"""Trainer-side helpers for the sample-indexed schedule (JEPA scaling v3, WP3b/WP4b-f).

Everything that decides *what the trainer does at sample count s* is a pure function here so
it can be unit-tested on CPU without building a model:

  * apply_schedule_state  -- write state(s) into optimizer param groups (lr/wd/betas)
  * plan_switch           -- batch-switch decision (exit-42 protocol) + switch.json
  * branch_targets/hits   -- where a trunk must write its stable 0.85*D_k checkpoints
  * run_end_samples       -- when a run stops
  * sample-state blob     -- what a checkpoint carries to resume mid-epoch and exactly
  * RNG / mask-collator counter capture + restore

Checkpoint blobs contain only plain python + tensors so they load under weights_only=True.
"""

import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.utils.sample_schedule import (
    TILES_PER_NODE,
    ScheduleConfig,
    cooldown_start,
    next_switch,
    nodes_for_batch,
    replace_cfg,
    schedule_hash,
    state,
)

EXIT_SWITCH = 42
SAMPLE_STATE_VERSION = 1


# --------------------------------------------------------------------------- schedule -> optimizer
def apply_schedule_state(optimizer, st: Dict) -> None:
    """Write ``state(s)`` into the optimizer. lr = eta * lr_mult; wd = lam * wd_mult (groups
    flagged WD_exclude keep their weight_decay); beta2 from the schedule, beta1 untouched.
    Groups without lr_mult/wd_mult (the SP groups) get multiplier 1."""
    for g in optimizer.param_groups:
        g["lr"] = st["eta"] * g.get("lr_mult", 1.0)
        if not g.get("WD_exclude", False):
            g["weight_decay"] = st["lam"] * g.get("wd_mult", 1.0)
        if "betas" in g:
            g["betas"] = (g["betas"][0], st["beta2"])


def lambda_ctx_iter(samples_seen: int, cfg: ScheduleConfig) -> int:
    """Iteration index fed to Lambda_LinearWarmupHold in sample mode: the step count a
    reference-batch run would have reached. A pure function of s (B-independent)."""
    return int(samples_seen // cfg.ref_batch)


# --------------------------------------------------------------------------- run length
def run_end_samples(cfg: ScheduleConfig, branch_points: Optional[List[float]], trunk_end: Optional[float]) -> int:
    """Samples at which this run stops. Branch/standalone run: D_total. Trunk: explicit
    ``trunk_end`` if given, else the last branch point s_c(D_max)."""
    if cfg.D_total is not None:
        return int(cfg.D_total)
    if trunk_end is not None:
        return int(trunk_end)
    if branch_points:
        return int(max(branch_targets(cfg, branch_points)))
    raise ValueError(
        "sample schedule run has no end: set meta.D_total (branch/standalone), "
        "meta.branch_points (trunk) or meta.trunk_end_samples"
    )


# --------------------------------------------------------------------------- batch switch (exit 42)
def plan_switch(
    s_prev: int, s_new: int, cfg: ScheduleConfig, bs_per_rank: int, tiles_per_node: int = TILES_PER_NODE
) -> Optional[Dict]:
    """Decide, after a step moved samples_seen s_prev -> s_new, whether the process must
    checkpoint and exit 42. Pure in (s_prev, s_new, cfg, bs_per_rank, tiles_per_node), where
    bs_per_rank is the per-rank batch of one OPTIMIZER step (batch_size * true_accum). Returns the switch.json payload
    (without ckpt_path) or None.

    The batch-ladder thresholds are snapped to step boundaries by the schedule, so a switch
    always lands exactly on s_new; anything else means the run's actual steps disagree with
    the schedule and silently continuing would corrupt the history -> raise.
    """
    t = next_switch(s_prev, cfg)
    if t is None or t > s_new:
        return None
    if t != s_new:
        raise RuntimeError(
            f"batch switch at {t} is not on a step boundary (s_prev={s_prev}, s_new={s_new}); "
            "the schedule and the actual step sizes disagree"
        )
    old_B = state(s_prev, cfg)["B"]
    new_B = state(t, cfg)["B"]
    if new_B == old_B:
        return None
    return dict(
        samples_seen=int(t),
        new_B=int(new_B),
        new_nodes=int(nodes_for_batch(new_B, bs_per_rank, tiles_per_node)),
        new_ranks=int(new_B // bs_per_rank),
        schedule_hash=schedule_hash(cfg),
    )


def write_switch_json(path: str, plan: Dict, ckpt_path: str) -> None:
    payload = dict(plan, ckpt_path=ckpt_path)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# --------------------------------------------------------------------------- branch points
def branch_targets(cfg: ScheduleConfig, d_list: List[float]) -> Dict[int, float]:
    """{s_c: D_k} for each branch D. A trunk checkpoints at s_c(D_k) = 0.85*D_k (snapped)."""
    out: Dict[int, float] = {}
    for D in d_list:
        sc = cooldown_start(replace_cfg(cfg.trunk(), D_total=float(D)))
        out[int(sc)] = float(D)
    return out


def branch_hits(s_prev: int, s_new: int, targets: Dict[int, float]) -> List[Tuple[int, float]]:
    """Branch points crossed by the step s_prev -> s_new, as sorted [(s_c, D_k)]."""
    hits = sorted((sc, D) for sc, D in targets.items() if s_prev < sc <= s_new)
    for sc, _ in hits:
        if sc != s_new:
            raise RuntimeError(
                f"branch point s_c={sc} is not on a step boundary (step {s_prev}->{s_new}); "
                "a branch from this checkpoint would not reproduce an independent run"
            )
    return hits


def branch_ckpt_name(s_c: int, D: float) -> str:
    return f"trunk_s{int(s_c)}_D{int(D)}.pth.tar"


def make_branch_cfg(cfg: ScheduleConfig, D_total: float, ckpt_samples_seen: int) -> ScheduleConfig:
    """Schedule of a cooldown branch: s_c is the checkpoint's samples_seen, which must equal
    the default 0.85*D_total (snapped). A mismatch means the wrong checkpoint/D pairing."""
    default_sc = cooldown_start(replace_cfg(cfg.trunk(), D_total=float(D_total)))
    if int(default_sc) != int(ckpt_samples_seen):
        raise ValueError(
            f"branch checkpoint is at samples_seen={ckpt_samples_seen} but D_total={D_total} "
            f"puts the cooldown start at {int(default_sc)}"
        )
    return replace_cfg(cfg.trunk(), D_total=float(D_total), s_c=float(ckpt_samples_seen))


# --------------------------------------------------------------------------- RNG
def capture_rng(device_type: str = "cpu") -> Dict:
    py = random.getstate()
    np_s = np.random.get_state()
    out = {
        "torch": torch.get_rng_state(),
        "python": {"version": py[0], "state": list(py[1]), "gauss": py[2]},
        "numpy": {
            "keys": torch.from_numpy(np_s[1].astype(np.int64)),
            "pos": int(np_s[2]),
            "has_gauss": int(np_s[3]),
            "cached": float(np_s[4]),
        },
    }
    if device_type == "xpu" and hasattr(torch, "xpu"):
        out["xpu"] = torch.xpu.get_rng_state()
    elif device_type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state()
    return out


def restore_rng(rng: Dict, device_type: str = "cpu") -> None:
    torch.set_rng_state(rng["torch"])
    py = rng["python"]
    random.setstate((py["version"], tuple(py["state"]), py["gauss"]))
    n = rng["numpy"]
    np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached"]))
    if device_type == "xpu" and "xpu" in rng and hasattr(torch, "xpu"):
        torch.xpu.set_rng_state(rng["xpu"])
    elif device_type == "cuda" and "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"])


def reseed_rank(seed: int, rank: int, samples_seen: int) -> None:
    """Deterministic per-rank RNG for ranks that have no saved state (only rank 0 writes)."""
    s = (int(seed) * 1_000_003 + int(rank) * 7919 + int(samples_seen)) % (2**31 - 1)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# --------------------------------------------------------------------------- mask collator counter
def collator_calls_set(collator, n_calls: int) -> None:
    """Mask generators seed from a shared call counter (-1 before the first call). Set it as
    if ``n_calls`` collates had happened. Must run BEFORE the loader's workers start."""
    for gens in collator.mask_generators.values():
        for g in gens:
            with g._itr_counter.get_lock():
                g._itr_counter.value = int(n_calls) - 1


def collator_calls_get(collator) -> List[int]:
    return [
        int(g._itr_counter.value) + 1
        for gens in collator.mask_generators.values()
        for g in gens
    ]


# --------------------------------------------------------------------------- checkpoint blob
def build_sample_state(
    *,
    samples_seen: int,
    global_step: int,
    itr_in_epoch: int,
    B: int,
    cfg: ScheduleConfig,
    stream,
    collator_calls: int,
    rng: Optional[Dict],
    opt_saved: bool,
    true_accum: int = 1,
) -> Dict:
    return dict(
        version=SAMPLE_STATE_VERSION,
        samples_seen=int(samples_seen),
        global_step=int(global_step),
        itr_in_epoch=int(itr_in_epoch),
        B=int(B),
        schedule_hash=schedule_hash(cfg),
        D_total=None if cfg.D_total is None else float(cfg.D_total),
        s_c=None if cooldown_start(cfg) is None else float(cooldown_start(cfg)),
        stream=stream.state_dict(samples_seen),
        collator_calls=int(collator_calls),
        true_accum=int(true_accum),
        opt_saved=bool(opt_saved),
        rng=rng,
    )


def check_sample_state(blob: Dict, *, cfg: ScheduleConfig, stream) -> int:
    """Assert a checkpoint's sample state is compatible with this run; return samples_seen."""
    assert blob.get("version") == SAMPLE_STATE_VERSION, f"sample_state version {blob.get('version')}"
    mine = schedule_hash(cfg)
    assert blob["schedule_hash"] == mine, (
        f"schedule hash mismatch on resume: ckpt={blob['schedule_hash']} now={mine} "
        "(the batch ladder / eta / rho / beta2 / lambda / warmup config changed)"
    )
    s = stream.check_state(blob["stream"])
    assert s == int(blob["samples_seen"]), (s, blob["samples_seen"])
    return s


def peek_sample_state(path: str) -> Optional[Dict]:
    """Read only the sample_state (and epoch) of a checkpoint without materialising the
    weights: mmap keeps the 100s of GB of tensor storage unread. None for pre-v3 checkpoints."""
    try:
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    ss = ck.get("sample_state")
    if ss is not None:
        ss = dict(ss)
        ss["_epoch"] = int(ck["epoch"])
    return ss
