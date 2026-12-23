"""Sample-indexed training schedule for the JEPA scaling v3 study (plan 3.4, 3.5, 3.7).

Everything here is a pure function of ``s`` (clips seen) and a config, so a cooldown
branch taken at D has exactly the history of an independent run of length D, and a
relaunch at a different width cannot change the schedule.

Units: ``s``, thresholds, warmup, D_total are all in CLIPS (not iterations).

Conventions (documented because the plan leaves them implicit):
  * B(s) switches at ``thresholds``; each threshold is snapped UP so the switch lands
    on a step boundary of the batch in force before it (``snap_to_step``, default on).
    Without this, 0.405M is not a multiple of B=96 and "checkpoint exactly at the
    threshold" is impossible. The snap is < B clips (< 0.03%).
  * eta, lam ramp linearly from the old level to the new one over ``ramp_clips`` after a
    threshold; rho and beta2 switch instantly with B (they are defined by B).
  * Cooldown starts at s_c = 0.85 * D_total (snapped up to a step boundary). Thresholds
    in [s_c, D_total] are deferred. Everything but eta is frozen at its s_c value.
  * At s = s_c the branch reports the PRE-switch regime if a threshold equals s_c.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, List, Optional, Tuple

TILES_PER_NODE = 12


@dataclass(frozen=True)
class ScheduleConfig:
    # batch ladder: batches[k] is in force from thresholds[k-1] to thresholds[k]
    thresholds: Tuple[float, ...] = (66_000, 405_000, 2_470_000)
    batches: Tuple[int, ...] = (48, 96, 192, 384)
    ref_batch: int = 192
    warmup_clips: float = 24_000
    ramp_clips: float = 24_000
    snap_to_step: bool = True

    # LR: eta(B) = eta192 * m ** log2(B / ref_batch)
    eta192: float = 1.75e-4
    m: float = math.sqrt(2.0)

    # EMA
    rho_mode: str = "tau_fixed"  # "tau_fixed" | "run_relative"
    rho192: float = 0.9985
    run_relative_tau_div: float = 7.8  # tau_EMA = D_total / 7.8 clips

    # AdamW
    beta2_192: float = 0.999

    # weight decay: eta*lam doubles per doubling of B
    lam192: float = 0.04
    wd_mode: str = "fixed_tau"  # "fixed_tau" | "tau_pl"
    N: Optional[float] = None  # encoder params of this cell (tau_pl only)
    N_ref: float = 86.2e6  # base rung encoder params (tau_pl anchor)
    D_ref: float = 8_000_000  # common WD reference horizon (plan 3.5)

    # cooldown / branch
    D_total: Optional[float] = None  # None => trunk (no cooldown)
    cooldown_frac: float = 0.15
    s_c: Optional[float] = None  # explicit branch point; default 0.85 * D_total

    def __post_init__(self):
        assert len(self.batches) == len(self.thresholds) + 1
        assert list(self.thresholds) == sorted(self.thresholds)
        assert self.rho_mode in ("tau_fixed", "run_relative")
        assert self.wd_mode in ("fixed_tau", "tau_pl")
        if self.wd_mode == "tau_pl":
            assert self.N is not None, "tau_pl needs cfg.N"

    @staticmethod
    def from_dict(d: Optional[dict]) -> "ScheduleConfig":
        d = dict(d or {})
        known = {f.name for f in fields(ScheduleConfig)}
        bad = set(d) - known
        assert not bad, f"unknown schedule keys: {sorted(bad)}"
        for k in ("thresholds", "batches"):
            if k in d:
                d[k] = tuple(d[k])
        return ScheduleConfig(**d)

    def trunk(self) -> "ScheduleConfig":
        return replace_cfg(self, D_total=None, s_c=None)


def replace_cfg(cfg: ScheduleConfig, **kw) -> ScheduleConfig:
    d = asdict(cfg)
    d.update(kw)
    return ScheduleConfig.from_dict(d)


def schedule_hash(cfg: ScheduleConfig) -> str:
    """Stable hash of the schedule. Excludes D_total/s_c so a trunk and its branches
    share a hash (the branch is the same schedule, cooldown aside)."""
    d = asdict(cfg)
    d.pop("D_total")
    d.pop("s_c")
    blob = json.dumps(d, sort_keys=True, separators=(",", ":"), default=float)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def thresholds(cfg: ScheduleConfig) -> List[int]:
    """Effective (step-snapped) thresholds in clips."""
    out: List[int] = []
    prev = 0
    for k, thr in enumerate(cfg.thresholds):
        if cfg.snap_to_step:
            b = cfg.batches[k]
            t = prev + max(1, math.ceil((thr - prev) / b)) * b
        else:
            t = int(round(thr))
        out.append(t)
        prev = t
    return out


def _segment(s: float, thr: List[float]) -> int:
    k = 0
    while k < len(thr) and s >= thr[k]:
        k += 1
    return k


def cooldown_start(cfg: ScheduleConfig) -> Optional[float]:
    """s_c for a branch, or None for a trunk. Snapped up to a step boundary of the
    batch in force at 0.85*D (clamped to the next threshold)."""
    if cfg.D_total is None:
        return None
    if cfg.s_c is not None:
        return float(cfg.s_c)
    raw = (1.0 - cfg.cooldown_frac) * cfg.D_total
    if not cfg.snap_to_step:
        return raw
    thr = thresholds(cfg)
    k = _segment(raw, thr)
    start = thr[k - 1] if k > 0 else 0
    b = cfg.batches[k]
    sc = start + math.ceil((raw - start) / b) * b
    if k < len(thr):
        sc = min(sc, thr[k])
    return float(sc)


def _log2_ratio(B: int, cfg: ScheduleConfig) -> float:
    return math.log2(B / cfg.ref_batch)


def _eta_level(B: int, cfg: ScheduleConfig) -> float:
    return cfg.eta192 * cfg.m ** _log2_ratio(B, cfg)


def _lam_level(B: int, s: float, cfg: ScheduleConfig) -> float:
    if cfg.wd_mode == "fixed_tau":
        # eta*lam doubles per doubling => lam *= 2/m per doubling
        return cfg.lam192 * (2.0 / cfg.m) ** _log2_ratio(B, cfg)
    # tau_pl: lam = B / (eta * tau_PL(N, s)); tau_PL = tau_ref * sqrt(s/D_ref) * sqrt(N/N_ref)
    # anchored so tau_PL == tau_fixed at (N_ref, D_ref).
    tau_ref = cfg.ref_batch / (cfg.eta192 * cfg.lam192)
    s_eff = max(s, 1.0)
    tau = tau_ref * math.sqrt(s_eff / cfg.D_ref) * math.sqrt(cfg.N / cfg.N_ref)
    return B / (_eta_level(B, cfg) * tau)


def _trunk_state(s: float, cfg: ScheduleConfig, thr: List[float]) -> Dict:
    k = _segment(s, thr)
    B = cfg.batches[k]
    eta_t, lam_t = _eta_level(B, cfg), _lam_level(B, s, cfg)
    ramp = 1.0
    ramping = False
    if k > 0:
        since = s - thr[k - 1]
        if since < cfg.ramp_clips:
            ramp = since / cfg.ramp_clips
            ramping = True
            Bp = cfg.batches[k - 1]
            eta_p, lam_p = _eta_level(Bp, cfg), _lam_level(Bp, s, cfg)
            eta_t = eta_p + ramp * (eta_t - eta_p)
            lam_t = lam_p + ramp * (lam_t - lam_p)
    warm = min(1.0, s / cfg.warmup_clips) if cfg.warmup_clips > 0 else 1.0
    phase = "warmup" if s < cfg.warmup_clips else "stable"
    return dict(
        B=B,
        segment=k,
        eta=eta_t * warm,
        lam=lam_t,
        beta2=cfg.beta2_192 ** (B / cfg.ref_batch),
        phase=phase,
        ramping=ramping,
    )


def _rho(B: int, cfg: ScheduleConfig) -> float:
    if cfg.rho_mode == "tau_fixed":
        return cfg.rho192 ** (B / cfg.ref_batch)
    assert (
        cfg.D_total is not None
    ), "run_relative EMA needs D_total (one run per D; trunks cannot use it)"
    tau = cfg.D_total / cfg.run_relative_tau_div
    return 1.0 - B / tau


def state(s: float, cfg: ScheduleConfig) -> Dict:
    """Schedule at s clips seen -> dict(B, eta, rho, beta2, lam, phase, segment,
    ramping, s_c). ``eta``/``lam`` are the base (mu-P multiplier = 1) values."""
    thr = [float(t) for t in thresholds(cfg)]
    sc = cooldown_start(cfg)
    if sc is None:
        st = _trunk_state(s, cfg, thr)
        st["s_c"] = None
    else:
        # thresholds in [s_c, D_total] are deferred
        thr = [t for t in thr if t < sc or t > cfg.D_total]
        if s < sc:
            st = _trunk_state(s, cfg, thr)
        else:
            st = _trunk_state(sc, cfg, thr)  # freeze B, rho, beta2, lam, eta_c
            eta_c = st["eta"]
            D = cfg.D_total
            if s >= D:
                st["eta"], st["phase"] = 0.0, "done"
            else:
                t = (s - sc) / (D - sc)
                st["eta"], st["phase"] = eta_c * (1.0 - math.sqrt(t)), "cooldown"
            st["ramping"] = False
        st["s_c"] = sc
    st["rho"] = _rho(st["B"], cfg)
    return st


def next_switch(s: float, cfg: ScheduleConfig) -> Optional[int]:
    """Clip count of the next (non-deferred) batch switch strictly after s, or None.
    The trainer must checkpoint exactly there and exit with code 42."""
    thr = thresholds(cfg)
    sc = cooldown_start(cfg)
    if sc is not None:
        thr = [t for t in thr if t < sc]  # later ones are deferred or past D
    for t in thr:
        if t > s:
            return int(t)
    return None


def nodes_for_batch(B: int, bs_per_rank: int, tiles_per_node: int = TILES_PER_NODE) -> int:
    """Arm width n = B / (12 * bs) (plan 3.5). Asserts exact divisibility."""
    per_node = tiles_per_node * bs_per_rank
    assert B % per_node == 0, f"B={B} not divisible by {tiles_per_node}*bs={per_node}"
    return B // per_node
