"""Training-health diagnostics for the scaling study (JEPA scaling v3, WP7).

Every `every_steps` optimizer steps the trainer logs, on a FIXED held-out batch (so values are
comparable across steps and cells):
  * RankMe (Garrido 2023), feature variance (mean / min over dims), covariance-spectrum
    top-1 fraction and participation ratio of the target-encoder pooled features;
  * the held-out JEPA loss;
and, from the training step itself, the McCandlish gradient-noise-scale ingredients
(|G|^2 estimate, tr(Sigma) estimate, B_noise) from per-rank vs all-reduced gradient norms.

Design constraints (see memory: data-dependent collectives deadlock):
  * whether a step is a health step is a PURE function of the global step, identical on all
    ranks; every collective is entered by every rank unconditionally on those steps;
  * tensors, not objects, are gathered (all_gather_object is unreliable on XPU);
  * diagnostics never stop a run. Missing inputs produce NaN columns.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

NAN = float("nan")

# Appended to the phase CSV after `loginfo-ms` (columns only ever grow at the end).
SCHED_COLUMNS = ("samples-seen", "sched-B", "sched-eta", "sched-rho", "sched-beta2", "sched-lam")
HEALTH_COLUMNS = (
    "h-rankme",
    "h-featvar",
    "h-featvar-min",
    "h-spec-top1",
    "h-spec-pr",
    "h-heldout-loss",
    "h-gns-g2",
    "h-gns-s",
    "h-bnoise",
)
SADL_HEALTH_COLUMNS = (
    "h-sadl-fh",
    "h-sadl-fexc",
    "h-patch-rankme",
)


@dataclass(frozen=True)
class HealthConfig:
    enabled: bool = False
    every_steps: int = 1000
    heldout_csv: Optional[str] = None  # CSV-of-paths of the fixed held-out clips (K700 slice)
    heldout_clips: int = 512
    gns: bool = True
    sadl: bool = False
    sadl_tokens_per_clip: int = 16
    sadl_gamma: float = 9.0

    def active_columns(self) -> tuple:
        return HEALTH_COLUMNS + (SADL_HEALTH_COLUMNS if self.sadl else ())

    @staticmethod
    def from_cfg(d: Optional[dict]) -> "HealthConfig":
        d = dict(d or {})
        if "k700_batch" in d:  # alias used in the WP spec
            d.setdefault("heldout_csv", d.pop("k700_batch"))
        known = HealthConfig.__dataclass_fields__
        bad = set(d) - set(known)
        if bad:
            raise ValueError(f"unknown health keys: {sorted(bad)}")
        hc = HealthConfig(**d)
        if hc.every_steps <= 0 or hc.heldout_clips <= 0:
            raise ValueError("health.every_steps and health.heldout_clips must be positive")
        if hc.sadl_tokens_per_clip <= 0 or hc.sadl_gamma <= 0:
            raise ValueError("health.sadl_tokens_per_clip and health.sadl_gamma must be positive")
        return hc


def is_health_step(global_step_after: int, hc: HealthConfig) -> bool:
    """True if the step that brings the run to ``global_step_after`` completed steps is a
    health step. Pure; the trainer evaluates it identically on every rank."""
    return bool(hc.enabled and global_step_after > 0 and global_step_after % hc.every_steps == 0)


# --------------------------------------------------------------------------- feature metrics
def _cov_eigs(X: np.ndarray) -> np.ndarray:
    Xc = X.astype(np.float64) - X.astype(np.float64).mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    return s**2 / max(len(X) - 1, 1)


def feature_metrics(X: np.ndarray) -> Dict[str, float]:
    """X: [n, d] pooled features. Same RankMe definition as scaling/info/metrics.py."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2 or not np.isfinite(X).all():
        return dict.fromkeys(("rankme", "featvar", "featvar_min", "spec_top1", "spec_pr"), NAN)
    lam = np.clip(_cov_eigs(X), 0.0, None)
    s = np.sqrt(lam)
    p = s / max(s.sum(), 1e-30) + 1e-12
    rankme = float(np.exp(-(p * np.log(p)).sum()))
    tot = float(lam.sum())
    var = X.var(axis=0, ddof=1)
    return dict(
        rankme=rankme,
        featvar=float(var.mean()),
        featvar_min=float(var.min()),
        spec_top1=float(lam[0] / tot) if tot > 0 else NAN,
        spec_pr=float(tot**2 / max((lam**2).sum(), 1e-30)) if tot > 0 else NAN,
    )


def sadl_from_moments(
    sum_x: np.ndarray, sum_xx: np.ndarray, n_tok: float, gamma: float = 9.0
) -> Dict[str, float]:
    """Compute SADL common-mode energy fraction f_H, uncentered excitation capacity F_exc(H)
    (arXiv:2611.21596), and centered patch-token RankMe from sufficient statistics
    (sum_x: [D], sum_xx: [D, D], n_tok: scalar) accumulated in float64 across ranks."""
    n = float(n_tok)
    sum_x = np.asarray(sum_x, dtype=np.float64)
    sum_xx = np.asarray(sum_xx, dtype=np.float64)
    if (
        n < 2.0
        or sum_x.ndim != 1
        or sum_xx.ndim != 2
        or sum_xx.shape != (sum_x.shape[0], sum_x.shape[0])
        or not (np.isfinite(sum_x).all() and np.isfinite(sum_xx).all())
    ):
        return {"sadl_fh": NAN, "sadl_fexc": NAN, "patch_rankme": NAN}
    d = sum_x.shape[0]
    mu = sum_x / n
    m2 = 0.5 * (sum_xx + sum_xx.T) / n  # uncentered E[x x^T]
    e_h = float(np.trace(m2)) / float(d)
    if e_h <= 1e-30:
        return {"sadl_fh": NAN, "sadl_fexc": NAN, "patch_rankme": NAN}
    cov = m2 - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    tr_cov = max(float(np.trace(cov)), 0.0)
    f_h = tr_cov / (float(d) * e_h)
    evals_u = np.clip(np.linalg.eigvalsh(m2), 0.0, None)
    lam_norm = evals_u / e_h
    f_exc = float(np.mean(lam_norm / (lam_norm + float(gamma))))
    evals_c = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    s = np.sqrt(evals_c)
    s_sum = float(s.sum())
    if s_sum <= 1e-30:
        patch_rankme = NAN
    else:
        p = s / s_sum + 1e-12
        patch_rankme = float(np.exp(-(p * np.log(p)).sum()))
    return {"sadl_fh": float(f_h), "sadl_fexc": f_exc, "patch_rankme": patch_rankme}


def sample_strided_patch_tokens(tokens: torch.Tensor, k: int) -> torch.Tensor:
    """Deterministically pick up to `k` uniformly strided patch tokens per clip from
    `tokens: [B, N, D]` -> `[B * k_eff, D]` float64."""
    B, N, D = tokens.shape
    k_eff = min(int(k), int(N))
    if k_eff <= 0:
        return tokens.new_empty((0, D), dtype=torch.float64)
    idx = torch.linspace(0, N - 1, steps=k_eff, device=tokens.device).round().long()
    return tokens[:, idx, :].reshape(-1, D).to(torch.float64)


def reduce_sadl_moments(
    sum_x: torch.Tensor, sum_xx: torch.Tensor, n_tok: float, world_size: int
) -> tuple:
    """Single unconditional float64 all_reduce(SUM) of packed (sum_x, sum_xx, n_tok).
    ALL ranks must call on health steps."""
    d = sum_x.shape[0]
    packed = torch.empty(d + d * d + 1, dtype=torch.float64, device=sum_x.device)
    packed[:d] = sum_x
    packed[d : d + d * d] = sum_xx.reshape(-1)
    packed[-1] = float(n_tok)
    if world_size > 1:
        import torch.distributed as dist

        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    p_cpu = packed.cpu().numpy()
    return p_cpu[:d], p_cpu[d : d + d * d].reshape(d, d), float(p_cpu[-1])


def sigreg_loss(
    tokens: torch.Tensor, n_slices: int = 256, n_t: int = 17, t_max: float = 3.0
) -> torch.Tensor:
    """Epps-Pulley sliced isotropic Gaussian characteristic-function regularizer (LeJEPA / SADL)
    on final-layer visible encoder tokens `tokens: [N, D]`."""
    z = tokens.float()
    if z.ndim > 2:
        z = z.reshape(-1, z.shape[-1])
    N, D = z.shape
    if N < 4:
        return z.new_zeros(())
    # Per-channel standardization so SIGReg regularizes geometry/isotropy without fighting LayerNorm scale
    z = (z - z.mean(dim=0, keepdim=True)) / (z.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5))
    dirs = torch.randn(D, int(n_slices), device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = z @ dirs  # [N, n_slices]
    t = torch.linspace(-t_max, t_max, int(n_t), device=z.device, dtype=z.dtype)
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_re = torch.cos(ang).mean(dim=0)
    ecf_im = torch.sin(ang).mean(dim=0)
    target_re = torch.exp(-0.5 * (t ** 2)).view(1, -1)
    w = torch.exp(-0.5 * (t ** 2)).view(1, -1)
    return (((ecf_re - target_re) ** 2 + ecf_im ** 2) * w).mean()


# --------------------------------------------------------------------------- gradient noise scale
def gns_estimate(small_sq: float, big_sq: float, b_small: int, b_big: int) -> Dict[str, float]:
    """McCandlish et al. 2018 (App. A) two-batch-size estimator.

    small_sq: mean over ranks of |g_rank|^2 (batch b_small); big_sq: |g_allreduced|^2 (batch
    b_big = world * b_small). Returns the unbiased |G|^2 and S = tr(Sigma) estimates and
    B_noise = S/|G|^2. Single-step values are noisy and G2 can be negative: AVERAGE g2 and s
    over many health steps BEFORE taking the ratio (this is why they are logged raw)."""
    if not (b_big > b_small > 0) or not all(map(math.isfinite, (small_sq, big_sq))):
        return dict(g2=NAN, s=NAN, bnoise=NAN)
    g2 = (b_big * big_sq - b_small * small_sq) / (b_big - b_small)
    s = (small_sq - big_sq) / (1.0 / b_small - 1.0 / b_big)
    return dict(g2=g2, s=s, bnoise=(s / g2) if g2 > 0 else NAN)


class GnsAccumulator:
    """Collects sum_buckets |local bucket|^2 inside a DDP comm hook (before the all-reduce)."""

    def __init__(self):
        self.active = False
        self.sq: Optional[torch.Tensor] = None

    def arm(self, device) -> None:
        self.sq = torch.zeros((), device=device, dtype=torch.float32)
        self.active = True

    def disarm(self) -> Optional[torch.Tensor]:
        self.active = False
        out, self.sq = self.sq, None
        return out


def register_gns_hook(ddp_module, acc: GnsAccumulator, bf16: bool = False) -> None:
    """Register ONE comm hook on a DDP module that records the local gradient norm^2 and then
    delegates to the usual all-reduce (or bf16-compressed all-reduce). Replaces, never stacks
    with, the trainer's own bf16 hook registration (DDP allows a single hook)."""
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    inner = default_hooks.bf16_compress_hook if bf16 else default_hooks.allreduce_hook

    def hook(state, bucket):
        if acc.active:
            acc.sq += bucket.buffer().detach().float().pow(2).sum()
        return inner(state, bucket)

    ddp_module.register_comm_hook(None, hook)


@torch.no_grad()
def reduced_grad_sq(params) -> torch.Tensor:
    """|g|^2 of the (already all-reduced) gradient: identical on every rank. Stays on device."""
    sq = None
    for p in params:
        if p.grad is not None:
            t = p.grad.detach().float().pow(2).sum()
            sq = t if sq is None else sq + t
    if sq is None:
        raise RuntimeError("no gradients present for GNS")
    return sq


# --------------------------------------------------------------------------- fixed held-out batch
def shard_ids(n: int, rank: int, world_size: int) -> List[int]:
    """Clip ids rank ``rank`` loads: ceil(n/world) contiguous ids, wrapped mod n so every rank
    holds the same count (equal-size all_gather). Rows with a position >= n in the gathered
    rank-ordered tensor are padding and dropped by ``assemble``."""
    per = -(-n // world_size)
    return [(rank * per + j) % n for j in range(per)]


def assemble(gathered: torch.Tensor, n: int) -> torch.Tensor:
    """Rank-ordered gathered rows [world*per, ...] -> the n original clips in id order."""
    return gathered[:n]


def gather_rows(local: torch.Tensor, world_size: int) -> torch.Tensor:
    """Equal-size all_gather of a per-rank [per, ...] tensor (ALL ranks must call)."""
    if world_size == 1:
        return local
    import torch.distributed as dist

    out = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(out, local.contiguous())
    return torch.cat(out, dim=0)


def mean_over_ranks(vals: Sequence[float], device, world_size: int) -> List[float]:
    """All-reduce-mean of a small vector (ALL ranks must call)."""
    t = torch.tensor(list(vals), dtype=torch.float64, device=device)
    if world_size > 1:
        import torch.distributed as dist

        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t /= world_size
    return [float(x) for x in t.cpu()]


def build_heldout(
    hc: HealthConfig,
    *,
    rank: int,
    world_size: int,
    fps,
    fpc: int,
    crop_size: int,
    mask_collator,
):
    """This rank's shard of the fixed held-out batch, collated by the (separate, health-only)
    mask collator so masks are the same at every health step. Returns ``(sample, n)``: the
    collated sample (the same structure the trainer's loader yields) and the number of distinct
    held-out clips n; ``(None, 0)`` when no source is configured / any failure occurs --
    diagnostics must never stop training. CPU RNG state is saved/restored."""
    if not hc.heldout_csv:
        return None, 0
    import random

    from app.vjepa_2_1.transforms import make_transforms
    from src.datasets.video_dataset import VideoDataset

    state = (torch.get_rng_state(), random.getstate(), np.random.get_state())
    try:
        tf = make_transforms(
            random_horizontal_flip=False,
            random_resize_aspect_ratio=(1.0, 1.0),
            random_resize_scale=(1.0, 1.0),
            reprob=0.0,
            auto_augment=False,
            motion_shift=False,
            crop_size=crop_size,
        )
        ds = VideoDataset(
            data_paths=[hc.heldout_csv],
            dataset_fpcs=[fpc],
            fps=fps,
            frame_step=None,
            transform=tf,
            random_clip_sampling=False,
        )
        n = min(hc.heldout_clips, len(ds))
        ids = shard_ids(n, rank, world_size)
        batch = [ds[i] for i in ids]
        return mask_collator(batch), n
    except Exception as e:  # noqa: BLE001
        print(f"[health] held-out batch unavailable on rank {rank}: {e}")
        return None, 0
    finally:
        torch.set_rng_state(state[0])
        random.setstate(state[1])
        np.random.set_state(state[2])
