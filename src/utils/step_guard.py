"""Rank-symmetric optimizer-step guard shared by the V-JEPA 2.1 (P) and AC (A) trainers.

Every rank must make the same step / skip / abort decision. If one rank steps while
another skips, DDP replicas or FSDP shards drift apart, and nothing crashes to tell
you. This module turns each rank's LOCAL evidence into one GLOBAL decision:

    local flags (int32, on the backend device) = [bad_loss, bad_grad, spike]
    ONE unconditional all_reduce(MAX) of those flags over the WORLD group
    -> identical decision, identical streak counters, identical abort step on all ranks

The world group is used on purpose, not the HSDP replica subgroup. Under HSDP a NaN
in one parameter chunk only reaches that chunk's shard ranks through reduce-scatter.
A rank-local loss-spike flag, or a non-finite loss whose gradient happens to be
finite, never propagates through any gradient reduction. Relying on "NaN spreads
through the reduction" (the pre-WP2 P guard) therefore lets ranks disagree.

Contract for callers:
  * Call ``StepGuard.decide`` on EVERY rank, EVERY step, after backward (and after
    ``scaler.unscale_`` for FP16), and before any clip / skip / abort / optimizer
    branch. It must never be called from inside a per-rank conditional.
  * Every rank, including a spiking rank, runs the identical forward/backward/
    collective sequence. The spike only sets a flag.
  * ``StepGuard.apply`` takes the step, or skips it. On a globally rejected FP16
    step it never calls ``scaler.step()``. For a non-finite rejection it backs the
    scale off identically on every rank. For a spike-only rejection it leaves the
    scale and growth tracker untouched.

Cost: one 3-element int32 all_reduce per optimizer step plus one host sync, which
folds in the existing fused gradient scan (it was already one sync).
"""

import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.distributed as dist

BAD_LOSS, BAD_GRAD, SPIKE = 0, 1, 2


class StepGuardAbort(RuntimeError):
    """Raised on every rank on the same step when a streak limit is reached."""


@dataclass(frozen=True)
class StepDecision:
    bad_loss: bool  # global: some rank's loss was non-finite
    bad_grad: bool  # global: some rank's local grads (or grad shard) were non-finite
    spike: bool  # global: some rank's loss exceeded its spike bound
    nonfinite_streak: int
    spike_streak: int
    local: tuple  # THIS rank's (bad_loss, bad_grad, spike), for logging only

    @property
    def nonfinite(self):
        return self.bad_loss or self.bad_grad

    @property
    def reject(self):
        return self.bad_loss or self.bad_grad or self.spike


def grad_nonfinite(params, device):
    """One fused scan: sum each grad (NaN/Inf propagate), stack, one isfinite."""
    sums = [p.grad.sum() for p in params if p.grad is not None]
    if not sums:
        return torch.zeros((), dtype=torch.bool, device=device)
    return torch.logical_not(torch.isfinite(torch.stack(sums)).all()).to(device)


def local_flags(loss, params, spike, device):
    """int32 [bad_loss, bad_grad, spike] on ``device``, built without a host sync."""
    if torch.is_tensor(loss):
        bad_loss = torch.logical_not(torch.isfinite(loss.detach()).all()).to(device)
    else:
        bad_loss = torch.tensor(not math.isfinite(float(loss)), device=device)
    bad_grad = grad_nonfinite(params, device)
    spike_t = torch.tensor(bool(spike), device=device)
    return torch.stack([bad_loss, bad_grad, spike_t]).to(torch.int32)


def global_rejections(flags):
    """The ONE world all_reduce(MAX). Returns (global_flags, local_flags) as tuples of bool."""
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if distributed and dist.get_backend() == "xccl" and os.environ.get("VJEPA_CONTROL_BACKEND", "device") == "gloo":
        # Opt-in CPU gloo fallback for XCCL step-guard reductions.
        from src.utils.distributed import control_all_reduce

        local = flags.tolist()
        verdict = control_all_reduce(local, dist.ReduceOp.MAX)
        if os.environ.get("VJEPA_STEPGUARD_XCHECK") == "1":
            shadow = flags.clone()
            dist.all_reduce(shadow, op=dist.ReduceOp.MAX)
            _xcheck(shadow.tolist(), local, verdict)
        return tuple(map(bool, verdict)), tuple(map(bool, local))
    reduced = flags.clone()
    if distributed:
        dist.all_reduce(reduced, op=dist.ReduceOp.MAX)
    both = torch.cat([reduced, flags]).tolist()  # single host sync
    if os.environ.get("VJEPA_STEPGUARD_XCHECK") == "1":
        _xcheck(both[:3], both[3:])
    return tuple(bool(x) for x in both[:3]), tuple(bool(x) for x in both[3:])


_XCHECK = {"steps": 0, "mismatch": 0}


def _xcheck(device_global, local, ref=None):
    """DIAGNOSTIC (VJEPA_STEPGUARD_XCHECK=1): recompute the global MAX on the CPU control group and
    compare with the device-backend result (src/utils/distributed.py control_all_reduce explains why).
    One extra collective + host print per step; never changes the decision."""
    from src.utils.distributed import control_all_reduce

    if ref is None:
        ref = control_all_reduce(local, dist.ReduceOp.MAX)
    _XCHECK["steps"] += 1
    bad = [int(x) for x in device_global] != ref
    _XCHECK["mismatch"] += int(bad)
    if bad or _XCHECK["steps"] % 50 == 0:
        print(f"[STEPGUARD_XCHECK] rank={dist.get_rank()} step#{_XCHECK['steps']} device={list(device_global)} "
              f"control={ref} local={list(local)} mismatches={_XCHECK['mismatch']}", file=sys.stderr, flush=True)


class StepGuard:
    """Holds the two streak counters. Every rank updates them from the same global flags.

    nonfinite_streak counts consecutive steps with a global bad_loss or bad_grad, and
    resets on any globally finite step. The abort fires at ``>= nonfinite_max_streak``
    (the P trainer's VJEPA_NONFINITE_MAX_STREAK semantics). 0 disables it.

    spike_streak counts global spike rejections since the last ACCEPTED step. The abort
    fires at ``> spike_max_streak`` (the A trainer's MAX_REPEAT_COUNTS semantics).
    ``spike_max_streak=0`` DISABLES the spike breaker (same convention as
    ``nonfinite_max_streak=0``); pre-WP2 A code aborted on the first spike at 0.
    0 disables it.
    """

    def __init__(self, nonfinite_max_streak=20, spike_max_streak=0, device=None):
        self.nonfinite_max_streak = int(nonfinite_max_streak)
        self.spike_max_streak = int(spike_max_streak)
        self.device = device if device is not None else torch.device("cpu")
        self.nonfinite_streak = 0
        self.spike_streak = 0

    def decide(self, loss, params, spike=False, context=""):
        g, loc = global_rejections(local_flags(loss, params, spike, self.device))
        nonfinite = g[BAD_LOSS] or g[BAD_GRAD]
        self.nonfinite_streak = self.nonfinite_streak + 1 if nonfinite else 0
        if g[SPIKE]:
            self.spike_streak += 1
        elif not nonfinite:  # accepted step
            self.spike_streak = 0
        d = StepDecision(g[BAD_LOSS], g[BAD_GRAD], g[SPIKE], self.nonfinite_streak, self.spike_streak, loc)
        if self.nonfinite_max_streak > 0 and self.nonfinite_streak >= self.nonfinite_max_streak:
            raise StepGuardAbort(
                f"NON-FINITE guard fired on {self.nonfinite_streak} CONSECUTIVE steps {context} -- not a "
                f"transient (bad tile?); no optimizer step is being taken. Global "
                f"(bad_loss, bad_grad)=({d.bad_loss}, {d.bad_grad}); this rank local "
                f"(bad_loss, bad_grad, spike)={loc}. Limit VJEPA_NONFINITE_MAX_STREAK="
                f"{self.nonfinite_max_streak} (0 disables)."
            )
        if self.spike_max_streak > 0 and self.spike_streak > self.spike_max_streak:
            raise StepGuardAbort(
                f"Loss-spike guard skipped {self.spike_streak} consecutive steps "
                f"(> MAX_REPEAT_COUNTS={self.spike_max_streak}) {context}. Exiting rather than "
                f"burning more node-hours on a latched guard."
            )
        return d

    @staticmethod
    def apply(decision, optimizer, scaler=None):
        """Step (accepted) or skip (rejected), keeping GradScaler state rank-identical.

        Returns True if an optimizer step was taken. Does not zero the grads.
        """
        if not decision.reject:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            return True
        if scaler is not None:
            if decision.nonfinite:
                # Another rank or shard overflowed, while this rank's local found_inf may
                # be 0. Apply torch's own overflow rule identically on every rank:
                # scale *= backoff_factor, growth tracker reset to 0. Only the public API
                # is used (update(new_scale) + state_dict round trip), so a GradScaler
                # internals change cannot silently break it. Equivalence with a native
                # local overflow: tests/test_distributed_step_guard.py.
                _backoff_like_overflow(scaler)
            else:
                # Spike-only rejection: this is not an overflow. Keep the scale and growth
                # tracker, but clear the per-optimizer "already unscaled" state so the
                # next unscale_ works.
                scaler.update(new_scale=scaler.get_scale())
        return False


def _backoff_like_overflow(scaler):
    scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
    sd = scaler.state_dict()
    for key in ("scale", "_growth_tracker"):
        if key not in sd:
            raise RuntimeError(f"GradScaler.state_dict() has no {key!r}; step_guard backoff needs updating")
    sd["_growth_tracker"] = 0
    scaler.load_state_dict(sd)


def push_trailing_loss(trailing, loss, accepted, max_len):
    """Append ``loss`` to the spike-bound history only if the step was accepted AND
    the loss is finite. One NaN in the history makes mean/std NaN, ``loss > bound``
    is then always False, and the spike guard stays dead for the rest of the run."""
    if accepted and math.isfinite(loss):
        trailing = trailing + [loss]
        if len(trailing) > max_len:
            trailing = trailing[1:]
    return trailing


class StepEnd:
    """End-of-step sequence shared by both trainers. The trainers call this, and the
    tests call the same object.

        spike = se.is_spike(loss, epoch)     # rank-LOCAL evidence (before backward)
        ... identical backward (+ unscale_) on every rank ...
        d = se.step(...)                     # guard -> clip (accepted only) -> apply -> zero_grad
        <trainer: phase_timer.mark("opt_step_done")>
        se.finish(d, loss, ema_fn)           # EMA policy, then spike-history bookkeeping

    Spike protocol: a step is a spike if ANY rank's own loss exceeds mean + k*std of
    THAT rank's own trailing history. The global spike flag is therefore the OR of
    per-rank k-sigma tests. This is a protocol choice: the false-positive rate grows
    with world size, roughly 1 - (1 - p)^W. The consecutive-spike breaker is the guard's
    spike_streak. It counts only spike rejections, resets on an accepted step, and
    aborts at > spike_max_streak.

    ema_on_reject keeps each trainer's EXISTING schedule semantics. P (True): EMA updates
    on every step. A (False): EMA updates on accepted steps only. LR/WD follow attempted
    steps in both (schedulers step at the top of train_step, outside this class).
    """

    def __init__(
        self,
        guard,
        *,
        ema_on_reject,
        loss_reg_std_mult=None,
        num_tracking_steps=300,
        min_epoch=0,
        epoch_inclusive=True,
    ):
        self.guard = guard
        self.ema_on_reject = bool(ema_on_reject)
        self.std_mult = loss_reg_std_mult
        self.num_tracking_steps = int(num_tracking_steps)
        self.min_epoch = min_epoch
        self.epoch_inclusive = bool(epoch_inclusive)
        self.trailing = []
        self.last_bound = None  # (mean, std, bound) of the last evaluated spike test, for logging

    def is_spike(self, loss, epoch):
        if self.std_mult is None or len(self.trailing) <= int(0.5 * self.num_tracking_steps):
            return False
        if not (epoch >= self.min_epoch if self.epoch_inclusive else epoch > self.min_epoch):
            return False
        mean = sum(self.trailing) / len(self.trailing)
        std = math.sqrt(sum((x - mean) ** 2 for x in self.trailing) / len(self.trailing))
        bound = mean + self.std_mult * std
        self.last_bound = (mean, std, bound)
        return bool(float(loss) > bound)

    def step(self, *, loss, params, spike, optimizer, scaler=None, clip_fn=None, context=""):
        d = self.guard.decide(loss, params, spike=spike, context=context)
        if not d.reject and clip_fn is not None:
            clip_fn()  # globally agreed, so any collective inside (HSDP clip) stays matched
        self.guard.apply(d, optimizer, scaler)
        optimizer.zero_grad()
        return d

    def finish(self, decision, loss, ema_fn=None):
        out = None
        if ema_fn is not None and (self.ema_on_reject or not decision.reject):
            out = ema_fn()
        if self.std_mult is not None:
            accepted = not decision.reject
            self.trailing = push_trailing_loss(self.trailing, float(loss), accepted, self.num_tracking_steps)
        return out
