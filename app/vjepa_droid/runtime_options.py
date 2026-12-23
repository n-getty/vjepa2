"""Opt-in AC runtime performance knobs (WP7). Every default reproduces the pre-WP7 trainer exactly.

  VJEPA_AC_GRAD_NORM=legacy|fp64|reuse  grad-norm diagnostics on log iterations (DDP only):
      legacy (default) -- pre-WP7 FP64 norm, one host sync PER PARAMETER;
      fp64  -- same FP64 norm aggregated on device, ONE host sync;
      reuse -- when clip_grad runs, log clip_grad_norm_'s returned pre-clip norm (grad dtype,
               one sync, no second pass); without clipping falls back to fp64.
  VJEPA_DDP_BUCKET_MB (default 25), VJEPA_DDP_GRAD_AS_BUCKET_VIEW=1  DDP wrap kwargs.
  VJEPA_DDP_BF16_COMPRESS=1  bf16 gradient COMPRESSION comm hook (lossy all-reduce payload; unrelated
      to bf16 autocast). Same torch hook as the P trainer's VJEPA_BF16_COMM, deliberately a separate
      variable so a P launcher's export cannot change an AC run.
  VJEPA_AC_CKPT_EVERY=k (default 1)  with activation checkpointing on, recompute only predictor
      blocks i % k == 0 (k=1 = every block = today).
"""
import os

import torch

_GRAD_NORM_MODES = ("legacy", "fp64", "reuse")


def grad_norm_mode(env=os.environ):
    mode = env.get("VJEPA_AC_GRAD_NORM", "legacy")
    if mode not in _GRAD_NORM_MODES:
        raise ValueError(f"VJEPA_AC_GRAD_NORM={mode!r}; expected one of {_GRAD_NORM_MODES}")
    return mode


def fp64_grad_norm(params):
    """FP64 global L2 norm of the present grads as a 0-dim device tensor (no host sync)."""
    sq = [torch.linalg.vector_norm(p.grad.double()) ** 2 for p in params if p.grad is not None]
    if not sq:
        return torch.zeros((), dtype=torch.float64)
    return torch.stack(sq).sum().sqrt()


def clip_and_grad_norm(params, clip_grad, log_now, mode, mark=None):
    """Non-HSDP clip + optional pre-clip norm for the log. Returns the norm (float) iff log_now.

    Clipping is exactly torch.nn.utils.clip_grad_norm_(params, max_norm=clip_grad) as before.
    `mark("gn_calib_done")` fires between the norm and the clip (legacy phase boundary).
    """
    norm = None
    if log_now and (mode == "fp64" or clip_grad is None):
        norm = float(fp64_grad_norm(params))
    if mark is not None:
        mark("gn_calib_done")
    if clip_grad is not None:
        total = torch.nn.utils.clip_grad_norm_(params, max_norm=clip_grad)
        if log_now and norm is None:
            norm = float(total)
    return norm


def hsdp_grad_norm_note(mode, dist_strategy):
    """The HSDP path keeps its own global-norm clip/log; say so instead of ignoring the knob silently."""
    if dist_strategy != "hsdp" or mode == "legacy":
        return None
    return f"VJEPA_AC_GRAD_NORM={mode} is ignored under VJEPA_DIST_STRATEGY=hsdp (HSDP clip/log path = legacy)"


def ddp_wrap_kwargs(env=os.environ):
    kw = {"bucket_cap_mb": int(env.get("VJEPA_DDP_BUCKET_MB", "25"))}
    if env.get("VJEPA_DDP_GRAD_AS_BUCKET_VIEW") == "1":
        kw["gradient_as_bucket_view"] = True
    return kw


def maybe_register_bf16_compress(ddp_module, env=os.environ):
    if env.get("VJEPA_DDP_BF16_COMPRESS") != "1":
        return False
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    ddp_module.register_comm_hook(None, default_hooks.bf16_compress_hook)
    return True


def ac_ckpt_every(env=os.environ):
    raw = env.get("VJEPA_AC_CKPT_EVERY", "1")
    try:
        k = int(raw)
    except ValueError:
        raise ValueError(f"VJEPA_AC_CKPT_EVERY={raw!r} must be a positive integer") from None
    if k < 1:
        raise ValueError(f"VJEPA_AC_CKPT_EVERY={raw!r} must be a positive integer")
    return k


class _TorchDeviceMem:
    def __init__(self, mod, index):
        self._m, self._i = mod, index

    def reset(self):
        self._m.reset_peak_memory_stats(self._i)

    def peak_reserved(self):
        return int(self._m.max_memory_reserved(self._i))

    def peak_allocated(self):
        return int(self._m.max_memory_allocated(self._i))

    def total(self):
        return int(self._m.get_device_properties(self._i).total_memory)


def device_mem_api(device):
    """Allocator-stats adapter for an xpu/cuda device; None elsewhere (fields then log null)."""
    mod = {"xpu": getattr(torch, "xpu", None), "cuda": torch.cuda}.get(device.type)
    if mod is None:
        return None
    return _TorchDeviceMem(mod, device.index if device.index is not None else mod.current_device())


class StepMemPeaks:
    """Per-step peak reserved/allocated bytes for the ext step record (VJEPA_EXT_METRICS=1 only).

    Off: never touches the device API. On: start() resets the peak stats at each step start, after
    folding the previous peak into a running max so the legacy `[mem:]` log keeps meaning
    "max allocated since start".
    """

    def __init__(self, on, api):
        self.on, self.api, self._cum = bool(on), api, 0

    def startup_fields(self):
        if not self.on:
            return {}
        return {"device_total_memory_b": self.api.total() if self.api is not None else None}

    def start(self):
        if self.on and self.api is not None:
            self._cum = max(self._cum, self.api.peak_allocated())
            self.api.reset()

    def fields(self):
        if not self.on:
            return {}
        if self.api is None:
            return {"mem_peak_reserved_b": None, "mem_peak_allocated_b": None}
        return {"mem_peak_reserved_b": self.api.peak_reserved(), "mem_peak_allocated_b": self.api.peak_allocated()}

    def max_allocated_since_start(self):
        if self.api is None:
            return 0
        return max(self._cum, self.api.peak_allocated())
