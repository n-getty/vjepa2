# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Backbone unfreezing for the action-conditioned trainer.

Read this before touching `model.unfreeze_last_n`
================================================

Under `app: vjepa_droid` the backbone is frozen by STRUCTURE, not by a flag.
`app/vjepa_droid/train.py` builds a trainable `encoder`, DDP-wraps it, and puts
its parameters in the optimizer -- and then never calls it. The only encoder
forward in the whole trainer is `h = target_encoder(c)` under `no_grad`, and
the predictor consumes that same `h`. So the trainable encoder's `.grad` stays
`None` and AdamW skips it silently.

The consequence that matters: **setting `requires_grad=True` does not unfreeze
anything.** It produces a run that logs normal losses, burns node-hours, and
leaves every encoder weight bit-identical. That is not a hypothetical -- it is
why e15's `target_encoder` matches its init at maxabsdiff exactly 0.0 across
590/590 tensors.

So a real unfreeze needs three separate things, and this module provides the
first two:

1. **The context encoder must enter the graph.** `select_trainable_encoder_params`
   only handles requires_grad; the trainer must additionally run the trainable
   encoder WITH grad and feed its output to the predictor, keeping the target
   encoder's output as the (no-grad) regression target. See
   `train.py:forward_context`.
2. **The target must not be a static deepcopy any more.** With a moving student
   and a frozen target there is nothing tying the two representations together.
   `EMAUpdater` below is the standard fix, lifted from `app/vjepa_2_1/train.py`.
3. **Only the tail should train** (the caller's choice, via `unfreeze_last_n`).
   Full-backbone unfreeze on a 1.8B ViT-g doubles optimizer state and risks
   spending the CPT gains that are this project's only validated asset.

Everything here is a no-op when `unfreeze_last_n == 0`, so existing configs
behave exactly as before.
"""
from __future__ import annotations

import torch

__all__ = [
    "select_trainable_encoder_params",
    "encoder_ignored_modules",
    "EMAUpdater",
    "assert_unfreeze_is_live",
]


def _unwrap(module):
    """Reach the real encoder through a DDP / FSDP wrapper."""
    return getattr(module, "module", module)


def _blocks_of(encoder):
    enc = _unwrap(encoder)
    blocks = getattr(enc, "blocks", None)
    if blocks is None:
        raise AttributeError(
            f"{type(enc).__name__} has no `.blocks`; partial unfreeze needs the "
            f"transformer block list to pick a tail from."
        )
    return enc, blocks


def _final_norm_of(enc):
    """The LayerNorm applied to the encoder's output, across both ViT variants.

    `src/models/vision_transformer.py` calls it `.norm`; the one the AC trainer
    actually builds from (`app/vjepa_2_1/models/vision_transformer.py`, via
    init_video_model) has no `.norm` at all -- its output norm is
    `norms_block[-1]`, the last entry of a ModuleList sized by the hierarchical
    output layers.

    Probing only for `.norm` therefore returned None on the real encoder and
    silently skipped the final norm while reporting success. Caught by the
    Phase-1 gate: `trains_final_norm: False` with `train_final_norm: true` in
    the config, and exactly 48 = 4 blocks x 12 trainable tensors instead of 50.
    Raise rather than return None if neither exists -- a silently-skipped norm
    is the failure this whole module is about.
    """
    norm = getattr(enc, "norm", None)
    if norm is not None:
        return norm, "norm"
    norms_block = getattr(enc, "norms_block", None)
    if norms_block is not None and len(norms_block) > 0:
        return norms_block[-1], f"norms_block[{len(norms_block) - 1}]"
    return None, None


def select_trainable_encoder_params(encoder, unfreeze_last_n, train_final_norm=True):
    """Freeze the encoder except its last N transformer blocks.

    MUST be called BEFORE `init_opt` and before any DDP/FSDP wrap:
    - `init_opt` (app/vjepa_droid/utils.py) builds param groups from
      `encoder.named_parameters()` with no requires_grad filter, so anything
      still marked trainable here lands in the optimizer.
    - FSDP decides flat-param layout at wrap time; flipping requires_grad
      afterwards silently disagrees with the wrap.

    `unfreeze_last_n == 0` freezes everything (the historical behavior).
    Returns a dict summarizing what was selected -- log it, don't discard it,
    because "unfreeze did nothing" is the failure mode this whole module exists
    to prevent and the counts are the cheapest evidence against it.
    """
    enc, blocks = _blocks_of(encoder)
    n_blocks = len(blocks)
    if unfreeze_last_n < 0:
        raise ValueError(f"unfreeze_last_n must be >= 0, got {unfreeze_last_n}")
    if unfreeze_last_n > n_blocks:
        raise ValueError(
            f"unfreeze_last_n={unfreeze_last_n} exceeds the encoder's {n_blocks} blocks"
        )

    for p in enc.parameters():
        p.requires_grad = False

    if unfreeze_last_n == 0:
        return {
            "unfreeze_last_n": 0,
            "n_blocks": n_blocks,
            "n_trainable_params": 0,
            "n_trainable_tensors": 0,
            "trains_final_norm": False,
        }

    for blk in blocks[n_blocks - unfreeze_last_n:]:
        for p in blk.parameters():
            p.requires_grad = True

    # The final LayerNorm sits downstream of every unfrozen block and is tiny
    # (2*embed_dim). Leaving it frozen pins the output distribution the tail is
    # allowed to produce, which mostly defeats the point of unfreezing the tail.
    trains_final_norm = False
    final_norm, final_norm_name = _final_norm_of(enc)
    if train_final_norm:
        if final_norm is None:
            raise AttributeError(
                f"train_final_norm=True but {type(enc).__name__} exposes neither `.norm` "
                f"nor a non-empty `.norms_block`. Refusing to silently skip it -- pass "
                f"train_final_norm=False if that is genuinely intended."
            )
        for p in final_norm.parameters():
            p.requires_grad = True
        trains_final_norm = True

    trainable = [p for p in enc.parameters() if p.requires_grad]
    return {
        "unfreeze_last_n": unfreeze_last_n,
        "n_blocks": n_blocks,
        "n_trainable_params": sum(p.numel() for p in trainable),
        "n_trainable_tensors": len(trainable),
        "trains_final_norm": trains_final_norm,
        "final_norm_attr": final_norm_name,
    }


def encoder_ignored_modules(encoder, unfreeze_last_n):
    """Frozen blocks to hand FSDP as `ignored_modules` on the HSDP path.

    Without this, frozen blocks share a flat-param unit with trainable ones and
    every step pays a FULL-model gradient buffer to reduce a PARTIAL-model
    gradient -- see the docstring of `wrap_hsdp` in app/vjepa_2_1/hsdp.py, which
    exists specifically for this case and is covered by
    tests/test_hsdp_partial_unfreeze.py.

    Returns [] when nothing is frozen or nothing is trainable, which are the two
    cases where FSDP should just wrap normally.
    """
    if unfreeze_last_n <= 0:
        return []
    _, blocks = _blocks_of(encoder)
    n_frozen = len(blocks) - unfreeze_last_n
    return list(blocks[:n_frozen]) if n_frozen > 0 else []


class EMAUpdater:
    """Momentum update of the target encoder toward the context encoder.

    Lifted from app/vjepa_2_1/train.py (momentum schedule + `_foreach_mul_`/
    `_foreach_add_`), which this trainer never had because its target was a
    permanently frozen deepcopy.

    Why it becomes necessary the moment the backbone trains: the predictor's
    input comes from the context encoder and its target comes from the target
    encoder. While the context encoder was frozen and identical to the target,
    those were the same function. Once the context encoder moves and the target
    does not, the two representations drift apart with nothing pulling them
    together, and the prediction loss starts measuring that drift rather than
    prediction quality.

    `m` runs ema[0] -> ema[1] over the run and is clamped at ema[1]; the
    generator is sized `total_steps + 1` and `step()` degrades to the final
    value rather than raising if the loop overruns (resumes can overshoot).
    """

    def __init__(self, ema, total_steps, start_step=0):
        if not (isinstance(ema, (list, tuple)) and len(ema) == 2):
            raise ValueError(f"ema must be a 2-element [m_start, m_end], got {ema!r}")
        self.m_start, self.m_end = float(ema[0]), float(ema[1])
        self.total_steps = max(1, int(total_steps))
        self.step_idx = int(start_step)

    def current_m(self):
        frac = min(self.step_idx / self.total_steps, 1.0)
        m = self.m_start + frac * (self.m_end - self.m_start)
        return min(m, self.m_end)

    @torch.no_grad()
    def step(self, encoder, target_encoder):
        """One momentum update. Returns the `m` actually applied.

        Only pairs where the CONTEXT side is trainable are updated. Under a
        partial unfreeze the frozen blocks are bit-identical on both sides
        already, so mixing them in would be a no-op that still costs a full
        model-sized `_foreach` traversal every step.
        """
        m = self.current_m()
        params_q, params_k = [], []
        for pq, pk in zip(_unwrap(encoder).parameters(), _unwrap(target_encoder).parameters()):
            if pq.requires_grad:
                params_q.append(pq)
                params_k.append(pk)
        if params_k:
            torch._foreach_mul_(params_k, m)
            torch._foreach_add_(params_k, params_q, alpha=1.0 - m)
        self.step_idx += 1
        return m


@torch.no_grad()
def assert_unfreeze_is_live(encoder, unfreeze_last_n, where=""):
    """Fail loudly if an 'unfreeze' run is not actually training anything.

    Call AFTER the first backward. The whole point is that this configuration
    fails silently: a run with no encoder gradients is indistinguishable from a
    healthy one in the loss curve, the throughput, and the checkpoint size. The
    only cheap tell is that `.grad` is None on every encoder parameter, so check
    exactly that, once, rather than discovering it from a bit-identity test
    after the node-hours are spent.
    """
    if unfreeze_last_n <= 0:
        return {"checked": False, "reason": "unfreeze_last_n == 0"}

    enc = _unwrap(encoder)
    want = [(n, p) for n, p in enc.named_parameters() if p.requires_grad]
    if not want:
        raise RuntimeError(
            f"{where}unfreeze_last_n={unfreeze_last_n} but NO encoder parameter has "
            f"requires_grad=True. select_trainable_encoder_params was not called, or "
            f"ran after the DDP/FSDP wrap."
        )
    with_grad = [n for n, p in want if p.grad is not None]
    if not with_grad:
        raise RuntimeError(
            f"{where}unfreeze_last_n={unfreeze_last_n} and {len(want)} encoder tensors are "
            f"marked trainable, but NONE received a gradient. The context encoder is "
            f"almost certainly still absent from the forward graph -- the predictor must "
            f"consume the trainable encoder's output, not the target encoder's. "
            f"See app/vjepa_droid/unfreeze.py's module docstring."
        )
    leaked = [n for n, p in enc.named_parameters() if (not p.requires_grad) and p.grad is not None]
    if leaked:
        raise RuntimeError(
            f"{where}{len(leaked)} FROZEN encoder tensors received gradients "
            f"(e.g. {leaked[:3]}). The freeze boundary is wrong."
        )
    return {
        "checked": True,
        "n_trainable_tensors": len(want),
        "n_with_grad": len(with_grad),
        "n_frozen_with_grad": 0,
    }
