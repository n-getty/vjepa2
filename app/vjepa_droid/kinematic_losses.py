# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Auxiliary objectives that ask the representation to carry kinematics.

Why the main loss does not already do this
==========================================

`app/vjepa_droid/train.py`'s loss is a dense elementwise L1 between predicted
and target latents over every token of the next frame. In manipulation video the
overwhelming majority of that tensor is static anatomy, specular highlights and
lighting, all of which are nearly identical frame to frame at 4 fps. The
cheapest way to drive that loss down is a strong visual-persistence prior, and
the trainer measures exactly this with its `frozen_floor` (just copy frame 0).
Nothing in the objective ever asks "which action produced this transition?"

That is consistent with what was measured: in-corpus action retrieval is well
above chance, yet the frozen-feature video->kinematics probe
(`evals/action_regression_frozen/`) is a replicated null at ratios 1.004-1.009,
and on a held-out site the action benefit goes NEGATIVE.

Both terms here make the action load-bearing, from opposite directions:

- `inverse_dynamics_loss` -- given the latent transition, RECOVER the action.
  This is the training-time analogue of the probe that currently reads null.
- `action_ranking_loss` -- the TRUE action must explain the observed transition
  better than other plausible actions. Discriminative rather than generative,
  so it cannot be satisfied by predicting the conditional median.

Deliberately NOT here: VICReg / SIGReg / isotropic-Gaussian regularizers. Those
target representational collapse, and against a frozen (or EMA) target that is
not the failure mode -- the failure mode is a representation that is perfectly
non-degenerate and simply uninformative about motion. Adding variance-covariance
terms would spend compute on a problem this program does not have.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["InverseDynamicsHead", "inverse_dynamics_loss", "action_ranking_loss"]


class InverseDynamicsHead(nn.Module):
    """Predict the applied action from a pair of consecutive frame latents.

    Input is the per-frame mean-pooled latent for frames t and t+1 concatenated
    with their difference. The difference is passed explicitly rather than left
    for the MLP to discover: the two frames are nearly identical at 4 fps, so
    their difference is small relative to their magnitude and an MLP reading
    only [h_t, h_{t+1}] spends most of its capacity representing the shared
    content before it can subtract it away.

    Mean-pooling over the spatial grid loses where in the frame the motion
    happened. That is a real limitation and the reason this is a cheap auxiliary
    signal rather than a full decoder; an attentive pooler (as in
    evals/action_regression_frozen) is the upgrade if this term proves useful.
    """

    def __init__(self, embed_dim, action_dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or max(action_dim * 16, embed_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.action_dim = action_dim

    def forward(self, h_t, h_next):
        """h_t, h_next: [B, T-1, D] pooled per-frame latents -> [B, T-1, A]."""
        return self.net(torch.cat([h_t, h_next, h_next - h_t], dim=-1))


def average_head_grads(head, world_size):
    """All-reduce-average the gradients of a module that is NOT wrapped in DDP.

    DDP only synchronizes the modules it wraps. The inverse-dynamics head is a plain
    nn.Module, so without this each rank steps on its own local gradient and the replicas
    drift apart. One flattened all-reduce; no-op for world_size == 1, outside a process
    group, or when the head has no gradients yet.
    """
    if world_size <= 1 or not torch.distributed.is_initialized():
        return
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
    flat /= world_size
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off : off + n].view_as(g))
        off += n


def _pool_frames(z, tokens_per_frame):
    """[B, T*tokens_per_frame, D] -> [B, T, D], mean over each frame's tokens."""
    b, n, d = z.shape
    if n % tokens_per_frame != 0:
        raise ValueError(
            f"token count {n} is not a multiple of tokens_per_frame={tokens_per_frame}"
        )
    return z.view(b, n // tokens_per_frame, tokens_per_frame, d).mean(dim=2)


def inverse_dynamics_loss(head, h, actions, tokens_per_frame):
    """Smooth-L1 between the action recovered from the latent transition and the
    true action.

    `h` is the full [B, T*tpf, D] latent sequence (context-encoder output when
    the backbone trains, target-encoder output otherwise); `actions` is
    [B, T-1, A], already normalized by the loader.

    Uses smooth-L1 rather than MSE because the normalized action channels have
    very different effective scales -- translation is ~O(1) after z-scoring but
    the gripper channel sits near its own noise floor for most frames, and MSE
    lets a few large-rotation outliers dominate the gradient. Matches
    evals/action_regression_frozen/train_probe.py so the training-time term and
    the offline probe are measuring the same quantity.
    """
    frames = _pool_frames(h, tokens_per_frame)
    t_avail = frames.size(1) - 1
    if t_avail < 1:
        raise ValueError("inverse dynamics needs at least 2 frames")
    # Rollout length can be shorter than the clip; score the overlap only.
    t = min(t_avail, actions.size(1))
    pred = head(frames[:, :t], frames[:, 1 : t + 1])
    return F.smooth_l1_loss(pred, actions[:, :t].to(pred.dtype))


def _rank_score(z, target, tokens_per_frame):
    """Negative pooled per-frame L1 distance of prediction `z` to `target`; higher == better."""
    pred = _pool_frames(z, tokens_per_frame)
    t = min(pred.size(1), target.size(1))
    return -(pred[:, :t] - target[:, :t].to(pred.dtype)).abs().mean(dim=(1, 2))


def action_ranking_loss(predict_fn, h, actions, tokens_per_frame, n_negatives=3,
                        temperature=0.1, generator=None, states=None, positive_prediction=None):
    """InfoNCE: the true action must explain the observed transition better than
    negatives drawn from the same batch.

    `predict_fn(actions) -> z` must run one teacher-forced predictor step and
    return [B, (T-1)*tpf, D]. The caller supplies it so this stays agnostic to
    the trainer's state/extrinsics plumbing.

    Negatives are other samples' action sequences, taken by nonzero cyclic
    shifts of the batch. Cyclic shifts are used for the same reason
    `run_validation`'s shuffled-action control does: a shift by c in [1, B-1] is
    fixed-point-free BY CONSTRUCTION, whereas a random permutation can map an
    element to itself and quietly score the true action as its own negative --
    which caps the achievable loss and looks like the term failing to learn.

    Coherent negatives (`states` given): the negatives' states are permuted
    with their actions, so each candidate is a kinematically self-consistent
    (state, action) trajectory and `predict_fn(actions, states)` is called.
    With `states=None` (historical) every candidate is scored against the
    query's own states, and since a_t = s_{t+1} - s_t for translation and
    gripper, a negative can be rejected by checking it against the states
    without looking at the video -- see docs/VISION_ACTION_PLAN_2026-10-20.md R1.

    Cost is (1 + n_negatives) predictor forwards per step, or n_negatives when
    `positive_prediction` is given: the caller's own teacher-forced output for the
    TRUE actions and states (same inputs, same post-processing, deterministic
    predictor). It is scored as-is -- NOT detached -- so the ranking gradient still
    reaches the predictor through it. Negatives, their generator draws and state
    permutations are unchanged.

    **Negatives come from the batch, so PER-RANK batch size bounds them**
    (n_negatives <= bs - 1; bs=2 allows one negative and a 1-in-2 choice).

    Measured behavior (Sept 2026 UNFREEZE arms, not inert as an earlier
    version of this docstring claimed): the loss starts near ln 2 and falls to
    <= 2e-3 after iteration ~1600 (last-500 medians: frozen 3e-5, treat
    8e-5). Caveat (R1): with incoherent negatives that fall may reflect a
    state/action consistency check rather than use of the video, so it is not
    evidence of vision-grounded action conditioning. Dropping the term is a
    recipe change, not a free speedup (it is ~4.8 s of a 9.97 s step).
    """
    b = actions.size(0)
    if b < 2:
        raise RuntimeError(
            f"action_ranking_loss needs batch_size >= 2 to form negatives (got {b}); "
            f"with B=1 the only 'negative' is the true action itself."
        )
    n_negatives = min(n_negatives, b - 1)

    target = _pool_frames(h, tokens_per_frame)[:, 1:]  # frames 1..T-1

    def _score(acts, sts=None):
        z = predict_fn(acts) if sts is None else predict_fn(acts, sts)
        return _rank_score(z, target, tokens_per_frame)

    if positive_prediction is None:
        logits = [_score(actions, states)]
    else:
        logits = [_rank_score(positive_prediction, target, tokens_per_frame)]
    # Distinct nonzero shifts => distinct negatives, none of which is the true
    # action for its own row.
    if generator is not None:
        offsets = (torch.randperm(b - 1, generator=generator, device="cpu")[:n_negatives] + 1).tolist()
    else:
        offsets = (torch.randperm(b - 1, device="cpu")[:n_negatives] + 1).tolist()
    for c in offsets:
        perm = (torch.arange(b, device=actions.device) + int(c)) % b
        logits.append(_score(actions[perm], None if states is None else states[perm]))

    logits = torch.stack(logits, dim=1) / temperature  # [B, 1+n_neg], col 0 is true
    labels = torch.zeros(b, dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, labels)
