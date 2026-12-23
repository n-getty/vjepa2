# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""End-to-end checks of the unfreeze path against the REAL AC predictor.

tests/test_ac_unfreeze.py pins the helpers against a toy encoder. This file
runs the actual forward/backward shape the trainer uses -- real
`VisionTransformerPredictorAC`, real token layout, real autoregressive rollout
-- because the defect class being guarded against is specifically "the wiring
looks right in isolation and does nothing in situ."

Small ViT, CPU, fp32. The point is gradient plumbing, not numerics.
"""
import copy

import pytest
import torch
import torch.nn.functional as F

from app.vjepa_droid.kinematic_losses import InverseDynamicsHead, inverse_dynamics_loss
from app.vjepa_droid.unfreeze import (
    EMAUpdater,
    assert_unfreeze_is_live,
    select_trainable_encoder_params,
)
from src.models.ac_predictor import vit_ac_predictor
from src.models.vision_transformer import VisionTransformer

CROP, PATCH, FRAMES, TUBELET, BS = 64, 16, 4, 2, 2
EMBED, DEPTH, HEADS = 48, 4, 4
ACTION_DIM = 16
TPF = (CROP // PATCH) ** 2  # tokens per frame


def _build():
    enc = VisionTransformer(
        img_size=CROP, patch_size=PATCH, num_frames=FRAMES, tubelet_size=TUBELET,
        embed_dim=EMBED, depth=DEPTH, num_heads=HEADS, uniform_power=True,
    )
    # Two kwargs here are easy to get wrong and both fail only at the first
    # forward, with a shape error that names no parameter:
    #   * the factory's kwarg is `num_frames`, NOT `max_num_frames` -- it takes
    #     **kwargs, so a misnamed one is swallowed and grid_depth silently
    #     defaults to 1, making the causal mask [tpf+2, tpf+2] for every config.
    #   * `tubelet_size=1`, NOT the encoder's 2 -- the predictor gets one token
    #     group per RAW frame (train.py duplicates frames for the Conv3d patch
    #     embed). See the long comment at app/vjepa_droid/utils.py:268.
    pred = vit_ac_predictor(
        img_size=CROP, patch_size=PATCH, num_frames=FRAMES, tubelet_size=1,
        embed_dim=EMBED, predictor_embed_dim=EMBED, depth=2, num_heads=HEADS,
        action_embed_dim=ACTION_DIM, use_extrinsics=False, is_frame_causal=True,
    )
    return enc, pred


def _batch():
    torch.manual_seed(0)
    clips = torch.randn(BS, 3, FRAMES, CROP, CROP)
    actions = torch.randn(BS, FRAMES - 1, ACTION_DIM)
    states = torch.randn(BS, FRAMES, ACTION_DIM)
    extrinsics = torch.zeros(BS, FRAMES, ACTION_DIM)
    return clips, actions, states, extrinsics


def _prepare(c):
    """Mirrors train.py:_prepare_clips."""
    return c.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2).repeat(1, 1, 2, 1, 1)


def _tokens(enc, c):
    h = enc(_prepare(c))
    h = h.view(BS, FRAMES, -1, h.size(-1)).flatten(1, 2)
    return F.layer_norm(h, (h.size(-1),))


def _rollout(pred, z, actions, states, extrinsics, auto_steps=2):
    """Mirrors train.py:forward_predictions."""
    def step(_z, _a, _s, _e):
        out = pred(_z, _a, _s, _e)
        return F.layer_norm(out, (out.size(-1),))

    z_tf = step(z[:, :-TPF], actions, states[:, :-1], extrinsics[:, :-1])
    _z = torch.cat([z[:, :TPF], z_tf[:, :TPF]], dim=1)
    for n in range(1, auto_steps):
        nxt = step(_z, actions[:, : n + 1], states[:, : n + 1], extrinsics[:, : n + 1])[:, -TPF:]
        _z = torch.cat([_z, nxt], dim=1)
    return z_tf, _z[:, TPF:]


def _loss(z, h):
    return (z - h[:, TPF : z.size(1) + TPF]).abs().mean()


def test_frozen_path_gives_no_encoder_gradient():
    """The status quo, pinned: feeding the predictor the TARGET tokens leaves
    the context encoder gradientless even with requires_grad=True everywhere.
    This is the bug the whole module exists to prevent, so it must stay
    demonstrable."""
    enc, pred = _build()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    clips, actions, states, extr = _batch()

    with torch.no_grad():
        h = _tokens(tgt, clips)
    z_tf, z_ar = _rollout(pred, h, actions, states, extr)
    (_loss(z_tf, h) + _loss(z_ar, h)).backward()

    assert all(p.grad is None for p in enc.parameters()), (
        "context encoder got a gradient on the target-fed path -- the premise "
        "of app/vjepa_droid/unfreeze.py would be wrong"
    )


def test_context_path_delivers_gradient_to_the_tail_only():
    """The fix: feed the predictor the CONTEXT encoder's tokens, keep the
    target's as the regression target. Gradient must reach the unfrozen tail
    and nothing else."""
    enc, pred = _build()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    select_trainable_encoder_params(enc, unfreeze_last_n=2)
    clips, actions, states, extr = _batch()

    with torch.no_grad():
        h = _tokens(tgt, clips)
    z_in = _tokens(enc, clips)
    z_tf, z_ar = _rollout(pred, z_in, actions, states, extr)
    (_loss(z_tf, h) + _loss(z_ar, h)).backward()

    info = assert_unfreeze_is_live(enc, 2)
    assert info["n_with_grad"] > 0
    assert all(p.grad is not None for p in enc.blocks[-2:].parameters())
    assert all(p.grad is None for p in enc.blocks[:-2].parameters())
    assert enc.patch_embed.proj.weight.grad is None


def test_optimizer_step_actually_moves_the_tail_and_not_the_rest():
    """requires_grad and a nonzero .grad still are not proof that weights
    CHANGE -- that is the claim the campaign's bit-identity check tests. Assert
    it directly."""
    enc, pred = _build()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    select_trainable_encoder_params(enc, unfreeze_last_n=2)
    before = {n: p.detach().clone() for n, p in enc.named_parameters()}

    opt = torch.optim.AdamW(
        [p for p in enc.parameters() if p.requires_grad] + list(pred.parameters()), lr=1e-2,
    )
    clips, actions, states, extr = _batch()
    with torch.no_grad():
        h = _tokens(tgt, clips)
    z_tf, z_ar = _rollout(pred, _tokens(enc, clips), actions, states, extr)
    (_loss(z_tf, h) + _loss(z_ar, h)).backward()
    opt.step()

    changed = [n for n, p in enc.named_parameters() if not torch.equal(p, before[n])]
    assert changed, "no encoder tensor changed after an optimizer step"
    assert all(n.startswith(("blocks.2", "blocks.3", "norm")) for n in changed), changed


def test_ema_keeps_target_tracking_a_moving_student():
    enc, pred = _build()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters():
        p.requires_grad = False
    select_trainable_encoder_params(enc, unfreeze_last_n=2)
    tail_before = tgt.blocks[-1].mlp.fc1.weight.detach().clone()
    frozen_before = tgt.blocks[0].mlp.fc1.weight.detach().clone()

    with torch.no_grad():  # move the student so the EMA has something to track
        for p in enc.parameters():
            if p.requires_grad:
                p.add_(0.1)

    EMAUpdater([0.9, 1.0], total_steps=10).step(enc, tgt)
    assert not torch.equal(tgt.blocks[-1].mlp.fc1.weight, tail_before)
    assert torch.equal(tgt.blocks[0].mlp.fc1.weight, frozen_before)


def test_inverse_dynamics_reaches_the_encoder_tail():
    """The aux term must backprop INTO the representation -- if it only trains
    its own head it cannot make the encoder kinematics-aware, which is the
    entire reason for adding it."""
    enc, _ = _build()
    select_trainable_encoder_params(enc, unfreeze_last_n=2)
    head = InverseDynamicsHead(EMBED, ACTION_DIM)
    clips, actions, _, _ = _batch()

    inverse_dynamics_loss(head, _tokens(enc, clips), actions, TPF).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.blocks[-1].parameters())
    assert all(p.grad is None for p in enc.blocks[0].parameters())


@pytest.mark.parametrize("auto_steps", [1, 2, 3])
def test_rollout_shapes_hold_with_context_tokens(auto_steps):
    enc, pred = _build()
    clips, actions, states, extr = _batch()
    z_tf, z_ar = _rollout(pred, _tokens(enc, clips), actions, states, extr, auto_steps)
    assert z_tf.shape == (BS, (FRAMES - 1) * TPF, EMBED)
    assert z_ar.shape == (BS, auto_steps * TPF, EMBED)
