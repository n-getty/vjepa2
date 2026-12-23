# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Contract tests for app/vjepa_droid/unfreeze.py.

Every test here targets a failure that is SILENT in a real run: an unfreeze
that trains nothing, a freeze boundary that leaks, an EMA that moves the wrong
tensors. None of these change the loss curve, the throughput, or the checkpoint
size, so a job would complete "successfully" and the defect would only surface
in a bit-identity check after the node-hours are gone.
"""
import pytest
import torch
import torch.nn as nn

from app.vjepa_droid.unfreeze import (
    EMAUpdater,
    assert_unfreeze_is_live,
    encoder_ignored_modules,
    select_trainable_encoder_params,
)

DIM = 8
N_BLOCKS = 6


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(DIM, DIM)

    def forward(self, x):
        return self.fc(x)


class _Enc(nn.Module):
    """Minimal stand-in for the ViT: what the helpers touch is `.blocks` and
    `.norm`, so the real 1.8B encoder is not needed to pin this behavior."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(DIM, DIM)
        self.blocks = nn.ModuleList(_Block() for _ in range(N_BLOCKS))
        self.norm = nn.LayerNorm(DIM)

    def forward(self, x):
        x = self.patch_embed(x)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


def test_zero_freezes_everything():
    """unfreeze_last_n=0 must reproduce the historical fully-frozen behavior."""
    enc = _Enc()
    info = select_trainable_encoder_params(enc, 0)
    assert info["n_trainable_params"] == 0
    assert not any(p.requires_grad for p in enc.parameters())


def test_last_n_selects_only_the_tail():
    enc = _Enc()
    info = select_trainable_encoder_params(enc, 2)

    for blk in enc.blocks[-2:]:
        assert all(p.requires_grad for p in blk.parameters())
    for blk in enc.blocks[:-2]:
        assert not any(p.requires_grad for p in blk.parameters())
    # patch_embed is the thing you least want to accidentally train.
    assert not any(p.requires_grad for p in enc.patch_embed.parameters())
    assert info["trains_final_norm"] is True
    assert all(p.requires_grad for p in enc.norm.parameters())
    assert info["n_trainable_tensors"] == 2 * 2 + 2  # 2 blocks x (w,b) + norm (w,b)


def test_final_norm_can_be_left_frozen():
    enc = _Enc()
    info = select_trainable_encoder_params(enc, 2, train_final_norm=False)
    assert info["trains_final_norm"] is False
    assert not any(p.requires_grad for p in enc.norm.parameters())


class _EncNormsBlock(nn.Module):
    """The shape the AC trainer ACTUALLY builds.

    `init_video_model` constructs from app/vjepa_2_1/models/vision_transformer.py,
    whose output LayerNorm is `norms_block[-1]` -- there is no `.norm` attribute
    at all. A `getattr(enc, "norm", None)` probe returns None there and skips the
    final norm while still reporting success; the Phase-1 gate caught exactly
    that (`trains_final_norm: False` against `train_final_norm: true`, 48
    trainable tensors instead of 50).
    """

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(DIM, DIM)
        self.blocks = nn.ModuleList(_Block() for _ in range(N_BLOCKS))
        self.norms_block = nn.ModuleList(nn.LayerNorm(DIM) for _ in range(4))


def test_final_norm_found_via_norms_block():
    enc = _EncNormsBlock()
    info = select_trainable_encoder_params(enc, 2, train_final_norm=True)
    assert info["trains_final_norm"] is True
    assert info["final_norm_attr"] == "norms_block[3]"
    # Only the LAST norms_block entry is the output norm; the others belong to
    # hierarchical intermediate outputs and must stay frozen.
    assert all(p.requires_grad for p in enc.norms_block[-1].parameters())
    assert not any(p.requires_grad for p in enc.norms_block[0].parameters())
    assert info["n_trainable_tensors"] == 2 * 2 + 2


def test_missing_final_norm_raises_rather_than_silently_skipping():
    class _NoNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(_Block() for _ in range(N_BLOCKS))

    with pytest.raises(AttributeError, match="neither"):
        select_trainable_encoder_params(_NoNorm(), 2, train_final_norm=True)


def test_rejects_out_of_range():
    enc = _Enc()
    with pytest.raises(ValueError):
        select_trainable_encoder_params(enc, N_BLOCKS + 1)
    with pytest.raises(ValueError):
        select_trainable_encoder_params(enc, -1)


def test_gradients_confined_to_tail():
    """The freeze must hold through a real backward, not just at flag level."""
    enc = _Enc()
    select_trainable_encoder_params(enc, 2)
    enc(torch.randn(4, DIM)).sum().backward()

    assert all(b.fc.weight.grad is not None for b in enc.blocks[-2:])
    assert all(b.fc.weight.grad is None for b in enc.blocks[:-2])
    assert enc.patch_embed.weight.grad is None


def test_ignored_modules_are_exactly_the_frozen_blocks():
    enc = _Enc()
    select_trainable_encoder_params(enc, 2)
    ignored = encoder_ignored_modules(enc, 2)
    assert len(ignored) == N_BLOCKS - 2
    assert [id(m) for m in ignored] == [id(b) for b in enc.blocks[:-2]]
    # Nothing to ignore when nothing trains -- FSDP should wrap normally.
    assert encoder_ignored_modules(enc, 0) == []


def test_assert_unfreeze_is_live_catches_encoder_absent_from_graph():
    """THE test. Params marked trainable, no backward through them -- exactly
    what today's trainer would do if someone only flipped requires_grad."""
    enc = _Enc()
    select_trainable_encoder_params(enc, 2)
    # Note: no forward/backward at all -- .grad is None everywhere.
    with pytest.raises(RuntimeError, match="NONE received a gradient"):
        assert_unfreeze_is_live(enc, 2)


def test_assert_unfreeze_is_live_catches_missing_selection():
    enc = _Enc()
    for p in enc.parameters():
        p.requires_grad = False
    with pytest.raises(RuntimeError, match="NO encoder parameter has"):
        assert_unfreeze_is_live(enc, 2)


def test_assert_unfreeze_is_live_passes_on_a_real_backward():
    enc = _Enc()
    select_trainable_encoder_params(enc, 2)
    enc(torch.randn(4, DIM)).sum().backward()
    info = assert_unfreeze_is_live(enc, 2)
    assert info["checked"] and info["n_with_grad"] > 0


def test_assert_unfreeze_is_live_catches_frozen_leak():
    enc = _Enc()
    select_trainable_encoder_params(enc, 2)
    enc(torch.randn(4, DIM)).sum().backward()
    # Simulate a wrap/order bug that let a frozen block accumulate grad.
    enc.blocks[0].fc.weight.grad = torch.zeros_like(enc.blocks[0].fc.weight)
    with pytest.raises(RuntimeError, match="FROZEN encoder tensors received"):
        assert_unfreeze_is_live(enc, 2)


def test_ema_moves_target_toward_context():
    enc, tgt = _Enc(), _Enc()
    select_trainable_encoder_params(enc, 2)
    with torch.no_grad():
        for p in enc.parameters():
            p.fill_(1.0)
        for p in tgt.parameters():
            p.fill_(0.0)

    ema = EMAUpdater([0.9, 1.0], total_steps=100)
    m = ema.step(enc, tgt)
    assert m == pytest.approx(0.9)
    # Trainable tail moves by (1-m) toward the context value of 1.0 ...
    assert tgt.blocks[-1].fc.weight.mean().item() == pytest.approx(0.1, abs=1e-6)
    # ... and frozen blocks are deliberately untouched (they are already
    # identical on both sides in a real run; skipping them saves a full
    # model-sized _foreach traversal per step).
    assert tgt.blocks[0].fc.weight.mean().item() == pytest.approx(0.0, abs=1e-6)


def test_ema_momentum_ramps_and_clamps():
    ema = EMAUpdater([0.9, 1.0], total_steps=10)
    assert ema.current_m() == pytest.approx(0.9)
    ema.step_idx = 5
    assert ema.current_m() == pytest.approx(0.95)
    # Overrunning the schedule (resume overshoot) must clamp, not extrapolate
    # past m=1.0, which would AMPLIFY the target instead of averaging it.
    ema.step_idx = 10_000
    assert ema.current_m() == pytest.approx(1.0)


def test_ema_rejects_malformed_spec():
    with pytest.raises(ValueError):
        EMAUpdater(0.99, total_steps=10)
    with pytest.raises(ValueError):
        EMAUpdater([0.9], total_steps=10)
