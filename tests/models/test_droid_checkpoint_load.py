# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Checkpoint-load hardening smoke test for app/vjepa_droid/utils.py
(CLAUDE.md §0.7 / §3.5).

Two things this test guards against:
  1. POSITIVE: a real checkpoint dict, produced by the SAME encoder class/
     kwargs app/vjepa_droid/utils.py now builds (app.vjepa_2_1.models.
     vision_transformer), loads with match_frac > 0.9.
  2. NEGATIVE: a deliberately mismatched checkpoint (wrong embed_dim, i.e. a
     genuinely incompatible architecture) must RAISE, not silently drop to
     init under strict=False. "A guard that has never been observed to fire
     is not a verified guard" (plan §Verification.4).
"""

import pytest
import torch

from app.vjepa_droid.utils import _load_pretrained_module, load_checkpoint


def _tiny_encoder(embed_dim=32, depth=12, num_heads=2, **extra):
    # depth MUST be one of {12, 24, 40, 48}: app/vjepa_2_1/models/
    # vision_transformer.py:147-175 only sets self.hierarchical_layers for
    # those depths, and self.norms_block construction (line 176-178)
    # unconditionally dereferences it -- any other depth raises AttributeError
    # at construction. 12 is the smallest, kept here for a cheap CPU test.
    import app.vjepa_2_1.models.vision_transformer as video_vit

    return video_vit.VisionTransformer(
        img_size=32,
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_rope=True,
        modality_embedding=True,
        img_temporal_dim_size=1,
        **extra,
    )


def test_matching_checkpoint_loads_with_high_match_fraction():
    torch.manual_seed(0)
    encoder = _tiny_encoder()
    checkpoint_dict = encoder.state_dict()
    # Should not raise, and should report a near-1.0 match fraction (identical
    # architecture -> every key matches).
    _load_pretrained_module(encoder, checkpoint_dict, "encoder", epoch=0, min_match_frac=0.9)


def test_mismatched_architecture_raises_rather_than_silently_dropping():
    """A checkpoint from an incompatible encoder (different embed_dim, so
    EVERY tensor shape-mismatches) must raise under a strict min_match_frac,
    not silently strict=False its way to a from-init module."""
    torch.manual_seed(0)
    small = _tiny_encoder(embed_dim=32, depth=12, num_heads=2)
    big = _tiny_encoder(embed_dim=64, depth=12, num_heads=4)
    checkpoint_dict = big.state_dict()
    with pytest.raises(RuntimeError, match="only .* keys"):
        _load_pretrained_module(small, checkpoint_dict, "encoder", epoch=0, min_match_frac=0.9)


def test_load_checkpoint_tolerates_opt_none_from_hsdp():
    """HSDP checkpoints write opt=None by design (optimizer state spans two
    FSDP roots). A DDP resume must not crash on `.load_state_dict(None)`."""
    torch.manual_seed(0)
    encoder = _tiny_encoder()
    # load_checkpoint calls the same _load_pretrained_module path for
    # "predictor"/"target_encoder" regardless of the real AC-predictor class,
    # so a second identical tiny encoder instance is a fine shape-compatible
    # stand-in for this opt/scaler-guard test.
    predictor = _tiny_encoder()
    target_encoder = _tiny_encoder()

    ckpt_path = "/tmp/test_droid_ckpt_opt_none.pt"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "opt": None,
            "scaler": None,
            "epoch": 3,
        },
        ckpt_path,
    )

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=1e-4)
    # Must not raise even though checkpoint["opt"] is None and `opt` is a real optimizer.
    _, _, _, opt_out, scaler_out, epoch_out = load_checkpoint(
        r_path=ckpt_path,
        encoder=encoder,
        predictor=predictor,
        target_encoder=target_encoder,
        opt=optimizer,
        scaler=None,
    )
    assert epoch_out == 3
    assert opt_out is optimizer  # untouched, still usable (cold)


def test_load_checkpoint_tolerates_scaler_none_when_scaler_present():
    """A checkpoint saved with mixed_precision=False has scaler=None; loading
    it into a run that DOES have a scaler must not crash."""
    torch.manual_seed(0)
    encoder = _tiny_encoder()
    predictor = _tiny_encoder()
    target_encoder = _tiny_encoder()

    ckpt_path = "/tmp/test_droid_ckpt_scaler_none.pt"
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "opt": None,
            "scaler": None,
            "epoch": 1,
        },
        ckpt_path,
    )

    fake_scaler = torch.amp.GradScaler(device="cpu", enabled=False)
    # Must not raise even though checkpoint["scaler"] is None.
    load_checkpoint(
        r_path=ckpt_path,
        encoder=encoder,
        predictor=predictor,
        target_encoder=target_encoder,
        opt=None,
        scaler=fake_scaler,
    )


# ---------------------------------------------------------------------------
# WP5: one deserialize returns/restores every piece of resumable state.
# ---------------------------------------------------------------------------


def _full_training_checkpoint(path):
    """Tiny checkpoint with the model pair, predictor, optimizer, scaler, inverse head, epoch,
    EMA position and unfreeze metadata -- everything the AC trainer's resume needs."""
    torch.manual_seed(0)
    encoder, predictor, target_encoder = _tiny_encoder(), _tiny_encoder(), _tiny_encoder()
    head = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(list(predictor.parameters()) + list(head.parameters()), lr=1e-3)
    predictor(torch.randn(1, 3, 4, 32, 32)).sum().backward()
    head(torch.randn(2, 4)).sum().backward()
    opt.step()
    scaler = torch.amp.GradScaler(device="cpu", init_scale=512.0)
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "inv_dyn_head": head.state_dict(),
            "epoch": 5,
            "ema_step": 37,
            "unfreeze_last_n": 2,
        },
        path,
    )
    return opt, head


def _fresh_modules():
    torch.manual_seed(1)
    encoder, predictor, target_encoder = _tiny_encoder(), _tiny_encoder(), _tiny_encoder()
    head = torch.nn.Linear(4, 3)
    opt = torch.optim.AdamW(list(predictor.parameters()) + list(head.parameters()), lr=1e-3)
    return encoder, predictor, target_encoder, head, opt


def _count_loads(monkeypatch):
    n = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: (n.append(a[0]), real(*a, **k))[1])
    return n


def test_restore_training_checkpoint_one_deserialize_restores_all_aux_state(tmp_path, monkeypatch):
    from app.vjepa_droid.utils import (
        checkpoint_restores_all_weights,
        read_training_checkpoint,
        restore_training_checkpoint,
    )

    path = str(tmp_path / "latest.pt")
    ref_opt, ref_head = _full_training_checkpoint(path)
    encoder, predictor, target_encoder, head, opt = _fresh_modules()
    scaler = torch.amp.GradScaler(device="cpu", init_scale=2.0)
    loads = _count_loads(monkeypatch)

    ck = read_training_checkpoint(path)
    complete, detail = checkpoint_restores_all_weights(ck, encoder, predictor, target_encoder)
    info = restore_training_checkpoint(
        ck, encoder, predictor, target_encoder, opt=opt, scaler=scaler, inv_dyn_head=head
    )

    assert len(loads) == 1
    assert complete, detail
    assert (info["epoch"], info["ema_step"], info["unfreeze_last_n"]) == (5, 37, 2)
    assert info["inv_dyn_head"] == "restored" and info["opt"] == "restored" and info["scaler"] == "restored"
    assert scaler.get_scale() == 512.0
    for k, v in ref_head.state_dict().items():
        assert torch.equal(head.state_dict()[k], v)
    for a, b in zip(ref_opt.state_dict()["state"].values(), opt.state_dict()["state"].values()):
        for k in a:
            assert torch.equal(a[k], b[k])


def test_incomplete_checkpoint_is_not_reported_complete(tmp_path):
    from app.vjepa_droid.utils import checkpoint_restores_all_weights, read_training_checkpoint

    path = str(tmp_path / "legacy.pt")
    _full_training_checkpoint(path)
    ck = read_training_checkpoint(path)
    del ck["predictor"][next(iter(ck["predictor"]))]
    encoder, predictor, target_encoder, _, _ = _fresh_modules()
    complete, detail = checkpoint_restores_all_weights(ck, encoder, predictor, target_encoder)
    assert not complete and "predictor" in detail
    ck2 = read_training_checkpoint(path)
    del ck2["target_encoder"]
    assert not checkpoint_restores_all_weights(ck2, encoder, predictor, target_encoder)[0]


def test_restore_requires_inverse_head_coverage(tmp_path):
    """A wrong-shaped inverse head must raise (strict), not silently train from scratch."""
    from app.vjepa_droid.utils import read_training_checkpoint, restore_training_checkpoint

    path = str(tmp_path / "latest.pt")
    _full_training_checkpoint(path)
    encoder, predictor, target_encoder, _, _ = _fresh_modules()
    with pytest.raises(RuntimeError):
        restore_training_checkpoint(
            read_training_checkpoint(path), encoder, predictor, target_encoder, inv_dyn_head=torch.nn.Linear(5, 3)
        )


def test_legacy_load_checkpoint_still_one_deserialize_and_six_tuple(tmp_path, monkeypatch):
    path = str(tmp_path / "latest.pt")
    _full_training_checkpoint(path)
    encoder, predictor, target_encoder, _, opt = _fresh_modules()
    loads = _count_loads(monkeypatch)
    out = load_checkpoint(r_path=path, encoder=encoder, predictor=predictor, target_encoder=target_encoder, opt=opt)
    assert len(out) == 6 and out[-1] == 5 and len(loads) == 1
