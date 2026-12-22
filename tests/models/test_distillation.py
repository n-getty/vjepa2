"""Distillation seams in app/vjepa_2_1 (V-JEPA 2.1 App. B recipe).

CPU-only, shape-level: tiny inputs, no numerics claims.
  * default init_video_model build is unchanged by the new passthroughs
  * distillation build: student emits ONE level at its own width, predictor heads
    emit the TEACHER's width for both masked and context tokens
  * the teacher loads strictly and a partial teacher checkpoint is fatal
"""

import pytest
import torch

from app.vjepa_2_1.utils import init_teacher_encoder, init_video_model

CPU = torch.device("cpu")
COMMON = dict(
    device=CPU,
    patch_size=16,
    max_num_frames=4,
    tubelet_size=2,
    crop_size=32,
    use_rope=True,
    use_mask_tokens=True,
    num_mask_tokens=2,
    uniform_power=True,
    interpolate_rope=True,
    img_temporal_dim_size=1,
    modality_embedding=True,
    return_all_tokens=True,
)


def _shapes(m):
    return {k: tuple(v.shape) for k, v in m.state_dict().items()}


def test_default_build_unchanged():
    torch.manual_seed(0)
    e0, p0 = init_video_model(model_name="vit_small", pred_depth=4, pred_embed_dim=64, **COMMON)
    e1, p1 = init_video_model(
        model_name="vit_small", pred_depth=4, pred_embed_dim=64,
        n_output_distillation=None, teacher_embed_dim=None, **COMMON,
    )
    assert _shapes(e0) == _shapes(e1)
    assert _shapes(p0) == _shapes(p1)
    # upstream default = 4-level predictor input MLP
    assert isinstance(p0.backbone.predictor_embed, torch.nn.Sequential)


def test_distill_build_dims():
    teacher_dim = 1024  # pretend teacher width != student width (vit_small = 384)
    enc, pred = init_video_model(
        model_name="vit_small", pred_depth=12, pred_embed_dim=96, pred_num_heads=2,
        n_output_distillation=1, teacher_embed_dim=teacher_dim, **COMMON,
    )
    pb = pred.backbone
    assert enc.backbone.out_layers_distillation == [11]
    assert isinstance(pb.predictor_embed, torch.nn.Linear)
    assert pb.predictor_embed.in_features == 384
    assert pb.predictor_proj.out_features == teacher_dim
    assert pb.predictor_proj_context.out_features == teacher_dim

    x = torch.randn(1, 3, 4, 32, 32)
    n = (4 // 2) * (32 // 16) ** 2  # 8 tokens
    with torch.no_grad():
        h = enc([x], gram_mode=False, training_mode=True)
        assert h[0].shape == (1, n, 384)
        m_enc = [[torch.arange(0, 5).unsqueeze(0)]]
        m_pred = [[torch.arange(5, n).unsqueeze(0)]]
        z = enc([x], m_enc, gram_mode=False, training_mode=True)
        z_pred, z_ctx = pred(z, m_enc, m_pred, mod="video")
    assert z_pred[0][0].shape == (1, n - 5, teacher_dim)
    assert z_ctx[0][0].shape == (1, 5, teacher_dim)


def _teacher_kwargs():
    return dict(
        device=CPU, model_name="vit_base", patch_size=16, max_num_frames=4, tubelet_size=2,
        crop_size=32, uniform_power=True, use_rope=True, img_temporal_dim_size=1,
        interpolate_rope=True, modality_embedding=True,
    )


def test_teacher_loads_strict_and_frozen(tmp_path):
    src, _ = init_video_model(model_name="vit_base", pred_depth=4, pred_embed_dim=64, **COMMON)
    p = tmp_path / "t.pt"
    torch.save({"target_encoder": src.state_dict(), "epoch": 7}, p)
    t = init_teacher_encoder(r_path=str(p), **_teacher_kwargs())
    assert all(not q.requires_grad for q in t.parameters())
    assert t.backbone.out_layers_distillation == [11]
    for k, v in src.state_dict().items():
        assert torch.equal(t.state_dict()[k], v), k
    x = torch.randn(1, 3, 4, 32, 32)
    with torch.no_grad():
        h = t([x], gram_mode=False, training_mode=True)
    assert h[0].shape == (1, 8, 768)


def test_partial_teacher_is_fatal(tmp_path):
    src, _ = init_video_model(model_name="vit_base", pred_depth=4, pred_embed_dim=64, **COMMON)
    sd = src.state_dict()
    sd.pop(next(k for k in sd if "blocks.3.attn.qkv.weight" in k))
    p = tmp_path / "t.pt"
    torch.save({"target_encoder": sd}, p)
    with pytest.raises(RuntimeError):
        init_teacher_encoder(r_path=str(p), **_teacher_kwargs())
