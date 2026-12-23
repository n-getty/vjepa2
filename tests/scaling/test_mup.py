"""WP3: µP + CompleteP param groups / init (src/utils/mup.py). CPU, tiny rung (192x12 enc, 96x6 pred)."""

import copy

import pytest
import torch

from app.vjepa_2_1.models.predictor import vit_predictor
from app.vjepa_2_1.models.vision_transformer import vit_tiny
from app.vjepa_2_1.utils import init_opt
from src.utils.mup import (
    MupConfig,
    build_mup_param_groups,
    canonical,
    infer_arch,
    mup_init_,
    plan_params,
)
from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule

REF = MupConfig(enabled=True, base_width=192, base_depth=12, pred_base_width=96, pred_base_depth=6)
KW = dict(img_size=(32, 32), num_frames=4, tubelet_size=2, use_rope=True)


def make_models(seed=0, width_mult=1):
    """Tiny-rung encoder + proportional predictor (width x `width_mult`, still head_dim 64 / 32)."""
    torch.manual_seed(seed)
    if width_mult == 1:
        enc = vit_tiny(**KW)
    else:
        from functools import partial

        import torch.nn as nn

        from app.vjepa_2_1.models.vision_transformer import VisionTransformer

        w = 192 * width_mult
        enc = VisionTransformer(
            embed_dim=w, depth=12, num_heads=w // 64, mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), **KW,
        )
    w = enc.embed_dim
    pred = vit_predictor(
        img_size=(32, 32), num_frames=4, tubelet_size=2, use_rope=True, embed_dim=w,
        predictor_embed_dim=w // 2, depth=6, num_heads=(w // 2) // 32, use_mask_tokens=True,
        num_mask_tokens=2,
    )
    return enc, pred


def batch(width, seed=123):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 3, 4, 32, 32, generator=g)
    ctx = torch.arange(0, 4).repeat(2, 1)
    tgt = torch.arange(4, 8).repeat(2, 1)
    return x, ctx, tgt


def loss_fn(enc, pred, data):
    x, ctx, tgt = data
    z = enc(x, masks=[ctx], training=True)
    out, _ = pred(z, [ctx], [tgt])
    with torch.no_grad():
        t = enc(x, training=True)[:, 4:8]
    return (out - t).abs().mean()


def sp_opt(enc, pred):
    opt, _, sched, wd_sched = init_opt(
        is_anneal=False, encoder=enc, predictor=pred, iterations_per_epoch=10, start_lr=1e-4,
        ref_lr=1e-3, warmup=1, num_epochs=2, wd=0.04, final_wd=0.4, final_lr=1e-5, ipe_scale=1.0,
    )
    return opt, sched, wd_sched


def mup_opt(enc, pred, cfg):
    groups = build_mup_param_groups(enc, pred, cfg, eps=1e-8)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    sched = WarmupCosineSchedule(opt, warmup_steps=10, start_lr=1e-4, ref_lr=1e-3, final_lr=1e-5, T_max=20)
    wd_sched = CosineWDSchedule(opt, ref_wd=0.04, final_wd=0.4, T_max=20)
    return opt, sched, wd_sched


def run_steps(enc, pred, opt, sched, wd_sched, n=10, honor_mult=False):
    """`honor_mult` mimics the integration patch to Warmup/Linear/CosineWD schedulers:
    group lr = scheduler lr * lr_mult, group weight_decay = scheduler wd * wd_mult (non-excluded groups)."""
    data = batch(enc.embed_dim)
    losses = []
    for _ in range(n):
        lr = sched.step()
        wd = wd_sched.step()
        if honor_mult:
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
                if not g.get("WD_exclude"):
                    g["weight_decay"] = wd * g.get("wd_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(enc, pred, data)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def test_reference_groups_match_init_opt():
    enc, pred = make_models()
    sp, _, _ = sp_opt(enc, pred)
    mu = build_mup_param_groups(enc, pred, REF)
    assert len(mu) == len(sp.param_groups) == 4
    for g_sp, g_mu in zip(sp.param_groups, mu):
        assert len(g_sp["params"]) == len(g_mu["params"]) > 0
        assert all(a is b for a, b in zip(g_sp["params"], g_mu["params"]))
        assert g_sp.get("WD_exclude") == g_mu.get("WD_exclude")
        assert g_sp.get("weight_decay") == g_mu.get("weight_decay") or "weight_decay" not in g_mu
        assert g_mu["lr_mult"] == 1.0 and g_mu["wd_mult"] == 1.0 and g_mu["lr_scale"] == 1.0
        assert "eps" not in g_mu
    assert [g["name"] for g in mu] == ["enc_matrix", "pred_matrix", "enc_vector", "pred_vector"]


def test_disabled_is_sp_exact_even_off_reference():
    enc, pred = make_models(width_mult=2)
    mu = build_mup_param_groups(enc, pred, MupConfig(enabled=False))
    assert len(mu) == 4 and all(g["lr_mult"] == 1.0 and g["wd_mult"] == 1.0 for g in mu)


def test_reference_first_10_steps_bitwise_identical_to_sp():
    e1, p1 = make_models()
    e2, p2 = make_models()
    rng = torch.get_rng_state()
    assert mup_init_(e2, p2, REF) == {}  # no-op at reference ...
    assert torch.equal(rng, torch.get_rng_state())  # ... and consumes no RNG
    for (_, a), (_, b) in zip(e1.state_dict().items(), e2.state_dict().items()):
        assert torch.equal(a, b)
    l1 = run_steps(e1, p1, *sp_opt(e1, p1))
    l2 = run_steps(e2, p2, *mup_opt(e2, p2, REF), honor_mult=True)
    assert l1 == l2
    for m1, m2 in ((e1, e2), (p1, p2)):
        for (n, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
            assert torch.equal(a, b), n


def test_bitwise_check_has_teeth():
    """Same init, but a config that is NOT at reference must change the trajectory (and training moves)."""
    e1, p1 = make_models()
    e2, p2 = make_models()
    l1 = run_steps(e1, p1, *sp_opt(e1, p1))
    off = MupConfig(enabled=True, base_width=96, base_depth=12, pred_base_width=48, pred_base_depth=6)  # m = 2
    l2 = run_steps(e2, p2, *mup_opt(e2, p2, off), honor_mult=True)
    assert l1[0] == l2[0] and l1[-1] != l1[0]
    assert l1 != l2
    assert any(not torch.equal(a, b) for a, b in zip(e1.parameters(), e2.parameters()))


def test_warmup_cosine_honours_lr_mult_and_wsd_honours_lr_scale():
    """Integration (WP3b) closed the gap this test used to document: WarmupCosineSchedule now
    scales by lr_mult; WSDSchedule still reads lr_scale."""
    from src.utils.schedulers import WSDSchedule

    enc, pred = make_models(width_mult=2)
    cfg = MupConfig(enabled=True, base_width=192, base_depth=12)
    opt, sched, _ = mup_opt(enc, pred, cfg)
    sched.step()
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(g["lr_mult"] * opt.param_groups[0]["lr"] / opt.param_groups[0]["lr_mult"])
    assert {g["lr_mult"] for g in opt.param_groups} == {1.0, 0.5}
    wsd = WSDSchedule(opt, warmup_steps=2, anneal_steps=2, T_max=10, start_lr=0.0, ref_lr=1e-3)
    wsd.step()
    wsd.step()
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(1e-3 * g["lr_mult"])
    assert {g["lr_mult"] for g in opt.param_groups} == {1.0, 0.5}


def test_off_reference_trajectory_differs():
    e1, p1 = make_models(width_mult=2)
    e2, p2 = copy.deepcopy(e1), copy.deepcopy(p1)
    cfg = MupConfig(enabled=True, base_width=192, base_depth=12)
    mup_init_(e2, p2, cfg)
    assert any(not torch.equal(a, b) for a, b in zip(e1.parameters(), e2.parameters()))


def by_name(plans, stream, suffix):
    hits = [pl for (s, n), pl in plans.items() if s == stream and n.endswith(suffix)]
    assert hits, suffix
    return hits


def test_width_multipliers_at_2x():
    enc, pred = make_models(width_mult=2)  # enc 384 / pred 192
    plans = plan_params(enc, pred, MupConfig(enabled=True, base_width=192, base_depth=12))
    m = 2.0
    for pl in by_name(plans, "enc", "attn.qkv.weight") + by_name(plans, "enc", "mlp.fc1.weight"):
        assert (pl.cls, pl.lr_mult, pl.init_mult, pl.wd_mult) == ("hidden", 1 / m, m**-0.5, m)
    for pl in by_name(plans, "enc", "patch_embed.proj.weight"):
        assert (pl.cls, pl.lr_mult, pl.init_mult) == ("embed", 1.0, 1.0)
    for pl in by_name(plans, "pred", "predictor_proj.weight"):
        assert (pl.cls, pl.lr_mult, pl.init_mult, pl.wd_mult) == ("readout", 1 / m, 1 / m, m)
    # predictor_embed fan_in lives on the ENCODER stream; both its linears are hidden, 1/m_enc
    for pl in by_name(plans, "pred", "predictor_embed.0.weight") + by_name(plans, "pred", "predictor_embed.2.weight"):
        assert (pl.cls, pl.lr_mult, pl.init_mult) == ("hidden", 1 / m, m**-0.5)
    for suf in ("attn.qkv.bias", "norm1.weight", "norms_block.0.bias"):
        for pl in by_name(plans, "enc", suf):
            assert (pl.cls, pl.lr_mult, pl.init_mult) == ("vector", 1.0, 1.0)
    for pl in by_name(plans, "pred", "mask_tokens.0") + by_name(plans, "pred", "predictor_norm.weight"):
        assert pl.cls == "vector" and pl.lr_mult == 1.0
    # independent WD: eta*lambda invariant
    assert all(pl.lr_mult * pl.wd_mult == 1.0 for pl in plans.values())


def test_every_param_in_exactly_one_group():
    enc, pred = make_models(width_mult=2)
    groups = build_mup_param_groups(enc, pred, MupConfig(enabled=True, base_width=192, base_depth=6))
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(enc.parameters())) + len(list(pred.parameters()))
    for g in groups:
        assert {"name", "class", "lr_mult", "wd_mult"} <= set(g)
        assert (g["lr_mult"] * g["wd_mult"]) == pytest.approx(1.0)
        if g["name"].split("[")[0].endswith("vector"):
            assert g["weight_decay"] == 0 and g["WD_exclude"]


def test_completep_depth_alpha1_only_branch_outputs_change():
    enc, pred = make_models()  # depth 12 / pred 6
    cfg = MupConfig(enabled=True, base_width=192, base_depth=6, pred_base_width=96, pred_base_depth=3)  # L/L_base = 2
    plans = plan_params(enc, pred, cfg)
    c = 0.5
    for suf in ("attn.proj.weight", "mlp.fc2.weight"):
        for stream in ("enc", "pred"):
            for pl in by_name(plans, stream, suf):
                assert (pl.lr_mult, pl.init_mult, pl.wd_mult) == (c, c, 1 / c)
    for suf in ("attn.proj.bias", "mlp.fc2.bias"):
        for pl in by_name(plans, "enc", suf):
            assert (pl.cls, pl.lr_mult, pl.init_mult) == ("vector", c, 1.0)
    for suf in ("attn.qkv.weight", "mlp.fc1.weight", "attn.qkv.bias", "norm1.weight", "mlp.fc1.bias"):
        for pl in by_name(plans, "enc", suf):
            assert pl.lr_mult == 1.0 and pl.init_mult == 1.0
    for pl in by_name(plans, "enc", "patch_embed.proj.weight") + by_name(plans, "pred", "predictor_proj.weight"):
        assert pl.lr_mult == 1.0 and pl.init_mult == 1.0


def test_completep_alpha_half_and_depth_off():
    enc, pred = make_models()
    base = dict(enabled=True, base_width=192, base_depth=6, pred_base_width=96, pred_base_depth=3)
    half = plan_params(enc, pred, MupConfig(alpha=0.5, **base))
    r = 2.0
    for pl in by_name(half, "enc", "attn.qkv.weight"):
        assert pl.lr_mult == pytest.approx(r**-0.5)  # L^(alpha-1)
    for pl in by_name(half, "enc", "attn.proj.weight"):
        assert pl.lr_mult == pytest.approx(r**-0.5 * r**-0.5) and pl.init_mult == pytest.approx(r**-0.5)
    off = plan_params(enc, pred, MupConfig(depth_scaling=False, **base))
    assert all(pl.lr_mult == 1.0 and pl.init_mult == 1.0 for pl in off.values())


def test_eps_scaling_is_opt_in():
    enc, pred = make_models(width_mult=2)
    cfg = dict(enabled=True, base_width=192, base_depth=12)
    assert all(pl.eps_mult == 1.0 for pl in plan_params(enc, pred, MupConfig(**cfg)).values())
    assert not any("eps" in g for g in build_mup_param_groups(enc, pred, MupConfig(**cfg), eps=1e-8))
    groups = build_mup_param_groups(enc, pred, MupConfig(scale_eps=True, **cfg), eps=1e-8)
    assert any(g["eps"] == pytest.approx(0.5e-8) for g in groups)
    assert not any("eps" in g for g in build_mup_param_groups(enc, pred, MupConfig(scale_eps=True, **cfg)))


def test_mup_init_scales_weights_exactly():
    e1, p1 = make_models(width_mult=2)
    e2, p2 = copy.deepcopy(e1), copy.deepcopy(p1)
    done = mup_init_(e2, p2, MupConfig(enabled=True, base_width=192, base_depth=12))
    assert set(done) == {"hidden", "readout"}  # embed untouched
    n1 = dict(e1.named_parameters())
    for n, p in e2.named_parameters():
        if n.endswith(("attn.qkv.weight", "mlp.fc1.weight")):
            assert torch.equal(p, n1[n] * 2.0**-0.5)
        elif "patch_embed" in n or n.endswith("bias") or "norm" in n:
            assert torch.equal(p, n1[n])
    q1 = dict(p1.named_parameters())
    assert torch.equal(dict(p2.named_parameters())["predictor_proj.weight"], q1["predictor_proj.weight"] * 0.5)


def test_helpers():
    assert canonical("module.backbone.blocks.3.attn.proj.weight") == "blocks.3.attn.proj.weight"
    with pytest.raises(ValueError):
        canonical("mystery.weight")
    assert infer_arch(*make_models()) == {"enc": (192, 12), "pred": (96, 6)}
    assert MupConfig.from_cfg(None).enabled is False
    assert MupConfig.from_cfg({"enabled": True, "base_width": 768, "base_depth": 12}).pred_bw == 384
    with pytest.raises(ValueError):
        MupConfig.from_cfg({"enabled": True, "base_widht": 1})
