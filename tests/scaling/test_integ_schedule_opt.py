"""WP3b/WP4 trainer integration, part 1: schedulers, optimizer wiring, batch-switch / branch
decisions (CPU, no trainer import). The trainer itself is exercised on hardware by the smokes.
"""

import json
import math

import pytest
import torch

from app.vjepa_2_1.models.predictor import vit_predictor
from app.vjepa_2_1.models.vision_transformer import vit_tiny
from app.vjepa_2_1.utils import init_opt
from src.utils import sample_resume as sr
from src.utils.mup import MupConfig
from src.utils.sample_schedule import ScheduleConfig, cooldown_start, replace_cfg, state, thresholds
from src.utils.schedulers import (
    CosineWDSchedule,
    LinearDecaySchedule,
    WarmupCosineSchedule,
)

M = 1_000_000
CFG = ScheduleConfig()
KW = dict(img_size=(32, 32), num_frames=4, tubelet_size=2, use_rope=True)


def tiny_models(seed=0):
    torch.manual_seed(seed)
    enc = vit_tiny(**KW)
    w = enc.embed_dim
    pred = vit_predictor(
        img_size=(32, 32), num_frames=4, tubelet_size=2, use_rope=True, embed_dim=w,
        predictor_embed_dim=w // 2, depth=6, num_heads=(w // 2) // 32, use_mask_tokens=True,
        num_mask_tokens=2,
    )
    return enc, pred


def sp_opt(**kw):
    enc, pred = tiny_models()
    return init_opt(
        False, enc, pred, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04, betas=(0.9, 0.999), **kw
    )


# --------------------------------------------------------------------------- defaults unchanged
def _ref_warmup_cosine(step, warmup, start, ref, T_max, final=0.0):
    T = T_max - warmup
    if step < warmup:
        return start + float(step) / max(1, warmup) * (ref - start)
    prog = float(step - warmup) / max(1, T)
    return max(final, final + (ref - final) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def test_schedulers_without_mults_are_the_original_formulas():
    """Groups with no lr_mult / wd_mult (every pre-v3 config) get the scheduler value verbatim."""
    opt, _, sched, wd_sched = sp_opt()
    assert all("lr_mult" not in g and "wd_mult" not in g for g in opt.param_groups)
    for step in range(1, 60):
        lr = sched.step()
        wd = wd_sched.step()
        assert lr == pytest.approx(_ref_warmup_cosine(step, 2 * 10, 1e-4, 1.75e-4, int(1.25 * 5 * 10)), abs=1e-15)
        for g in opt.param_groups:
            assert g["lr"] == lr
            if not g.get("WD_exclude"):
                assert g["weight_decay"] == wd
            else:
                assert g["weight_decay"] == 0


def test_linear_decay_and_cosine_wd_unchanged_without_mults():
    opt, _, _, _ = sp_opt()
    s = LinearDecaySchedule(opt, ref_lr=1e-3, T_max=10, final_lr=0.0)
    for k in range(1, 11):
        lr = s.step()
        assert lr == pytest.approx(1e-3 * (1 - k / 10))
        assert all(g["lr"] == lr for g in opt.param_groups)
    w = CosineWDSchedule(opt, ref_wd=0.05, T_max=10, final_wd=0.0)
    wd = w.step()
    assert all(g["weight_decay"] == wd for g in opt.param_groups if not g.get("WD_exclude"))


def test_schedulers_apply_multipliers_when_present():
    opt, _, _, _ = sp_opt()
    opt.param_groups[0]["lr_mult"], opt.param_groups[0]["wd_mult"] = 0.25, 4.0
    sched = WarmupCosineSchedule(opt, warmup_steps=0, start_lr=1e-4, ref_lr=1e-3, T_max=10)
    wsched = CosineWDSchedule(opt, ref_wd=0.1, T_max=10)
    lr, wd = sched.step(), wsched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.25 * lr)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(4.0 * wd)
    assert opt.param_groups[1]["lr"] == lr


def test_init_opt_default_has_no_mup_keys_and_mup_disabled_is_identical():
    o1 = sp_opt()[0]
    o2 = sp_opt(mup=MupConfig(enabled=False))[0]
    assert [len(g["params"]) for g in o1.param_groups] == [len(g["params"]) for g in o2.param_groups]
    assert all("name" not in g for g in o1.param_groups + o2.param_groups)


def test_init_opt_mup_at_reference_is_four_unit_groups():
    ref = MupConfig(enabled=True, base_width=192, base_depth=12, pred_base_width=96, pred_base_depth=6)
    opt = sp_opt(mup=ref)[0]
    assert len(opt.param_groups) == 4
    assert all(g["lr_mult"] == 1.0 and g["wd_mult"] == 1.0 for g in opt.param_groups)
    # reference params partition == the SP partition (counts)
    sp = sp_opt()[0]
    assert [len(g["params"]) for g in opt.param_groups] == [len(g["params"]) for g in sp.param_groups]


# --------------------------------------------------------------------------- apply_schedule_state
def test_apply_schedule_state_sp_groups():
    opt = sp_opt()[0]
    st = state(30_000, CFG)
    sr.apply_schedule_state(opt, st)
    for g in opt.param_groups:
        assert g["lr"] == st["eta"]
        assert g["betas"] == (0.9, st["beta2"])
        assert g["weight_decay"] == (0 if g.get("WD_exclude") else st["lam"])


def test_apply_schedule_state_mup_groups_keep_eta_lambda_invariant():
    cfg = MupConfig(enabled=True, base_width=96, base_depth=6, pred_base_width=48, pred_base_depth=3)
    opt = sp_opt(mup=cfg)[0]
    assert any(g["lr_mult"] != 1.0 for g in opt.param_groups)
    st = state(500_000, CFG)
    sr.apply_schedule_state(opt, st)
    for g in opt.param_groups:
        assert g["lr"] == pytest.approx(st["eta"] * g["lr_mult"])
        if not g.get("WD_exclude"):
            assert g["weight_decay"] == pytest.approx(st["lam"] * g["wd_mult"])
            assert g["lr"] * g["weight_decay"] == pytest.approx(st["eta"] * st["lam"])
        else:
            assert g["weight_decay"] == 0


def test_lambda_ctx_iter_is_batch_independent_function_of_s():
    assert sr.lambda_ctx_iter(0, CFG) == 0
    assert sr.lambda_ctx_iter(192 * 7 + 5, CFG) == 7
    assert sr.lambda_ctx_iter(10 * M, CFG) == (10 * M) // CFG.ref_batch


# --------------------------------------------------------------------------- run length / branch
def test_run_end_samples_cases():
    assert sr.run_end_samples(replace_cfg(CFG, D_total=1.0 * M), None, None) == M
    assert sr.run_end_samples(CFG, None, 123_456) == 123_456
    pts = [0.76 * M, 1.0 * M]
    end = sr.run_end_samples(CFG, pts, None)
    assert end == max(sr.branch_targets(CFG, pts))
    with pytest.raises(ValueError):
        sr.run_end_samples(CFG, None, None)


def test_branch_targets_and_hits_land_on_step_boundaries():
    pts = [0.25 * M, 0.38 * M, 0.76 * M, 1.0 * M]
    tg = sr.branch_targets(CFG, pts)
    assert len(tg) == 4
    for sc, D in tg.items():
        assert 0.85 * D <= sc < 0.85 * D + CFG.ref_batch * 2
        cfg = replace_cfg(CFG, D_total=D)
        assert cooldown_start(cfg) == sc
    # walk a trunk through its own batch schedule; every target is hit exactly once on a boundary
    s, hit = 0, []
    end = max(tg)
    while s < end:
        B = state(s, CFG)["B"]
        h = sr.branch_hits(s, s + B, tg)
        hit += [x[0] for x in h]
        s += B
    assert sorted(hit) == sorted(tg)


def test_branch_hits_raises_when_target_is_inside_a_step():
    with pytest.raises(RuntimeError):
        sr.branch_hits(1000, 1048, {1020: 1200.0})


def test_make_branch_cfg_requires_matching_checkpoint():
    D = 1.0 * M
    sc = cooldown_start(replace_cfg(CFG, D_total=D))
    bcfg = sr.make_branch_cfg(CFG, D, sc)
    assert cooldown_start(bcfg) == sc and bcfg.D_total == D
    assert sr.schedule_hash(bcfg) == sr.schedule_hash(CFG)  # trunk and branch share the hash
    with pytest.raises(ValueError):
        sr.make_branch_cfg(CFG, D, sc + 48)


def test_branch_state_matches_independent_run_after_s_c():
    D = 0.76 * M
    ind = replace_cfg(CFG, D_total=D)
    sc = cooldown_start(ind)
    br = sr.make_branch_cfg(CFG, D, sc)
    for t in (0, 0.3, 0.7, 1.0):
        s = sc + t * (D - sc)
        assert state(s, br) == state(s, ind)


# --------------------------------------------------------------------------- batch switch (exit 42)
def test_plan_switch_none_between_thresholds():
    assert sr.plan_switch(1000, 1048, CFG, 1) is None


def test_plan_switch_at_threshold_and_switch_json(tmp_path):
    thr = int(CFG.thresholds[0])
    B = state(thr - 1, CFG)["B"]
    # snapped thresholds land on a step boundary of the OLD batch
    s_prev = thr - B
    plan = sr.plan_switch(s_prev, thr, CFG, 1, 12)
    assert plan is not None
    assert plan["samples_seen"] == thr
    assert plan["new_B"] == state(thr, CFG)["B"] == 2 * B
    assert plan["new_nodes"] == plan["new_B"] // 12
    assert plan["new_ranks"] == plan["new_B"]
    assert plan["schedule_hash"] == sr.schedule_hash(CFG)
    # purity
    assert plan == sr.plan_switch(s_prev, thr, CFG, 1, 12)
    p = tmp_path / "switch.json"
    sr.write_switch_json(str(p), plan, "/x/latest.pth.tar")
    d = json.loads(p.read_text())
    assert set(d) == {"samples_seen", "new_B", "new_nodes", "new_ranks", "schedule_hash", "ckpt_path"}
    assert d["ckpt_path"] == "/x/latest.pth.tar"
    assert not list(tmp_path.glob("*.tmp.*"))


def test_plan_switch_with_per_rank_batch_and_small_tiles():
    thr = int(CFG.thresholds[0])
    B = state(thr - 1, CFG)["B"]
    # smoke topology: 4 tiles/node, per-optimizer-step per-rank batch 12 -> 48 on 4 ranks, 96 on 8
    plan = sr.plan_switch(thr - B, thr, CFG, 12, 4)
    assert (plan["new_B"], plan["new_nodes"], plan["new_ranks"]) == (96, 2, 8)


def test_plan_switch_raises_when_threshold_is_mid_step():
    thr = int(CFG.thresholds[0])
    with pytest.raises(RuntimeError):
        sr.plan_switch(thr - 10, thr + 38, CFG, 1)


def test_plan_switch_none_in_cooldown_and_after_last_threshold():
    cfg = replace_cfg(CFG, D_total=0.46 * M)  # 0.405M doubling deferred into the cooldown
    sc = cooldown_start(cfg)
    assert sr.plan_switch(int(sc), int(sc) + 96, cfg, 1) is None
    thr = int(CFG.thresholds[2])
    assert sr.plan_switch(thr + 384, thr + 768, CFG, 1) is None


def test_plan_switch_pure_in_all_steps_of_a_trunk():
    """Walk a whole trunk: exactly len(thresholds) switches, each at its threshold."""
    s, out = 0, []
    end = int(4 * M)
    while s < end:
        B = state(s, CFG)["B"]
        plan = sr.plan_switch(s, s + B, CFG, 1)
        if plan:
            out.append(plan["samples_seen"])
        s += B
    assert out == [int(t) for t in thresholds(CFG)]
