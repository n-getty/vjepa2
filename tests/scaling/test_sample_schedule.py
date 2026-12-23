import math

import pytest

from src.utils.sample_schedule import (
    ScheduleConfig,
    cooldown_start,
    next_switch,
    nodes_for_batch,
    replace_cfg,
    schedule_hash,
    state,
    thresholds,
)

M = 1_000_000
CFG = ScheduleConfig()
THR = thresholds(CFG)


def test_thresholds_snap_to_step_boundaries():
    assert THR[0] == 66_000  # already a multiple of 48
    # each segment length is a multiple of the batch in force during it
    prev = 0
    for k, t in enumerate(THR):
        assert (t - prev) % CFG.batches[k] == 0
        prev = t
    for raw, t in zip(CFG.thresholds, THR):
        assert 0 <= t - raw < 2 * 384  # snapping moves a threshold by < a few batches


def test_batch_ladder_and_rho_values():
    expect = {20_000: (48, 0.99963), 200_000: (96, None), 1 * M: (192, 0.9985), 3 * M: (384, 0.99700)}
    for s, (B, rho) in expect.items():
        st = state(s, CFG)
        assert st["B"] == B
        if rho is not None:
            assert st["rho"] == pytest.approx(rho, abs=1e-5)
    # rho horizon is fixed in samples: B / (1 - rho) ~ constant (128k clips)
    for s in (20_000, 200_000, 1 * M, 3 * M):
        st = state(s, CFG)
        assert st["B"] / (1 - st["rho"]) == pytest.approx(128_000, rel=0.01)


def test_beta2_is_compounded_by_batch():
    for B, s in ((48, 20_000), (192, 1 * M), (384, 3 * M)):
        assert state(s, CFG)["beta2"] == pytest.approx(0.999 ** (B / 192))


def test_warmup_is_linear_in_clips():
    assert state(0, CFG)["eta"] == 0.0
    assert state(12_000, CFG)["phase"] == "warmup"
    e = state(12_000, CFG)["eta"]
    assert e == pytest.approx(0.5 * CFG.eta192 * math.sqrt(48 / 192))
    assert state(24_000, CFG)["phase"] == "stable"
    assert state(24_000, CFG)["eta"] == pytest.approx(CFG.eta192 * math.sqrt(48 / 192))


def test_eta_levels_and_wd_product_doubles_per_doubling():
    s_mid = [THR[0] + CFG.ramp_clips + 1000, THR[1] + CFG.ramp_clips + 1000, THR[2] + CFG.ramp_clips + 1000]
    sts = [state(s, CFG) for s in [30_000] + s_mid]
    assert [x["B"] for x in sts] == [48, 96, 192, 384]
    for x in sts:
        assert x["eta"] == pytest.approx(CFG.eta192 * math.sqrt(x["B"] / 192))
    prods = [x["eta"] * x["lam"] for x in sts]
    for a, b in zip(prods, prods[1:]):
        assert b / a == pytest.approx(2.0)
    assert sts[2]["lam"] == pytest.approx(CFG.lam192)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_lr_continuity_through_ramps(k):
    t = THR[k]
    r = CFG.ramp_clips
    before = state(t - 1, CFG)["eta"]
    assert state(t, CFG)["eta"] == pytest.approx(before, rel=1e-3)
    assert state(t, CFG)["ramping"]
    # linear ramp between the two plateaus
    lo = state(t, CFG)["eta"]
    hi = state(t + r, CFG)["eta"]
    assert hi == pytest.approx(lo * math.sqrt(2.0))
    mid = state(t + r / 2, CFG)["eta"]
    assert mid == pytest.approx((lo + hi) / 2)
    # no step anywhere in the ramp window: max one-clip change is tiny
    prev = lo
    for s in range(int(t), int(t + r) + 1, 1000):
        e = state(s, CFG)["eta"]
        assert abs(e - prev) <= (hi - lo) / 20
        prev = e
    assert not state(t + r, CFG)["ramping"]


def test_next_switch():
    assert next_switch(0, CFG) == THR[0]
    assert next_switch(THR[0], CFG) == THR[1]
    assert next_switch(THR[2] - 1, CFG) == THR[2]
    assert next_switch(THR[2], CFG) is None


def test_cooldown_shape_and_freezing():
    D = 1.0 * M
    cfg = replace_cfg(CFG, D_total=D)
    sc = cooldown_start(cfg)
    assert 0.85 * D <= sc < 0.85 * D + 192
    pre = state(sc - 1, cfg)
    at = state(sc, cfg)
    assert at["eta"] == pytest.approx(pre["eta"], rel=1e-3)
    eta_c = at["eta"]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = sc + t * (D - sc)
        st = state(s, cfg)
        assert st["eta"] == pytest.approx(eta_c * (1 - math.sqrt(t)), abs=1e-12)
        for key in ("B", "rho", "beta2", "lam"):
            assert st[key] == pytest.approx(at[key])
    assert state(D, cfg)["eta"] == 0.0
    assert state(D, cfg)["phase"] == "done"
    assert state(sc + 1, cfg)["phase"] == "cooldown"


def test_large_046M_defers_405k_doubling():
    cfg = replace_cfg(CFG, D_total=0.46 * M)
    sc = cooldown_start(cfg)
    assert THR[1] > sc  # 0.405M is inside the 0.39-0.46M cooldown
    assert state(0.46 * M - 1, cfg)["B"] == 96
    assert next_switch(sc - 1, cfg) is None
    assert next_switch(0, cfg) == THR[0]
    # control: D=0.76M keeps the 0.405M doubling
    cfg2 = replace_cfg(CFG, D_total=0.76 * M)
    assert state(0.7 * M, cfg2)["B"] == 192
    assert next_switch(THR[0], cfg2) == THR[1]


@pytest.mark.parametrize("D", [0.25 * M, 0.38 * M, 0.46 * M, 0.76 * M, 1.0 * M, 3.04 * M, 6.08 * M])
def test_branch_exactness(D):
    """A branch at D replays the trunk's state for every s < s_c."""
    cfg = replace_cfg(CFG, D_total=D)
    sc = cooldown_start(cfg)
    n = 400
    for i in range(n):
        s = sc * i / n
        a, b = state(s, CFG), state(s, cfg)
        for key in ("B", "eta", "rho", "beta2", "lam", "phase"):
            if key == "phase":
                assert a[key] == b[key], (D, s)
            else:
                assert a[key] == pytest.approx(b[key]), (D, s, key)


def test_branch_start_is_step_aligned_with_trunk():
    # s_c must be reachable by summing whole steps of the trunk's batch ladder
    for D in (0.25 * M, 0.76 * M, 1.0 * M, 3.04 * M):
        cfg = replace_cfg(CFG, D_total=D)
        sc = cooldown_start(cfg)
        thr = [0] + [t for t in THR if t <= sc]
        k = len(thr) - 1
        assert (sc - thr[-1]) % CFG.batches[k] == 0


def test_run_relative_rho():
    cfg = replace_cfg(CFG, rho_mode="run_relative", D_total=1.0 * M)
    st = state(0.5 * M, cfg)
    assert st["B"] == 192
    # tau = D/7.8 = 128.2k clips: matches tau-fixed at D=1M
    assert 1 - st["rho"] == pytest.approx(192 * 7.8 / M)
    assert st["rho"] == pytest.approx(0.9985, abs=2e-5)
    assert 1 - state(0.1 * M, cfg)["rho"] == pytest.approx(96 * 7.8 / M)
    with pytest.raises(AssertionError):
        state(0.5 * M, replace_cfg(CFG, rho_mode="run_relative"))  # trunks cannot


def test_tau_pl_anchor_and_ratios():
    base = replace_cfg(CFG, wd_mode="tau_pl", N=86.2e6)
    # anchored: at (N_ref, D_ref) tau_PL equals the fixed-tau value
    ref_fixed = state(8 * M, CFG)
    ref_pl = state(8 * M, base)
    assert ref_pl["lam"] == pytest.approx(ref_fixed["lam"])
    # plan: base@0.76M has tau_PL ~ tau/3.2 -> lam ~3.2x larger at the same B
    st_f, st_pl = state(0.7 * M, CFG), state(0.7 * M, base)
    assert st_pl["B"] == st_f["B"]
    assert st_pl["lam"] / st_f["lam"] == pytest.approx(math.sqrt(8 / 0.7), rel=1e-6)
    # plan: small@2.38M -> tau/3.6
    small = replace_cfg(CFG, wd_mode="tau_pl", N=21.9e6)
    ratio = state(2.38 * M, small)["lam"] / state(2.38 * M, CFG)["lam"]
    assert ratio == pytest.approx(3.6, rel=0.02)
    with pytest.raises(AssertionError):
        ScheduleConfig(wd_mode="tau_pl")


def test_hash_stable_and_branch_invariant():
    assert schedule_hash(CFG) == schedule_hash(ScheduleConfig())
    assert schedule_hash(CFG) == schedule_hash(replace_cfg(CFG, D_total=3 * M))
    assert schedule_hash(CFG) != schedule_hash(replace_cfg(CFG, eta192=3.5e-4))
    assert schedule_hash(CFG) != schedule_hash(replace_cfg(CFG, thresholds=(0.07 * M, 0.4 * M, 2.5 * M)))


def test_from_dict_roundtrip_and_unknown_key():
    cfg = ScheduleConfig.from_dict({"thresholds": [1000, 5000, 20000], "eta192": 3.5e-4})
    assert cfg.thresholds == (1000, 5000, 20000)
    with pytest.raises(AssertionError):
        ScheduleConfig.from_dict({"etta192": 1})


def test_debug_reduced_thresholds_snap():
    cfg = ScheduleConfig.from_dict(
        {"thresholds": [2000, 5000, 9000], "warmup_clips": 500, "ramp_clips": 500}
    )
    thr = thresholds(cfg)
    assert thr[0] % 48 == 0 and (thr[1] - thr[0]) % 96 == 0 and (thr[2] - thr[1]) % 192 == 0
    assert state(thr[0] - 1, cfg)["B"] == 48 and state(thr[0], cfg)["B"] == 96


def test_nodes_for_batch():
    assert [nodes_for_batch(B, 1) for B in (48, 96, 192, 384)] == [4, 8, 16, 32]
    assert [nodes_for_batch(B, 4) for B in (48, 96, 192, 384)] == [1, 2, 4, 8]
    with pytest.raises(AssertionError):
        nodes_for_batch(48, 5)
