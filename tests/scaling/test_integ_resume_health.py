"""WP4(c) checkpoint/resume + WP7 health, trainer integration, part 2 (CPU)."""

import copy
import math
import random

import numpy as np
import pytest
import torch

from app.vjepa_2_1.models.predictor import vit_predictor
from app.vjepa_2_1.models.vision_transformer import vit_tiny
from app.vjepa_2_1.utils import init_opt, load_checkpoint
from src.datasets.global_stream import GlobalStream, GlobalStreamBatchSampler
from src.masks.multiseq_multiblock3d import MaskCollator
from src.utils import health as hlth
from src.utils import sample_resume as sr
from src.utils.sample_schedule import ScheduleConfig, replace_cfg, state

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


# --------------------------------------------------------------------------- sample-state blob
def _blob(samples_seen, stream, cfg=CFG, B=48, step=7):
    return sr.build_sample_state(
        samples_seen=samples_seen, global_step=step, itr_in_epoch=step % 5, B=B, cfg=cfg,
        stream=stream, collator_calls=samples_seen // B, rng=sr.capture_rng("cpu"),
        opt_saved=True, true_accum=1,
    )


def test_sample_state_roundtrips_through_weights_only_torch_save(tmp_path):
    stream = GlobalStream(10_000, seed=3)
    blob = _blob(336, stream)
    p = tmp_path / "ck.pth.tar"
    torch.save({"epoch": 1, "sample_state": blob}, p)
    got = torch.load(p, weights_only=True)["sample_state"]  # primitives + tensors only
    assert sr.check_sample_state(got, cfg=CFG, stream=stream) == 336
    peek = sr.peek_sample_state(str(p))
    assert peek["samples_seen"] == 336 and peek["_epoch"] == 1
    # a pre-v3 checkpoint has no sample_state
    torch.save({"epoch": 4}, tmp_path / "old.pth.tar")
    assert sr.peek_sample_state(str(tmp_path / "old.pth.tar")) is None


def test_check_sample_state_rejects_changed_schedule_and_stream():
    stream = GlobalStream(10_000, seed=3)
    blob = _blob(336, stream)
    with pytest.raises(AssertionError, match="schedule hash"):
        sr.check_sample_state(blob, cfg=replace_cfg(CFG, eta192=2e-4), stream=stream)
    with pytest.raises(AssertionError, match="seed"):
        sr.check_sample_state(blob, cfg=CFG, stream=GlobalStream(10_000, seed=4))
    with pytest.raises(AssertionError, match="n"):
        sr.check_sample_state(blob, cfg=CFG, stream=GlobalStream(9_999, seed=3))


def test_trunk_checkpoint_seeds_branch_with_same_hash():
    stream = GlobalStream(10_000, seed=1)
    blob = _blob(1000, stream)
    D = 1_000_000.0
    sc = sr.cooldown_start(replace_cfg(CFG, D_total=D))
    br = sr.make_branch_cfg(CFG, D, sc)
    assert sr.check_sample_state(blob, cfg=br, stream=stream) == 1000


# --------------------------------------------------------------------------- RNG
def test_rng_capture_restore_reproduces_draws():
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    for _ in range(3):
        random.random(), np.random.rand(), torch.rand(1)
    snap = sr.capture_rng("cpu")
    torch.save(snap, "/tmp/_rng_snap_test.pt")
    ref = (random.random(), np.random.rand(3), torch.rand(3))
    random.seed(99), np.random.seed(99), torch.manual_seed(99)
    sr.restore_rng(torch.load("/tmp/_rng_snap_test.pt", weights_only=True), "cpu")
    got = (random.random(), np.random.rand(3), torch.rand(3))
    assert ref[0] == got[0]
    np.testing.assert_array_equal(ref[1], got[1])
    assert torch.equal(ref[2], got[2])


def test_reseed_rank_is_deterministic_and_rank_distinct():
    def draw(rank, s):
        sr.reseed_rank(7, rank, s)
        return torch.rand(2).tolist(), random.random(), float(np.random.rand())

    assert draw(3, 100) == draw(3, 100)
    assert draw(3, 100) != draw(4, 100)
    assert draw(3, 100) != draw(3, 101)


# --------------------------------------------------------------------------- collator counter
def test_collator_counter_set_get():
    mc = MaskCollator(
        cfgs_mask=[dict(aspect_ratio=[0.75, 1.5], num_blocks=2, spatial_scale=[0.15, 0.15],
                        temporal_scale=[1.0, 1.0], max_temporal_keep=1.0)],
        dataset_fpcs=[4], crop_size=(32, 32), patch_size=(16, 16), tubelet_size=2,
    )
    assert sr.collator_calls_get(mc) == [0]
    sr.collator_calls_set(mc, 17)
    assert sr.collator_calls_get(mc) == [17]


# --------------------------------------------------------------------------- mid-epoch resume
class IdxDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 1000

    def __getitem__(self, i):
        return i


def _loader(stream, world, B, rank, start, steps=None):
    bs = GlobalStreamBatchSampler(stream, B, rank, world, start_samples=start, num_steps=steps)
    return torch.utils.data.DataLoader(IdxDataset(), batch_sampler=bs, num_workers=0)


def test_midepoch_resume_reproduces_the_same_subsequent_batches_across_topology():
    """Kill at step k (any B, any world), relaunch on a DIFFERENT world size seeked to
    samples_seen: the subsequent global batches are exactly the uninterrupted run's."""
    N, B = 1000, 48
    stream = GlobalStream(N, seed=11)

    def gather(world, start, steps):
        loaders = [iter(_loader(stream, world, B, r, start, steps)) for r in range(world)]
        out = []
        for _ in range(steps):
            out.append(np.concatenate([next(l).numpy() for l in loaders]))
        return out

    full = gather(4, 0, 30)  # crosses the 1000-sample epoch boundary at step 21
    k = 13  # "mid-epoch": 13*48 = 624 samples
    resumed = gather(8, k * B, 30 - k)
    for a, b in zip(full[k:], resumed):
        np.testing.assert_array_equal(a, b)
    # unbounded sampler (the trainer's mode) has no len and does not stop
    ub = iter(_loader(stream, 4, B, 0, 0, None))
    for _ in range(100):
        next(ub)
    with pytest.raises(TypeError):
        len(_loader(stream, 4, B, 0, 0, None))


def _train_n(model, opt, stream, cfg, s0, steps, B, world=1):
    """Tiny deterministic 'trainer': one step = one global batch of dataset indices."""
    s = s0
    for _ in range(steps):
        st = state(s, cfg)
        sr.apply_schedule_state(opt, st)
        idx = torch.tensor(stream.indices(s, B), dtype=torch.float32)
        x = (idx[:, None] % 17) / 17.0
        loss = (model(x) - x.sum(1, keepdim=True)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        s += B
    return s


def test_checkpoint_roundtrip_mid_run_gives_identical_trajectory(tmp_path):
    cfg = replace_cfg(CFG, thresholds=(1e9, 2e9, 3e9), warmup_clips=96)  # constant B=48
    B = 48
    stream = GlobalStream(997, seed=2)

    def make():
        torch.manual_seed(0)
        m = torch.nn.Linear(1, 1)
        o = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=0.04)
        return m, o

    m1, o1 = make()
    _train_n(m1, o1, stream, cfg, 0, 20, B)

    m2, o2 = make()
    s = _train_n(m2, o2, stream, cfg, 0, 9, B)
    p = tmp_path / "ck.pth.tar"
    torch.save({"model": m2.state_dict(), "opt": o2.state_dict(), "epoch": 0,
                "sample_state": _blob(s, stream, cfg=cfg, B=B, step=9)}, p)
    m3, o3 = make()
    ck = torch.load(p, weights_only=True)
    m3.load_state_dict(ck["model"])
    o3.load_state_dict(ck["opt"])
    s3 = sr.check_sample_state(ck["sample_state"], cfg=cfg, stream=stream)
    assert s3 == 9 * B
    _train_n(m3, o3, stream, cfg, s3, 11, B)
    for a, b in zip(m1.parameters(), m3.parameters()):
        assert torch.equal(a, b)


# --------------------------------------------------------------------------- load_checkpoint
def _save_ckpt(path, enc, pred, tgt, opt, blob=None, opt_saved=True):
    d = {"encoder": enc.state_dict(), "predictor": pred.state_dict(),
         "target_encoder": tgt.state_dict(), "opt": opt.state_dict() if opt_saved else None,
         "scaler": None, "epoch": 3, "loss": 0.0, "batch_size": 1, "world_size": 1, "lr": 1e-4}
    if blob is not None:
        d["sample_state"] = blob
    torch.save(d, path)


def test_load_checkpoint_strict_roundtrip_and_sample_state(tmp_path):
    enc, pred = tiny_models(0)
    tgt = copy.deepcopy(enc)
    opt = init_opt(False, enc, pred, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04)[0]
    # take a step so Adam moments are non-trivial
    for p in list(enc.parameters()) + list(pred.parameters()):
        p.grad = torch.randn_like(p)
    opt.step()
    stream = GlobalStream(500, seed=0)
    blob = _blob(480, stream)
    p = str(tmp_path / "ck.pth.tar")
    _save_ckpt(p, enc, pred, tgt, opt, blob)

    enc2, pred2 = tiny_models(5)
    tgt2 = copy.deepcopy(enc2)
    opt2 = init_opt(False, enc2, pred2, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04)[0]
    out = {}
    e, pr, t, o, sc, epoch = load_checkpoint(p, enc2, pred2, tgt2, opt2, None,
                                             sample_state_out=out, strict_keys=True)
    assert epoch == 3 and out["samples_seen"] == 480
    for a, b in zip(enc.parameters(), e.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(tgt.parameters(), t.parameters()):
        assert torch.equal(a, b)
    s_old = opt.state_dict()["state"]
    s_new = o.state_dict()["state"]
    assert set(s_old) == set(s_new)
    k = next(iter(s_old))
    assert torch.equal(s_old[k]["exp_avg"], s_new[k]["exp_avg"])


def test_load_checkpoint_strict_rejects_missing_unexpected_and_missing_opt(tmp_path):
    enc, pred = tiny_models(0)
    tgt = copy.deepcopy(enc)
    opt = init_opt(False, enc, pred, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04)[0]
    p = str(tmp_path / "ck.pth.tar")
    d = {"encoder": enc.state_dict(), "predictor": pred.state_dict(), "target_encoder": tgt.state_dict(),
         "opt": opt.state_dict(), "scaler": None, "epoch": 1}
    k = next(iter(d["encoder"]))
    bad = dict(d, encoder={kk: v for kk, v in d["encoder"].items() if kk != k})
    torch.save(bad, p)
    with pytest.raises(AssertionError, match="strict checkpoint load"):
        load_checkpoint(p, enc, pred, tgt, opt, None, strict_keys=True)
    torch.save(dict(d, opt=None), p)
    with pytest.raises(AssertionError, match="no optimizer state"):
        load_checkpoint(p, enc, pred, tgt, opt, None, strict_keys=True)
    # HSDP-style load (opt=None) of an opt-less checkpoint is fine
    load_checkpoint(p, enc, pred, tgt, None, None, strict_keys=True)


def test_load_checkpoint_default_path_still_loads_old_checkpoints(tmp_path):
    """No sample_state, default (lenient) path: the pre-v3 contract."""
    enc, pred = tiny_models(0)
    tgt = copy.deepcopy(enc)
    opt = init_opt(False, enc, pred, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04)[0]
    p = str(tmp_path / "old.pth.tar")
    _save_ckpt(p, enc, pred, tgt, opt, blob=None)
    enc2, pred2 = tiny_models(9)
    tgt2 = copy.deepcopy(enc2)
    opt2 = init_opt(False, enc2, pred2, 10, 1e-4, 1.75e-4, 2, 5, wd=0.04, final_wd=0.04)[0]
    out = {}
    res = load_checkpoint(p, enc2, pred2, tgt2, opt2, None, sample_state_out=out)
    assert res[-1] == 3 and out == {}
    for a, b in zip(enc.parameters(), res[0].parameters()):
        assert torch.equal(a, b)


# --------------------------------------------------------------------------- health
def test_is_health_step_is_pure_and_gated():
    hc = hlth.HealthConfig(enabled=True, every_steps=1000)
    assert not hlth.is_health_step(0, hc) and not hlth.is_health_step(999, hc)
    assert hlth.is_health_step(1000, hc) and hlth.is_health_step(5000, hc)
    assert not hlth.is_health_step(1000, hlth.HealthConfig(enabled=False))


def test_health_config_alias_and_unknown_key():
    hc = hlth.HealthConfig.from_cfg({"enabled": True, "k700_batch": "/x.csv"})
    assert hc.heldout_csv == "/x.csv"
    with pytest.raises(ValueError):
        hlth.HealthConfig.from_cfg({"enabled": True, "bogus": 1})
    assert hlth.HealthConfig.from_cfg(None).enabled is False


def test_feature_metrics_on_synthetic_features():
    rng = np.random.default_rng(0)
    iso = hlth.feature_metrics(rng.standard_normal((512, 32)))
    assert iso["rankme"] > 28 and iso["featvar"] == pytest.approx(1.0, rel=0.2)
    assert iso["spec_top1"] < 0.1 and iso["spec_pr"] > 25
    # rank-1 collapse
    col = np.outer(rng.standard_normal(512), np.ones(32))
    c = hlth.feature_metrics(col + 1e-9 * rng.standard_normal((512, 32)))
    assert c["rankme"] < 1.5 and c["spec_top1"] > 0.99 and c["spec_pr"] < 1.1
    # dimensional collapse: 4 of 32 dims carry the variance
    dc = rng.standard_normal((512, 32)) * np.r_[np.ones(4), 1e-3 * np.ones(28)]
    d = hlth.feature_metrics(dc)
    assert 3.5 < d["spec_pr"] < 4.5 and d["featvar_min"] < 1e-4
    # non-finite / degenerate inputs -> NaN, never an exception
    bad = hlth.feature_metrics(np.full((8, 4), np.nan))
    assert all(math.isnan(v) for v in bad.values())
    assert all(math.isnan(v) for v in hlth.feature_metrics(np.zeros((1, 4))).values())


def test_gns_estimator_recovers_known_noise_scale():
    """Gradient = G + noise with per-sample covariance trace S: E|g_b|^2 = |G|^2 + S/b."""
    G2, S, bs, bb = 4.0, 600.0, 8, 96
    small, big = G2 + S / bs, G2 + S / bb
    g = hlth.gns_estimate(small, big, bs, bb)
    assert g["g2"] == pytest.approx(G2) and g["s"] == pytest.approx(S)
    assert g["bnoise"] == pytest.approx(S / G2)
    # invalid inputs
    assert math.isnan(hlth.gns_estimate(1.0, 1.0, 8, 8)["g2"])
    assert math.isnan(hlth.gns_estimate(float("nan"), 1.0, 4, 8)["s"])
    # negative |G|^2 estimate -> bnoise NaN (raw g2/s are still logged for averaging)
    assert hlth.gns_estimate(10.0, 1.0, 4, 16)["g2"] < 0
    assert math.isnan(hlth.gns_estimate(10.0, 1.0, 4, 16)["bnoise"])


def test_gns_hook_wraps_allreduce_and_records_local_norm(tmp_path):
    """Single-process gloo DDP: the comm hook must record the PRE-reduce local |g|^2 only
    while armed, and training must proceed (world 1: reduced == local)."""
    import os

    import torch.distributed as dist

    if not dist.is_available():
        pytest.skip("no torch.distributed")
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(29511 + os.getpid() % 200))
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        m = torch.nn.Linear(4, 3)
        ddp = torch.nn.parallel.DistributedDataParallel(m)
        acc = hlth.GnsAccumulator()
        hlth.register_gns_hook(ddp, acc, bf16=False)
        x = torch.randn(5, 4)
        # disarmed: nothing recorded
        ddp(x).sum().backward()
        assert acc.sq is None
        ddp.zero_grad()
        acc.arm(torch.device("cpu"))
        ddp(x).sum().backward()
        small = acc.disarm()
        big = hlth.reduced_grad_sq(m.parameters())
        assert float(small) == pytest.approx(float(big), rel=1e-5)
        assert float(small) > 0
    finally:
        dist.destroy_process_group()


def test_heldout_sharding_pads_and_assembles():
    n, world = 10, 4
    ids = [hlth.shard_ids(n, r, world) for r in range(world)]
    assert all(len(i) == 3 for i in ids)  # equal per-rank counts
    flat = [i for r in ids for i in r]
    assert flat[:n] == list(range(n)) and flat[n:] == [0, 1]  # wrapped padding
    g = torch.arange(world * 3)[:, None].float()
    assert hlth.assemble(g, n).shape[0] == n


def test_build_heldout_without_source_returns_none():
    hc = hlth.HealthConfig(enabled=True)
    assert hlth.build_heldout(hc, rank=0, world_size=1, fps=4, fpc=4, crop_size=32, mask_collator=None) == (None, 0)
    hc2 = hlth.HealthConfig(enabled=True, heldout_csv="/nonexistent.csv")
    s, n = hlth.build_heldout(hc2, rank=0, world_size=1, fps=4, fpc=4, crop_size=32, mask_collator=None)
    assert (s, n) == (None, 0)  # failure is swallowed: diagnostics never stop a run


def test_mean_over_ranks_and_gather_rows_single_rank():
    assert hlth.mean_over_ranks([1.0, float("nan")], torch.device("cpu"), 1)[0] == 1.0
    x = torch.randn(3, 2)
    assert torch.equal(hlth.gather_rows(x, 1), x)
