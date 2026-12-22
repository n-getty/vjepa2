"""HSDP optimizer-shard resume: layout identity, rank-agreed verdict, consent (WP6).

CPU only. FSDP refuses CPU, so the FSDP shard is replaced by a faithful stand-in:
each rank owns an unwrapped replica of a tiny model (identical init, identical
data, so replicas stay identical as under HSDP) and its optimizer holds only the
parameters of its "shard" (param index % local_world_size == shard). That gives
per-shard optimizer state that differs between shard indices and is identical
across replicas, which is the property save_optim_replica0 relies on. The real
FSDP path is gated on XPU by scripts/gate_hsdp_resume_xpu.py.

Contract under test (app/vjepa_2_1/hsdp.py):
  * A shard file must match the live run's ordered parameter layout (FQNs, order,
    shapes, local numel, optimizer groups, wrap and sharding policy, local world
    size) and the model checkpoint's generation id, not only its epoch.
  * Any failure on any rank gives ONE world-agreed verdict.
  * The default for a failed or legacy restore is to REFUSE (raise on every rank).
    Cold Adam needs allow_cold (VJEPA_ALLOW_COLD_OPTIM=1); legacy v1 shards need
    allow_legacy (VJEPA_ALLOW_LEGACY_OPTIM=1).
  * Save then restart gives bit-identical moments and the same next update as an
    uninterrupted run, in both read modes (independent, replica0).
"""

import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_2_1 import hsdp as H

LAYOUT = {"sharding_strategy": "_HYBRID_SHARD_ZERO2", "wrap": "toplevel"}


class Tiny(torch.nn.Module):
    """Explicit params so shapes can change while numel stays fixed."""

    def __init__(self, w_shape=(3, 4), names=("w", "b", "u", "v")):
        super().__init__()
        torch.manual_seed(0)
        self.names = names
        setattr(self, names[0], torch.nn.Parameter(torch.randn(*w_shape)))
        setattr(self, names[1], torch.nn.Parameter(torch.randn(4)))
        setattr(self, names[2], torch.nn.Parameter(torch.randn(4, 4)))
        setattr(self, names[3], torch.nn.Parameter(torch.randn(4)))

    def forward(self, x):
        w, b, u, v = (getattr(self, n) for n in self.names)
        h = torch.tanh(x @ w.reshape(-1)[:12].reshape(4, 3))
        h = torch.cat([h, h[:, :1]], dim=1) + b
        return torch.tanh(h @ u) + v


def _owned(model, shard, lws, reverse=False):
    ps = [p for i, (_, p) in enumerate(model.named_parameters()) if i % lws == shard]
    return ps[::-1] if reverse else ps


def _make_opt(model, shard, lws, *, reverse=False, split_groups=False):
    ps = _owned(model, shard, lws, reverse=reverse)
    if split_groups and len(ps) > 1:
        groups = [{"params": ps[:1]}, {"params": ps[1:], "weight_decay": 0.0, "WD_exclude": True}]
    else:
        groups = [{"params": ps}]
    return torch.optim.AdamW(groups, lr=1e-2, betas=(0.9, 0.999), weight_decay=0.04)


def _x(k):
    g = torch.Generator().manual_seed(100 + k)
    return torch.randn(5, 4, generator=g)


def _step(model, opt, k):
    opt.zero_grad(set_to_none=True)
    model(_x(k)).pow(2).mean().backward()
    opt.step()


def _identity(model, opt, lws, shard, layout=LAYOUT, global_shapes=None, shard_offsets=None):
    return H.optim_layout_identity(
        opt,
        {"encoder": model},
        layout=dict(layout, local_world_size=lws),
        shard=shard,
        global_shapes=global_shapes,
        shard_offsets=shard_offsets,
    )


def _moments(opt):
    out = []
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state.get(p, {})
            out.append({k: v.clone() for k, v in st.items()})
    return out


def _same_moments(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if set(x) != set(y) or not all(torch.equal(x[k], y[k]) for k in x):
            return False
    return True


# --------------------------------------------------------------------- single process


def _trained(tmp_path, epoch=5, lws=1):
    model = Tiny()
    opt = _make_opt(model, 0, lws)
    for k in range(3):
        _step(model, opt, k)
    gen = H.new_optim_generation(epoch, torch.device("cpu"))
    prefix = str(tmp_path / "latest.pth.tar")
    H.save_optim_replica0(opt, prefix, lws, epoch, identity=_identity(model, opt, lws, 0), generation=gen)
    return model, opt, prefix, gen


def _load(model, opt, prefix, gen, epoch=5, lws=1, layout=LAYOUT, global_shapes=None, shard_offsets=None, **kw):
    return H.load_optim_replica0(
        opt,
        prefix,
        lws,
        epoch,
        torch.device("cpu"),
        identity=_identity(
            model, opt, lws, 0, layout=layout, global_shapes=global_shapes, shard_offsets=shard_offsets
        ),
        generation=gen,
        **kw,
    )


def test_matching_layout_restores_exact_moments(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    opt2 = _make_opt(model, 0, 1)
    res = _load(model, opt2, prefix, gen)
    assert res.status == "warm" and bool(res)
    assert _same_moments(_moments(opt), _moments(opt2))


def test_generation_is_bound_into_file_name_and_epoch(tmp_path):
    _, _, prefix, gen = _trained(tmp_path)
    assert gen.startswith("e0005-")
    assert os.path.exists(f"{prefix}.optshard-{gen}_0.pt")


@pytest.mark.parametrize(
    "change",
    ["param_order", "optimizer_groups", "shapes", "param_names", "global_shapes", "shard_offsets"],
)
def test_changed_layout_with_matching_epoch_and_shard_count_is_refused(tmp_path, change):
    model, opt, prefix, gen = _trained(tmp_path)
    m2, layout, gshapes, offsets = model, LAYOUT, None, None
    if change == "shapes":
        m2 = Tiny(w_shape=(2, 6))  # same numel, different shape
    elif change == "param_names":
        m2 = Tiny(names=("w", "b", "u", "z"))
    elif change == "global_shapes":  # FSDP view is 1-D: only the pre-wrap shape can tell
        gshapes = {"encoder.w": (6, 2)}
    elif change == "shard_offsets":  # same local numel, different slice of the global param
        offsets = {"encoder.w": (6, 11)}
    opt2 = _make_opt(
        m2, 0, 1, reverse=(change == "param_order"), split_groups=(change == "optimizer_groups")
    )
    before = _moments(opt2)
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _load(m2, opt2, prefix, gen, layout=layout, global_shapes=gshapes, shard_offsets=offsets)
    assert _same_moments(before, _moments(opt2))  # nothing applied positionally


@pytest.mark.parametrize(
    "layout", [dict(LAYOUT, wrap="perlayer"), dict(LAYOUT, sharding_strategy="HYBRID_SHARD")], ids=["wrap", "shard"]
)
def test_policy_label_change_with_identical_local_layout_is_not_a_refusal(tmp_path, layout):
    """full_shard vs zero2 (or a wrap label) with the same per-param local slices maps moments 1:1."""
    model, opt, prefix, gen = _trained(tmp_path)
    opt2 = _make_opt(model, 0, 1)
    res = _load(model, opt2, prefix, gen, layout=layout)
    assert res.status == "warm"
    assert _same_moments(_moments(opt), _moments(opt2))


def test_changed_layout_with_cold_consent_starts_cold_and_says_so(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    opt2 = _make_opt(model, 0, 1, reverse=True)
    events = []

    class Ext:
        def event(self, name, **kw):
            events.append((name, kw))

    res = _load(model, opt2, prefix, gen, allow_cold=True, ext=Ext())
    assert res.status == "cold" and not bool(res)
    assert "identity" in res.reasons
    assert opt2.state == {} or all(len(s) == 0 for s in opt2.state.values())
    assert events and events[-1][0] == "optim_resume"
    assert events[-1][1]["status"] == "cold" and events[-1][1]["exact"] is False


def test_model_generation_without_shards_is_refused(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    other = H.new_optim_generation(5, torch.device("cpu"))  # model published a gen whose shards never landed
    with pytest.raises(H.OptimResumeRefused, match="missing"):
        _load(model, _make_opt(model, 0, 1), prefix, other)


def test_file_whose_inner_generation_differs_is_refused(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    other = H.new_optim_generation(5, torch.device("cpu"))
    os.link(f"{prefix}.optshard-{gen}_0.pt", f"{prefix}.optshard-{other}_0.pt")
    with pytest.raises(H.OptimResumeRefused, match="generation"):
        _load(model, _make_opt(model, 0, 1), prefix, other)


def test_epoch_mismatch_is_refused(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    with pytest.raises(H.OptimResumeRefused, match="epoch"):
        _load(model, _make_opt(model, 0, 1), prefix, gen, epoch=6)


def test_torn_shard_is_refused_not_silently_cold(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    p = f"{prefix}.optshard-{gen}_0.pt"
    with open(p, "r+b") as f:
        f.truncate(os.path.getsize(p) // 2)
    with pytest.raises(H.OptimResumeRefused, match="unreadable"):
        _load(model, _make_opt(model, 0, 1), prefix, gen)


def _write_legacy(opt, prefix, lws, shard, epoch):
    torch.save(
        {"format": "hsdp-optshard-replica0-v1", "local_world_size": lws, "shard": shard, "epoch": epoch,
         "state": opt.state_dict()},
        f"{prefix}.optshard_{shard}.pt",
    )


def test_legacy_shards_refused_by_default(tmp_path):
    model = Tiny()
    opt = _make_opt(model, 0, 1)
    _step(model, opt, 0)
    prefix = str(tmp_path / "latest.pth.tar")
    _write_legacy(opt, prefix, 1, 0, 5)
    with pytest.raises(H.OptimResumeRefused, match="legacy"):
        _load(model, _make_opt(model, 0, 1), prefix, None)


def test_legacy_shards_with_consent_load_and_are_labelled(tmp_path):
    model = Tiny()
    opt = _make_opt(model, 0, 1)
    _step(model, opt, 0)
    prefix = str(tmp_path / "latest.pth.tar")
    _write_legacy(opt, prefix, 1, 0, 5)
    opt2 = _make_opt(model, 0, 1)
    res = _load(model, opt2, prefix, None, allow_legacy=True)
    assert res.status == "warm_legacy" and bool(res)
    assert _same_moments(_moments(opt), _moments(opt2))


def test_legacy_shards_with_wrong_structure_are_refused_even_with_legacy_consent(tmp_path):
    model = Tiny()
    opt = _make_opt(model, 0, 1)
    _step(model, opt, 0)
    prefix = str(tmp_path / "latest.pth.tar")
    _write_legacy(opt, prefix, 1, 0, 5)
    m2 = Tiny(w_shape=(13,))  # different numel in slot 0: positional load would misapply
    with pytest.raises(H.OptimResumeRefused, match="legacy_invalid"):
        _load(m2, _make_opt(m2, 0, 1), prefix, None, allow_legacy=True)


def test_env_cold_consent_bound_to_resume_epoch(tmp_path, monkeypatch):
    model, opt, prefix, gen = _trained(tmp_path)
    monkeypatch.setenv("VJEPA_ALLOW_COLD_OPTIM", "epoch:5")
    res = _load(model, _make_opt(model, 0, 1, reverse=True), prefix, gen)
    assert res.status == "cold"


@pytest.mark.parametrize("val", ["1", "true", "epoch:4", "epoch:", "5"])
def test_env_cold_consent_not_matching_resume_epoch_is_refused(tmp_path, monkeypatch, val):
    model, opt, prefix, gen = _trained(tmp_path)
    monkeypatch.setenv("VJEPA_ALLOW_COLD_OPTIM", val)
    with pytest.raises(H.OptimResumeRefused) as e:
        _load(model, _make_opt(model, 0, 1, reverse=True), prefix, gen)
    msg = str(e.value)
    assert "VJEPA_ALLOW_COLD_OPTIM=epoch:5" in msg and "fresh qsub" in msg and "not forwarded" in msg


def test_env_legacy_consent_bound_to_resume_epoch(tmp_path, monkeypatch):
    model = Tiny()
    opt = _make_opt(model, 0, 1)
    _step(model, opt, 0)
    prefix = str(tmp_path / "latest.pth.tar")
    _write_legacy(opt, prefix, 1, 0, 5)
    monkeypatch.setenv("VJEPA_ALLOW_LEGACY_OPTIM", "1")
    with pytest.raises(H.OptimResumeRefused, match="VJEPA_ALLOW_LEGACY_OPTIM=epoch:5"):
        _load(model, _make_opt(model, 0, 1), prefix, None)
    monkeypatch.setenv("VJEPA_ALLOW_LEGACY_OPTIM", "epoch:5")
    assert _load(model, _make_opt(model, 0, 1), prefix, None).status == "warm_legacy"


def _ckpt(path, **extra):
    enc, pred = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    torch.save({"encoder": enc.state_dict(), "predictor": pred.state_dict(), "target_encoder": enc.state_dict(),
                "epoch": 3, "opt": None, "scaler": None, **extra}, path)
    return enc, pred


def test_load_checkpoint_returns_generation_from_the_same_load(tmp_path, monkeypatch):
    from app.vjepa_2_1 import utils as U

    p = tmp_path / "latest.pth.tar"
    enc, pred = _ckpt(p, optim_generation="e0003-abc")
    calls = []
    real = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    out = U.load_checkpoint(str(p), enc, pred, None, opt=None, scaler=None, return_meta=True)
    assert out[5] == 3 and out[6] == {"optim_generation": "e0003-abc"}
    assert len(calls) == 1  # one open of the model file, no second read for the generation
    assert len(U.load_checkpoint(str(p), enc, pred, None, opt=None, scaler=None)) == 6  # legacy callers


def test_load_checkpoint_generation_absent_is_none_malformed_raises(tmp_path):
    from app.vjepa_2_1 import utils as U

    p = tmp_path / "a.pth.tar"
    enc, pred = _ckpt(p)
    assert U.load_checkpoint(str(p), enc, pred, None, None, None, return_meta=True)[6] == {"optim_generation": None}
    enc, pred = _ckpt(p, optim_generation=7)
    with pytest.raises(ValueError, match="optim_generation"):
        U.load_checkpoint(str(p), enc, pred, None, None, None, return_meta=True)


def test_read_checkpoint_generation_helper_is_gone():
    assert not hasattr(H, "read_checkpoint_generation")  # it reopened a 15 GB file on every rank


def test_malformed_blob_maps_to_unreadable_not_an_exception(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    p = f"{prefix}.optshard-{gen}_0.pt"
    blob = torch.load(p, weights_only=False)
    blob["state"]["state"] = {0: "not-a-dict"}
    torch.save(blob, p)
    with pytest.raises(H.OptimResumeRefused, match="unreadable"):
        _load(model, _make_opt(model, 0, 1), prefix, gen)
    torch.save({"format": H.OPTSHARD_FORMAT_V2, "generation": gen, "epoch": 5, "identity": [1], "state": 3}, p)
    with pytest.raises(H.OptimResumeRefused, match="unreadable|identity"):
        _load(model, _make_opt(model, 0, 1), prefix, gen)


# --- item 3: bootstrap from another run's checkpoint


def test_foreign_checkpoint_without_any_shards_is_a_fresh_optimizer(tmp_path):
    model = Tiny()
    prefix = str(tmp_path / "other_run_e40.pth.tar")
    events = []

    class Ext:
        def event(self, name, **kw):
            events.append((name, kw))

    for gen in (None, "e0040-deadbeef"):
        res = _load(model, _make_opt(model, 0, 1), prefix, gen, epoch=40, foreign_bootstrap=True, ext=Ext())
        assert res.status == "fresh" and not bool(res)
        assert events[-1][1]["status"] == "fresh_from_foreign_checkpoint" and events[-1][1]["exact"] is False


def test_foreign_checkpoint_with_valid_shards_is_an_exact_resume(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    assert _load(model, _make_opt(model, 0, 1), prefix, gen, foreign_bootstrap=True).status == "warm"


def test_foreign_checkpoint_with_broken_shards_still_refuses(tmp_path):
    model, opt, prefix, gen = _trained(tmp_path)
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _load(model, _make_opt(model, 0, 1, reverse=True), prefix, gen, foreign_bootstrap=True)


def test_foreign_bootstrap_only_when_this_run_has_no_latest(tmp_path):
    latest = tmp_path / "latest.pth.tar"
    other = str(tmp_path / "other" / "e40.pth.tar")
    cpu = torch.device("cpu")
    assert H.is_foreign_bootstrap(other, str(latest), cpu) is True
    latest.write_bytes(b"x")
    assert H.is_foreign_bootstrap(other, str(latest), cpu) is False
    assert H.is_foreign_bootstrap(str(latest), str(latest), cpu) is False


# --- item 4: save -> agree -> publish -> prune


class _SaveRecorder:
    def __init__(self, shard_fail=False, publish_fail=False):
        self.shard_fail, self.publish_fail, self.log = shard_fail, publish_fail, []

    def save_shards(self, gen):
        self.log.append(("shards", gen))
        if self.shard_fail:
            raise OSError("disk full")

    def publish(self, gen):
        self.log.append(("publish", gen))
        if self.publish_fail:
            raise OSError("disk full")

    def prune(self, keep):
        self.log.append(("prune", tuple(keep)))


def _seq(rec, prev="e0004-prev"):
    return H.hsdp_save_sequence(
        epoch=5, device=torch.device("cpu"), local_world_size=1, prev_generation=prev,
        save_shards=rec.save_shards, publish_model=rec.publish, prune=rec.prune,
    )


def test_save_sequence_all_ok_publishes_and_prunes_to_new():
    rec = _SaveRecorder()
    gen, published = _seq(rec)
    assert published and gen.startswith("e0005-")
    assert [k for k, _ in rec.log] == ["shards", "publish", "prune"]
    assert rec.log[1] == ("publish", gen) and rec.log[2] == ("prune", (gen,))


def test_save_sequence_shard_failure_does_not_publish_and_keeps_previous():
    rec = _SaveRecorder(shard_fail=True)
    gen, published = _seq(rec)
    assert not published and gen == "e0004-prev"
    assert [k for k, _ in rec.log] == ["shards", "prune"]  # no publish
    assert rec.log[-1] == ("prune", ("e0004-prev",))  # partial new set removed, previous kept


def test_save_sequence_publish_failure_keeps_both():
    rec = _SaveRecorder(publish_fail=True)
    gen, published = _seq(rec)
    assert not published and gen == "e0004-prev"
    new = rec.log[0][1]
    assert rec.log[-1] == ("prune", (new, "e0004-prev"))


def test_prune_keeps_only_requested_generations_of_own_shard(tmp_path):
    prefix = str(tmp_path / "latest.pth.tar")
    for g in ("e0001-a", "e0002-b", "e0003-c"):
        for s in (0, 1):
            open(f"{prefix}.optshard-{g}_{s}.pt", "w").close()
    open(f"{prefix}.optshard_0.pt", "w").close()  # legacy file: never touched
    H.prune_optim_generations(prefix, 0, keep=("e0003-c",))
    left = sorted(os.listdir(tmp_path))
    assert "latest.pth.tar.optshard-e0003-c_0.pt" in left
    assert "latest.pth.tar.optshard-e0001-a_0.pt" not in left
    assert "latest.pth.tar.optshard-e0002-b_0.pt" not in left
    assert "latest.pth.tar.optshard-e0001-a_1.pt" in left  # other shard: not ours
    assert "latest.pth.tar.optshard_0.pt" in left


# --------------------------------------------------------------------- multi process (gloo)

WORLD, LWS = 4, 2  # 2 replicas x 2 shards, row-major like build_hsdp_mesh


def _entry(rank, world, store_path, out_dir, fn_name, kwargs):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, world)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    try:
        res = {"ok": True, **globals()[fn_name](rank, world, **kwargs)}
    except Exception as e:
        res = {"ok": False, "exc_type": type(e).__name__, "msg": str(e), "tb": traceback.format_exc()}
    torch.save(res, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def _run(tmp_path, fn_name, **kwargs):
    out_dir = tmp_path / fn_name
    out_dir.mkdir()
    mp.spawn(
        _entry,
        args=(WORLD, str(tmp_path / f"{fn_name}.store"), str(out_dir), fn_name, kwargs),
        nprocs=WORLD,
        join=True,
    )
    return [torch.load(out_dir / f"r{r}.pt", weights_only=False) for r in range(WORLD)]


def _replicate_groups(rank):
    """Same construction order on every rank; returns this rank's replica group + its src."""
    groups = [dist.new_group([s + n * LWS for n in range(WORLD // LWS)]) for s in range(LWS)]
    return groups[rank % LWS], rank % LWS


def _mp_save_then_load(rank, world, prefix, fault=None, read_mode="independent", allow_cold=False):
    shard = rank % LWS
    cpu = torch.device("cpu")
    group, src = _replicate_groups(rank)
    model = Tiny()
    opt = _make_opt(model, shard, LWS)
    for k in range(3):
        _step(model, opt, k)
    gen = H.new_optim_generation(3, cpu)
    H.save_optim_replica0(opt, prefix, LWS, 3, identity=_identity(model, opt, LWS, shard), generation=gen)
    ok = H.agree_all_ranks(True, cpu)  # writers done before anyone reads (the save path agrees too)
    saved = _moments(opt)
    snap = [p.detach().clone() for p in model.parameters()]
    for k in range(3, 5):
        _step(model, opt, k)
    ref_params = [p.detach().clone() for p in model.parameters()]
    ref_moments = _moments(opt)

    if fault == "torn_shard1" and rank == 0:
        p = f"{prefix}.optshard-{gen}_1.pt"
        with open(p, "r+b") as f:
            f.truncate(os.path.getsize(p) // 2)
    H.agree_all_ranks(True, cpu)

    loads = [0]
    real_load = torch.load

    def counting_load(f, *a, **kw):
        if ".optshard" in str(f):
            loads[0] += 1
        return real_load(f, *a, **kw)

    torch.load = counting_load
    m2 = Tiny()
    with torch.no_grad():
        for p, s in zip(m2.parameters(), snap):
            p.copy_(s)
    opt2 = _make_opt(m2, shard, LWS, reverse=(fault == "layout_rank2" and rank == 2))
    status, refused = None, None
    try:
        res = H.load_optim_replica0(
            opt2,
            prefix,
            LWS,
            3,
            cpu,
            identity=_identity(m2, opt2, LWS, shard),
            generation=gen,
            allow_cold=allow_cold,
            read_mode=read_mode,
            replicate_group=group,
            replicate_src=src,
        )
        status = res.status
    except H.OptimResumeRefused as e:
        refused = str(e)
    finally:
        torch.load = real_load
    out = {"status": status, "refused": refused, "loads": loads[0], "agree": ok}
    if status == "warm":
        out["moments_equal_saved"] = _same_moments(saved, _moments(opt2))
        for k in range(3, 5):
            _step(m2, opt2, k)
        out["params_equal"] = all(torch.equal(a, b) for a, b in zip(ref_params, m2.parameters()))
        out["moments_equal_continuous"] = _same_moments(ref_moments, _moments(opt2))
        out["state_dict"] = opt2.state_dict()
    return out


def _check_ok(res):
    for r in res:
        assert r["ok"], r.get("tb")


@pytest.mark.parametrize("read_mode", ["independent", "replica0"])
def test_continuous_vs_save_restart_identical(tmp_path, read_mode):
    res = _run(tmp_path, "_mp_save_then_load", prefix=str(tmp_path / "latest.pth.tar"), read_mode=read_mode)
    _check_ok(res)
    for r in res:
        assert r["status"] == "warm"
        assert r["moments_equal_saved"] and r["params_equal"] and r["moments_equal_continuous"]


def test_replica0_read_mode_reads_each_shard_once_and_matches_independent(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    ind = _run(tmp_path / "a", "_mp_save_then_load", prefix=str(tmp_path / "a" / "latest.pth.tar"))
    one = _run(
        tmp_path / "b", "_mp_save_then_load", prefix=str(tmp_path / "b" / "latest.pth.tar"), read_mode="replica0"
    )
    _check_ok(ind)
    _check_ok(one)
    assert [r["loads"] for r in ind] == [1, 1, 1, 1]
    assert [r["loads"] for r in one] == [1, 1, 0, 0]  # only replica 0 (ranks < lws) touches the files
    for a, b in zip(ind, one):
        sa, sb = a["state_dict"], b["state_dict"]
        assert sa["param_groups"] == sb["param_groups"]
        assert sa["state"].keys() == sb["state"].keys()
        for i in sa["state"]:
            for k in sa["state"][i]:
                assert torch.equal(sa["state"][i][k], sb["state"][i][k]), (i, k)


@pytest.mark.parametrize("read_mode", ["independent", "replica0"])
def test_torn_shard_on_one_index_refused_on_all_ranks(tmp_path, read_mode):
    res = _run(
        tmp_path, "_mp_save_then_load", prefix=str(tmp_path / "latest.pth.tar"), fault="torn_shard1",
        read_mode=read_mode,
    )
    _check_ok(res)
    assert all(r["refused"] is not None and r["status"] is None for r in res), [r["refused"] for r in res]
    assert all("unreadable" in r["refused"] for r in res)  # the agreed reason, not just this rank's


@pytest.mark.parametrize("read_mode", ["independent", "replica0"])
def test_layout_change_on_one_rank_refused_on_all_ranks(tmp_path, read_mode):
    res = _run(
        tmp_path, "_mp_save_then_load", prefix=str(tmp_path / "latest.pth.tar"), fault="layout_rank2",
        read_mode=read_mode,
    )
    _check_ok(res)
    assert all(r["refused"] is not None and "identity" in r["refused"] for r in res)


def test_one_rank_failure_with_consent_is_cold_on_all_ranks(tmp_path):
    res = _run(
        tmp_path, "_mp_save_then_load", prefix=str(tmp_path / "latest.pth.tar"), fault="torn_shard1",
        allow_cold=True,
    )
    _check_ok(res)
    assert [r["status"] for r in res] == ["cold"] * WORLD


def _mp_review_faults(rank, world, prefix, fault):
    """Review items 3, 4 and 6 under a real 4-rank world: every rank must reach the same outcome."""
    shard = rank % LWS
    cpu = torch.device("cpu")
    model = Tiny()
    opt = _make_opt(model, shard, LWS)
    _step(model, opt, 0)
    ident = _identity(model, opt, LWS, shard)
    published = []

    def save_shards(gen):
        if fault == "shard_save_fails_rank1" and rank == 1:
            raise OSError("injected")
        H.save_optim_replica0(opt, prefix, LWS, 3, identity=ident, generation=gen)

    gen, ok = H.hsdp_save_sequence(
        epoch=3, device=cpu, local_world_size=LWS, prev_generation="e0002-prev",
        save_shards=save_shards, publish_model=lambda g: published.append(g),
        prune=lambda keep: H.prune_optim_generations(prefix, shard, keep) if rank < LWS else None,
    )
    out = {"gen": gen, "published_new": ok, "published": published}
    if fault == "shard_save_fails_rank1":
        out["files"] = sorted(os.listdir(os.path.dirname(prefix)))
        return out
    if fault == "malformed_shard1" and rank == 0:
        p = f"{prefix}.optshard-{gen}_1.pt"
        blob = torch.load(p, weights_only=False)
        blob["state"]["param_groups"] = [None]
        torch.save(blob, p)
    if fault == "foreign_partial" and rank == 0:
        os.remove(f"{prefix}.optshard-{gen}_1.pt")
    H.agree_all_ranks(True, cpu)
    try:
        res = H.load_optim_replica0(
            _make_opt(model, shard, LWS), prefix, LWS, 3, cpu, identity=ident, generation=gen,
            foreign_bootstrap=(fault == "foreign_partial"),
        )
        out["status"] = res.status
    except H.OptimResumeRefused as e:
        out["refused"] = str(e)
    return out


def test_shard_save_failure_on_one_rank_publishes_nothing_anywhere(tmp_path):
    res = _run(tmp_path, "_mp_review_faults", prefix=str(tmp_path / "latest.pth.tar"), fault="shard_save_fails_rank1")
    _check_ok(res)
    assert all(r["published"] == [] and r["published_new"] is False and r["gen"] == "e0002-prev" for r in res)
    assert not any(".optshard-e0003-" in f for f in res[0]["files"])  # partial new set pruned


@pytest.mark.parametrize("fault", ["malformed_shard1", "foreign_partial"])
def test_malformed_or_partial_shards_refused_on_all_ranks(tmp_path, fault):
    res = _run(tmp_path, "_mp_review_faults", prefix=str(tmp_path / "latest.pth.tar"), fault=fault)
    _check_ok(res)
    assert all("refused" in r for r in res), res
    want = "unreadable" if fault == "malformed_shard1" else "missing"
    assert all(want in r["refused"] for r in res)


# --------------------------------------------------------------------- collective schedule (XPU gate 9237170)
# The gate segfaulted (xccl) in the replicate-group digest all_reduce on the first replica0 load
# after a READER failed, following R1's per-tensor fan-out. Two properties are pinned here on
# gloo with 2 "nodes" x 4 tiles and the gate's exact leg order:
#   1. every member of every group issues the identical collective sequence (op, shape, dtype),
#      including when a reader fails, the legacy path, cold consent and refusal;
#   2. the replica0 payload is a FIXED, small number of group collectives that reuse one staging
#      buffer (header + hyperparameters + ceil(total/chunk) chunks), not one per tensor.

WORLD8, LWS4 = 8, 4


def _entry8(rank, world, store_path, out_dir, fn_name, kwargs):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, world)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    log = []
    real = {n: getattr(dist, n) for n in ("all_reduce", "broadcast")}

    def wrap(name):
        def f(tensor, *a, group=None, **kw):
            ranks = tuple(dist.get_process_group_ranks(group)) if group is not None else "world"
            log.append((name, ranks, tuple(tensor.shape), str(tensor.dtype)))
            return real[name](tensor, *a, group=group, **kw)

        return f

    for n in real:
        setattr(dist, n, wrap(n))
    try:
        res = {"ok": True, **globals()[fn_name](rank, world, **kwargs)}
    except Exception as e:
        res = {"ok": False, "exc_type": type(e).__name__, "msg": str(e), "tb": traceback.format_exc()}
    for n, f in real.items():
        setattr(dist, n, f)
    res["log"] = log
    torch.save(res, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def _run8(tmp_path, fn_name, **kwargs):
    out_dir = tmp_path / fn_name
    out_dir.mkdir()
    mp.spawn(
        _entry8, args=(WORLD8, str(tmp_path / f"{fn_name}.store"), str(out_dir), fn_name, kwargs),
        nprocs=WORLD8, join=True,
    )
    return [torch.load(out_dir / f"r{r}.pt", weights_only=False) for r in range(WORLD8)]


def _mp_gate_sequence(rank, world, prefix, chunk_elems):
    shard = rank % LWS4
    cpu = torch.device("cpu")
    groups = [dist.new_group([s + n * LWS4 for n in range(world // LWS4)]) for s in range(LWS4)]
    group = groups[shard]
    model = Tiny()
    opt = _make_opt(model, shard % 2, 2)  # 4 shard indices, 2 distinct layouts: shard state differs
    for k in range(2):
        _step(model, opt, k)
    ident = _identity(model, opt, LWS4, shard)
    gen = H.new_optim_generation(3, cpu)
    H.save_optim_replica0(opt, prefix, LWS4, 3, identity=ident, generation=gen)
    H.agree_all_ranks(True, cpu)
    out = {"legs": []}

    def leg(name, mode, **kw):
        o = _make_opt(model, shard % 2, 2)
        try:
            r = H.load_optim_replica0(
                o, prefix, LWS4, 3, cpu, identity=ident, generation=gen, read_mode=mode,
                replicate_group=group, fanout_chunk_elems=chunk_elems, **kw,
            )
            st = r.status
            if st == "warm":
                out["warm_" + mode] = _same_moments(_moments(opt), _moments(o))
        except H.OptimResumeRefused:
            st = "refused"
        out["legs"].append((name, mode, st))

    leg("R1", "independent")
    leg("R1", "replica0")
    if rank == 0:  # R2: truncate shard 3 (its reader is rank 3)
        p = f"{prefix}.optshard-{gen}_3.pt"
        with open(p, "r+b") as f:
            f.truncate(os.path.getsize(p) // 2)
    H.agree_all_ranks(True, cpu)
    for mode in ("independent", "replica0"):
        leg("R2", mode)
        leg("R2cold", mode, allow_cold=True)
    return out


@pytest.mark.parametrize("chunk_elems", [7, 1 << 20], ids=["many_chunks", "one_chunk"])
def test_collective_schedule_is_identical_within_every_group_incl_failed_reader(tmp_path, chunk_elems):
    res = _run8(tmp_path, "_mp_gate_sequence", prefix=str(tmp_path / "latest.pth.tar"), chunk_elems=chunk_elems)
    _check_ok(res)
    legs = [r["legs"] for r in res]
    assert all(lg == legs[0] for lg in legs), legs
    assert [s for _, _, s in legs[0]] == ["warm", "warm", "refused", "cold", "refused", "cold"]
    assert all(r["warm_replica0"] and r["warm_independent"] for r in res)
    # 1. per group, identical sequences
    by_group = {}
    for rank, r in enumerate(res):
        for op, ranks, shape, dtype in r["log"]:
            members = tuple(range(WORLD8)) if ranks == "world" else ranks
            by_group.setdefault(members, {}).setdefault(rank, []).append((op, shape, dtype))
    for members, seqs in by_group.items():
        ref = seqs[members[0]]
        for m in members:
            assert seqs.get(m) == ref, (members, m)
    # 2. bounded replica0 payload: header + hyperparameters + chunks, one reused buffer size
    for s in range(LWS4):
        g = tuple(s + n * LWS4 for n in range(WORLD8 // LWS4))
        bcasts = [x for x in by_group[g][g[0]] if x[0] == "broadcast"]
        payload = bcasts[2:]
        assert len({sh for _, sh, _ in payload}) == 1, payload  # one staging buffer shape
        total = payload[0][1][0] * len(payload)
        assert len(payload) == -(-total // min(chunk_elems, total)) or len(payload) <= -(-total // chunk_elems) + 1
        if chunk_elems >= (1 << 20):
            assert len(bcasts) == 3, bcasts  # header, hyperparameters, one chunk
