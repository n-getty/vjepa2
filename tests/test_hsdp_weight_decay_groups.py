"""HSDP weight-decay grouping must equal the DDP grouping (by FQN).

Bug: under VJEPA_DIST_STRATEGY=hsdp the optimizer is built AFTER the FSDP1 wrap
(use_orig_params=True). The live params are then 1-D shard views (or size 0), so
init_opt's rule `("bias" not in n) and (len(p.shape) != 1)` put NO parameter in the
weight-decay groups: HSDP runs trained with weight_decay = 0.

Fix under test: init_opt classifies by the PRE-WRAP shape (param_shapes, the same
dict WP6 records for the optimizer identity) and normalized FQN, refuses to build
groups for FSDP modules without it, and a pre-fix optimizer shard set is remapped
by FQN (exact) on resume.

CPU only: FSDP1 runs on CPU/gloo when device_id=cpu is passed; wrap_hsdp does not
pass one (XPU picks it from the mesh), so the tests inject it.
"""

import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_2_1 import hsdp as H
from app.vjepa_2_1.utils import init_opt, init_video_model

CPU = torch.device("cpu")
WD, LR = 0.04, 1e-2
MODEL = dict(
    device=CPU,
    model_name="vit_small",
    patch_size=16,
    max_num_frames=4,
    tubelet_size=2,
    crop_size=32,
    pred_depth=4,
    pred_embed_dim=64,
    use_rope=True,
    use_mask_tokens=True,
    num_mask_tokens=2,
    zero_init_mask_tokens=False,
    uniform_power=True,
    interpolate_rope=True,
    img_temporal_dim_size=1,
    modality_embedding=True,
    return_all_tokens=True,
)
CONFIGS = {
    "default": {},
    "distill": dict(n_output_distillation=1, teacher_embed_dim=96),
    "partial_unfreeze": {},  # patch embed + first block frozen (requires_grad=False)
}


def _build(cfg):
    torch.manual_seed(0)
    enc, pred = init_video_model(**MODEL, **CONFIGS[cfg])
    if cfg == "partial_unfreeze":
        for n, p in enc.named_parameters():
            if "patch_embed" in n or ".blocks.0." in n:
                p.requires_grad = False
    return enc, pred


def _pre_wrap_shapes(enc, pred):
    """Exactly what train.py records before wrap_hsdp."""
    return {
        f"{root}.{n}": tuple(p.shape)
        for root, m in (("encoder", enc), ("predictor", pred))
        for n, p in m.named_parameters()
    }


def _opt(enc, pred, param_shapes=None):
    kw = {} if param_shapes is None else {"param_shapes": param_shapes}
    return init_opt(
        is_anneal=False,
        encoder=enc,
        predictor=pred,
        iterations_per_epoch=10,
        start_lr=LR,
        ref_lr=LR,
        warmup=0,
        num_epochs=2,
        wd=WD,
        final_wd=WD,
        **kw,
    )


def _names(enc, pred):
    out = {}
    for root, m in (("encoder", enc), ("predictor", pred)):
        for n, p in m.named_parameters():
            out[id(p)] = f"{root}.{H._clean_fqn(n)}"
    return out


def _grouping(opt, enc, pred):
    """[(WD_exclude, sorted FQNs, local numel)] per param group."""
    names = _names(enc, pred)
    return [
        (
            bool(g.get("WD_exclude", False)),
            sorted(names[id(p)] for p in g["params"]),
            sum(p.numel() for p in g["params"]),
        )
        for g in opt.param_groups
    ]


def _legacy_rule_groups(enc, pred):
    """The pre-fix init_opt rule, verbatim, on whatever modules it is given."""

    def sel(m, decay):
        return [p for n, p in m.named_parameters() if (("bias" not in n) and (len(p.shape) != 1)) == decay]

    return [sel(enc, True), sel(pred, True), sel(enc, False), sel(pred, False)]


# ------------------------------------------------------------------ single process (DDP path)


@pytest.mark.parametrize("cfg", sorted(CONFIGS))
def test_ddp_grouping_is_the_legacy_rule_bit_for_bit(cfg):
    enc, pred = _build(cfg)
    opt = _opt(enc, pred)[0]
    legacy = _legacy_rule_groups(enc, pred)
    assert [[id(p) for p in g["params"]] for g in opt.param_groups] == [[id(p) for p in g] for g in legacy]
    assert [g.get("WD_exclude") for g in opt.param_groups] == [None, None, True, True]


@pytest.mark.parametrize("cfg", sorted(CONFIGS))
def test_unwrapped_grouping_with_pre_wrap_shapes_equals_ddp_grouping(cfg):
    enc, pred = _build(cfg)
    ref = _grouping(_opt(enc, pred)[0], enc, pred)
    got = _grouping(_opt(enc, pred, _pre_wrap_shapes(enc, pred))[0], enc, pred)
    assert got == ref
    # the categories the rule is meant to separate are all present and classified
    dec = set(ref[0][1]) | set(ref[1][1])
    exc = set(ref[2][1]) | set(ref[3][1])
    assert any(n.endswith("qkv.weight") for n in dec) and any(n.endswith("qkv.bias") for n in exc)
    assert any("norm" in n and n.endswith(".weight") for n in exc)  # LayerNorm weight is 1-D
    assert any("mask_tokens" in n for n in dec | exc)
    assert any("predictor_proj" in n for n in dec)


def test_ddp_one_step_unchanged():
    enc, pred = _build("default")
    enc2, pred2 = _build("default")
    o1, _, _, w1 = _opt(enc, pred)
    o2, _, _, w2 = _legacy_opt(enc2, pred2)
    w1.step(), w2.step()
    for m, mm in ((enc, enc2), (pred, pred2)):
        for (n, p), (_, q) in zip(m.named_parameters(), mm.named_parameters()):
            g = torch.Generator().manual_seed(hash(n) % 1000)
            p.grad = torch.randn(p.shape, generator=g)
            q.grad = p.grad.clone()
    o1.step(), o2.step()
    ps1, ps2 = list(enc.parameters()) + list(pred.parameters()), list(enc2.parameters()) + list(pred2.parameters())
    for a, b in zip(ps1, ps2):
        assert torch.equal(a, b)


def _legacy_opt(enc, pred):
    from src.utils.schedulers import CosineWDSchedule

    g = _legacy_rule_groups(enc, pred)
    groups = [{"params": g[0]}, {"params": g[1]}]
    groups += [{"params": g[i], "WD_exclude": True, "weight_decay": 0} for i in (2, 3)]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    return opt, None, None, CosineWDSchedule(opt, ref_wd=WD, final_wd=WD, T_max=25)


def test_wd_scheduler_targets_the_non_excluded_groups_and_they_are_non_empty():
    enc, pred = _build("default")
    opt, _, _, wds = _opt(enc, pred, _pre_wrap_shapes(enc, pred))
    wds.step()
    for g in opt.param_groups:
        if g.get("WD_exclude"):
            assert g["weight_decay"] == 0
        else:
            assert g["weight_decay"] == pytest.approx(WD) and len(g["params"]) > 0


def test_missing_pre_wrap_shape_is_an_error_not_a_silent_fallback():
    enc, pred = _build("default")
    shapes = _pre_wrap_shapes(enc, pred)
    shapes.pop(next(k for k in shapes if k.startswith("encoder.")))
    with pytest.raises(KeyError, match="pre-wrap"):
        _opt(enc, pred, shapes)


def test_group_summary_counts():
    from app.vjepa_2_1.utils import optim_group_summary

    enc, pred = _build("default")
    opt = _opt(enc, pred)[0]
    s = optim_group_summary(opt, {"encoder": enc, "predictor": pred}, _pre_wrap_shapes(enc, pred))
    ref = _grouping(opt, enc, pred)
    assert [d["n_params"] for d in s] == [len(r[1]) for r in ref]
    assert [d["numel_global"] for d in s] == [r[2] for r in ref]
    assert [d["numel_local"] for d in s] == [r[2] for r in ref]
    assert [d["WD_exclude"] for d in s] == [False, False, True, True]


# ------------------------------------------------------------------ multi process FSDP (gloo, CPU)

WORLD = 2


class _CpuFSDP:
    """Patch torch's FSDP symbol so wrap_hsdp's own construction runs on CPU."""

    def __init__(self):
        from torch.distributed import fsdp

        self.mod, self.orig = fsdp, fsdp.FullyShardedDataParallel
        orig = self.orig

        class FSDP(orig):
            def __init__(self, module, **kw):
                kw.setdefault("device_id", CPU)
                super().__init__(module, **kw)

        self.cls = FSDP

    def __enter__(self):
        self.mod.FullyShardedDataParallel = self.cls

    def __exit__(self, *a):
        self.mod.FullyShardedDataParallel = self.orig


def _wrapped(cfg, sharding):
    from torch.distributed.device_mesh import init_device_mesh

    os.environ["FSDP_SHARDING"] = sharding
    mesh = init_device_mesh("cpu", (1, WORLD), mesh_dim_names=("replicate", "shard"))
    enc, pred = _build(cfg)
    ref = _grouping(_opt(enc, pred)[0], enc, pred)
    shapes = _pre_wrap_shapes(enc, pred)
    with _CpuFSDP():
        fenc = H.wrap_hsdp(enc, mesh, requires_grad=True)
        fpred = H.wrap_hsdp(pred, mesh, requires_grad=True)
    if cfg == "partial_unfreeze":  # wrap_hsdp(requires_grad=True) leaves flags as they were
        assert any(not p.requires_grad for p in fenc.parameters())
    return fenc, fpred, shapes, ref


def _mp_grouping(rank, world, cfg, sharding):
    fenc, fpred, shapes, ref = _wrapped(cfg, sharding)
    legacy = [sorted(n for p in g for n in [_names(fenc, fpred)[id(p)]]) for g in _legacy_rule_groups(fenc, fpred)]
    out = {"legacy_decay_counts": [len(legacy[0]), len(legacy[1])], "ref": ref}
    try:
        opt = _opt(fenc, fpred, shapes)[0]
    except Exception as e:
        out["fixed_error"] = f"{type(e).__name__}: {e}"
        return out
    got = _grouping(opt, fenc, fpred)
    numel = torch.tensor([g[2] for g in got], dtype=torch.int64)
    dist.all_reduce(numel)
    out.update(got=got, numel_sum=numel.tolist())
    try:
        _opt(fenc, fpred)
        out["no_shapes"] = "built"
    except Exception as e:
        out["no_shapes"] = type(e).__name__
    return out


def _mp_step(rank, world, cfg, sharding):
    """One AdamW step with WD vs the same step with WD=0, from the same params/grads."""
    fenc, fpred, shapes, _ = _wrapped(cfg, sharding)
    opt, _, _, wds = _opt(fenc, fpred, shapes)
    wds.step()
    names = _names(fenc, fpred)
    params = [p for g in opt.param_groups for p in g["params"]]
    p0 = [p.detach().clone() for p in params]
    for p in params:
        g = torch.Generator().manual_seed(7 + p.numel())
        p.grad = torch.randn(p.shape, generator=g)

    def run(wd_on):
        with torch.no_grad():
            for p, x in zip(params, p0):
                p.copy_(x)
        opt.state.clear()
        for gr in opt.param_groups:
            gr["lr"] = LR  # the LR scheduler is not stepped here
            if not gr.get("WD_exclude"):
                gr["weight_decay"] = WD if wd_on else 0.0
        opt.step()
        return [p.detach().clone() for p in params]

    a, b = run(True), run(False)
    decayed, excluded = [], []
    for g in opt.param_groups:
        for p in g["params"]:
            i = next(k for k, q in enumerate(params) if q is p)
            if p.numel() == 0:
                continue
            # decoupled AdamW: no-WD minus WD update == lr*wd*p0, up to fp32 rounding of the params
            err = ((b[i] - a[i]) - LR * WD * p0[i]).abs().max().item()
            tol = 8 * torch.finfo(torch.float32).eps * (a[i].abs().max().item() + b[i].abs().max().item())
            want = (LR * WD * p0[i]).abs().max().item()
            (excluded if g.get("WD_exclude") else decayed).append((names[id(p)], err, tol, want))
    return {"decayed": decayed, "excluded": excluded}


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
    res = [torch.load(out_dir / f"r{r}.pt", weights_only=False) for r in range(WORLD)]
    for r in res:
        assert r["ok"], r.get("tb")
    return res


SHARDINGS = ["full_shard", "shard_grad_op"]  # HYBRID_SHARD and _HYBRID_SHARD_ZERO2 on a 1x2 mesh


@pytest.mark.parametrize("sharding", SHARDINGS)
@pytest.mark.parametrize("cfg", sorted(CONFIGS))
def test_hsdp_grouping_equals_ddp_grouping(tmp_path, cfg, sharding):
    res = _run(tmp_path, "_mp_grouping", cfg=cfg, sharding=sharding)
    for r in res:
        # the bug, reproduced through the real wrap: the live-shape rule decays nothing
        assert r["legacy_decay_counts"] == [0, 0]
        assert "fixed_error" not in r, r.get("fixed_error")
        ref = r["ref"]
        assert [(x[0], x[1]) for x in r["got"]] == [(x[0], x[1]) for x in ref]  # same FQNs per group
        assert r["numel_sum"] == [x[2] for x in ref]  # shards add up to the unwrapped numel per group
        assert r["got"][0][1] and r["got"][1][1]  # decay groups non-empty
        assert r["no_shapes"] == "ValueError"  # FSDP modules without pre-wrap shapes refuse


@pytest.mark.parametrize("sharding", SHARDINGS)
def test_hsdp_adamw_step_decays_weights_by_lr_times_wd(tmp_path, sharding):
    res = _run(tmp_path, "_mp_step", cfg="default", sharding=sharding)
    n_resolved = 0
    for r in res:
        for name, err, tol, want in r["decayed"]:
            assert err <= tol, (name, err, tol, want)
            n_resolved += want > 100 * tol  # the decay term is far above rounding for this param
        for name, err, tol, want in r["excluded"]:
            assert abs(err - want) <= tol, name  # excluded: no-WD and WD runs are identical (diff 0)
    assert n_resolved > 10


# ------------------------------------------------------------------ resume of a PRE-FIX optimizer (WP6 shards)


class _Ext:
    def __init__(self):
        self.events = []

    def event(self, name, **kw):
        self.events.append((name, kw))


class _Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.fc = torch.nn.Linear(4, 6)
        self.norm = torch.nn.LayerNorm(6)
        self.tok = torch.nn.Parameter(torch.randn(1, 1, 6))

    def forward(self, x):
        return self.norm(self.fc(x)) + self.tok[0, 0]


def _prefix_opt(enc, pred):
    """What a pre-fix HSDP run built: the same 4 groups, both decay groups EMPTY."""
    groups = [{"params": []}, {"params": []}]
    groups += [{"params": list(m.parameters()), "WD_exclude": True, "weight_decay": 0} for m in (enc, pred)]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def _train(enc, pred, opt, n=3):
    for k in range(n):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(5, 4, generator=torch.Generator().manual_seed(k))
        (enc(x).pow(2).mean() + pred(x).pow(2).mean()).backward()
        opt.step()


def _moments_by_fqn(opt, named):
    names = {id(p): f"{r}.{H._clean_fqn(n)}" for r, m in named.items() for n, p in m.named_parameters()}
    return {
        names[id(p)]: {k: v.clone() for k, v in opt.state[p].items()} for g in opt.param_groups for p in g["params"]
    }


def _ident(opt, named, shapes):
    return H.optim_layout_identity(
        opt, named, layout={"sharding_strategy": "X", "wrap": "toplevel", "local_world_size": 1}, shard=0,
        global_shapes=shapes,
    )


def _save_prefix_run(tmp_path, epoch=3):
    enc, pred = _Small(), _Small()
    named = {"encoder": enc, "predictor": pred}
    shapes = _pre_wrap_shapes(enc, pred)
    old = _prefix_opt(enc, pred)
    _train(enc, pred, old)
    gen = H.new_optim_generation(epoch, CPU)
    prefix = str(tmp_path / "latest.pth.tar")
    H.save_optim_replica0(old, prefix, 1, epoch, identity=_ident(old, named, shapes), generation=gen)
    return enc, pred, named, shapes, old, prefix, gen


def _resume(new, named, shapes, prefix, gen, epoch=3, **kw):
    return H.load_optim_replica0(
        new, prefix, 1, epoch, CPU, identity=_ident(new, named, shapes), generation=gen, **kw
    )


def test_prefix_shards_are_regrouped_by_fqn_with_bit_identical_moments(tmp_path):
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    new = _opt(enc, pred, shapes)[0]
    assert new.param_groups[0]["params"] and new.param_groups[1]["params"]  # grouping really changed
    ext = _Ext()
    res = _resume(new, named, shapes, prefix, gen, ext=ext)
    assert res.status == "warm_regrouped" and bool(res)
    want, got = _moments_by_fqn(old, named), _moments_by_fqn(new, named)
    assert set(want) == set(got)
    for fqn in want:
        assert set(want[fqn]) == set(got[fqn]) and all(torch.equal(want[fqn][k], got[fqn][k]) for k in want[fqn]), fqn
    ev = [kw for n, kw in ext.events if n == "optim_resume"][-1]
    assert ev["status"] == "warm_regrouped" and ev["exact"] is True and ev["reasons"] == ["regrouped"]
    # group hyperparameters come from the file (positional groups), exclusion flags stay the live ones
    assert [g.get("WD_exclude") for g in new.param_groups] == [None, None, True, True]
    assert [g["lr"] for g in new.param_groups] == [g["lr"] for g in old.param_groups]


def test_regroup_refused_when_parameter_sets_differ(tmp_path):
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    pred.extra = torch.nn.Parameter(torch.zeros(3, 3))  # a param the file has no moments for
    shapes = _pre_wrap_shapes(enc, pred)
    new = _opt(enc, pred, shapes)[0]
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _resume(new, named, shapes, prefix, gen)
    assert all(len(new.state[p]) == 0 for g in new.param_groups for p in g["params"])


def test_regroup_refused_when_group_hyperparameter_keys_differ(tmp_path):
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    new = _opt(enc, pred, shapes)[0]
    new.param_groups[0]["extra_key"] = True
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _resume(new, named, shapes, prefix, gen)


def test_regroup_with_cold_consent_still_prefers_exact_remap(tmp_path):
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    new = _opt(enc, pred, shapes)[0]
    assert _resume(new, named, shapes, prefix, gen, allow_cold=True).status == "warm_regrouped"


def test_legacy_v1_shards_under_the_new_grouping_are_refused(tmp_path):
    enc, pred = _Small(), _Small()
    named, shapes = {"encoder": enc, "predictor": pred}, _pre_wrap_shapes(enc, pred)
    old = _prefix_opt(enc, pred)
    _train(enc, pred, old)
    prefix = str(tmp_path / "latest.pth.tar")
    torch.save(
        {"format": H.OPTSHARD_FORMAT_V1, "local_world_size": 1, "shard": 0, "epoch": 3, "state": old.state_dict()},
        H._legacy_optshard_path(prefix, 0),
    )
    new = _opt(enc, pred, shapes)[0]
    with pytest.raises(H.OptimResumeRefused, match="v1 shards.*only resume cold.*VJEPA_ALLOW_COLD_OPTIM=epoch:3"):
        _resume(new, named, shapes, prefix, None, allow_legacy=True)


def _move(opt, fqn, named, src, dst):
    """Move one param (by FQN) from group src to the END of group dst."""
    names = {id(p): f"{r}.{H._clean_fqn(n)}" for r, m in named.items() for n, p in m.named_parameters()}
    ps = opt.param_groups[src]["params"]
    i = next(i for i, q in enumerate(ps) if names[id(q)] == fqn)
    opt.param_groups[dst]["params"].append(ps.pop(i))


def _save(opt, named, shapes, tmp_path, epoch=3):
    gen = H.new_optim_generation(epoch, CPU)
    prefix = str(tmp_path / "latest.pth.tar")
    H.save_optim_replica0(opt, prefix, 1, epoch, identity=_ident(opt, named, shapes), generation=gen)
    return prefix, gen


def test_arbitrary_regroup_of_a_post_fix_file_is_refused(tmp_path):
    """Reviewer case: file has the FIXED grouping; live moves encoder.norm.weight into a decay group."""
    enc, pred = _Small(), _Small()
    named, shapes = {"encoder": enc, "predictor": pred}, _pre_wrap_shapes(enc, pred)
    saved = _opt(enc, pred, shapes)[0]
    _train(enc, pred, saved)
    prefix, gen = _save(saved, named, shapes, tmp_path)
    new = _opt(enc, pred, shapes)[0]
    _move(new, "encoder.norm.weight", named, 2, 0)
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _resume(new, named, shapes, prefix, gen)


def test_prefix_file_regrouped_off_the_fixed_rule_is_refused(tmp_path):
    """Pre-fix file, but the live placement is NOT the fixed init_opt rule (a bias decays)."""
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    new = _opt(enc, pred, shapes)[0]
    _move(new, "encoder.fc.bias", named, 2, 0)
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _resume(new, named, shapes, prefix, gen)


def test_prefix_file_param_moved_to_the_other_modules_group_is_refused(tmp_path):
    enc, pred, named, shapes, old, prefix, gen = _save_prefix_run(tmp_path)
    new = _opt(enc, pred, shapes)[0]
    _move(new, "encoder.fc.weight", named, 0, 1)  # encoder weight into the PREDICTOR decay group
    with pytest.raises(H.OptimResumeRefused, match="identity"):
        _resume(new, named, shapes, prefix, gen)


def _mp_regroup(rank, world, prefix, sharding):
    fenc, fpred, shapes, _ = _wrapped("default", sharding)
    named = {"encoder": fenc, "predictor": fpred}
    old = _prefix_opt(fenc, fpred)
    params = [p for g in old.param_groups for p in g["params"]]
    for k in range(2):
        for p in params:  # as in production: a size-0 local shard gets no grad, hence no Adam state
            p.grad = None if p.numel() == 0 else torch.randn(
                p.shape, generator=torch.Generator().manual_seed(k * 1000 + p.numel())
            )
        old.step()
    layout = H.hsdp_layout(world)
    ident = H.optim_layout_identity(old, named, layout=layout, shard=rank, global_shapes=shapes)
    H.save_optim_replica0(old, prefix, world, 3, identity=ident, generation="e0003-test")
    dist.barrier()
    new = _opt(fenc, fpred, shapes)[0]
    ident = H.optim_layout_identity(new, named, layout=layout, shard=rank, global_shapes=shapes)
    res = H.load_optim_replica0(new, prefix, world, 3, CPU, identity=ident, generation="e0003-test")
    want, got = _moments_by_fqn(old, named), _moments_by_fqn(new, named)
    same = set(want) == set(got) and all(
        set(want[f]) == set(got[f]) and all(torch.equal(want[f][k], got[f][k]) for k in want[f]) for f in want
    )
    n_dec = len(new.param_groups[0]["params"]) + len(new.param_groups[1]["params"])
    empty = [p for g in new.param_groups for p in g["params"] if p.numel() == 0]
    return {
        "status": res.status,
        "same": same,
        "n_dec": n_dec,
        "n_fqn": len(want),
        "n_empty": len(empty),
        "empty_have_state": any(len(new.state.get(p, {})) for p in empty),
        "n_with_state": sum(1 for g in new.param_groups for p in g["params"] if len(new.state.get(p, {}))),
    }


@pytest.mark.parametrize("sharding", SHARDINGS)
def test_fsdp_prefix_optimizer_regroups_exactly_on_every_rank(tmp_path, sharding):
    res = _run(tmp_path, "_mp_regroup", prefix=str(tmp_path / "latest.pth.tar"), sharding=sharding)
    assert sum(r["n_empty"] for r in res) > 0  # size-0 local shards are really exercised
    for r in res:
        assert r["status"] == "warm_regrouped" and r["same"] and r["n_dec"] > 0, r
        assert not r["empty_have_state"] and r["n_with_state"] == r["n_fqn"] - r["n_empty"], r
