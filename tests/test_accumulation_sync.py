"""Gradient accumulation sync semantics for app/vjepa_2_1/train.py (WP2).

Both VJEPA_TRUE_ACCUM and VJEPA_GRAD_ACCUM route through
app/vjepa_2_1/accumulation.py:accumulate_backward. Under DDP the reducer is armed
in FORWARD (`prepare_for_backward` runs when `require_backward_grad_sync` is set at
forward time), so a no_sync() that wraps only the backward still all-reduces every
microbatch. These tests mirror the trainer's structure -- two DDP modules,
encoder (static_graph=True) and predictor (find_unused_parameters=True) -- on
CPU/Gloo, count bucket reductions with a comm hook, and check exact gradient /
parameter equivalence with one full-batch backward.

HSDP/FSDP1 reads `_sync_gradients` in its post-backward hook, so its no_sync
semantics, reduction counts and peak memory must be checked separately on XPU
(scripts/gate_step_guard_hsdp_xpu.py); they are NOT inferred from this DDP test.
"""

import os
import re
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from app.vjepa_2_1.accumulation import accumulate_backward

BATCH = 8


def _entry(rank, world, store_path, out_dir, fn_name, kwargs):
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, world)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    try:
        res = {"ok": True, **globals()[fn_name](rank, world, **kwargs)}
    except Exception as e:
        res = {"ok": False, "msg": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()}
    torch.save(res, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def _run(tmp_path, world, fn_name, **kwargs):
    out_dir = tmp_path / fn_name
    out_dir.mkdir()
    mp.spawn(
        _entry, args=(world, str(tmp_path / f"{fn_name}.store"), str(out_dir), fn_name, kwargs), nprocs=world
    )
    res = [torch.load(out_dir / f"r{r}.pt", weights_only=False) for r in range(world)]
    for r, x in enumerate(res):
        assert x["ok"], f"rank {r}: {x['msg']}\n{x['tb']}"
    return res


class _Pred(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(6, 6)
        self.fc2 = torch.nn.Linear(6, 3)
        self.unused = torch.nn.Linear(3, 3)  # why the trainer needs find_unused_parameters=True

    def forward(self, z):
        return self.fc2(torch.tanh(self.fc1(z)))


def _build(counter):
    torch.manual_seed(0)
    enc = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 6))
    pred = _Pred()
    # tiny buckets -> several buckets per backward, so "one sync" != "one collective"
    enc = DDP(enc, static_graph=True, bucket_cap_mb=0.0002)
    pred = DDP(pred, find_unused_parameters=True, bucket_cap_mb=0.0002)

    def hook(state, bucket):
        counter[0] += 1
        return default_hooks.allreduce_hook(None, bucket)

    enc.register_comm_hook(None, hook)
    pred.register_comm_hook(None, hook)
    return enc, pred


def _data(rank, step=0):
    g = torch.Generator().manual_seed(100 * rank + step)
    return torch.randn(BATCH, 4, generator=g), torch.randn(BATCH, 3, generator=g)


def _forward_loss(enc, pred, mb):
    x, y = mb
    z = enc(x)
    return ((pred(z) - y) ** 2).mean(), z.detach().mean()


def _step(enc, pred, opt, rank, accum, step, scaler=None):
    """One optimizer step through the trainer's accumulation helper."""
    x, y = _data(rank, step)
    mb = BATCH // accum
    outs = accumulate_backward(
        accum,
        lambda j: (x[j * mb : (j + 1) * mb], y[j * mb : (j + 1) * mb]),
        lambda m, j: _forward_loss(enc, pred, m),
        (enc, pred),
        scaler=scaler,
    )
    if scaler is not None:
        scaler.unscale_(opt)
    return outs


def _body_counts(rank, world, accum):
    counter = [0]
    enc, pred = _build(counter)
    opt = torch.optim.SGD(list(enc.parameters()) + list(pred.parameters()), lr=0.1)
    for s in range(3):  # bucket warmup / static-graph recording, synchronized
        _step(enc, pred, opt, rank, 1, s)
        opt.step()
        opt.zero_grad()
    counter[0] = 0
    _step(enc, pred, opt, rank, 1, 10)
    one_sync = counter[0]
    opt.zero_grad()
    counter[0] = 0
    _step(enc, pred, opt, rank, accum, 11)
    return {"one_sync": one_sync, "accum": counter[0]}


@pytest.mark.parametrize("accum", [1, 2, 4])
def test_one_synchronized_backward_worth_of_bucket_reductions(tmp_path, accum):
    res = _run(tmp_path, 2, "_body_counts", accum=accum)
    for x in res:
        assert x["one_sync"] >= 3, "fixture must produce several buckets"
        assert x["accum"] == x["one_sync"], (
            f"accum={accum}: {x['accum']} bucket reductions per optimizer step, expected one "
            f"synchronized backward's worth ({x['one_sync']})"
        )


def _body_equiv(rank, world, accum, fp16, warmup):
    counter = [0]
    enc_f, pred_f = _build(counter)
    enc_a, pred_a = _build(counter)
    opt_f = torch.optim.SGD(list(enc_f.parameters()) + list(pred_f.parameters()), lr=0.1)
    opt_a = torch.optim.SGD(list(enc_a.parameters()) + list(pred_a.parameters()), lr=0.1)
    # warmup=0 exercises the static-graph first-step fallback; warmup=2 the steady state
    for s in range(warmup):
        for e, p, o in ((enc_f, pred_f, opt_f), (enc_a, pred_a, opt_a)):
            _step(e, p, o, rank, 1, 50 + s)
            o.step()
            o.zero_grad()
    sc_f = torch.amp.GradScaler("cpu", init_scale=2.0**8) if fp16 else None
    sc_a = torch.amp.GradScaler("cpu", init_scale=2.0**8) if fp16 else None
    out_f = _step(enc_f, pred_f, opt_f, rank, 1, 0, scaler=sc_f)
    out_a = _step(enc_a, pred_a, opt_a, rank, accum, 0, scaler=sc_a)
    gf = [p.grad.clone() for p in list(enc_f.parameters()) + list(pred_f.parameters()) if p.grad is not None]
    ga = [p.grad.clone() for p in list(enc_a.parameters()) + list(pred_a.parameters()) if p.grad is not None]
    for opt, sc in ((opt_f, sc_f), (opt_a, sc_a)):
        if sc is not None:
            sc.step(opt)
            sc.update()
        else:
            opt.step()
    pf = [p.detach().clone() for p in list(enc_f.parameters()) + list(pred_f.parameters())]
    pa = [p.detach().clone() for p in list(enc_a.parameters()) + list(pred_a.parameters())]
    loss_f = float(out_f[0][0])
    loss_a = sum(float(o[0]) for o in out_a) / accum
    return {"gf": gf, "ga": ga, "pf": pf, "pa": pa, "loss_f": loss_f, "loss_a": loss_a, "n_out": len(out_a)}


@pytest.mark.parametrize("warmup", [0, 2])
@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("accum", [2, 4])
def test_accumulated_gradient_and_update_equal_full_batch(tmp_path, accum, fp16, warmup):
    res = _run(tmp_path, 2, "_body_equiv", accum=accum, fp16=fp16, warmup=warmup)
    for x in res:
        assert x["n_out"] == accum
        assert len(x["gf"]) == len(x["ga"]) > 0
        for a, b in zip(x["ga"], x["gf"]):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        for a, b in zip(x["pa"], x["pf"]):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        assert abs(x["loss_a"] - x["loss_f"]) < 1e-5
    for a, b in zip(res[0]["pa"], res[1]["pa"]):  # replicas stay identical
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _train_src():
    p = os.path.join(os.path.dirname(__file__), "..", "app", "vjepa_2_1", "train.py")
    return open(os.path.abspath(p)).read()


def test_trainer_routes_both_accum_modes_through_helper():
    """Both accumulation modes must use the tested helper (scaled backward, forward
    AND backward inside no_sync) -- no hand-rolled per-mode loops."""
    s = _train_src()
    assert s.count("accumulate_backward(") >= 2
    assert not re.search(r"^\s*l\.backward\(\)", s, re.M), "bare unscaled l.backward() in an accum loop"
    assert "def _accum_no_sync" not in s


def test_trainer_step_guard_is_global_and_unconditional():
    """P trainer: the decision is the world StepGuard (not the pre-WP2 local scan),
    sits at train_step's top level (never inside a per-rank branch), precedes the
    optimizer step, and every path reaches it after its backward."""
    s = _train_src()
    assert "local_bad" not in s and "all_finite = not local_bad" not in s
    i = s.index("_dec = _step_end.step(")
    indent = i - (s.rindex("\n", 0, i) + 1)
    j = s.index("# Step 2. Backward & step.")
    assert indent == j - (s.rindex("\n", 0, j) + 1)
    i_ema = s.index("_step_end.finish(_dec, loss, ema_fn=_ema_update)")
    i_opt = s.index('phase_timer.mark("opt_step_done")', i)
    assert s.rindex('phase_timer.mark("backward_done")', 0, i) < i < i_opt < i_ema
    # spike ranks run the same scaled backward as everyone else (no early loss.backward())
    seg = s[j:i]
    assert seg.count("scaler.scale(loss).backward()") == 1 and "run_step = False" not in seg


def test_can_defer_defaults_to_sync_when_private_attr_missing():
    """A torch without `_static_graph_delay_allreduce_enqueued` must NOT defer a
    static-graph module (deferring an unrecorded static graph -> reducer INTERNAL ASSERT)."""
    from app.vjepa_2_1.accumulation import _can_defer

    class NoAttr:
        static_graph = True

    class Recorded:
        static_graph = True
        _static_graph_delay_allreduce_enqueued = True

    class Unrecorded:
        static_graph = True
        _static_graph_delay_allreduce_enqueued = False

    class Dynamic:
        static_graph = False

    assert not _can_defer(NoAttr())
    assert _can_defer(Recorded())
    assert not _can_defer(Unrecorded())
    assert _can_defer(Dynamic())
    assert _can_defer(object())  # FSDP / plain module: no static_graph attr -> defer


def _body_fp16_accum_guard(rank, world):
    """FP16 + VJEPA accumulation (accum=2) + StepEnd: an overflow on ONE rank after the
    accumulated reduction rejects everywhere with identical backoff; the next accumulated
    step is accepted with identical params on every rank."""
    from src.utils import step_guard as sg

    counter = [0]
    enc, pred = _build(counter)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-2)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**8, growth_interval=1)
    se = sg.StepEnd(sg.StepGuard(device=torch.device("cpu")), ema_on_reject=True)
    log = []
    for step, fault in enumerate((False, True, False)):
        outs = _step(enc, pred, opt, rank, 2, step, scaler=scaler)  # accumulate + ONE unscale_
        if fault and rank == 1:
            params[0].grad.view(-1)[0] = float("inf")
        before = [p.detach().clone() for p in params]
        loss = sum(float(o[0]) for o in outs) / 2
        d = se.step(loss=loss, params=params, spike=False, optimizer=opt, scaler=scaler)
        se.finish(d, loss)
        log.append(
            {
                "reject": d.reject,
                "scale": scaler.get_scale(),
                "unchanged": all(torch.equal(a, b) for a, b in zip(before, params)),
            }
        )
    return {"log": log, "params": [p.detach().clone() for p in params]}


def test_fp16_accumulation_with_guard(tmp_path):
    res = _run(tmp_path, 2, "_body_fp16_accum_guard")
    assert res[0]["log"] == res[1]["log"], res
    lg = res[0]["log"]
    assert [e["reject"] for e in lg] == [False, True, False]
    assert [e["unchanged"] for e in lg] == [False, True, False]
    assert lg[0]["scale"] == 2.0**9 and lg[1]["scale"] == 2.0**8 and lg[2]["scale"] == 2.0**9
    for a, b in zip(res[0]["params"], res[1]["params"]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_trainer_uses_step_end_with_p_semantics():
    """P: guard/apply/EMA/bookkeeping go through StepEnd; EMA runs on rejected steps
    (preserved); spike gate is epoch > min_epoch; spike breaker = consecutive, spike-only."""
    s = _train_src()
    assert "StepEnd(" in s and "ema_on_reject=True" in s and "epoch_inclusive=False" in s
    assert "spike_max_streak=MAX_REPEAT_COUNTS" in s
    assert "_step_end.step(" in s and "_step_end.finish(" in s and "_step_end.is_spike(" in s
    assert "step_count" not in s, "lifetime step_count replaced by the guard's consecutive spike streak"
