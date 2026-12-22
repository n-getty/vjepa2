"""Rank-symmetric optimizer-step guard (src/utils/step_guard.py), WP2.

Multi-process CPU/Gloo tests (world 2-4, tiny tensors). Each rank owns a tiny
UNWRAPPED model with identical init and identical data, so its local grads stand
in for "this rank's FSDP shard": a fault injected on one rank is exactly the
shard-local case where NaN never reaches the other ranks through a reduction.
Faults are injected into these test tensors only.

Contract under test:
  * every rank reaches the SAME decision (one world all_reduce(MAX) of the
    [bad_loss, bad_grad, spike] status vector),
  * nonfinite / spike streak counters are identical on every rank,
  * a rejected step leaves params AND Adam moments bit-identical,
  * streaks reset, and a streak abort raises on every rank on the same step,
  * FP16: a globally rejected step never calls scaler.step(); the scale backs off
    identically on every rank and the next healthy step unscales and steps,
  * a NaN loss never enters trailing_losses (A trainer's spike bound).
"""

import math
import os
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.utils import step_guard as sg

# --------------------------------------------------------------------------- harness


def _entry(rank, world, store_path, out_dir, fn_name, kwargs):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    store = dist.FileStore(store_path, world)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=world)
    try:
        res = globals()[fn_name](rank, world, **kwargs)
        res = {"ok": True, **res}
    except Exception as e:  # report to parent; never leave peers hanging silently
        res = {"ok": False, "exc_type": type(e).__name__, "msg": str(e), "tb": traceback.format_exc()}
    torch.save(res, os.path.join(out_dir, f"r{rank}.pt"))
    dist.destroy_process_group()


def _run(tmp_path, world, fn_name, **kwargs):
    out_dir = tmp_path / fn_name
    out_dir.mkdir()
    mp.spawn(
        _entry,
        args=(world, str(tmp_path / f"{fn_name}.store"), str(out_dir), fn_name, kwargs),
        nprocs=world,
        join=True,
    )
    return [torch.load(out_dir / f"r{r}.pt", weights_only=False) for r in range(world)]


def _model_and_opt():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Tanh(), torch.nn.Linear(3, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt


def _x():
    g = torch.Generator().manual_seed(1)
    return torch.randn(5, 4, generator=g)


def _backward(model, scaler=None):
    loss = model(_x()).pow(2).mean()
    (scaler.scale(loss) if scaler is not None else loss).backward()
    return loss.detach()


def _state(model, opt):
    params = [p.detach().clone() for p in model.parameters()]
    moments = []
    for p in model.parameters():
        st = opt.state.get(p, {})
        moments.append(
            (
                st["exp_avg"].clone() if "exp_avg" in st else None,
                st["exp_avg_sq"].clone() if "exp_avg_sq" in st else None,
                float(st["step"]) if "step" in st else None,
            )
        )
    return params, moments


def _healthy_step(model, opt, guard):
    """A normal accepted step to populate Adam moments."""
    opt.zero_grad()
    loss = _backward(model)
    d = guard.decide(loss, model.parameters())
    assert not d.reject
    guard.apply(d, opt, scaler=None)
    opt.zero_grad()


def _dec(d):
    return {
        "reject": d.reject,
        "bad_loss": d.bad_loss,
        "bad_grad": d.bad_grad,
        "spike": d.spike,
        "nonfinite_streak": d.nonfinite_streak,
        "spike_streak": d.spike_streak,
    }


def _all_ok(res):
    for r, x in enumerate(res):
        assert x["ok"], f"rank {r} raised {x.get('exc_type')}: {x.get('msg')}\n{x.get('tb')}"


# --------------------------------------------------------------------------- per-rank bodies

FAULT_RANK = 1


def _body_fault(rank, world, fault):
    """One healthy step, then one step with `fault` injected on FAULT_RANK only."""
    model, opt = _model_and_opt()
    guard = sg.StepGuard(nonfinite_max_streak=20, device=torch.device("cpu"))
    _healthy_step(model, opt, guard)
    before = _state(model, opt)

    loss = _backward(model)
    spike = False
    if rank == FAULT_RANK:
        if fault == "shard_nan":  # this rank's shard only; loss stays finite everywhere
            next(model.parameters()).grad[0, 0] = float("nan")
        elif fault == "shard_inf":
            next(model.parameters()).grad[0, 1] = float("inf")
        elif fault == "nan_loss":  # non-finite loss, finite grads
            loss = torch.tensor(float("nan"))
        elif fault == "spike":  # rank-local spike: finite loss/grads, this rank wants to skip
            spike = True
    d = sg.StepEnd(guard, ema_on_reject=False).step(
        loss=loss, params=list(model.parameters()), spike=spike, optimizer=opt
    )  # the trainers' end-of-step: guard -> apply -> zero_grad
    stepped = not d.reject
    after = _state(model, opt)
    return {"dec": _dec(d), "stepped": stepped, "before": before, "after": after}


def _assert_same_decision(res):
    decs = [x["dec"] for x in res]
    assert all(d == decs[0] for d in decs), f"ranks disagree: {decs}"
    stepped = [x["stepped"] for x in res]
    assert all(s == stepped[0] for s in stepped), f"ranks disagree on stepping: {stepped}"
    return decs[0]


def _assert_unchanged(res):
    for r, x in enumerate(res):
        (p0, m0), (p1, m1) = x["before"], x["after"]
        for a, b in zip(p0, p1):
            assert torch.equal(a, b), f"rank {r}: rejected step changed a parameter"
        for (ea0, eq0, s0), (ea1, eq1, s1) in zip(m0, m1):
            assert torch.equal(ea0, ea1) and torch.equal(eq0, eq1), f"rank {r}: Adam moments changed"
            assert s0 == s1, f"rank {r}: Adam step count advanced on a rejected step"


# --------------------------------------------------------------------------- tests


@pytest.mark.parametrize("world", [2, 4])
def test_shard_local_nan_with_finite_losses_rejects_on_all_ranks(tmp_path, world):
    res = _run(tmp_path, world, "_body_fault", fault="shard_nan")
    _all_ok(res)
    d = _assert_same_decision(res)
    assert d["reject"] and d["bad_grad"] and not d["bad_loss"] and not d["spike"]
    assert d["nonfinite_streak"] == 1
    _assert_unchanged(res)


def test_shard_local_inf_rejects_on_all_ranks(tmp_path):
    res = _run(tmp_path, 3, "_body_fault", fault="shard_inf")
    _all_ok(res)
    d = _assert_same_decision(res)
    assert d["reject"] and d["bad_grad"]
    _assert_unchanged(res)


def test_rank_local_spike_rejects_on_all_ranks(tmp_path):
    res = _run(tmp_path, 3, "_body_fault", fault="spike")
    _all_ok(res)
    d = _assert_same_decision(res)
    assert d["reject"] and d["spike"] and not d["bad_loss"] and not d["bad_grad"]
    assert d["spike_streak"] == 1 and d["nonfinite_streak"] == 0
    _assert_unchanged(res)


def test_nonfinite_loss_with_finite_grads_rejects_on_all_ranks(tmp_path):
    res = _run(tmp_path, 3, "_body_fault", fault="nan_loss")
    _all_ok(res)
    d = _assert_same_decision(res)
    assert d["reject"] and d["bad_loss"] and not d["bad_grad"]
    assert d["nonfinite_streak"] == 1
    _assert_unchanged(res)


def test_all_finite_accepts_on_all_ranks_and_updates_identically(tmp_path):
    res = _run(tmp_path, 2, "_body_fault", fault="none")
    _all_ok(res)
    d = _assert_same_decision(res)
    assert not d["reject"] and d["nonfinite_streak"] == 0 and d["spike_streak"] == 0
    assert all(x["stepped"] for x in res)
    for x in res:
        assert not all(torch.equal(a, b) for a, b in zip(x["before"][0], x["after"][0]))
    for a, b in zip(res[0]["after"][0], res[1]["after"][0]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _body_streak(rank, world, pattern, max_streak):
    """pattern: per-step list of the rank that injects a shard-local NaN (None = healthy).
    The faulting rank ROTATES, so no single rank sees consecutive local faults."""
    model, opt = _model_and_opt()
    guard = sg.StepGuard(nonfinite_max_streak=max_streak, device=torch.device("cpu"))
    trace = []
    for step, fault_rank in enumerate(pattern):
        opt.zero_grad()
        loss = _backward(model)
        if fault_rank == rank:
            next(model.parameters()).grad[0, 0] = float("nan")
        try:
            d = guard.decide(loss, model.parameters())
        except sg.StepGuardAbort as e:
            trace.append(("abort", step, str(e)[:40]))
            return {"trace": trace}
        guard.apply(d, opt, scaler=None)
        trace.append((step, d.reject, d.nonfinite_streak))
    return {"trace": trace}


def test_streak_resets_on_finite_step(tmp_path):
    res = _run(tmp_path, 3, "_body_streak", pattern=[1, 2, None, 0, 1], max_streak=3)
    _all_ok(res)
    traces = [x["trace"] for x in res]
    assert all(t == traces[0] for t in traces), traces
    assert [s for (_, _, s) in traces[0]] == [1, 2, 0, 1, 2]


def test_streak_abort_is_synchronized(tmp_path):
    res = _run(tmp_path, 3, "_body_streak", pattern=[0, 1, 2, None, None], max_streak=3)
    _all_ok(res)
    traces = [x["trace"] for x in res]
    for t in traces:
        assert t[-1][0] == "abort" and t[-1][1] == 2, f"every rank must abort at step 2: {traces}"
    assert all(t == traces[0] for t in traces)


def _body_fp16(rank, world):
    model, opt = _model_and_opt()
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**10, growth_interval=1)
    se = sg.StepEnd(sg.StepGuard(nonfinite_max_streak=20, device=torch.device("cpu")), ema_on_reject=False)
    log = []

    def step(fault=None, spike=False):
        opt.zero_grad()
        loss = _backward(model, scaler=scaler)
        if fault == "inf" and rank == FAULT_RANK:
            next(model.parameters()).grad[0, 0] = float("inf")
        scaler.unscale_(opt)
        before = _state(model, opt)
        d = se.step(
            loss=loss,
            params=list(model.parameters()),
            spike=(spike and rank == FAULT_RANK),
            optimizer=opt,
            scaler=scaler,
        )
        stepped = not d.reject
        after = _state(model, opt)
        unchanged = all(torch.equal(a, b) for a, b in zip(before[0], after[0]))
        log.append(
            {
                "reject": d.reject,
                "stepped": stepped,
                "unchanged": unchanged,
                "scale": scaler.get_scale(),
                "growth": scaler._get_growth_tracker(),
            }
        )

    step()  # healthy: grows 2^10 -> 2^11 (growth_interval=1)
    step(fault="inf")  # shard-local overflow on one rank: back off on ALL ranks
    step()  # next successful unscale + step
    step(spike=True)  # spike-only reject: no step, scale untouched, next unscale must work
    step()
    return {"log": log}


def test_fp16_overflow_backoff_identical_and_recovers(tmp_path):
    res = _run(tmp_path, 3, "_body_fp16")
    _all_ok(res)
    logs = [x["log"] for x in res]
    assert all(lg == logs[0] for lg in logs), f"scaler state diverged across ranks: {logs}"
    lg = logs[0]
    assert [e["reject"] for e in lg] == [False, True, False, True, False]
    assert [e["stepped"] for e in lg] == [True, False, True, False, True]
    assert lg[1]["unchanged"] and lg[3]["unchanged"]
    assert lg[0]["scale"] == 2.0**11
    assert lg[1]["scale"] == 2.0**10 and lg[1]["growth"] == 0  # backoff 0.5, tracker reset
    assert lg[2]["scale"] == 2.0**11  # next successful unscale/step, growth resumes
    assert lg[3]["scale"] == lg[2]["scale"] and lg[3]["growth"] == lg[2]["growth"]  # spike: untouched
    assert lg[4]["scale"] == 2.0**12


def _body_trailing(rank, world):
    """A trainer bookkeeping: NaN loss on one rank must be rejected everywhere and
    never enter trailing_losses (else mean/std -> NaN and the spike bound is dead)."""
    model, opt = _model_and_opt()
    se = sg.StepEnd(
        sg.StepGuard(nonfinite_max_streak=20, device=torch.device("cpu")), ema_on_reject=False, loss_reg_std_mult=4
    )
    se.trailing = [0.5, 0.51, 0.49]
    loss = _backward(model)
    loss_val = float("nan") if rank == FAULT_RANK else float(loss)
    d = se.step(loss=loss_val, params=list(model.parameters()), spike=se.is_spike(loss_val, 1), optimizer=opt)
    se.finish(d, loss_val)
    return {"reject": d.reject, "trailing": se.trailing}


def test_nan_loss_rejected_everywhere_and_does_not_poison_trailing_losses(tmp_path):
    res = _run(tmp_path, 2, "_body_trailing")
    _all_ok(res)
    assert all(x["reject"] for x in res)
    for x in res:
        assert all(math.isfinite(v) for v in x["trailing"]), x["trailing"]
        assert len(x["trailing"]) == 3


def test_push_trailing_loss_refuses_nonfinite_even_if_accepted():
    assert sg.push_trailing_loss([1.0], float("nan"), accepted=True, max_len=5) == [1.0]
    assert sg.push_trailing_loss([1.0, 2.0], 3.0, accepted=True, max_len=2) == [2.0, 3.0]
    assert sg.push_trailing_loss([1.0], 3.0, accepted=False, max_len=5) == [1.0]


def test_single_process_without_dist_still_works():
    """world_size==1 / dist not initialized: no collective, same decision logic."""
    model, opt = _model_and_opt()
    guard = sg.StepGuard(nonfinite_max_streak=2, device=torch.device("cpu"))
    loss = _backward(model)
    d = guard.decide(loss, model.parameters())
    assert not d.reject and guard.apply(d, opt, scaler=None)


# --------------------------------------------------------------------------- GradScaler route (review item 2)


def _fp16_pair(growth_interval):
    model, opt = _model_and_opt()
    return model, opt, torch.amp.GradScaler("cpu", init_scale=2.0**10, growth_interval=growth_interval)


def test_forced_backoff_matches_native_local_overflow():
    """StepGuard.apply on a non-finite rejection must leave the scaler exactly where
    torch leaves it after a genuine LOCAL overflow: scale * backoff, growth tracker 0
    (checked mid-growth, tracker=2 of 3), and the next unscale/step must work."""
    ref_m, ref_o, ref_s = _fp16_pair(3)
    g_m, g_o, g_s = _fp16_pair(3)
    guard = sg.StepGuard(device=torch.device("cpu"))
    for _ in range(2):  # healthy: tracker 0 -> 2
        for m, o, s in ((ref_m, ref_o, ref_s), (g_m, g_o, g_s)):
            o.zero_grad()
            _backward(m, scaler=s)
            s.unscale_(o)
            s.step(o)
            s.update()
    assert ref_s._get_growth_tracker() == g_s._get_growth_tracker() == 2
    # native: this process overflowed
    ref_o.zero_grad()
    _backward(ref_m, scaler=ref_s)
    next(ref_m.parameters()).grad[0, 0] = float("inf")
    ref_s.unscale_(ref_o)
    ref_s.step(ref_o)
    ref_s.update()
    # guard: local grads finite, but some OTHER rank/shard overflowed -> global nonfinite
    g_o.zero_grad()
    _backward(g_m, scaler=g_s)
    g_s.unscale_(g_o)
    d = sg.StepDecision(False, True, False, 1, 0, (False, False, False))
    assert guard.apply(d, g_o, scaler=g_s) is False
    assert g_s.get_scale() == ref_s.get_scale() == 2.0**9
    assert g_s._get_growth_tracker() == ref_s._get_growth_tracker() == 0
    for m, o, s in ((ref_m, ref_o, ref_s), (g_m, g_o, g_s)):  # next successful unscale + step
        o.zero_grad()
        _backward(m, scaler=s)
        s.unscale_(o)
        s.step(o)
        s.update()
    assert g_s.get_scale() == ref_s.get_scale() and g_s._get_growth_tracker() == ref_s._get_growth_tracker() == 1


def test_step_guard_uses_only_public_gradscaler_api():
    """A torch upgrade that changes GradScaler internals must not silently break the
    backoff: no private per-optimizer state is touched."""
    src = open(sg.__file__).read()
    assert "_per_optimizer_states" not in src and "found_inf_per_device" not in src


# --------------------------------------------------------------------------- StepEnd (review items 3/4)


def _step_end(std_mult=4, n=300, min_epoch=0, inclusive=True, max_repeat=10, ema_on_reject=False):
    guard = sg.StepGuard(nonfinite_max_streak=20, spike_max_streak=max_repeat, device=torch.device("cpu"))
    return sg.StepEnd(
        guard,
        ema_on_reject=ema_on_reject,
        loss_reg_std_mult=std_mult,
        num_tracking_steps=n,
        min_epoch=min_epoch,
        epoch_inclusive=inclusive,
    )


def _drive(se, loss_val, epoch=1, model_opt=None, ema_calls=None):
    """One trainer end-of-step through StepEnd exactly as the trainers call it."""
    model, opt = model_opt
    opt.zero_grad()
    _backward(model)
    spike = se.is_spike(loss_val, epoch)
    d = se.step(loss=loss_val, params=list(model.parameters()), spike=spike, optimizer=opt, scaler=None)
    se.finish(d, loss_val, ema_fn=(lambda: ema_calls.append(1)) if ema_calls is not None else None)
    return d


def test_spike_streak_is_consecutive_and_resets_on_accepted_step():
    se, mo = _step_end(), _model_and_opt()
    se.trailing = [0.5] * 200
    for _ in range(6):
        assert _drive(se, 100.0, model_opt=mo).spike
    assert se.guard.spike_streak == 6
    assert not _drive(se, 0.5, model_opt=mo).reject
    assert se.guard.spike_streak == 0
    for _ in range(6):  # a fresh run of 6 must not reach the cap of 10
        _drive(se, 100.0, model_opt=mo)
    assert se.guard.spike_streak == 6


def test_eleven_consecutive_spikes_abort_ten_do_not():
    se, mo = _step_end(max_repeat=10), _model_and_opt()
    se.trailing = [0.5] * 200
    for _ in range(10):
        _drive(se, 100.0, model_opt=mo)
    with pytest.raises(sg.StepGuardAbort):
        _drive(se, 100.0, model_opt=mo)


def test_nonfinite_rejections_neither_count_nor_reset_spike_streak():
    se, mo = _step_end(), _model_and_opt()
    se.trailing = [0.5] * 200
    for _ in range(3):
        _drive(se, 100.0, model_opt=mo)
    d = _drive(se, float("nan"), model_opt=mo)
    assert d.reject and d.bad_loss and not d.spike
    assert se.guard.spike_streak == 3
    assert all(math.isfinite(v) for v in se.trailing)


def test_healthy_run_never_skips_and_trailing_caps():
    se, mo = _step_end(n=300), _model_and_opt()
    for i in range(400):
        assert not _drive(se, 0.5 + 0.01 * ((-1) ** i), model_opt=mo).reject
    assert len(se.trailing) == 300 and se.guard.spike_streak == 0


def test_spike_epoch_gate_inclusive_vs_exclusive():
    a, p = _step_end(min_epoch=5, inclusive=True), _step_end(min_epoch=5, inclusive=False)
    a.trailing = p.trailing = [0.5] * 200
    assert a.is_spike(100.0, 5) and not p.is_spike(100.0, 5) and p.is_spike(100.0, 6)
    assert not a.is_spike(100.0, 4)
    short = _step_end(n=300)
    short.trailing = [0.5] * 150  # needs > 0.5 * n entries before the bound is trusted
    assert not short.is_spike(100.0, 9)
    off = _step_end(std_mult=None)
    off.trailing = [0.5] * 200
    assert not off.is_spike(100.0, 9)


@pytest.mark.parametrize("ema_on_reject", [False, True])
def test_ema_policy_on_rejected_step(ema_on_reject):
    se, mo, calls = _step_end(ema_on_reject=ema_on_reject), _model_and_opt(), []
    se.trailing = [0.5] * 200
    _drive(se, 0.5, model_opt=mo, ema_calls=calls)
    _drive(se, 100.0, model_opt=mo, ema_calls=calls)  # rejected (spike)
    assert len(calls) == (2 if ema_on_reject else 1)


def test_clip_runs_only_on_accepted_step_and_before_the_step():
    se, (model, opt) = _step_end(), _model_and_opt()
    se.trailing = [0.5] * 200
    seen = []
    for loss_val in (0.5, 100.0):
        opt.zero_grad()
        _backward(model)
        before = [p.detach().clone() for p in model.parameters()]

        def clip():
            seen.append(all(torch.equal(a, b) for a, b in zip(before, model.parameters())))

        d = se.step(loss=loss_val, params=list(model.parameters()), spike=se.is_spike(loss_val, 1),
                    optimizer=opt, clip_fn=clip)
        se.finish(d, loss_val)
    assert seen == [True]  # once (accepted step only), and params not yet stepped when it ran
