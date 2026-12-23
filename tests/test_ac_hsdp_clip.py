"""clip_grad_norm_hsdp must equal clipping the FULL gradient vector on one process.

Two gloo ranks each hold HALF of a "sharded" gradient vector plus an identical replicated
gradient. The reference clips the concatenated full vector with torch's clip_grad_norm_ on a
single process. Also shows the bug it fixes: clip_grad_norm_ on the local shards alone gives a
different result on each rank.
"""
import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_droid.hsdp_clip import clip_grad_norm_hsdp

FULL, REP, MAX_NORM = 10, 4, 0.5


def _grads():
    g = torch.Generator().manual_seed(7)
    return torch.randn(FULL, generator=g) * 3.0, torch.randn(REP, generator=g) * 3.0


def _worker(rank, world, init_file, out):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    full, rep = _grads()
    half = FULL // world
    shard = torch.nn.Parameter(torch.zeros(half))
    shard.grad = full[rank * half : (rank + 1) * half].clone()
    rp = torch.nn.Parameter(torch.zeros(REP))
    rp.grad = rep.clone()

    naive_shard = torch.nn.Parameter(torch.zeros(half))
    naive_shard.grad = shard.grad.clone()
    naive_rp = torch.nn.Parameter(torch.zeros(REP))
    naive_rp.grad = rep.clone()
    naive_norm = float(torch.nn.utils.clip_grad_norm_([naive_shard, naive_rp], max_norm=MAX_NORM))

    norm = clip_grad_norm_hsdp([shard], [rp], MAX_NORM)
    torch.save(
        {"norm": norm, "shard": shard.grad.clone(), "rep": rp.grad.clone(), "naive_norm": naive_norm,
         "naive_shard": naive_shard.grad.clone()},
        f"{out}.{rank}",
    )
    dist.destroy_process_group()


def _run():
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker, args=(2, os.path.join(d, "init"), os.path.join(d, "r")), nprocs=2, join=True)
        return [torch.load(os.path.join(d, f"r.{r}")) for r in range(2)]


def _reference():
    full, rep = _grads()
    a, b = torch.nn.Parameter(torch.zeros(FULL)), torch.nn.Parameter(torch.zeros(REP))
    a.grad, b.grad = full.clone(), rep.clone()
    norm = float(torch.nn.utils.clip_grad_norm_([a, b], max_norm=MAX_NORM))
    return norm, a.grad, b.grad


def test_matches_single_process_global_clip():
    ref_norm, ref_full, ref_rep = _reference()
    r0, r1 = _run()
    assert ref_norm > MAX_NORM, "test must exercise the clipping branch"
    for r in (r0, r1):
        assert abs(r["norm"] - ref_norm) < 1e-5
        torch.testing.assert_close(r["rep"], ref_rep, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.cat([r0["shard"], r1["shard"]]), ref_full, rtol=1e-5, atol=1e-6)


def test_naive_local_clip_is_wrong():
    """Documents the bug: per-rank local-shard clipping disagrees with the global clip."""
    ref_norm, _, _ = _reference()
    r0, r1 = _run()
    assert abs(r0["naive_norm"] - ref_norm) > 1e-3 or abs(r1["naive_norm"] - ref_norm) > 1e-3
    assert r0["naive_norm"] != r1["naive_norm"], "local norms should differ across ranks"


def test_no_clip_when_below_threshold():
    full, rep = _grads()
    p, q = torch.nn.Parameter(torch.zeros(FULL)), torch.nn.Parameter(torch.zeros(REP))
    p.grad, q.grad = full * 1e-4, rep * 1e-4
    before = (p.grad.clone(), q.grad.clone())
    clip_grad_norm_hsdp([p], [q], MAX_NORM)  # single process, no group initialised
    assert torch.equal(p.grad, before[0]) and torch.equal(q.grad, before[1])
