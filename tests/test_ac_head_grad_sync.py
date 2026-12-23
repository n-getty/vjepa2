"""The inverse-dynamics head is outside DDP, so its gradients must be averaged explicitly.

Runs a real 2-process gloo group on CPU: each rank feeds the head a different batch, so local
grads differ. Without average_head_grads the replicas diverge after one optimizer step; with it
they stay bit-identical and equal the mean of the per-rank grads.
"""
import os
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_droid.kinematic_losses import InverseDynamicsHead, average_head_grads


def _worker(rank, world, init_file, sync, out):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.manual_seed(0)  # identical init on every rank, as in the trainer
    head = InverseDynamicsHead(embed_dim=8, action_dim=3)
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    g = torch.Generator().manual_seed(100 + rank)  # DIFFERENT data per rank
    h = torch.randn(4, 5, 8, generator=g)
    loss = head(h[:, :-1], h[:, 1:]).pow(2).mean()
    loss.backward()
    local = torch.cat([p.grad.flatten() for p in head.parameters()]).clone()
    if sync:
        average_head_grads(head, world)
    synced = torch.cat([p.grad.flatten() for p in head.parameters()]).clone()
    opt.step()
    weights = torch.cat([p.detach().flatten() for p in head.parameters()])
    torch.save({"local": local, "synced": synced, "w": weights}, f"{out}.{rank}")
    dist.destroy_process_group()


def _run(sync):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_worker, args=(2, os.path.join(d, "init"), sync, os.path.join(d, "r")), nprocs=2, join=True)
        return [torch.load(os.path.join(d, f"r.{r}")) for r in range(2)]


@pytest.mark.skipif(sys.platform == "win32", reason="file:// init")
def test_without_sync_replicas_diverge():
    a, b = _run(sync=False)
    assert not torch.equal(a["w"], b["w"]), "control failed: replicas should diverge without averaging"


@pytest.mark.skipif(sys.platform == "win32", reason="file:// init")
def test_with_sync_replicas_identical_and_mean():
    a, b = _run(sync=True)
    assert torch.equal(a["w"], b["w"]), "replicas diverged despite average_head_grads"
    mean = (a["local"] + b["local"]) / 2
    torch.testing.assert_close(a["synced"], mean, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(b["synced"], mean, rtol=1e-6, atol=1e-7)


def test_noop_single_process():
    head = InverseDynamicsHead(embed_dim=8, action_dim=3)
    head(torch.randn(2, 3, 8), torch.randn(2, 3, 8)).sum().backward()
    before = [p.grad.clone() for p in head.parameters()]
    average_head_grads(head, world_size=1)
    assert all(torch.equal(x, p.grad) for x, p in zip(before, head.parameters()))
