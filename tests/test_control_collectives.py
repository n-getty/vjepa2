"""Control-plane collectives (src/utils/distributed.py control_all_reduce) and their HSDP users."""
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_2_1 import hsdp as H
from src.utils import distributed as D


def _worker(rank, world, port, mode, out):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["VJEPA_CONTROL_BACKEND"] = mode
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        cpu = torch.device("cpu")
        s = D.control_all_reduce([rank, 1, 0], dist.ReduceOp.SUM, cpu)
        m = D.control_all_reduce([rank, 0, 7 if rank == 1 else 0], dist.ReduceOp.MAX, cpu)
        gen = H.new_optim_generation(5, cpu)
        ok = H.agree_all_ranks(True, cpu)
        notok = H.agree_all_ranks(rank != 2, cpu)
        out[rank] = (s, m, gen, ok, notok)
    finally:
        D.destroy_distributed()


@pytest.mark.parametrize("mode", ["gloo", "device"])
def test_control_all_reduce_world3_identical_on_every_rank(mode):
    out = mp.Manager().dict()
    port = 31000 + (0 if mode == "gloo" else 7)
    mp.spawn(_worker, args=(3, port, mode, out), nprocs=3, join=True)
    res = dict(out)
    assert set(res) == {0, 1, 2}
    for r in range(3):
        s, m, gen, ok, notok = res[r]
        assert s == [3, 3, 0]
        assert m == [2, 0, 7]
        assert ok is True and notok is False
    gens = {res[r][2] for r in range(3)}
    assert len(gens) == 1 and next(iter(gens)).startswith("e0005-")


def test_control_all_reduce_uninitialized_is_identity():
    assert D.control_all_reduce([4, 0, 1], dist.ReduceOp.SUM) == [4, 0, 1]
    assert H.new_optim_generation(3, torch.device("cpu")).startswith("e0003-")


def test_hsdp_control_paths_do_not_use_device_all_reduce():
    """agree / generation / resume verdict must go through control_all_reduce (device backend is unsafe)."""
    import inspect

    for fn in (H.agree_all_ranks, H.new_optim_generation):
        assert "dist.all_reduce" not in inspect.getsource(fn)
        assert "control_all_reduce" in inspect.getsource(fn)
    src = inspect.getsource(H.load_optim_replica0)
    assert "control_all_reduce(flags" in src
