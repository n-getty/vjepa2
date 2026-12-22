"""agree_all_ranks: True iff every rank's flag is True (MAX-of-failure form; see hsdp.py docstring)."""
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_2_1 import hsdp as H


def _worker(rank, world, port, flags, out):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        out[rank] = H.agree_all_ranks(flags[rank], torch.device("cpu"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "flags,want",
    [((True, True, True), True), ((True, False, True), False), ((False, False, False), False), ((True, True, False), False)],
)
def test_agree_all_ranks_world3(flags, want):
    out = mp.Manager().dict()
    port = 29000 + (abs(hash(flags)) % 2000)
    mp.spawn(_worker, args=(3, port, flags, out), nprocs=3, join=True)
    assert dict(out) == {0: want, 1: want, 2: want}


def test_agree_all_ranks_single_process():
    assert H.agree_all_ranks(True, torch.device("cpu")) is True
    assert H.agree_all_ranks(False, torch.device("cpu")) is False


def test_no_min_reduction_in_hsdp_module():
    src = open(H.__file__).read()
    assert "ReduceOp.MIN" not in src
