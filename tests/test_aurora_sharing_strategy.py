"""Tests for Aurora multiprocessing sharing strategy configuration (prevents post-XCCL fork corruption)."""
import torch

from app import main_dist_aurora as launcher


def test_default_sharing_strategy_is_file_descriptor(monkeypatch):
    monkeypatch.delenv("VJEPA_MP_SHARING_STRATEGY", raising=False)
    seen = []
    monkeypatch.setattr(torch.multiprocessing, "set_sharing_strategy", lambda s: seen.append(s))
    strategy = launcher._configure_mp_sharing_strategy()
    assert strategy == "file_descriptor"
    assert seen == ["file_descriptor"]


def test_file_system_strategy_prewarms_shm_before_xccl(monkeypatch):
    monkeypatch.setenv("VJEPA_MP_SHARING_STRATEGY", "file_system")
    monkeypatch.delenv("VJEPA_SHM_PREWARM", raising=False)
    seen = []
    shared = []
    monkeypatch.setattr(torch.multiprocessing, "set_sharing_strategy", lambda s: seen.append(s))
    orig_share = torch.Tensor.share_memory_

    def _track_share(self):
        shared.append(self.numel())
        return orig_share(self)

    monkeypatch.setattr(torch.Tensor, "share_memory_", _track_share)
    strategy = launcher._configure_mp_sharing_strategy()
    assert strategy == "file_system"
    assert seen == ["file_system"]
    assert shared == [4]
    assert launcher._SHM_PREWARM_TENSOR is not None
