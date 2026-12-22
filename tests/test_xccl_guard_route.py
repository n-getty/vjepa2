import torch
import torch.distributed as dist

from src.utils import distributed, step_guard


def test_xccl_guard_defaults_to_device_backend(monkeypatch):
    monkeypatch.delenv('VJEPA_CONTROL_BACKEND', raising=False)
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 24)
    monkeypatch.setattr(dist, 'get_backend', lambda: 'xccl')
    calls = []

    def reduce(tensor, op, group=None):
        calls.append(group)
        assert op == dist.ReduceOp.MAX
        tensor[0] = 1

    monkeypatch.setattr(dist, 'all_reduce', reduce)
    flags = torch.tensor([0, 0, 1], dtype=torch.int32)
    assert step_guard.global_rejections(flags) == ((True, False, True), (False, False, True))
    assert calls == [None]


def test_xccl_guard_uses_host_verdict_when_gloo_fallback_enabled(monkeypatch):
    monkeypatch.setenv('VJEPA_CONTROL_BACKEND', 'gloo')
    monkeypatch.setattr(dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(dist, 'get_world_size', lambda: 24)
    monkeypatch.setattr(dist, 'get_backend', lambda: 'xccl')
    group = object()
    monkeypatch.setattr(distributed, 'control_group', lambda: group)
    calls = []

    def reduce(tensor, op, group=None):
        calls.append(group)
        assert op == dist.ReduceOp.MAX
        if group is not None:
            assert tensor.device.type == 'cpu'
            tensor[1] = 1

    monkeypatch.setattr(dist, 'all_reduce', reduce)
    flags = torch.tensor([0, 0, 1], dtype=torch.int32)
    assert step_guard.global_rejections(flags) == ((False, True, True), (False, False, True))
    assert calls == [group]
