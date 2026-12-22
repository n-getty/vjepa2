"""DDP resume must not silently restart Adam; launcher sets the XPU allocator for DDP pretraining."""

import pytest
import torch

from app.vjepa_2_1 import utils as U
from app.vjepa_2_1.hsdp import OptimResumeRefused


def _resume(tmp_path, opt_state, epoch=3, require_optim=True, groups=1):
    modules = [torch.nn.Linear(2, 2) for _ in range(3)]
    path = tmp_path / "latest.pth.tar"
    ckpt = {k: m.state_dict() for k, m in zip(("encoder", "predictor", "target_encoder"), modules)}
    torch.save({**ckpt, "opt": opt_state, "epoch": epoch}, path)
    params = list(modules[0].parameters())
    opt = torch.optim.AdamW([{"params": [p]} for p in params[:groups]])
    return U.load_checkpoint(str(path), *modules, opt, None, require_optim=require_optim)


def test_missing_optimizer_state_refuses(tmp_path, monkeypatch):
    monkeypatch.delenv("VJEPA_ALLOW_COLD_OPTIM", raising=False)
    with pytest.raises(OptimResumeRefused, match="VJEPA_ALLOW_COLD_OPTIM=epoch:3") as e:
        _resume(tmp_path, None)
    assert e.value.vjepa_exit_code == 78


def test_mismatched_groups_refuse(tmp_path, monkeypatch):
    monkeypatch.delenv("VJEPA_ALLOW_COLD_OPTIM", raising=False)
    other = torch.optim.AdamW(torch.nn.Linear(2, 2).parameters()).state_dict()
    with pytest.raises(OptimResumeRefused, match="parameter groups"):
        _resume(tmp_path, other, groups=2)


@pytest.mark.parametrize("consent,ok", [("epoch:3", True), ("epoch:2", False), ("1", False)])
def test_consent_is_bound_to_the_epoch(tmp_path, monkeypatch, consent, ok):
    monkeypatch.setenv("VJEPA_ALLOW_COLD_OPTIM", consent)
    if ok:
        assert _resume(tmp_path, None)[-1] == 3
    else:
        with pytest.raises(OptimResumeRefused):
            _resume(tmp_path, None)


@pytest.mark.parametrize("epoch,require_optim", [(0, True), (3, False)])
def test_fresh_starts_are_not_refused(tmp_path, monkeypatch, epoch, require_optim):
    monkeypatch.delenv("VJEPA_ALLOW_COLD_OPTIM", raising=False)
    assert _resume(tmp_path, None, epoch=epoch, require_optim=require_optim)[-1] == epoch
