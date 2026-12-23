"""WP4 follow-up: multi-step (>=50 AdamW steps) FP32 CPU trajectory, old recompute vs positive reuse,
through the REAL app/vjepa_droid/train.py main() (DDP over a world-size-1 gloo group), aux losses
and ranking active from step 1. Question: does act-rank-loss drift apart systematically, or stay at
rounding level?"""

import csv
import os

import pytest
import torch

import app.vjepa_droid.train as T
import tests.test_ac_instrumentation as H  # noqa: F401  (gloo pg fixture + fake model/data)
from tests.test_ac_instrumentation import _fake_load_pretrained, _pg  # noqa: F401

STEPS = 60
BS, FR, CROP, A = H.BS, H.FRAMES, H.CROP, H.A


class _Loader:
    def __init__(self):
        g = torch.Generator().manual_seed(321)
        self.b = [(torch.randn(BS, 3, FR, CROP, CROP, generator=g), torch.randn(BS, FR - 1, A, generator=g),
                   torch.randn(BS, FR, A, generator=g), torch.zeros(BS, FR, A)) for _ in range(STEPS)]

    def __len__(self):
        return STEPS

    def __iter__(self):
        return iter(self.b)


def _run(folder, monkeypatch, reuse, ckpt, perturb=0.0, lr=1e-3, epochs=1):
    for k in ("VJEPA_EXT_METRICS", "VJEPA_PHASE_TIMING", "VJEPA_AC_SHUFFLE_ACTIONS", "VJEPA_AC_BLIND_ACTIONS",
              "VJEPA_DIST_STRATEGY", "VJEPA_AC_REUSE_POSITIVE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VJEPA_AC_REUSE_POSITIVE", reuse)

    def _model(device, **kw):
        enc, pred = H._fake_init_video_model(device, **kw)
        pred.use_activation_checkpointing = ckpt
        if perturb:
            g = torch.Generator().manual_seed(99)
            with torch.no_grad():
                for p in pred.parameters():
                    p.mul_(1 + perturb * torch.randn(p.shape, generator=g))
        return enc, pred

    monkeypatch.setattr(T, "init_video_model", _model)
    monkeypatch.setattr(T, "init_data", lambda **kw: (_Loader(), H._Sampler()))
    monkeypatch.setattr(T, "init_ac_data", lambda **kw: (_Loader(), H._Sampler()))
    monkeypatch.setattr(T, "load_pretrained", _fake_load_pretrained)
    monkeypatch.setattr(T.mp, "set_start_method", lambda *a, **k: None)
    rec = []
    real_arl = T.action_ranking_loss

    def _arl(*a, **k):
        out = real_arl(*a, **k)
        rec.append(out.item())
        return out

    monkeypatch.setattr(T, "action_ranking_loss", _arl)
    args = H._args(folder)
    args["loss"].update({"aux_warmup_start_iter": 0, "aux_warmup_end_iter": 1, "act_rank_coeff": 0.05,
                         "inv_dyn_coeff": 0.1, "act_rank_negatives": 3})
    args["optimization"].update({"ipe": STEPS, "lr": lr, "start_lr": lr, "final_lr": lr, "epochs": epochs,
                                 "loss_reg_std_mult": None, "clip_grad": 0.2})
    os.makedirs(folder, exist_ok=True)
    T.main(args)
    with open(os.path.join(folder, "log_r0.csv")) as f:
        rows = list(csv.reader(f))[1:]
    # loss, jloss, sloss, inv-dyn, act-rank
    return torch.tensor([[float(r[i]) for i in (2, 13, 14, 15, 16)] for r in rows], dtype=torch.float64), \
        torch.tensor(rec, dtype=torch.float64)


@pytest.mark.parametrize("lr,epochs", [(1e-3, 1), (3e-3, 2)])
def test_reuse_trajectory_vs_rounding_perturbation(tmp_path, monkeypatch, lr, epochs):
    _, old = _run(tmp_path / "old", monkeypatch, "0", True, lr=lr, epochs=epochs)
    _, old2 = _run(tmp_path / "old2", monkeypatch, "0", True, lr=lr, epochs=epochs)
    _, new = _run(tmp_path / "new", monkeypatch, "1", True, lr=lr, epochs=epochs)
    _, pert = _run(tmp_path / "pert", monkeypatch, "0", True, perturb=1e-7, lr=lr, epochs=epochs)
    assert torch.equal(old, old2)
    n = old.numel()
    h = n // 2
    for name, x in (("reuse", new), ("perturb1e-7", pert)):
        d = x - old
        print(f"\n[lr={lr} steps={n}] {name}-old: act-rank old mean(2nd half) {old[h:].mean():.4f}; "
              f"d mean(2nd half) {d[h:].mean():+.3e}  frac>0 {(d[h:] > 0).double().mean():.2f}  "
              f"max|d| {d.abs().max():.3e}  |d| @10/25/50/end "
              f"{[f'{d[min(i, n - 1)].abs().item():.1e}' for i in (10, 25, 50, n - 1)]}")
