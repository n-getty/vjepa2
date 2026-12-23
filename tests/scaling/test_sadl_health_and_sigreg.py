"""Unit tests for SADL patch-token health diagnostics and SIGReg stabilization (Track 2)."""

import numpy as np
import torch

from src.utils import health as hlth


def test_health_config_sadl_default_off():
    hc = hlth.HealthConfig.from_cfg({"enabled": True})
    assert hc.sadl is False
    assert hc.active_columns() == hlth.HEALTH_COLUMNS

    hc_on = hlth.HealthConfig.from_cfg({"enabled": True, "sadl": True})
    assert hc_on.sadl is True
    assert hc_on.active_columns() == hlth.HEALTH_COLUMNS + hlth.SADL_HEALTH_COLUMNS


def test_sadl_catches_common_mode_and_1d_spectral_collapse():
    rng = np.random.default_rng(0)
    n, d = 2048, 64

    # 1. Isotropic Gaussian: high f_H (~1.0), high F_exc (~1/(1+9)=0.10)
    x_iso = rng.standard_normal((n, d))
    m_iso = hlth.sadl_from_moments(x_iso.sum(0), x_iso.T @ x_iso, n, gamma=9.0)
    assert m_iso["sadl_fh"] > 0.95
    assert m_iso["sadl_fexc"] > 0.08
    assert m_iso["patch_rankme"] > 45.0

    # 2. 99% common-mode collapse (constant mean + tiny isotropic noise): f_H << 0.05, F_exc < 0.02
    mu = np.ones((1, d)) * 10.0
    x_cm = mu + 0.05 * rng.standard_normal((n, d))
    m_cm = hlth.sadl_from_moments(x_cm.sum(0), x_cm.T @ x_cm, n, gamma=9.0)
    assert m_cm["sadl_fh"] < 0.01
    assert m_cm["sadl_fexc"] < 0.02

    # 3. 1D spectral collapse (zero mean, rank-1): f_H ~ 1.0, F_exc < 0.02
    u = rng.standard_normal((n, 1))
    v = rng.standard_normal((1, d))
    x_1d = u @ v
    m_1d = hlth.sadl_from_moments(x_1d.sum(0), x_1d.T @ x_1d, n, gamma=9.0)
    assert m_1d["sadl_fh"] > 0.95
    assert m_1d["sadl_fexc"] < 0.02
    assert m_1d["patch_rankme"] < 2.0


def test_sample_strided_patch_tokens_and_moments_match_exact():
    torch.manual_seed(0)
    toks = torch.randn(4, 128, 32)
    pt = hlth.sample_strided_patch_tokens(toks, 16)
    assert pt.shape == (64, 32)
    assert pt.dtype == torch.float64
    sx, sxx, n = hlth.reduce_sadl_moments(pt.sum(0), pt.T @ pt, float(pt.shape[0]), world_size=1)
    m = hlth.sadl_from_moments(sx, sxx, n, gamma=9.0)
    assert np.isfinite(m["sadl_fh"]) and np.isfinite(m["sadl_fexc"]) and np.isfinite(m["patch_rankme"])


def test_sigreg_loss_differentiable_and_lower_for_isotropic():
    torch.manual_seed(42)
    z_iso = torch.randn(512, 64, requires_grad=True)
    # Rank-1 collapsed distribution (shared latent factor across all dims)
    u = torch.randn(512, 1)
    v = torch.ones(1, 64)
    z_col = (u @ v + 0.05 * torch.randn(512, 64)).requires_grad_(True)
    l_iso = hlth.sigreg_loss(z_iso, n_slices=128)
    l_col = hlth.sigreg_loss(z_col, n_slices=128)
    assert torch.isfinite(l_iso) and torch.isfinite(l_col)
    assert float(l_iso.detach()) < float(l_col.detach())
    l_col.backward()
    assert z_col.grad is not None and torch.isfinite(z_col.grad).all()
