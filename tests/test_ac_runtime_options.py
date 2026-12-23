"""WP7 opt-in AC runtime options (app/vjepa_droid/runtime_options.py).

Every knob is default OFF and the default must reproduce today's behaviour exactly:
  * VJEPA_AC_GRAD_NORM       legacy (default) | fp64 | reuse   -- grad-norm diagnostics
  * VJEPA_DDP_BUCKET_MB      25 (default)                       -- already existed; now via helper
  * VJEPA_DDP_GRAD_AS_BUCKET_VIEW=1                             -- DDP gradient_as_bucket_view
  * VJEPA_DDP_BF16_COMPRESS=1                                   -- bf16 gradient COMPRESSION hook
                                                                   (not autocast; same torch hook as
                                                                   the P trainer's VJEPA_BF16_COMM)
  * VJEPA_AC_CKPT_EVERY=k    1 (default = every block)          -- AC predictor selective recompute
"""
import os
import re
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from app.vjepa_droid import runtime_options as ro
from src.models.ac_predictor import VisionTransformerPredictorAC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- grad-norm diagnostics
def _legacy_fp64(params):
    """Verbatim copy of the pre-WP7 trainer expression (one host sync per parameter)."""
    return sum(float(torch.linalg.vector_norm(p.grad.double()) ** 2) for p in params) ** 0.5


def _model_with_grads(seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 8))
    m(torch.randn(4, 16)).pow(2).sum().backward()
    return m


def test_grad_norm_mode_default_is_legacy_and_validates():
    assert ro.grad_norm_mode({}) == "legacy"
    for v in ("legacy", "fp64", "reuse"):
        assert ro.grad_norm_mode({"VJEPA_AC_GRAD_NORM": v}) == v
    with pytest.raises(ValueError):
        ro.grad_norm_mode({"VJEPA_AC_GRAD_NORM": "fast"})


def test_fp64_norm_matches_legacy_and_stays_on_device():
    params = list(_model_with_grads().parameters())
    n = ro.fp64_grad_norm(params)
    assert isinstance(n, torch.Tensor) and n.dim() == 0 and n.dtype == torch.float64  # ONE extraction left
    assert abs(float(n) - _legacy_fp64(params)) <= 1e-12 * _legacy_fp64(params)
    assert f"{float(n):.4f}" == f"{_legacy_fp64(params):.4f}"


def test_fp64_norm_zeros_missing_and_empty():
    m = _model_with_grads()
    ps = list(m.parameters())
    for p in ps:
        p.grad.zero_()
    assert float(ro.fp64_grad_norm(ps)) == 0.0
    m = _model_with_grads()
    ps = list(m.parameters())
    ps[0].grad = None  # missing grad is skipped, not an error
    present = [p for p in ps if p.grad is not None]
    assert abs(float(ro.fp64_grad_norm(ps)) - _legacy_fp64(present)) <= 1e-12 * _legacy_fp64(present)
    assert float(ro.fp64_grad_norm([])) == 0.0


def _grads(params):
    return [p.grad.clone() for p in params]


@pytest.mark.parametrize("mode", ["fp64", "reuse"])
@pytest.mark.parametrize("clip", [None, 0.05, 1e6])
@pytest.mark.parametrize("log_now", [True, False])
def test_clip_and_grad_norm_equals_legacy_sequence(mode, clip, log_now):
    """Clipped grads are bit-identical to legacy (norm log -> clip_grad_norm_); logged value matches FP64."""
    ref = list(_model_with_grads().parameters())
    ref_norm = _legacy_fp64(ref)
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(ref, max_norm=clip)
    cand = list(_model_with_grads().parameters())
    got = ro.clip_and_grad_norm(cand, clip_grad=clip, log_now=log_now, mode=mode)
    for a, b in zip(_grads(ref), _grads(cand)):
        assert torch.equal(a, b)
    if not log_now:
        assert got is None
    else:
        assert isinstance(got, float)
        rtol = 1e-12 if (mode == "fp64" or clip is None) else 1e-6  # reuse = clip's fp32 pre-clip norm
        assert abs(got - ref_norm) <= rtol * ref_norm
        assert f"{got:.4f}" == f"{ref_norm:.4f}"


def test_reuse_returns_pre_clip_norm_not_post_clip():
    cand = list(_model_with_grads().parameters())
    pre = _legacy_fp64(cand)
    got = ro.clip_and_grad_norm(cand, clip_grad=pre / 10, log_now=True, mode="reuse")
    assert abs(got - pre) <= 1e-6 * pre
    assert abs(_legacy_fp64(cand) - pre / 10) <= 1e-5 * pre  # grads really were clipped


def test_trainer_wires_grad_norm_mode_and_keeps_hsdp_and_legacy_paths():
    src = open(os.path.join(ROOT, "app/vjepa_droid/train.py")).read()
    assert "grad_norm_mode(" in src and "clip_and_grad_norm(" in src
    assert "clip_grad_norm_hsdp(" in src  # HSDP joint clip untouched
    assert "sum(float(torch.linalg.vector_norm(p.grad.double()) ** 2)" in src  # legacy default kept


# --------------------------------------------------------------------------- DDP kwargs / hooks
def test_ddp_kwargs_default_is_exactly_todays():
    assert ro.ddp_wrap_kwargs({}) == {"bucket_cap_mb": 25}


def test_ddp_kwargs_knobs():
    kw = ro.ddp_wrap_kwargs({"VJEPA_DDP_BUCKET_MB": "64", "VJEPA_DDP_GRAD_AS_BUCKET_VIEW": "1"})
    assert kw == {"bucket_cap_mb": 64, "gradient_as_bucket_view": True}
    assert ro.ddp_wrap_kwargs({"VJEPA_DDP_GRAD_AS_BUCKET_VIEW": "0"}) == {"bucket_cap_mb": 25}


class _HookRecorder:
    def __init__(self):
        self.calls = []

    def register_comm_hook(self, state, hook):
        self.calls.append((state, hook))


def test_bf16_hook_registered_only_when_enabled():
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

    r = _HookRecorder()
    assert ro.maybe_register_bf16_compress(r, {}) is False
    assert ro.maybe_register_bf16_compress(r, {"VJEPA_DDP_BF16_COMPRESS": "0"}) is False
    assert ro.maybe_register_bf16_compress(r, {"VJEPA_BF16_COMM": "1"}) is False  # P knob does not leak in
    assert r.calls == []
    assert ro.maybe_register_bf16_compress(r, {"VJEPA_DDP_BF16_COMPRESS": "1"}) is True
    assert r.calls == [(None, default_hooks.bf16_compress_hook)]  # the P trainer's hook, not a fork


def test_trainer_predictor_ddp_keeps_find_unused_true():
    src = open(os.path.join(ROOT, "app/vjepa_droid/train.py")).read()
    m = re.search(r"predictor = DistributedDataParallel\((.*?)\n\s*\)", src, re.S)
    assert m, "predictor DDP wrap not found"
    assert "find_unused_parameters=True" in m.group(1)
    assert "ddp_wrap_kwargs(" in src and "maybe_register_bf16_compress(" in src


class _Net(torch.nn.Module):
    """Two layers plus a never-used one (exercises find_unused_parameters=True)."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(64, 64)
        self.b = torch.nn.Linear(64, 8)
        self.unused = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def _ddp_worker(rank, world, init_file, env, out):
    from torch.nn.parallel import DistributedDataParallel

    os.environ.update(env)
    if not torch.xpu.is_available():
        # torch refuses bf16_compress_hook unless CUDA+NCCL or XPU+XCCL (a __name__ check in
        # _check_comm_hook). Lift ONLY that platform gate so the real hook runs over gloo on CPU.
        DistributedDataParallel._check_comm_hook = lambda self, hook: None
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    torch.manual_seed(0)
    net = _Net()
    ddp = DistributedDataParallel(net, find_unused_parameters=True, **ro.ddp_wrap_kwargs(os.environ))
    ro.maybe_register_bf16_compress(ddp, os.environ)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.1)
    g = torch.Generator().manual_seed(100 + rank)
    steps = []
    for _ in range(3):
        ddp(torch.randn(8, 64, generator=g)).pow(2).mean().backward()
        steps.append({n: (None if p.grad is None else p.grad.clone()) for n, p in net.named_parameters()})
        opt.step()
        opt.zero_grad()  # set_to_none=True (torch default), as StepEnd does
    w = {n: p.detach().clone() for n, p in net.named_parameters()}
    torch.save({"grads": steps, "w": w}, f"{out}.{rank}")
    dist.destroy_process_group()


def _run_ddp(env):
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(_ddp_worker, args=(2, os.path.join(d, "init"), env, os.path.join(d, "r")), nprocs=2, join=True)
        return torch.load(os.path.join(d, "r.0"))


@pytest.fixture(scope="module")
def ddp_default():
    return _run_ddp({})


@pytest.mark.skipif(sys.platform == "win32", reason="file:// init")
@pytest.mark.parametrize(
    "env",
    [
        {"VJEPA_DDP_BUCKET_MB": "1"},
        {"VJEPA_DDP_BUCKET_MB": "128"},
        {"VJEPA_DDP_GRAD_AS_BUCKET_VIEW": "1"},
        {"VJEPA_DDP_GRAD_AS_BUCKET_VIEW": "1", "VJEPA_DDP_BUCKET_MB": "1"},
    ],
)
def test_bucket_knobs_fp32_grads_and_weights_identical(ddp_default, env):
    got = _run_ddp(env)
    for s_ref, s_got in zip(ddp_default["grads"], got["grads"]):
        for n in s_ref:
            # zeroing semantics: an unused param's grad stays None (not a zero bucket view) after
            # set_to_none, so AdamW weight decay/moments never touch it -- same as default.
            assert (s_ref[n] is None) == (s_got[n] is None), n
            if s_ref[n] is not None:
                assert torch.equal(s_ref[n], s_got[n]), n
    for n in ddp_default["w"]:
        assert torch.equal(ddp_default["w"][n], got["w"][n]), n


@pytest.mark.skipif(sys.platform == "win32", reason="file:// init")
def test_bf16_compress_finite_and_bounded_error(ddp_default):
    got = _run_ddp({"VJEPA_DDP_BF16_COMPRESS": "1"})
    g_ref, g_got = ddp_default["grads"][0], got["grads"][0]  # same weights at step 0 -> pure comm error
    differs = False
    for n, ref in g_ref.items():
        if ref is None:
            assert g_got[n] is None
            continue
        assert torch.isfinite(g_got[n]).all(), n
        rel = (g_got[n] - ref).norm() / ref.norm().clamp_min(1e-30)
        assert rel < 1e-2, (n, float(rel))  # bf16 has 8 mantissa bits: ~2^-9 per element
        differs |= not torch.equal(g_got[n], ref)
    assert differs, "bf16 hook appears inactive (grads bit-identical to fp32 allreduce)"


# --------------------------------------------------------------------------- selective recompute
def test_ckpt_every_parse():
    assert ro.ac_ckpt_every({}) == 1
    assert ro.ac_ckpt_every({"VJEPA_AC_CKPT_EVERY": "3"}) == 3
    for bad in ("0", "-1", "x", "1.5"):
        with pytest.raises(ValueError):
            ro.ac_ckpt_every({"VJEPA_AC_CKPT_EVERY": bad})


def _tiny_pred(ckpt):
    torch.manual_seed(0)
    return VisionTransformerPredictorAC(
        img_size=16, patch_size=8, num_frames=3, tubelet_size=1, embed_dim=32, predictor_embed_dim=32,
        depth=4, num_heads=2, action_embed_dim=7, use_rope=True, is_frame_causal=True,
        use_activation_checkpointing=ckpt,
    )


def _fwd_bwd(model):
    g = torch.Generator().manual_seed(1)
    B, T = 2, 3
    x = torch.randn(B, T * model.grid_height * model.grid_width, 32, generator=g)
    a, s = torch.randn(B, T, 7, generator=g), torch.randn(B, T, 7, generator=g)
    out = model(x, a, s)
    out.pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_predictor_default_ckpt_every_is_one():
    assert _tiny_pred(True).activation_checkpoint_every == 1


@pytest.mark.parametrize("k", [2, 3, 4, 7])
def test_ckpt_every_k_outputs_and_grads_identical_fp32(k):
    ref_out, ref_g = _fwd_bwd(_tiny_pred(True))
    m = _tiny_pred(True)
    m.activation_checkpoint_every = k
    out, g = _fwd_bwd(m)
    assert torch.equal(out, ref_out)
    assert ref_g.keys() == g.keys()
    for n in ref_g:
        assert torch.equal(ref_g[n], g[n]), n


@pytest.mark.parametrize("k,expected", [(1, 4), (2, 2), (3, 2), (4, 1), (7, 1)])
def test_ckpt_every_k_checkpoints_blocks_0_mod_k(monkeypatch, k, expected):
    calls = []
    real = torch.utils.checkpoint.checkpoint

    def spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)
    m = _tiny_pred(True)
    m.activation_checkpoint_every = k
    _fwd_bwd(m)
    assert len(calls) == expected


def test_ckpt_every_ignored_when_checkpointing_off(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda *a, **kw: calls.append(1))
    m = _tiny_pred(False)
    m.activation_checkpoint_every = 2
    _fwd_bwd(m)
    assert calls == []


def test_trainer_sets_ckpt_every_from_env():
    src = open(os.path.join(ROOT, "app/vjepa_droid/train.py")).read()
    assert "_ckpt_every = ac_ckpt_every()" in src
    assert "predictor.activation_checkpoint_every = _ckpt_every" in src


# --------------------------------------------------------------------------- per-step peak memory (ext only)
class FakeMem:
    """Stands in for the device memory API: records every call."""

    def __init__(self, reserved=7 << 30, allocated=5 << 30, total=64 << 30):
        self.calls = []
        self.r, self.a, self.t = reserved, allocated, total

    def reset(self):
        self.calls.append("reset")

    def peak_reserved(self):
        self.calls.append("peak_reserved")
        return self.r

    def peak_allocated(self):
        self.calls.append("peak_allocated")
        return self.a

    def total(self):
        self.calls.append("total")
        return self.t


def test_mem_peaks_off_makes_no_device_calls():
    api = FakeMem()
    mp_ = ro.StepMemPeaks(on=False, api=api)
    mp_.start()
    assert mp_.fields() == {} and mp_.startup_fields() == {}
    assert api.calls == []


def test_mem_peaks_on_fields_and_reset_per_step():
    api = FakeMem()
    m = ro.StepMemPeaks(on=True, api=api)
    assert m.startup_fields() == {"device_total_memory_b": 64 << 30}
    m.start()
    assert api.calls.count("reset") == 1
    assert m.fields() == {"mem_peak_reserved_b": 7 << 30, "mem_peak_allocated_b": 5 << 30}


def test_mem_peaks_on_cpu_fields_null():
    m = ro.StepMemPeaks(on=True, api=None)
    m.start()
    assert m.fields() == {"mem_peak_reserved_b": None, "mem_peak_allocated_b": None}
    assert m.startup_fields() == {"device_total_memory_b": None}
    assert m.max_allocated_since_start() == 0


def test_mem_peaks_keeps_cumulative_max_for_legacy_log():
    """Per-step resets must not shrink the legacy [mem:] (max allocated since start) value."""
    api = FakeMem(allocated=9)
    m = ro.StepMemPeaks(on=True, api=api)
    m.start()  # folds the pre-reset peak (9) before resetting
    api.a = 4  # later steps peak lower
    m.start()
    assert m.max_allocated_since_start() == 9
    api.a = 12
    assert m.max_allocated_since_start() == 12


def test_device_mem_api_none_on_cpu():
    assert ro.device_mem_api(torch.device("cpu")) is None


# --------------------------------------------------------------------------- review fixes
@pytest.mark.parametrize("mode", ["fp64", "reuse"])
@pytest.mark.parametrize("clip", [None, 0.05])
def test_gn_calib_mark_fires_before_clip(monkeypatch, mode, clip):
    """Legacy phase boundary: norm -> gn_calib_done -> clip (clip time must not land in grad_norm_calib)."""
    order = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(*a, **kw):
        order.append("clip")
        return real(*a, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    params = list(_model_with_grads().parameters())
    ro.clip_and_grad_norm(params, clip_grad=clip, log_now=True, mode=mode, mark=order.append)
    assert order == (["gn_calib_done", "clip"] if clip is not None else ["gn_calib_done"])


def test_hsdp_grad_norm_fallback_note():
    assert ro.hsdp_grad_norm_note("legacy", "hsdp") is None
    assert ro.hsdp_grad_norm_note("fp64", "ddp") is None
    for m in ("fp64", "reuse"):
        msg = ro.hsdp_grad_norm_note(m, "hsdp")
        assert msg and m in msg and "legacy" in msg


def test_trainer_wires_review_fixes():
    src = open(os.path.join(ROOT, "app/vjepa_droid/train.py")).read()
    assert "hsdp_grad_norm_note(_gn_mode, dist_strategy)" in src
    assert "mark=_fmark" in src
