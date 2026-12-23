"""WP1 AC instrumentation: zero-behavior-change contract for app/vjepa_droid/train.py.

Runs the REAL trainer main() end-to-end on CPU with a tiny encoder/predictor,
a synthetic in-memory loader and a world-size-1 gloo process group (so the
DDP wrap, the loss-spike guard's all_reduce and the head-grad all_reduce all
execute for real). Only model construction, data and pretrained loading are
stubbed; train_step, the guard, clipping, the optimizer and save_checkpoint are
the shipped code.

What this CANNOT cover on a login node: PhaseTimer is disabled without an
accelerator, so device-event phase values (and their overhead with timing on
vs off) are XPU-only. Here `phases` is null and the legacy timing columns are
-1, exactly as before the change.
"""

import csv
import json
import os

import pytest
import torch
import torch.distributed as dist

import app.vjepa_droid.train as T
from src.models.ac_predictor import vit_ac_predictor
from src.models.vision_transformer import VisionTransformer

CROP, PATCH, FRAMES, BS, A = 64, 16, 4, 2, 7
IPE = 4

LEGACY_HEADER = [
    "epoch", "itr", "loss", "iter-time(ms)", "gpu-time(ms)", "dataload-time(ms)",
    "fwd-target-ms", "fwd-context-ms", "backward-ms", "opt-step-ms", "ema-ms",
    "l0-free-mib", "l0-ext-mib", "jloss", "sloss", "inv-dyn-loss", "act-rank-loss", "ema-m",
]


@pytest.fixture(scope="module", autouse=True)
def _pg(tmp_path_factory):
    if not dist.is_initialized():
        f = tmp_path_factory.mktemp("pg") / "store"
        dist.init_process_group("gloo", init_method=f"file://{f}", rank=0, world_size=1)
    yield


class _Sampler:
    def set_epoch(self, e):
        pass


class _Loader:
    def __init__(self):
        g = torch.Generator().manual_seed(123)
        self.batches = [
            (
                torch.randn(BS, 3, FRAMES, CROP, CROP, generator=g),
                torch.randn(BS, FRAMES - 1, A, generator=g),
                torch.randn(BS, FRAMES, A, generator=g),
                torch.zeros(BS, FRAMES, A),
            )
            for _ in range(IPE)
        ]

    def __len__(self):
        return IPE

    def __iter__(self):
        return iter(self.batches)


def _fake_init_video_model(device, **kw):
    enc = VisionTransformer(
        img_size=CROP, patch_size=PATCH, num_frames=FRAMES, tubelet_size=2,
        embed_dim=48, depth=2, num_heads=4, uniform_power=True,
    )
    pred = vit_ac_predictor(
        img_size=CROP, patch_size=PATCH, num_frames=FRAMES, tubelet_size=1,
        embed_dim=48, predictor_embed_dim=48, depth=2, num_heads=4,
        action_embed_dim=A, use_extrinsics=False, is_frame_causal=True,
    )
    return enc.to(device), pred.to(device)


def _fake_init_data(**kw):
    return _Loader(), _Sampler()


def _fake_load_pretrained(r_path, encoder, predictor, target_encoder, **kw):
    return encoder, predictor, target_encoder


def _args(folder):
    return {
        "folder": str(folder),
        "meta": {"dtype": "float32", "seed": 0, "pretrain_checkpoint": "unused.pt"},
        "model": {"model_name": "tiny", "pred_depth": 2, "pred_embed_dim": 48, "action_embed_dim": A},
        "data": {
            "datasets": ["unused"], "dataset_fpcs": [FRAMES], "batch_size": BS, "tubelet_size": 2,
            "fps": 4, "crop_size": CROP, "patch_size": PATCH, "num_workers": 0,
        },
        "data_aug": {},
        "loss": {
            "loss_exp": 1.0, "normalize_reps": True, "auto_steps": 2,
            "inv_dyn_coeff": 0.1, "act_rank_coeff": 0.1, "act_rank_negatives": 1, "act_rank_coherent": True,
        },
        "optimization": {
            "ipe": IPE, "weight_decay": 0.04, "final_weight_decay": 0.04, "epochs": 1, "anneal": 0,
            "warmup": 1, "start_lr": 1e-4, "lr": 1e-4, "final_lr": 1e-4, "clip_grad": 1.0,
            "log_grad_norm": True,
            # Huge negative multiplier: once the guard arms (len(trailing) > 2,
            # i.e. at step 3) every loss is "above the bound" -> deterministic
            # spike rejection of the last step, after three accepted steps.
            "loss_reg_std_mult": -1e6, "loss_reg_num_tracking_steps": 4,
        },
    }


def _run(folder, monkeypatch, ext=None, phase_timing=None, reuse=None, env=None):
    for k in ("VJEPA_EXT_METRICS", "VJEPA_PHASE_TIMING", "VJEPA_AC_SHUFFLE_ACTIONS", "VJEPA_AC_BLIND_ACTIONS",
              "VJEPA_DIST_STRATEGY", "VJEPA_AC_REUSE_POSITIVE"):
        monkeypatch.delenv(k, raising=False)
    if reuse is not None:
        monkeypatch.setenv("VJEPA_AC_REUSE_POSITIVE", reuse)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    if ext is not None:
        monkeypatch.setenv("VJEPA_EXT_METRICS", ext)
    if phase_timing is not None:
        monkeypatch.setenv("VJEPA_PHASE_TIMING", phase_timing)
    monkeypatch.setattr(T, "init_video_model", _fake_init_video_model)
    monkeypatch.setattr(T, "init_data", _fake_init_data)
    monkeypatch.setattr(T, "init_ac_data", _fake_init_data)
    monkeypatch.setattr(T, "load_pretrained", _fake_load_pretrained)
    # main() calls mp.set_start_method("spawn") process-wide; keep it from leaking into
    # later tests in the same pytest process (num_workers=0 here, so it is irrelevant).
    monkeypatch.setattr(T.mp, "set_start_method", lambda *a, **k: None)
    os.makedirs(folder, exist_ok=True)
    T.main(_args(folder))
    with open(os.path.join(folder, "log_r0.csv")) as f:
        rows = list(csv.reader(f))
    return rows


def _records(folder):
    p = os.path.join(folder, "metrics_v1_r0.jsonl")
    with open(p) as f:
        return [json.loads(line) for line in f]


def _pred_state(folder):
    ck = torch.load(os.path.join(folder, "latest.pt"), map_location="cpu", weights_only=False)
    return ck["predictor"]


def test_legacy_csv_header_unchanged_and_no_metrics_file_by_default(tmp_path, monkeypatch):
    rows = _run(tmp_path / "off", monkeypatch)
    assert rows[0] == LEGACY_HEADER
    assert len(rows) == 1 + IPE
    # Timing columns keep their -1 "not measured" behaviour off-accelerator.
    for r in rows[1:]:
        assert [r[i] for i in range(6, 11)] == ["-1"] * 5
    assert not any(n.startswith("metrics_v") for n in os.listdir(tmp_path / "off"))


def test_ext_step_records_accept_and_spike_reject(tmp_path, monkeypatch):
    _run(tmp_path / "on", monkeypatch, ext="1")
    recs = _records(tmp_path / "on")
    steps = [r for r in recs if r["kind"] == "step"]
    assert [s["itr"] for s in steps] == list(range(IPE))
    assert [s["step"] for s in steps] == list(range(IPE))
    assert [s["accepted"] for s in steps] == [True, True, True, False]
    assert [s["reject"] for s in steps] == [[], [], [], ["spike"]]
    for s in steps:
        assert s["clips_local"] == BS
        assert s["t1"] >= s["t0"]
        assert isinstance(s["lr"], float) and isinstance(s["wd"], float)
        assert s["ema_m"] is None  # no EMA configured: absent, never -1
        assert s["phases"] is None  # no accelerator -> not resolved
        # 1 teacher-forced + 1 rollout step (auto_steps=2) + 1 negative ranking forward; the positive
        # is REUSED from z_tf (DEFAULT ON since 2026-12-20; the =0 kill switch is covered by
        # test_positive_reuse_e2e_matches_kill_switch) -- except at iter 0, where the aux ramp lambda
        # is 0 and ranking does not run. The predictor is DDP-wrapped, so this also proves the hook
        # counts through DDP.
        expect, reused = (2, 0) if s["itr"] == 0 else (3, 1)
        assert s["counts"] == {"predictor_calls": expect, "positive_reused": reused, "microbatches": 1}
    names = [r["name"] for r in recs if r["kind"] == "event"]
    for a, b in [("load_start", "load_done"), ("load_done", "first_step"), ("first_step", "save_start"),
                 ("save_start", "save_done"), ("save_done", "teardown")]:
        assert names.index(a) < names.index(b), names
    assert names.count("first_step") == 1


def test_loss_and_updates_unchanged_with_instrumentation_toggled(tmp_path, monkeypatch):
    base = _run(tmp_path / "a", monkeypatch)
    on = _run(tmp_path / "b", monkeypatch, ext="1")
    off = _run(tmp_path / "c", monkeypatch, ext="1", phase_timing="0")
    # Loss columns (loss, jloss, sloss, inv-dyn, act-rank, ema-m) bit-identical.
    cols = [0, 1, 2, 13, 14, 15, 16, 17]
    pick = lambda rows: [[r[i] for i in cols] for r in rows[1:]]  # noqa: E731
    assert pick(base) == pick(on) == pick(off)
    assert sum(s["accepted"] for s in _records(tmp_path / "b") if s["kind"] == "step") == 3
    assert sum(s["accepted"] for s in _records(tmp_path / "c") if s["kind"] == "step") == 3
    sa, sb, sc = _pred_state(tmp_path / "a"), _pred_state(tmp_path / "b"), _pred_state(tmp_path / "c")
    for k in sa:
        assert torch.equal(sa[k], sb[k]) and torch.equal(sa[k], sc[k]), k


def test_phase_timer_opt_out_env():
    assert T._phase_timing_enabled() is True
    os.environ["VJEPA_PHASE_TIMING"] = "0"
    try:
        assert T._phase_timing_enabled() is False
    finally:
        del os.environ["VJEPA_PHASE_TIMING"]


# ---------------------------------------------------------------------------
# Enabled-timer path (CPU has no device events, so stub PhaseTimer).
# ---------------------------------------------------------------------------

LEGACY_MARKS = ["start", "fwd_target_done", "fwd_context_done", "backward_done", "opt_step_done", "ema_done"]
LEGACY_COLS = {6: ("start", "fwd_target_done"), 7: ("fwd_target_done", "fwd_context_done"),
               8: ("fwd_context_done", "backward_done"), 9: ("backward_done", "opt_step_done"),
               10: ("opt_step_done", "ema_done")}


class _FakeTimer:
    """Enabled PhaseTimer stand-in: mark i happens at fake time 10*i ms, so a span's value
    encodes exactly which two marks bound it."""

    instances = []

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.names = []
        _FakeTimer.instances.append(self)

    def mark(self, name):
        if self.enabled:
            self.names.append(name)

    def _t(self, name):
        return 10.0 * (len(self.names) - 1 - self.names[::-1].index(name))

    def spans(self, pairs, default=-1.0):
        out = {}
        for label, a, b in pairs:
            ok = self.enabled and a in self.names and b in self.names
            out[label] = self._t(b) - self._t(a) if ok else default
        return out

    def to_dict(self):  # the old API; must no longer be what feeds the CSV
        raise AssertionError("legacy columns must come from spans() over the frozen boundaries")


def _run_fake(folder, monkeypatch, **kw):
    _FakeTimer.instances = []
    monkeypatch.setattr(T, "PhaseTimer", _FakeTimer)
    rows = _run(folder, monkeypatch, **kw)
    return rows, list(_FakeTimer.instances)


def test_enabled_timer_default_path_records_only_legacy_marks(tmp_path, monkeypatch):
    rows, timers = _run_fake(tmp_path / "f0", monkeypatch)
    assert len(timers) == IPE
    for t, r in zip(timers, rows[1:]):
        assert t.names == LEGACY_MARKS  # no fine marks with ext off
        assert [r[i] for i in range(6, 11)] == ["10"] * 5


def ph_null(rec, keys):
    return all(rec["phases"].get(k) is None for k in keys)


def test_enabled_timer_ext_on_fine_marks_and_same_legacy_boundaries(tmp_path, monkeypatch):
    rows, timers = _run_fake(tmp_path / "f1", monkeypatch, ext="1")
    steps = [s for s in _records(tmp_path / "f1") if s["kind"] == "step"]
    for t, r, s in zip(timers, rows[1:], steps):
        assert [n for n in t.names if n in LEGACY_MARKS] == LEGACY_MARKS
        assert {"ctx_enc_done", "pred_tf_done", "loss_main_done", "bwd_start"} <= set(t.names)
        # WP2: guard/clip marks fire inside StepEnd's clip callback -> ACCEPTED steps only.
        if s["accepted"]:
            assert {"guard_done", "gn_calib_done", "clip_done"} <= set(t.names)
        else:
            assert not ({"guard_done", "clip_done"} & set(t.names))
            assert ph_null(s, ("guard_allreduce", "clip", "opt_step"))
        for col, (a, b) in LEGACY_COLS.items():
            assert int(r[col]) == int(t._t(b) - t._t(a)), (col, t.names)
        ph = s["phases"]
        assert ph is not None and ph["step_total"] == sum(int(r[i]) for i in range(6, 11))
        assert ph["pred_teacher_forced"] > 0 and ph["pred_rollout"] > 0 and ph["backward"] > 0
        if s["itr"] == 0:  # aux lambda 0: aux work absent, reported null (not ~0)
            assert ph["inv_dyn"] is None and ph["act_rank"] is None
        else:
            assert "act_rank_pos_done" in t.names and "act_rank_neg_done" in t.names
            # Default (reuse ON): no positive forward ran, so its span is null (not ~0).
            assert ph["act_rank_pos"] is None and ph["act_rank_neg"] > 0
        assert s["t0"] <= s["t1"] and "t_iter0" not in s
        assert s["physical_batch"] == BS and s["true_accum"] == 1


def test_phase_timing_opt_out_records_nothing(tmp_path, monkeypatch):
    rows, timers = _run_fake(tmp_path / "f2", monkeypatch, ext="1", phase_timing="0")
    assert all(t.names == [] and not t.enabled for t in timers)
    assert all([r[i] for i in range(6, 11)] == ["-1"] * 5 for r in rows[1:])
    assert all(s["phases"] is None for s in _records(tmp_path / "f2") if s["kind"] == "step")


# ---------------------------------------------------------------------------
# fp16 GradScaler skip -> accepted=False, reject other:scaler_skip
# ---------------------------------------------------------------------------


class _FakeScaler:
    """Mimics GradScaler: on the chosen attempt, step() skips the optimizer and update()
    backs the scale off, as a real scaler does on inf/nan gradients."""

    def __init__(self, skip_calls):
        self.scale_v, self.calls, self.skip_calls = 1024.0, 0, set(skip_calls)

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def step(self, opt):
        self._skip = self.calls in self.skip_calls
        self.calls += 1
        if not self._skip:
            opt.step()

    def update(self, new_scale=None):
        # StepGuard.apply on a spike-only rejection calls update(new_scale=get_scale())
        # without a step(): keep the scale (GradScaler semantics for an explicit new_scale).
        if new_scale is not None:
            self.scale_v = float(new_scale)
            return
        if self._skip:
            self.scale_v *= 0.5

    def get_scale(self):
        return self.scale_v

    def state_dict(self):
        return {"scale": self.scale_v}


def test_scaler_skip_is_rejected_in_ext_record(tmp_path, monkeypatch):
    real = T.init_opt

    def _init_opt(**kw):
        opt, _, sch, wds = real(**kw)
        return opt, _FakeScaler(skip_calls={1}), sch, wds

    monkeypatch.setattr(T, "init_opt", _init_opt)
    _run(tmp_path / "s", monkeypatch, ext="1")
    steps = [s for s in _records(tmp_path / "s") if s["kind"] == "step"]
    assert [s["accepted"] for s in steps] == [True, False, True, False]
    assert [s["reject"] for s in steps] == [[], ["other:scaler_skip"], [], ["spike"]]


def test_spike_latch_writes_abort_before_raise(tmp_path, monkeypatch):
    # Since WP2 the spike breaker lives in StepGuard (aborts at > MAX_REPEAT_COUNTS=10
    # consecutive spikes; 0 = disabled, like the non-finite limit). This fixture only has
    # one spike (itr 3), so latch on the FIRST spike via a StepGuard whose decide raises
    # the real StepGuardAbort, and check the trainer labels it before re-raising.
    from src.utils.step_guard import StepGuard, StepGuardAbort

    class _LatchFirst(StepGuard):
        def decide(self, *a, **k):
            d = super().decide(*a, **k)
            if d.spike:
                raise StepGuardAbort("Loss-spike guard skipped 1 consecutive steps (test latch)")
            return d

    monkeypatch.setattr(T, "StepGuard", _LatchFirst)
    with pytest.raises(RuntimeError, match="consecutive steps"):
        _run(tmp_path / "l", monkeypatch, ext="1")
    ev = [r for r in _records(tmp_path / "l") if r["kind"] == "event" and r["name"] == "abort"]
    assert len(ev) == 1 and ev[0]["reason"] == "step_guard" and ev[0]["itr"] == 3


# ---------------------------------------------------------------------------
# WP4 positive reuse through the REAL train_step: same losses / weights, one fewer forward.
# ---------------------------------------------------------------------------


def _loss_cols(rows):
    return torch.tensor([[float(r[i]) for i in (2, 13, 14, 15, 16)] for r in rows[1:]], dtype=torch.float64)


@pytest.mark.parametrize("env", [{}, {"VJEPA_AC_BLIND_ACTIONS": "1"}])
def test_positive_reuse_e2e_matches_kill_switch(tmp_path, monkeypatch, env):
    old = _run(tmp_path / "old", monkeypatch, ext="1", reuse="0", env=env)
    new = _run(tmp_path / "new", monkeypatch, ext="1", reuse="1", env=env)
    torch.testing.assert_close(_loss_cols(new), _loss_cols(old), rtol=1e-5, atol=1e-6)
    so, sn = _pred_state(tmp_path / "old"), _pred_state(tmp_path / "new")
    assert so.keys() == sn.keys()
    for k in so:
        torch.testing.assert_close(sn[k], so[k], rtol=1e-5, atol=1e-6, msg=lambda m: f"{k}: {m}")
    co = [s["counts"] for s in _records(tmp_path / "old") if s["kind"] == "step"]
    cn = [s["counts"] for s in _records(tmp_path / "new") if s["kind"] == "step"]
    assert [c["predictor_calls"] for c in co] == [2, 4, 4, 4]
    assert [c["predictor_calls"] for c in cn] == [2, 3, 3, 3]
    assert [c["positive_reused"] for c in co] == [0, 0, 0, 0]
    assert [c["positive_reused"] for c in cn] == [0, 1, 1, 1]


def test_positive_reuse_disabled_for_stochastic_predictor(tmp_path, monkeypatch):
    """drop_path/dropout make a second forward a different sample: reuse must fall back."""
    from src.models.utils.modules import DropPath

    def _stochastic(device, **kw):
        enc, pred = _fake_init_video_model(device, **kw)
        pred.predictor_blocks[0].drop_path = DropPath(0.1)
        return enc, pred

    folder = tmp_path / "sto"
    _run(folder, monkeypatch, ext="1", reuse="1")  # installs the stubs + REQUESTS reuse ...
    monkeypatch.setattr(T, "init_video_model", _stochastic)  # ... then swap in the stochastic model
    folder = tmp_path / "sto2"
    os.makedirs(folder, exist_ok=True)
    T.main(_args(folder))
    counts = [s["counts"] for s in _records(folder) if s["kind"] == "step"]
    assert [c["positive_reused"] for c in counts] == [0, 0, 0, 0]
    assert [c["predictor_calls"] for c in counts] == [2, 4, 4, 4]


# --------------------------------------------------------------------------- WP7 per-step peak memory (ext only)
def _fake_mem(monkeypatch):
    from tests.test_ac_runtime_options import FakeMem

    api = FakeMem()
    monkeypatch.setattr(T, "device_mem_api", lambda device: api)
    return api


def test_ext_off_no_peak_memory_calls(tmp_path, monkeypatch):
    api = _fake_mem(monkeypatch)
    _run(tmp_path / "off", monkeypatch)
    assert api.calls == []


def test_ext_on_peak_memory_fields_and_total_event(tmp_path, monkeypatch):
    api = _fake_mem(monkeypatch)
    _run(tmp_path / "on", monkeypatch, ext="1")
    recs = _records(tmp_path / "on")
    steps = [r for r in recs if r["kind"] == "step"]
    assert len(steps) == IPE
    for s in steps:
        assert s["mem_peak_reserved_b"] == 7 << 30 and s["mem_peak_allocated_b"] == 5 << 30
    ev = [r for r in recs if r["kind"] == "event" and r["name"] == "device_memory"]
    assert len(ev) == 1 and ev[0]["device_total_memory_b"] == 64 << 30
    assert api.calls.count("reset") == IPE  # once per step start, only because ext is on


def test_ext_on_cpu_peak_memory_fields_null(tmp_path, monkeypatch):
    _run(tmp_path / "cpu", monkeypatch, ext="1")
    recs = _records(tmp_path / "cpu")
    for s in (r for r in recs if r["kind"] == "step"):
        assert s["mem_peak_reserved_b"] is None and s["mem_peak_allocated_b"] is None
    ev = [r for r in recs if r["kind"] == "event" and r["name"] == "device_memory"]
    assert len(ev) == 1 and ev[0]["device_total_memory_b"] is None


# --------------------------------------------------------------------------- WP7 review fixes
class _FakeXpu:
    def __init__(self):
        self.resets = 0

    def install(self, monkeypatch):
        x = torch.xpu
        monkeypatch.setattr(x, "is_available", lambda: True)
        monkeypatch.setattr(x, "synchronize", lambda *a: None)
        monkeypatch.setattr(x, "mem_get_info", lambda *a: (1 << 30, 64 << 30))
        monkeypatch.setattr(x, "memory_allocated", lambda *a: 0)
        monkeypatch.setattr(x, "max_memory_allocated", lambda *a: 0)
        monkeypatch.setattr(x, "memory_reserved", lambda *a: 0)
        monkeypatch.setattr(x, "reset_peak_memory_stats", lambda *a: setattr(self, "resets", self.resets + 1))


@pytest.mark.parametrize("ext,expect", [(None, 1), ("1", 0)])
def test_memtrace_does_not_reset_peaks_when_ext_on(monkeypatch, ext, expect):
    """VJEPA_MEM_TRACE's per-stage reset would corrupt mem_peak_*_b and the [mem:] running max."""
    fx = _FakeXpu()
    fx.install(monkeypatch)
    monkeypatch.setattr(T, "_MEMTRACE", True)
    monkeypatch.delenv("PALS_RANKID", raising=False)
    monkeypatch.delenv("PMI_RANK", raising=False)
    monkeypatch.delenv("VJEPA_EXT_METRICS", raising=False)
    if ext:
        monkeypatch.setenv("VJEPA_EXT_METRICS", ext)
    T._mt("stage")
    assert fx.resets == expect


def _calib(caplog):
    out = []
    for r in caplog.records:
        m = r.getMessage()
        if "[grad-norm-calib]" in m:
            out.append((m.split(" itr=")[1].split(" ")[0], float(m.rsplit("=", 1)[1])))
    return out


_BASE_INIT = _fake_init_video_model


def _fake_init_ckpt(device, **kw):
    enc, pred = _BASE_INIT(device, **kw)
    pred.use_activation_checkpointing = True  # the fixture default is OFF, which would make the knob inert
    return enc, pred


@pytest.mark.parametrize(
    "wenv", [{"VJEPA_AC_GRAD_NORM": "fp64"}, {"VJEPA_AC_GRAD_NORM": "reuse"}, {"VJEPA_AC_CKPT_EVERY": "2"}]
)
def test_wp7_knobs_e2e_match_default(tmp_path, monkeypatch, caplog, wenv):
    """Real main(): each WP7 knob gives the default run's loss columns, weights and logged grad norm."""
    import logging
    import sys

    caplog.set_level(logging.INFO)
    for k in ("VJEPA_AC_GRAD_NORM", "VJEPA_AC_CKPT_EVERY"):
        monkeypatch.delenv(k, raising=False)
    ckpt = "VJEPA_AC_CKPT_EVERY" in wenv
    calls = []
    if ckpt:
        # _run installs this module's _fake_init_video_model; route it through the checkpointing variant.
        monkeypatch.setattr(sys.modules[__name__], "_fake_init_video_model", _fake_init_ckpt)
        real = torch.utils.checkpoint.checkpoint

        def spy(*a, **kw):
            calls.append(1)
            return real(*a, **kw)

        monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", spy)

    caplog.clear()
    ref = _run(tmp_path / "ref", monkeypatch)
    ref_gn, n_ref = _calib(caplog), len(calls)
    caplog.clear()
    got = _run(tmp_path / "got", monkeypatch, env=wenv)
    got_gn, n_got = _calib(caplog), len(calls) - n_ref

    assert _loss_cols(got).tolist() == _loss_cols(ref).tolist()
    sa, sb = _pred_state(tmp_path / "ref"), _pred_state(tmp_path / "got")
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert ref_gn and [i for i, _ in got_gn] == [i for i, _ in ref_gn]
    for (_, a), (_, b) in zip(ref_gn, got_gn):
        assert f"{a:.4f}" == f"{b:.4f}"
    if ckpt:  # depth-2 predictor: k=1 checkpoints both blocks per forward, k=2 only block 0
        assert n_ref > 0 and n_got * 2 == n_ref
