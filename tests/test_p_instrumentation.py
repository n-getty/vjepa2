"""WP1 P-trainer instrumentation (app/vjepa_2_1/train.py + app/vjepa_2_1/step_metrics.py).

The full 2B HSDP trainer cannot run on a login-node CPU, so this pins the pieces that
can be checked here:

* the legacy per-rank CSV header is unchanged (names AND order);
* legacy phase columns computed with PhaseTimer.spans() over the outer boundaries are
  identical to the old adjacent-pair to_dict() values, even with finer marks inserted;
* the extended metrics file is absent unless VJEPA_EXT_METRICS=1, and records carry the
  right accepted / reject reasons / clips / counts;
* instrumentation never feeds the update decision (AST check of train_step) and the
  helper is decision-neutral when timing is toggled.
"""

import ast
import json
from pathlib import Path

import pytest
import torch

from app.vjepa_2_1 import step_metrics as sm
from src.utils.aurora_metrics import ExtMetricsLogger
from src.utils.logging import PhaseTimer

REPO = Path(__file__).resolve().parents[1]
TRAIN_PY = REPO / "app" / "vjepa_2_1" / "train.py"

LEGACY_HEADER = [
    "epoch", "itr", "loss", "iter-time(ms)", "gpu-time(ms)", "dataload-time(ms)",
    "fwd-target-ms", "fwd-context-ms", "backward-ms", "opt-step-ms", "ema-ms",
    "loss-pred", "loss-context", "lambda", "l0-free-mib", "l0-ext-mib", "barrier-ms",
    "host-avail-mib", "rss-mib", "gap-ms", "log-io-ms", "fwd-context-encoder-ms",
    "fwd-context-predictor-ms", "loginfo-ms",
]


# --------------------------------------------------------------------------- helpers
class _FakeEvent:
    def __init__(self, clock):
        self.clock = clock
        self.t = None

    def record(self):
        self.t = self.clock.pop(0)

    def elapsed_time(self, other):
        return other.t - self.t


class FakeTimer(PhaseTimer):
    """PhaseTimer with deterministic CPU 'device' events (times given in ms)."""

    def __init__(self, times, enabled=True):
        super().__init__(enabled=False)
        self.enabled = enabled
        self._clock = list(times)
        self.syncs = 0

    def _new_event(self):
        return _FakeEvent(self._clock)

    def _sync(self):
        self.syncs += 1


def _old_legacy(timer):
    """The pre-WP1 computation, verbatim from train.py (adjacent pairs via to_dict)."""
    pt = timer.to_dict()
    enc = pt.get("fwd_target_done->fwd_context_encoder_done", 0.0)
    pred = pt.get("fwd_context_encoder_done->fwd_context_done", 0.0)
    return {
        "fwd-target-ms": pt.get("start->fwd_target_done", 0.0),
        "fwd-context-ms": enc + pred,
        "backward-ms": pt.get("fwd_context_done->backward_done", 0.0),
        "opt-step-ms": pt.get("backward_done->opt_step_done", 0.0),
        "ema-ms": pt.get("opt_step_done->ema_done", 0.0),
        "fwd-context-encoder-ms": enc,
        "fwd-context-predictor-ms": pred,
    }


LEGACY_MARKS = ["start", "fwd_target_done", "fwd_context_encoder_done", "fwd_context_done",
                "backward_done", "opt_step_done", "ema_done"]


def _mark_all(timer, names):
    for n in names:
        timer.mark(n)


# --------------------------------------------------------------------------- header
def _csv_logger_columns(src):
    import re

    start = src.index("csv_logger = CSVLogger(")
    depth = 0
    for i in range(start, len(src)):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return re.findall(r'\(\s*"%[^"]*"\s*,\s*"([^"]+)"\s*\)', src[start:i + 1])
    raise AssertionError("unterminated CSVLogger call")


def test_legacy_header_unchanged():
    assert _csv_logger_columns(TRAIN_PY.read_text()) == LEGACY_HEADER


def test_legacy_row_still_written_in_header_order():
    """The csv_logger.log(...) call still passes the legacy variables in order."""
    src = TRAIN_PY.read_text()
    call = src[src.index("csv_logger.log(\n"):]
    call = call[: call.index("\n                )\n")]
    args = [a.strip() for a in call[len("csv_logger.log("):].split(",") if a.strip()]
    assert args == [
        "epoch + 1", "itr", "loss", "iter_elapsed_time_ms", "gpu_etime_ms", "data_elapsed_time_ms",
        "phase_fwd_target", "phase_fwd_context", "phase_backward", "phase_opt_step", "phase_ema",
        "loss_pred_val", "loss_context_val", "lambda_value_step_val", "l0_free_mib", "l0_ext_mib",
        "barrier_ms", "host_avail_mib", "rss_mib", "gap_ms", "log_io_ms",
        "phase_fwd_context_encoder", "phase_fwd_context_predictor", "loginfo_ms",
        "*_extra_csv_vals",  # sample-schedule and health columns, appended after the legacy ones
    ]


# --------------------------------------------------------------------------- phases
def test_legacy_phases_identical_without_finer_marks():
    times = [0.0, 10.0, 15.0, 30.0, 70.0, 80.0, 83.0]
    t_old, t_new = FakeTimer(times), FakeTimer(times)
    _mark_all(t_old, LEGACY_MARKS)
    _mark_all(t_new, LEGACY_MARKS)
    legacy, _, _ = sm.resolve_phases(t_new, n_microbatches=1, want_ext=False)
    assert legacy == _old_legacy(t_old)


def test_spike_step_backward_is_absent_not_zero():
    """loss_reg spike: backward runs inside the spike branch BEFORE mb0_fwd_done, so the mb0 split
    is meaningless -> mb0 fwd/bwd, totals and backward_proper are null/absent, legacy unchanged."""
    names = ["start", "mb0_start", "fwd_target_done", "fwd_context_encoder_done", "fwd_predictor_done",
             "fwd_context_done", "mb0_fwd_done", "mb0_bwd_done", "backward_done", "guard_done",
             "opt_step_done", "ema_done"]
    t = FakeTimer([0.0, 0, 5, 8, 11, 12, 40, 40, 40, 41, 42, 43])
    _mark_all(t, names)
    legacy, ext, mb = sm.resolve_phases(t, n_microbatches=1, want_ext=True, mb0_split_valid=False)
    assert legacy["backward-ms"] == 28.0
    assert mb == {"fwd": [None], "bwd": [None]}
    for k in ("backward_proper", "bwd_mb_total", "fwd_mb_total"):
        assert k not in ext
    assert ext["backward"] == 28.0


def test_legacy_phases_unchanged_by_inserted_finer_marks():
    # old timeline, legacy marks only
    old = FakeTimer([0.0, 10.0, 15.0, 30.0, 70.0, 80.0, 83.0])
    _mark_all(old, LEGACY_MARKS)
    # same outer boundary times, finer marks inserted in between (single-batch path)
    names = ["start", "fwd_target_done", "fwd_context_encoder_done", "fwd_predictor_done",
             "fwd_context_done", "mb0_fwd_done", "backward_done", "mb0_bwd_done", "guard_done",
             "opt_step_done", "ema_done"]
    times = [0.0, 10.0, 15.0, 27.0, 30.0, 31.0, 70.0, 70.0, 72.0, 80.0, 83.0]
    new = FakeTimer(times)
    _mark_all(new, names)
    legacy, ext, mb = sm.resolve_phases(new, n_microbatches=1, want_ext=True)
    assert legacy == _old_legacy(old)
    assert new.syncs == 1  # one sync for legacy + ext together
    assert ext["fwd_predictor"] == 12.0
    assert ext["loss"] == 3.0
    assert ext["guard"] == 2.0
    assert ext["opt_step"] == 8.0
    assert ext["ema"] == 3.0
    assert ext["step_total"] == 83.0
    assert ext["backward"] == 40.0  # legacy boundary kept in ext too


def test_true_accum_microbatch_totals_distinct_from_first_forward():
    names = ["start", "mb0_start", "fwd_target_done", "fwd_context_encoder_done", "fwd_predictor_done",
             "fwd_context_done", "mb0_fwd_done", "mb0_bwd_done",
             "mb1_start", "mb1_fwd_done", "mb1_bwd_done",
             "backward_done", "guard_done", "opt_step_done", "ema_done"]
    times = [0, 0, 5, 8, 11, 12, 12, 30, 35, 47, 65, 66, 67, 70, 71]
    t = FakeTimer([float(x) for x in times])
    _mark_all(t, names)
    legacy, ext, mb = sm.resolve_phases(t, n_microbatches=2, want_ext=True)
    assert legacy["fwd-target-ms"] == 5.0  # microbatch 0 only, as before
    assert legacy["backward-ms"] == 54.0  # fwd_context_done -> backward_done, all mbs
    assert mb["fwd"] == [12.0, 12.0]
    assert mb["bwd"] == [18.0, 18.0]
    assert ext["fwd_mb_total"] == 24.0
    assert ext["bwd_mb_total"] == 36.0
    assert ext["backward_proper"] == 36.0
    assert ext["accum_gap"] == 5.0  # mb0_bwd_done -> mb1_start (host fetch of the next batch)


def test_disabled_timer_gives_legacy_zero_and_ext_absent():
    t = FakeTimer([], enabled=False)
    _mark_all(t, LEGACY_MARKS)
    legacy, ext, mb = sm.resolve_phases(t, n_microbatches=1, want_ext=True)
    assert legacy == _old_legacy(t)
    assert set(legacy.values()) == {0.0}
    assert ext is None and mb is None


def test_ext_phases_not_resolved_when_not_wanted():
    t = FakeTimer([0.0, 1, 2, 3, 4, 5, 6])
    _mark_all(t, LEGACY_MARKS)
    _, ext, mb = sm.resolve_phases(t, n_microbatches=1, want_ext=False)
    assert ext is None and mb is None


def test_missing_marks_are_absent_not_zero_in_ext():
    t = FakeTimer([0.0, 1, 2, 3, 4, 5, 6])
    _mark_all(t, LEGACY_MARKS)  # no guard_done / fwd_predictor_done
    _, ext, _ = sm.resolve_phases(t, n_microbatches=1, want_ext=True)
    assert "guard" not in ext and "loss" not in ext
    assert ext["ema"] == 1.0


@pytest.mark.parametrize("val,expect", [(None, True), ("1", True), ("0", False), ("", True)])
def test_phase_timing_env(monkeypatch, val, expect):
    if val is None:
        monkeypatch.delenv("VJEPA_PHASE_TIMING", raising=False)
    else:
        monkeypatch.setenv("VJEPA_PHASE_TIMING", val)
    assert sm.phase_timing_enabled() is expect


# --------------------------------------------------------------------------- reasons
@pytest.mark.parametrize(
    "bad_loss,bad_grad,spike,expect",
    [
        (False, False, False, []),
        (True, False, False, ["nonfinite_loss"]),
        (True, True, False, ["nonfinite_loss", "nonfinite_grad"]),
        (False, True, False, ["nonfinite_grad"]),
        (False, False, True, ["spike"]),
        (False, True, True, ["nonfinite_grad", "spike"]),
    ],
)
def test_reject_reasons_takes_three_flags(bad_loss, bad_grad, spike, expect):
    """Pure (bad_loss, bad_grad, spike) -> reasons: the WP2 global flag vector plugs in directly."""
    assert sm.reject_reasons(bad_loss, bad_grad, spike) == expect
    # also accepts the WP2 flag vector shape, e.g. tuple(bool(x) for x in flags.tolist())
    assert sm.reject_reasons(*(bad_loss, bad_grad, spike)) == expect


@pytest.mark.parametrize(
    "loss,local_bad,pre_guard_run_step,expect",
    [
        (1.0, False, True, (False, False, False)),
        (float("nan"), True, True, (True, False, False)),
        (float("inf"), True, True, (True, False, False)),
        (1.0, True, True, (False, True, False)),
        (5.0, False, False, (False, False, True)),
        (5.0, True, False, (False, True, True)),
    ],
)
def test_guard_flags_from_current_guard(loss, local_bad, pre_guard_run_step, expect):
    """Adapter from the CURRENT guard's locals; the grad scan only runs on a finite loss."""
    assert sm.guard_flags(loss, local_bad, pre_guard_run_step) == expect


def test_count_clips_video_only():
    clips = [torch.zeros(3, 3, 2, 4, 4), torch.zeros(2, 3, 2, 4, 4)]
    assert sm.count_clips(clips) == (5, 0)
    assert sm.count_clips(clips, img_temporal_dim_size=1) == (5, 0)


def test_count_clips_separates_image_branch():
    """Same rule as forward_context: clips[0].shape[2] == img_temporal_dim_size -> image."""
    imgs = [torch.zeros(4, 3, 1, 4, 4)]
    assert sm.count_clips(imgs, img_temporal_dim_size=1) == (0, 4)
    assert sm.count_clips(imgs, img_temporal_dim_size=None) == (4, 0)


# --------------------------------------------------------------------------- records
def test_no_metrics_file_when_ext_off(tmp_path, monkeypatch):
    monkeypatch.delenv("VJEPA_EXT_METRICS", raising=False)
    ext = ExtMetricsLogger(str(tmp_path), rank=0, world_size=1)
    sm.write_step(ext, epoch=1, itr=0, run_step=True, loss=1.0, step_info={"local_bad": False,
                  "pre_guard_run_step": True, "ema_m": 0.99}, clips_local=4, t0=0.0, t1=1.0, lr=1e-4,
                  wd=0.04, legacy=None, ext_phases=None, mb=None, counts={"microbatches": 1})
    ext.close()
    assert list(tmp_path.iterdir()) == []


def test_trainer_constructs_ext_logger_without_forcing():
    src = TRAIN_PY.read_text()
    assert "ExtMetricsLogger(folder, rank, world_size)" in src


def test_deliberate_aborts_are_labelled():
    src = TRAIN_PY.read_text()
    # Since WP2 the non-finite and spike streak latches live in StepGuard and raise
    # StepGuardAbort (identical on every rank); the trainer labels it once as "step_guard".
    i = src.index('_ext.abort("data_retries"')
    assert "raise RuntimeError" in src[i:i + 400]
    i = src.index("except StepGuardAbort")
    assert '_ext.abort("step_guard"' in src[i:i + 300] and "raise" in src[i:i + 400]
    assert "force=" not in src[src.index("ExtMetricsLogger(folder"):][:80]


def _read(tmp_path):
    (f,) = list(tmp_path.glob("metrics_v1_r*.jsonl"))
    return [json.loads(line) for line in f.read_text().splitlines()]


def test_ext_step_records_with_reasons(tmp_path, monkeypatch):
    monkeypatch.setenv("VJEPA_EXT_METRICS", "1")
    ext = ExtMetricsLogger(str(tmp_path), rank=3, world_size=8)
    cases = [
        (True, 1.0, False, True),
        (False, float("nan"), True, True),
        (False, 1.0, True, True),
        (False, 9.0, False, False),
    ]
    for i, (run_step, loss, local_bad, pre) in enumerate(cases):
        sm.write_step(ext, epoch=2, itr=i, run_step=run_step, loss=loss,
                      step_info={"local_bad": local_bad, "pre_guard_run_step": pre, "ema_m": 0.999,
                                 "accum_fetch_ms": 0.0},
                      clips_local=6, t0=10.0 + i, t1=11.0 + i, lr=2e-4, wd=0.05,
                      legacy={"backward-ms": 1.0}, ext_phases={"guard": 0.5}, mb={"fwd": [1.0], "bwd": [2.0]},
                      counts={"microbatches": 2, "true_accum": 2, "grad_accum": 1}, images=0,
                      physical_batch=3, true_accum=2, grad_accum=1)
    ext.close()
    recs = _read(tmp_path)
    steps = [r for r in recs if r["kind"] == "step"]
    assert [r["accepted"] for r in steps] == [True, False, False, False]
    assert [r["reject"] for r in steps] == [[], ["nonfinite_loss"], ["nonfinite_grad"], ["spike"]]
    assert [r["step"] for r in steps] == [0, 1, 2, 3]
    s = steps[0]
    assert s["clips_local"] == 6 and s["rank"] == 3 and s["world_size"] == 8
    assert s["lr"] == 2e-4 and s["wd"] == 0.05 and s["ema_m"] == 0.999
    assert s["counts"] == {"microbatches": 2, "true_accum": 2, "grad_accum": 1, "clips_video": 6, "images": 0}
    assert (s["physical_batch"], s["true_accum"], s["grad_accum"]) == (3, 2, 1)
    assert s["phases"]["guard"] == 0.5 and s["phases"]["backward-ms"] == 1.0
    assert s["mb_phases"] == {"fwd": [1.0], "bwd": [2.0]}
    assert recs[-1]["kind"] == "event" and recs[-1]["name"] == "teardown"


def test_inconsistent_decision_is_flagged_not_hidden(tmp_path, monkeypatch):
    """accepted=False with no recognised reason must still be recorded (other:...)."""
    monkeypatch.setenv("VJEPA_EXT_METRICS", "1")
    ext = ExtMetricsLogger(str(tmp_path), rank=0, world_size=1)
    sm.write_step(ext, epoch=1, itr=0, run_step=False, loss=1.0,
                  step_info={"local_bad": False, "pre_guard_run_step": True}, clips_local=1, t0=0.0, t1=1.0,
                  lr=None, wd=None, legacy=None, ext_phases=None, mb=None, counts={})
    ext.close()
    (s,) = [r for r in _read(tmp_path) if r["kind"] == "step"]
    assert s["accepted"] is False and s["reject"] == ["other:unclassified"]


# --------------------------------------------------------------------------- decisions
def _train_step_fn():
    tree = ast.parse(TRAIN_PY.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "train_step":
            return node
    raise AssertionError("train_step not found")


INSTR_NAMES = {"phase_timer", "_fine_mark", "_step_info", "_ext", "sm"}


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def test_instrumentation_never_feeds_update_decision():
    """No assignment to a decision/loss variable inside train_step reads instrumentation state."""
    fn = _train_step_fn()
    decision_vars = {"run_step", "local_bad", "all_finite", "loss", "l", "m", "loss_sum"}
    for node in ast.walk(fn):
        targets = []
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            tl = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in tl:
                targets += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
            if set(targets) & decision_vars:
                assert not (_names(node.value) & INSTR_NAMES), ast.unparse(node)
        if isinstance(node, (ast.If, ast.While)):
            assert not (_names(node.test) & INSTR_NAMES), ast.unparse(node.test)


def test_train_step_has_finer_marks():
    src = ast.unparse(_train_step_fn())
    for mark in ("fwd_predictor_done", "guard_done", "mb0_fwd_done", "mb0_bwd_done"):
        assert f"'{mark}'" in src, mark
    for templ in ("mb{j}_start", "mb{j}_fwd_done", "mb{j}_bwd_done"):
        assert templ in src, templ
    # WP2: reject reasons come from the GLOBAL StepGuard decision flags.
    assert "_step_info['guard_flags'] = (bool(_dec.bad_loss), bool(_dec.bad_grad), bool(_dec.spike))" in src


def test_default_runs_record_only_legacy_device_events():
    """phase_timer.mark is called with legacy names only; finer marks go through _fine_mark,
    which is sm.no_mark unless the ext record resolves phases on this step."""
    fn = _train_step_fn()
    direct = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "phase_timer.mark":
            direct.add(node.args[0].value)
    assert direct == set(LEGACY_MARKS)
    src = TRAIN_PY.read_text()
    assert "_fine_mark = phase_timer.mark if _want_ext_phases else sm.no_mark" in src
    assert sm.no_mark("x") is None


def test_trainer_phase_timer_honours_opt_out():
    src = TRAIN_PY.read_text()
    assert "PhaseTimer(enabled=_phase_timing)" in src
    assert "_phase_timing = sm.phase_timing_enabled()" in src


def test_lifecycle_events_emitted():
    src = TRAIN_PY.read_text()
    for ev in ("load_start", "load_done", "first_step", "save_start", "save_done"):
        assert f'_ext.event("{ev}"' in src, ev
    assert src.count("_ext.close()") >= 3  # two early returns + end of main


def test_decisions_unchanged_with_timing_toggled():
    """Toy step that mirrors the trainer's guard; timer on/off and ext on/off must not change
    losses, decisions or parameters (the helper only reads)."""

    def run(timer_on, ext_on, tmp):
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.ones(4))
        opt = torch.optim.SGD([w], lr=0.1)
        ext = ExtMetricsLogger(str(tmp), 0, 1, force=ext_on)
        out = []
        for i, x in enumerate([1.0, float("nan"), 2.0, 3.0]):
            timer = FakeTimer([float(k) for k in range(100)], enabled=timer_on)
            info = {}
            timer.mark("start")
            loss = (w * x).sum()
            timer.mark("fwd_target_done")
            timer.mark("fwd_context_encoder_done")
            timer.mark("fwd_context_done")
            loss.backward()
            timer.mark("backward_done")
            info["pre_guard_run_step"] = True
            loss = float(loss)
            local_bad = not torch.isfinite(torch.tensor(loss)).item()
            if not local_bad:
                local_bad = not bool(torch.isfinite(w.grad.sum()))
            run_step = not local_bad
            info["local_bad"] = local_bad
            timer.mark("guard_done")
            if run_step:
                opt.step()
            opt.zero_grad()
            timer.mark("opt_step_done")
            timer.mark("ema_done")
            legacy, extp, mb = sm.resolve_phases(timer, 1, want_ext=ext.want_phases())
            sm.write_step(ext, epoch=1, itr=i, run_step=run_step, loss=loss, step_info=info,
                          clips_local=1, t0=0.0, t1=1.0, lr=0.1, wd=0.0, legacy=legacy,
                          ext_phases=extp, mb=mb, counts={"microbatches": 1})
            out.append((loss, run_step))
        ext.close()
        return out, w.detach().clone()

    import tempfile

    ref_out, ref_w = None, None
    for ton, eon in [(False, False), (True, False), (True, True), (False, True)]:
        with tempfile.TemporaryDirectory() as td:
            out, w = run(ton, eon, td)
        out = [(("nan" if v != v else v), r) for v, r in out]
        if ref_out is None:
            ref_out, ref_w = out, w
        assert out == ref_out
        assert torch.equal(w, ref_w)
    assert [r for _, r in ref_out] == [True, False, True, True]
