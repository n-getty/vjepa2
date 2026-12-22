"""Versioned, optional extended training metrics (WP1 shared contract, schema v1).

Written BESIDE the legacy per-rank CSV (log_r<rank>.csv), never instead of it:
legacy column names, order and meaning are unchanged. Off unless
VJEPA_EXT_METRICS=1, so default runs are byte-identical in their outputs.

File: <folder>/metrics_v1_r<rank>.jsonl -- one JSON object per line, opened once
(same Lustre reasoning as CSVLogger), flushed per record, never fsynced.

Record kinds
------------
{"kind": "step", ...}   one per ATTEMPTED optimizer step, on EVERY step (never sampled):
    schema, run_id, attempt_id, rank, world_size, epoch, itr, step (attempted, 0-based,
    process-global), accepted (bool), reject (list[str], [] when accepted;
    vocabulary: nonfinite_loss, nonfinite_grad, spike, other:<text>),
    clips_local (int, clips this rank contributed to THIS attempt),
    lr, wd, ema_m (null when not applicable), t0, t1 (host time.time() seconds),
    phases (dict name->ms of raw device-event deltas, or null when not resolved
    this step because of sampling / no accelerator), counts (dict, e.g.
    {"predictor_calls": 3, "positive_reused": 0, "microbatches": 1}).
{"kind": "event", "name": <str>, "t": <host s>, ...}  lifecycle markers:
    load_start, load_done, first_step, val_start, val_done, save_start, save_done,
    restart, teardown, abort (reason=...). Extra keys allowed.
    Recommended extra step keys: physical_batch (per-rank loader batch), true_accum,
    grad_accum -- the analyzer derives global_batch = ranks*physical_batch*true_accum.
    attempt_id is SHARED by all ranks of one mpiexec (VJEPA_ATTEMPT_ID or PBS job id);
    `proc` (host:pid:start) identifies the process. `t0` = iteration start INCLUDING
    the data load (itr_start_time) in every trainer; t1 = after the optimizer/EMA step.

Semantics rules
---------------
* ABSENT vs ZERO: a quantity that was not observed is omitted or null; 0 means
  "observed and zero". Never write -1 sentinels into this file.
* phases are RAW event deltas. Rollover correction (2**32 * 80e-9 * 1000 ms) is
  applied by the ANALYZER to device-event fields only, never here and never to
  host times.
* Sampling (VJEPA_EXT_METRICS_PHASE_EVERY=N, default 1) only controls whether
  device phases are resolved into this record; the step record itself, the
  accept/reject decision and the update guard are never sampled away.
"""

import atexit
import json
import os
import socket
import time

SCHEMA_VERSION = 1
REJECT_REASONS = ("nonfinite_loss", "nonfinite_grad", "spike")


def enabled():
    return os.environ.get("VJEPA_EXT_METRICS", "0") == "1"


def phase_every():
    try:
        return max(1, int(os.environ.get("VJEPA_EXT_METRICS_PHASE_EVERY", "1")))
    except ValueError:
        return 1


def _attempt_id():
    """Rank-SHARED attempt id (joinable across ranks without a collective).

    VJEPA_ATTEMPT_ID (set by the launcher once per mpiexec, e.g. "<jobid>.<retry>")
    wins; otherwise the PBS job id. Per-process identity goes in `proc` instead.
    """
    return os.environ.get("VJEPA_ATTEMPT_ID") or os.environ.get("PBS_JOBID", "nojob").split(".")[0]


def _proc_id():
    return f"{socket.gethostname()}:{os.getpid()}:{int(time.time())}"


class ExtMetricsLogger:
    """No-op unless enabled. Construct once per process per rank."""

    def __init__(self, folder, rank, world_size, run_id=None, force=None):
        self.on = enabled() if force is None else bool(force)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.run_id = run_id or os.path.basename(os.path.normpath(folder))
        self.attempt_id = _attempt_id()
        self.proc = _proc_id()
        self.every = phase_every()
        self._step = 0
        self._f = None
        if self.on:
            self.path = os.path.join(folder, f"metrics_v{SCHEMA_VERSION}_r{self.rank}.jsonl")
            self._f = open(self.path, "a")
            self.event("restart", host=socket.gethostname(), proc=self.proc)
            atexit.register(self.close)

    def want_phases(self):
        """True when this attempted step should resolve device phases."""
        return self.on and (self._step % self.every == 0)

    def _write(self, rec):
        rec.setdefault("schema", SCHEMA_VERSION)
        rec.setdefault("run_id", self.run_id)
        rec.setdefault("attempt_id", self.attempt_id)
        rec.setdefault("rank", self.rank)
        self._f.write(json.dumps(rec, allow_nan=True, separators=(",", ":")) + "\n")
        self._f.flush()

    def event(self, name, **kw):
        if not self.on:
            return
        rec = {"kind": "event", "name": name, "t": time.time()}
        rec.update(kw)
        self._write(rec)

    def step(self, *, epoch, itr, accepted, reject=(), clips_local, t0, t1,
             lr=None, wd=None, ema_m=None, phases=None, counts=None, **extra):
        if not self.on:
            self._step += 1
            return
        bad = [r for r in reject if r not in REJECT_REASONS and not str(r).startswith("other:")]
        if bad:
            raise ValueError(f"unknown reject reason(s) {bad}; use {REJECT_REASONS} or 'other:<text>'")
        if accepted and reject:
            raise ValueError("accepted step cannot carry reject reasons")
        rec = {
            "kind": "step", "world_size": self.world_size, "epoch": int(epoch), "itr": int(itr),
            "step": self._step, "accepted": bool(accepted), "reject": list(reject),
            "clips_local": int(clips_local), "lr": lr, "wd": wd, "ema_m": ema_m,
            "t0": float(t0), "t1": float(t1), "phases": phases, "counts": counts or {},
        }
        rec.update(extra)
        self._write(rec)
        self._step += 1

    def abort(self, reason, **kw):
        """Label a deliberate abort (guard latch, streak limit) before raising."""
        self.event("abort", reason=str(reason), **kw)

    def close(self):
        if self._f is not None and not self._f.closed:
            self.event("teardown")
            self._f.close()
