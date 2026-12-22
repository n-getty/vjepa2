"""Pure helpers for WP1 step instrumentation of app/vjepa_2_1/train.py.

Kept out of the trainer so they can be tested on a CPU login node
(tests/test_p_instrumentation.py). Nothing here touches the update decision: the
trainer computes `run_step` exactly as before and these functions only READ it.

Mark names recorded by train_step (PhaseTimer, device events, no per-mark sync):

  start, fwd_target_done, fwd_context_encoder_done, fwd_context_done,
  backward_done, opt_step_done, ema_done          -- legacy outer boundaries
  fwd_predictor_done                              -- predictor fwd vs loss construction (mb 0)
  mb{j}_start, mb{j}_fwd_done, mb{j}_bwd_done     -- per-microbatch (accum paths; mb0_* single)
  guard_done                                      -- end of the non-finite guard scan

Legacy CSV columns are resolved with PhaseTimer.spans() over the SAME outer
boundaries the old adjacent-pair to_dict() used, so inserting finer marks between
them leaves every legacy value unchanged.
"""

import math
import os

# (legacy column, start mark, end mark) -- the boundaries of the pre-WP1 adjacent pairs.
LEGACY_PHASE_PAIRS = (
    ("fwd-target-ms", "start", "fwd_target_done"),
    ("fwd-context-encoder-ms", "fwd_target_done", "fwd_context_encoder_done"),
    ("fwd-context-predictor-ms", "fwd_context_encoder_done", "fwd_context_done"),
    ("backward-ms", "fwd_context_done", "backward_done"),
    ("opt-step-ms", "backward_done", "opt_step_done"),
    ("ema-ms", "opt_step_done", "ema_done"),
)

# Extended (ext record only) phases. Raw device-event deltas; absent when a mark is absent.
EXT_PHASE_PAIRS = (
    ("fwd_target", "start", "fwd_target_done"),  # microbatch 0
    ("fwd_context_encoder", "fwd_target_done", "fwd_context_encoder_done"),  # microbatch 0
    ("fwd_predictor", "fwd_context_encoder_done", "fwd_predictor_done"),  # microbatch 0
    ("loss", "fwd_predictor_done", "fwd_context_done"),  # loss construction, microbatch 0
    ("backward", "fwd_context_done", "backward_done"),  # == legacy backward-ms
    ("guard", "backward_done", "guard_done"),  # non-finite grad scan (+ host log)
    ("opt_step", "guard_done", "opt_step_done"),  # optimizer.step + zero_grad
    ("ema", "opt_step_done", "ema_done"),
    ("step_total", "start", "ema_done"),
)


def no_mark(name):
    """Stand-in for PhaseTimer.mark on steps whose ext phases are not resolved."""


def phase_timing_enabled(env=None):
    """VJEPA_PHASE_TIMING=0 disables PhaseTimer (default enabled, unchanged)."""
    env = os.environ if env is None else env
    return env.get("VJEPA_PHASE_TIMING", "1") != "0"


def count_clips(clips, img_temporal_dim_size=None):
    """(video_clips, images) in one (micro)batch: batch dims over the per-fpc tensors, no sync.

    Uses forward_context's modality rule: the batch is the 2.1 IMAGE branch when
    img_temporal_dim_size is set and clips[0].shape[2] equals it. clips_local in the ext record
    is VIDEO clips only; images are reported separately (counts.images).
    """
    n = int(sum(int(c.shape[0]) for c in clips))
    if img_temporal_dim_size is not None and len(clips) and clips[0].shape[2] == img_temporal_dim_size:
        return 0, n
    return n, 0


def _mb_pairs(n):
    out = []
    for j in range(n):
        out.append((f"mb{j}.fwd", f"mb{j}_start", f"mb{j}_fwd_done"))
        out.append((f"mb{j}.bwd", f"mb{j}_fwd_done", f"mb{j}_bwd_done"))
        if j > 0:
            out.append((f"mb{j}.gap", f"mb{j - 1}_bwd_done", f"mb{j}_start"))
    return out


def resolve_phases(timer, n_microbatches, want_ext, mb0_split_valid=True):
    """Resolve legacy columns (always) and ext phases (when want_ext), ONE device sync.

    Returns (legacy, ext, mb):
      legacy: {column: ms}, 0.0 when a mark is absent or timing disabled (old .get(..., 0.0)),
              with fwd-context-ms = encoder + predictor as before.
      ext:    {name: ms} with absent marks omitted, or None if not resolved / timer disabled.
      mb:     {"fwd": [...], "bwd": [...]} per microbatch (None entries for absent marks),
              or None if not resolved.
    mb0_split_valid=False (loss_reg spike step: its backward runs inside the spike branch,
    BEFORE mb0_fwd_done) nulls microbatch 0's fwd/bwd and everything summed from them.
    """
    n = max(1, int(n_microbatches))
    pairs = list(LEGACY_PHASE_PAIRS)
    if want_ext and timer.enabled:
        pairs += [(f"ext.{k}", a, b) for k, a, b in EXT_PHASE_PAIRS] + _mb_pairs(n)
    got = timer.spans(pairs, default=None)
    legacy = {k: (got[k] if got[k] is not None else 0.0) for k, _, _ in LEGACY_PHASE_PAIRS}
    legacy["fwd-context-ms"] = legacy["fwd-context-encoder-ms"] + legacy["fwd-context-predictor-ms"]
    if not (want_ext and timer.enabled):
        return legacy, None, None
    ext = {k[4:]: v for k, v in got.items() if k.startswith("ext.") and v is not None}
    mb = {
        "fwd": [got[f"mb{j}.fwd"] for j in range(n)],
        "bwd": [got[f"mb{j}.bwd"] for j in range(n)],
    }
    if not mb0_split_valid:
        mb["fwd"][0] = mb["bwd"][0] = None
    if all(v is not None for v in mb["fwd"]):
        ext["fwd_mb_total"] = float(sum(mb["fwd"]))
    if all(v is not None for v in mb["bwd"]):
        ext["bwd_mb_total"] = float(sum(mb["bwd"]))
        ext["backward_proper"] = ext["bwd_mb_total"]
    gaps = [got[f"mb{j}.gap"] for j in range(1, n)]
    if gaps and all(v is not None for v in gaps):
        ext["accum_gap"] = float(sum(gaps))
    return legacy, ext, mb


def reject_reasons(bad_loss, bad_grad, spike):
    """Pure: guard flags -> reject reasons (vocabulary of src/utils/aurora_metrics.py).

    Takes the same (bad_loss, bad_grad, spike) triple as the WP2 global status vector, so a
    guard that reduces flags across ranks can pass tuple(bool(x) for x in flags.tolist()).
    """
    out = []
    if bad_loss:
        out.append("nonfinite_loss")
    if bad_grad:
        out.append("nonfinite_grad")
    if spike:
        out.append("spike")
    return out


def guard_flags(loss, local_bad, pre_guard_run_step):
    """(bad_loss, bad_grad, spike) from the pre-WP2 guard's locals (never re-decided here).

    Since WP2 the trainer passes step_info["guard_flags"] = the GLOBAL decision flags of the
    StepGuard all_reduce, which write_step prefers; this fallback stays for old callers.

    The guard sets local_bad = not isfinite(loss) and, only when the loss is finite, ORs in
    the grad-sum scan; so local_bad with a finite loss is the grad scan. run_step already
    False before the guard is the loss_reg spike path.
    """
    bad_loss = not math.isfinite(float(loss))
    return bad_loss, bool(local_bad) and not bad_loss, pre_guard_run_step is False


def write_step(ext, *, epoch, itr, run_step, loss, step_info, clips_local, t0, t1, lr, wd,
               legacy, ext_phases, mb, counts, images=0, physical_batch=None, true_accum=None,
               grad_accum=None):
    """Emit one ext step record (every attempted step). accepted is the trainer's run_step."""
    if not ext.on:
        ext.step(epoch=epoch, itr=itr, accepted=bool(run_step), clips_local=clips_local, t0=t0, t1=t1)
        return
    accepted = bool(run_step)
    reject = [] if accepted else reject_reasons(
        *(step_info["guard_flags"] if "guard_flags" in step_info
          else guard_flags(loss, step_info.get("local_bad"), step_info.get("pre_guard_run_step")))
    )
    if not accepted and not reject:
        reject = ["other:unclassified"]  # flag, never hide, an unexplained skip
    phases = None
    if ext_phases is not None:
        phases = dict(ext_phases)
        if legacy is not None:
            phases.update(legacy)
    counts = dict(counts or {})
    counts.update(clips_video=int(clips_local), images=int(images))
    extra = {"loss": float(loss), "physical_batch": physical_batch, "true_accum": true_accum,
             "grad_accum": grad_accum}
    if mb is not None:
        extra["mb_phases"] = mb
    if step_info.get("accum_fetch_ms") is not None:
        extra["host_ms"] = {"accum_fetch": float(step_info["accum_fetch_ms"])}
    ext.step(
        epoch=epoch, itr=itr, accepted=accepted, reject=reject, clips_local=clips_local,
        t0=t0, t1=t1, lr=lr, wd=wd, ema_m=step_info.get("ema_m"), phases=phases, counts=counts,
        **extra,
    )
