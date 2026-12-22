"""CSVLogger must not open()/close() the file on every log() call.

Job 8744839 (2n, `sb10`-clean, docs/THROUGHPUT_RECIPE_AURORA.md "backward
drift episode") caught a rank stalling for 9253 ms inside `csv_logger.log()`
alone -- the direct, measured mechanism behind the drift-episode
investigation's leading hypothesis. `log()` used to `open(fname, "+a")` a
fresh file handle every iteration; at production scale (1536+ ranks each
doing this every ~3s) that is a per-iteration Lustre metadata RPC per rank,
and it is exactly the kind of call an MDS/OST can occasionally stall on.

The fix keeps one file handle open for the logger's lifetime and only
writes + flushes per call. These tests pin: (1) the open() call count stays
at 1 regardless of how many log() calls follow, (2) a flush()ed row is
visible to an independent reader before the logger is ever closed (the
watchdog's external `awk`/`tail` polling depends on this), and (3) resume
mode (`mode="+a"` on an existing file) still works and still emits a second
header row on construction -- downstream scripts (backward_drift_scan.py,
scaling_efficiency.py) use the repeated header line to detect a resume
boundary, so that behavior must not change.
"""

import builtins
import importlib.util
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGGING_PY = os.path.join(REPO, "src", "utils", "logging.py")


def _load_logging_mod():
    spec = importlib.util.spec_from_file_location("_vjepa_logging", LOGGING_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_log_does_not_reopen_the_file_per_call(tmp_path, monkeypatch):
    mod = _load_logging_mod()
    fname = str(tmp_path / "log_r0.csv")

    open_calls = []
    real_open = builtins.open

    def counting_open(path, *a, **kw):
        if str(path) == fname:
            open_calls.append((a, kw))
        return real_open(path, *a, **kw)

    monkeypatch.setattr(builtins, "open", counting_open)

    logger = mod.CSVLogger(fname, ("%d", "itr"), ("%.2f", "loss"))
    assert len(open_calls) == 1, "constructor should open the file exactly once"

    for i in range(50):
        logger.log(i, 0.5)
    assert len(open_calls) == 1, (
        f"log() reopened the file {len(open_calls) - 1} extra times -- this is "
        "the exact per-iteration Lustre open/close job 8744839 caught stalling "
        "for 9253 ms on one rank"
    )
    logger.close()


def test_flushed_row_is_visible_before_close(tmp_path):
    """The PBS watchdog tails log_r0.csv externally while the trainer still
    holds it open (scripts/scaling_ladder.sh's start_rung_watchdog). A fix
    that batches writes until close() would make every watchdog stall-check
    read stale data.
    """
    mod = _load_logging_mod()
    fname = str(tmp_path / "log_r0.csv")
    logger = mod.CSVLogger(fname, ("%d", "itr"), ("%.2f", "loss"))
    logger.log(0, 1.0)
    logger.log(1, 2.0)

    # Independent read while `logger` is still open, mirroring an external
    # `awk`/`tail` process reading the same path.
    with open(fname) as f:
        content = f.read()
    assert content == "itr,loss\n0,1.00\n1,2.00\n"
    logger.close()


def test_resume_mode_appends_and_still_emits_a_header_row():
    """A resumed run re-constructs CSVLogger against an existing file with
    mode="+a" (app/vjepa_2_1/train.py). The repeated header line is how
    scripts/backward_drift_scan.py's read_rank0() detects a resume boundary
    (`if line.startswith("epoch,"): continue` / segment counter) -- it must
    keep firing.
    """
    import tempfile

    mod = _load_logging_mod()
    with tempfile.TemporaryDirectory() as d:
        fname = os.path.join(d, "log_r0.csv")
        first = mod.CSVLogger(fname, ("%d", "itr"), ("%.2f", "loss"))
        first.log(0, 1.0)
        first.close()

        second = mod.CSVLogger(fname, ("%d", "itr"), ("%.2f", "loss"), mode="+a")
        second.log(1, 2.0)
        second.close()

        lines = open(fname).read().splitlines()
        assert lines == ["itr,loss", "0,1.00", "itr,loss", "1,2.00"]


def test_close_is_idempotent():
    """`__del__` calls close() again at teardown; a caller might also close()
    explicitly. Neither should raise.
    """
    import tempfile

    mod = _load_logging_mod()
    with tempfile.TemporaryDirectory() as d:
        fname = os.path.join(d, "log_r0.csv")
        logger = mod.CSVLogger(fname, ("%d", "itr"))
        logger.close()
        logger.close()  # must not raise
