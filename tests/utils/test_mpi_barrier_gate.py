"""The pre-init MPI barrier must fire for the oneCCL mpi transport and ONLY there.

Both directions matter and they fail differently:

  * Not firing when it should -> job 8925117: init_process_group succeeds on
    every rank, the model loads, and then DDP construction dies with
    "Attempting to use an MPI routine (internal_Comm_rank) before
    initializing or after finalizing MPICH". No traceback, ~50 s of a 4 h
    slice burned per attempt.
  * Firing when it should not -> an unrequested MPI_Init + world barrier on
    the HSDP ofi/none path that is validated to 3072 ranks, where startup is
    already 12 min/slice.

So the gate is tested on the actual env blocks the launchers export, not on
synthetic flags.
"""

import pytest

from src.utils.distributed import _mpi_init_barrier_if_required, _oneccl_uses_mpi_transport

# downstream arm scripts and the whole pmix/mpi launcher family.
MPI_TRANSPORT_ENV = {
    "CCL_PROCESS_LAUNCHER": "pmix",
    "CCL_ATL_TRANSPORT": "mpi",
    "CCL_KVS_MODE": "mpi",
    "CCL_KVS_USE_MPI_RANKS": "1",
}

# scripts/lib/aurora_hsdp_env.sh -- note it explicitly *unsets* KVS_MODE.
OFI_TRANSPORT_ENV = {
    "CCL_PROCESS_LAUNCHER": "none",
    "CCL_ATL_TRANSPORT": "ofi",
    "CCL_KVS_IFACE": "hsn0",
}


def _apply(monkeypatch, env, clear=("CCL_ATL_TRANSPORT", "CCL_KVS_MODE", "CCL_KVS_USE_MPI_RANKS")):
    for k in clear:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_detects_mpi_transport(monkeypatch):
    _apply(monkeypatch, MPI_TRANSPORT_ENV)
    assert _oneccl_uses_mpi_transport()


def test_ofi_transport_is_not_mpi(monkeypatch):
    _apply(monkeypatch, OFI_TRANSPORT_ENV)
    assert not _oneccl_uses_mpi_transport()


@pytest.mark.parametrize("key,val", [
    ("CCL_ATL_TRANSPORT", "mpi"),
    ("CCL_KVS_MODE", "mpi"),
    ("CCL_KVS_USE_MPI_RANKS", "1"),
])
def test_any_single_mpi_knob_is_enough(monkeypatch, key, val):
    """A launcher that sets only one of the three still reaches MPICH."""
    _apply(monkeypatch, {key: val})
    assert _oneccl_uses_mpi_transport()


class _Spy:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1


@pytest.fixture
def spy(monkeypatch):
    """Stand in for mpi4py so the test needs no MPI runtime."""
    s = _Spy()
    import sys
    import types

    mod = types.ModuleType("mpi4py")
    comm = types.SimpleNamespace(Barrier=s)
    mod.MPI = types.SimpleNamespace(COMM_WORLD=comm)
    monkeypatch.setitem(sys.modules, "mpi4py", mod)
    return s


def test_barrier_runs_on_xccl_with_mpi_transport(monkeypatch, spy):
    _apply(monkeypatch, MPI_TRANSPORT_ENV)
    monkeypatch.delenv("VJEPA_SKIP_MPI_BARRIER", raising=False)
    _mpi_init_barrier_if_required("xccl")
    assert spy.calls == 1


def test_barrier_skipped_on_ofi_transport(monkeypatch, spy):
    """The 3072-rank HSDP path must be left exactly as validated."""
    _apply(monkeypatch, OFI_TRANSPORT_ENV)
    _mpi_init_barrier_if_required("xccl")
    assert spy.calls == 0


@pytest.mark.parametrize("backend", ["nccl", "gloo"])
def test_barrier_skipped_for_non_ccl_backends(monkeypatch, spy, backend):
    _apply(monkeypatch, MPI_TRANSPORT_ENV)
    _mpi_init_barrier_if_required(backend)
    assert spy.calls == 0


def test_escape_hatch(monkeypatch, spy):
    _apply(monkeypatch, MPI_TRANSPORT_ENV)
    monkeypatch.setenv("VJEPA_SKIP_MPI_BARRIER", "1")
    _mpi_init_barrier_if_required("xccl")
    assert spy.calls == 0


def test_barrier_failure_is_not_fatal(monkeypatch):
    """A broken mpi4py must not turn a recoverable warning into a crash."""
    import sys
    import types

    mod = types.ModuleType("mpi4py")

    def boom():
        raise RuntimeError("no MPI here")

    mod.MPI = types.SimpleNamespace(COMM_WORLD=types.SimpleNamespace(Barrier=boom))
    monkeypatch.setitem(sys.modules, "mpi4py", mod)
    _apply(monkeypatch, MPI_TRANSPORT_ENV)
    monkeypatch.delenv("VJEPA_SKIP_MPI_BARRIER", raising=False)
    _mpi_init_barrier_if_required("xccl")  # must not raise
