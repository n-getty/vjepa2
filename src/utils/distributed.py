# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from src.utils.logging import get_logger

logger = get_logger()


_PMI_VAR_CHAINS = {
    "RANK": ("PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK", "PALS_RANKID"),
    # Aurora's PALS does NOT export a global size — only PALS_LOCAL_SIZE per
    # node — so we resolve SIZE by either reading PMI_SIZE/PMIX_SIZE/OMPI_*
    # directly, or computing PALS_LOCAL_SIZE * num_nodes from PBS_NODEFILE.
    "SIZE": ("PMI_SIZE", "PMIX_SIZE", "OMPI_COMM_WORLD_SIZE"),
    "LOCAL_RANK": (
        "PMI_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "PALS_LOCAL_RANKID",
        "LOCAL_RANK",
    ),
}


def _get_pmi_env(kind):
    for var in _PMI_VAR_CHAINS[kind]:
        if var in os.environ:
            return os.environ[var]
    if kind == "SIZE":
        # PALS fallback: total ranks = local_size * num_unique_nodes.
        local_size = os.environ.get("PALS_LOCAL_SIZE")
        nodefile = os.environ.get("PBS_NODEFILE")
        if local_size and nodefile and os.path.exists(nodefile):
            try:
                with open(nodefile) as f:
                    nodes = {line.strip() for line in f if line.strip()}
                return str(int(local_size) * len(nodes))
            except (OSError, ValueError):
                pass
        # Single-node fallback when no PBS_NODEFILE (e.g. SSH'd into the node).
        if local_size:
            return local_size
    return None


def clamp_encoder_bucket_mb(bucket_mb, grad_bytes):
    """DDP's post-step-1 bucket rebuild raises "Empty bucket specified" on XPU/xccl when the cap is large relative
    to the gradient bytes (vit_tiny, 22.1 MB: caps 1-10 train, 11/12/16/25/100 abort; vit_base at 25 is fine).
    Keep the cap <= 0.4x gradient size, floor 1 MB; models >= vit_small are unchanged at the 25 MB default."""
    return min(int(bucket_mb), max(1, int(0.4 * grad_bytes / 2**20)))


def is_dist_initialized():
    return dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1)


def _select_backend():
    """Choose a torch.distributed backend appropriate for the local accelerator.

    Order of preference:
      1. XPU present (Aurora / Intel Max): prefer xccl if torch ships it, else
         oneCCL via `ccl` (requires `oneccl_bindings_for_pytorch` to be importable).
      2. CUDA present: nccl.
      3. CPU-only: gloo.
    The caller (the platform launcher) is responsible for setting the local
    accelerator device *before* this is reached (e.g. torch.xpu.set_device(local_rank)
    or CUDA_VISIBLE_DEVICES pin); we do not touch device state here.
    """
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    force_xpu = os.environ.get("VJEPA_FORCE_XPU") == "1"
    if xpu_available or force_xpu:
        if hasattr(dist, "is_xccl_available") and dist.is_xccl_available():
            return "xccl"
        try:
            import oneccl_bindings_for_pytorch  # noqa: F401
            return "ccl"
        except Exception as e:
            # Do NOT silently fall back to gloo on XPU: gloo runs collectives on
            # the CPU and handles bf16 poorly, so a "successful" run would
            # quietly route every gradient AllReduce through CPU/fp32 at a
            # fraction of the throughput — looking like a slow run, not a
            # misconfiguration. Fail loud instead. Set VJEPA_ALLOW_GLOO=1 only
            # for deliberate CPU-collective debugging.
            if os.environ.get("VJEPA_ALLOW_GLOO") == "1":
                logger.warning(
                    "XPU detected but neither xccl nor oneccl_bindings_for_pytorch "
                    f"is available ({e}); VJEPA_ALLOW_GLOO=1 set, using gloo "
                    "(CPU collectives — expect degraded throughput)."
                )
                return "gloo"
            raise RuntimeError(
                "XPU is available but no XPU-capable distributed backend was "
                f"found: torch.distributed.is_xccl_available() is False and "
                f"`import oneccl_bindings_for_pytorch` failed ({e}). Refusing to "
                "fall back to gloo (CPU collectives) on XPU. Check that the "
                "`frameworks` module is loaded and oneCCL is on PYTHONPATH "
                "(see python-env-shadowing-hpc). Set VJEPA_ALLOW_GLOO=1 to "
                "override for debugging only."
            )
    if torch.cuda.is_available():
        return "nccl"
    return "gloo"


def _try_mpi4py_broadcast_master_addr():
    """If MASTER_ADDR is missing and we're under MPI, broadcast rank-0's hostname.

    Only invoked when we have PMI/PALS env (i.e. we know we're under mpiexec)
    *and* the launcher hasn't already exported MASTER_ADDR. Safe no-op otherwise.
    """
    try:
        from mpi4py import MPI
    except Exception:
        return None
    comm = MPI.COMM_WORLD
    host = os.uname()[1] if comm.Get_rank() == 0 else None
    host = comm.bcast(host, root=0)
    return host


def _oneccl_uses_mpi_transport():
    """True when oneCCL is configured to call MPICH directly.

    `CCL_ATL_TRANSPORT=mpi` / `CCL_KVS_MODE=mpi` / `CCL_KVS_USE_MPI_RANKS=1`
    make oneCCL's transport layer issue real MPI calls (`internal_Comm_rank`
    and friends) on the first collective. The alternative block used by the
    HSDP/scale-out launchers (`CCL_PROCESS_LAUNCHER=none`,
    `CCL_ATL_TRANSPORT=ofi`, `CCL_KVS_MODE` unset) never enters MPICH at all.
    Only the former regime needs MPI to have been initialized.
    """
    return (
        os.environ.get("CCL_ATL_TRANSPORT") == "mpi"
        or os.environ.get("CCL_KVS_MODE") == "mpi"
        or os.environ.get("CCL_KVS_USE_MPI_RANKS") == "1"
    )


def _mpi_init_barrier_if_required(backend):
    """Initialize MPICH (via mpi4py) before the first oneCCL collective.

    WHY. Under `mpiexec --pmi=pmix` the ranks are launched by PMIx, not by MPI,
    so MPICH is never initialized unless some Python code imports mpi4py
    (importing it calls `MPI_Init`). When oneCCL is ALSO configured for the
    mpi transport (see `_oneccl_uses_mpi_transport`), the result is a failure
    that looks nothing like its cause:

      * `init_process_group(backend='xccl')` SUCCEEDS on every rank -- it only
        stands up the TCP store, and oneCCL's KVS is created lazily.
      * the first real collective -- a bare `all_reduce`, or the parameter
        broadcast inside `DistributedDataParallel.__init__` -- dies on every
        rank with `Attempting to use an MPI routine (internal_Comm_rank)
        before initializing or after finalizing MPICH`, with no Python
        traceback, after the model has already loaded.

    Aurora production multi-node runs therefore need
    `from mpi4py import MPI; MPI.COMM_WORLD.Barrier()` before `init_process_group()`.

    This lives in `init_distributed()` because it is the single
    bootstrap chokepoint -- putting it here fixes every trainer, eval and
    probe launcher at once instead of N copies that drift.

    GATED, not unconditional. The scale-out HSDP launchers
    (`scripts/lib/aurora_hsdp_env.sh`) deliberately run `ATL_TRANSPORT=ofi` /
    `PROCESS_LAUNCHER=none` and are validated to 3072 ranks without MPI ever
    being initialized; adding an `MPI_Init` + world barrier to that path would
    be an unrequested change to a working configuration at a scale where
    startup cost is already 12 min/slice. So we act only in the regime that
    actually requires it.
    """
    if backend not in ("xccl", "ccl"):
        return
    if not _oneccl_uses_mpi_transport():
        return
    if os.environ.get("VJEPA_SKIP_MPI_BARRIER") == "1":
        logger.warning("VJEPA_SKIP_MPI_BARRIER=1 -- skipping the pre-init MPI barrier")
        return
    try:
        from mpi4py import MPI  # importing initializes MPICH

        MPI.COMM_WORLD.Barrier()
        logger.info("pre-init MPI.COMM_WORLD.Barrier() done (oneCCL mpi transport)")
    except Exception:
        # Loud, but not fatal: if mpi4py is genuinely unavailable the run will
        # fail at the first collective anyway, and the message below is what
        # tells the next reader why.
        logger.exception(
            "oneCCL is configured for the mpi transport (CCL_ATL_TRANSPORT/"
            "CCL_KVS_MODE=mpi) but the pre-init mpi4py barrier FAILED. The "
            "first collective will likely die with 'Attempting to use an MPI "
            "routine ... before initializing ... MPICH'. Either make mpi4py "
            "importable (`module load frameworks`) or switch the launcher to "
            "the ofi/none CCL block."
        )


def init_distributed(port=37129, rank_and_world_size=(None, None)):
    # try to set all environment variables to avoid triggering a segfault
    # environment variables can be reallocated during the execution of torch.distributed.init_process_group
    # the idea is a race condition may trigger if init_progress_group is modifying an environment variable at
    # the same time as Python, so we try to set all environs before initializing distributed
    if "SLURM_JOB_ID" in os.environ:
        # Use the slurm_tmpdir (if it exists) instead of /tmp
        tmpdir = Path(f"/scratch/slurm_tmpdir/{os.environ['SLURM_JOB_ID']}")
        if tmpdir.exists():
            os.environ["TMPDIR"] = str(tmpdir)

    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()

    rank, world_size = rank_and_world_size

    if (rank is None) or (world_size is None):
        # 1) SLURM
        if "SLURM_NTASKS" in os.environ and "SLURM_PROCID" in os.environ:
            world_size = int(os.environ["SLURM_NTASKS"])
            rank = int(os.environ["SLURM_PROCID"])
            os.environ.setdefault("MASTER_ADDR", os.environ.get("HOSTNAME", "localhost"))
        # 2) PMI / PMIX / PALS / OMPI  (PBS + mpiexec on Polaris and Aurora)
        elif _get_pmi_env("RANK") is not None and _get_pmi_env("SIZE") is not None:
            rank = int(_get_pmi_env("RANK"))
            # PMIx SIZE is unreliable when several independent `mpiexec
            # --pmi=pmix` sub-launches share one PBS allocation's PMIx
            # namespace (the multi-MPI-per-PBS-job orchestrator pattern):
            # different hosts of the SAME task have been observed reporting
            # different SIZE values (e.g. host 0 sees the true task size,
            # other hosts see their own per-host rank count instead), which
            # silently breaks any collective (DDP construction, barriers).
            # RANK from PMI is reliable; prefer an orchestrator-supplied
            # WORLD_SIZE env (the true per-task world) over PMI SIZE when set.
            env_world_size = os.environ.get("WORLD_SIZE")
            world_size = int(env_world_size) if env_world_size else int(_get_pmi_env("SIZE"))
            master_addr = os.environ.get("MASTER_ADDR")
            if not master_addr:
                nodefile = os.environ.get("PBS_NODEFILE")
                if nodefile and os.path.exists(nodefile):
                    with open(nodefile, "r") as f:
                        master_addr = f.readline().strip()
                else:
                    # last resort: only Aurora gets here; mpi4py is in the
                    # `frameworks` module so the import generally succeeds
                    master_addr = _try_mpi4py_broadcast_master_addr() or os.uname()[1]
                os.environ["MASTER_ADDR"] = master_addr
        # 3) Generic torchrun-style env://
        elif "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            os.environ.setdefault("MASTER_ADDR", "localhost")
        else:
            logger.info("No distributed env vars set (distributed training not available)")
            os.environ.setdefault("MASTER_ADDR", "localhost")
            return 1, 0
    else:
        os.environ.setdefault("MASTER_ADDR", "localhost")

    if world_size <= 1:
        return 1, 0

    master_port = int(os.environ.get("MASTER_PORT", port))
    os.environ["MASTER_PORT"] = str(master_port)
    backend = _select_backend()
    # 900 s, not torch's 300. 192 ranks were MEASURED to need more than 300 s to
    # rendezvous on Aurora and died with DistStoreError; the whole 16n launcher
    # family omits this env var and so silently took the too-short default. A
    # too-long timeout costs nothing on a healthy job -- it only delays how fast
    # a genuinely-hung one is declared dead -- so the safe direction is up. The
    # scale-out path raises it further still (scripts/lib/aurora_hsdp_env.sh sets
    # 3600 for 3072 ranks).
    timeout_seconds = int(os.environ.get("TORCH_DIST_TIMEOUT_SECONDS", "900"))
    logger.info(
        f"init_process_group backend={backend} world_size={world_size} rank={rank} "
        f"master={os.environ['MASTER_ADDR']}:{master_port}"
    )
    # Must precede init_process_group: oneCCL's mpi transport assumes MPICH is
    # already up by the time the first collective runs. See the function's
    # docstring for the failure signature when it is not.
    _mpi_init_barrier_if_required(backend)
    # NOTE: we deliberately do *not* pass `device_id=` here. On XPU multi-node
    # it hangs DataLoader workers (seen in other XPU trainers). The
    # launcher pins the device per-rank before this call.
    try:
        torch.distributed.init_process_group(
            backend=backend,
            world_size=world_size,
            rank=rank,
            timeout=timedelta(seconds=timeout_seconds),
        )
    except Exception:
        logger.exception(
            "Failed to initialize distributed process group "
            f"(rank={rank}, world_size={world_size}, master={os.environ['MASTER_ADDR']}:{master_port})"
        )
        raise

    return world_size, rank


def destroy_distributed():
    _CONTROL_GROUP.clear()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ---- control-plane collectives (rank agreement, save generation, resume verdict) ----------------------
# Small integer vectors whose RESULT decides what every rank does next.
# Default is the native device backend (VJEPA_CONTROL_BACKEND=device): the D3/D4 stale-allreduce defect
# on Aurora xccl (frameworks/2026.1.0) was root-caused to post-XCCL os.fork() triggered by lazy
# torch_shm_manager startup under `file_system` sharing, fixed in app/main_dist_aurora.py
# (_configure_mp_sharing_strategy defaults to `file_descriptor` and prewarms `file_system` before XCCL
# init; validated 2n-64n fresh + exact warm resume, jobs 9245386, 9246856, 9246938, 9248703, 9248705).
# Set VJEPA_CONTROL_BACKEND=gloo to route control collectives over the lazy-init CPU gloo group instead.
_CONTROL_GROUP = {}


def control_group():
    """The CPU process group for control-plane collectives (created once, COLLECTIVE on first use).

    None = the default group (already gloo, e.g. CPU tests). Raises if dist is not initialized.
    TORCH_GLOO_LAZY_INIT=1 (defaulted here) connects only the pairs an algorithm uses, so a 3072-rank
    job does not open a full mesh of sockets.
    """
    if dist.get_backend() == "gloo":
        return None
    if "g" not in _CONTROL_GROUP:
        os.environ.setdefault("TORCH_GLOO_LAZY_INIT", "1")
        _CONTROL_GROUP["g"] = dist.new_group(backend="gloo")
    return _CONTROL_GROUP["g"]


def control_all_reduce(values, op, device=None):
    """Reduce a short list of ints over EVERY rank and return the list on every rank. COLLECTIVE.

    Uncollective (returns `values`) when torch.distributed is not initialized. Defaults to the native
    device backend (`VJEPA_CONTROL_BACKEND=device`, kernel-filled int32); set
    `VJEPA_CONTROL_BACKEND=gloo` to use the CPU gloo control group as a fallback.
    """
    vals = [int(v) for v in values]
    if not (dist.is_available() and dist.is_initialized()):
        return vals
    if os.environ.get("VJEPA_CONTROL_BACKEND", "device") != "gloo":
        t = torch.zeros(len(vals), dtype=torch.int32, device=device)
        for i, v in enumerate(vals):
            if v:
                t[i].fill_(v)
        dist.all_reduce(t, op=op)
        return [int(x) for x in t.tolist()]
    t = torch.tensor(vals, dtype=torch.int64)
    dist.all_reduce(t, op=op, group=control_group())
    return [int(x) for x in t.tolist()]


class AllGather(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous()
            outputs = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
            dist.all_gather(outputs, x)
            return torch.cat(outputs, 0)
        return x

    @staticmethod
    def backward(ctx, grads):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            s = (grads.shape[0] // dist.get_world_size()) * dist.get_rank()
            e = (grads.shape[0] // dist.get_world_size()) * (dist.get_rank() + 1)
            grads = grads.contiguous()
            dist.all_reduce(grads)
            return grads[s:e]
        return grads


class AllReduceSum(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads


class AllReduce(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous() / dist.get_world_size()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads
