# Aurora (PBS + PALS/mpiexec, Intel XPU + oneCCL) multi-node launcher for V-JEPA 2.1.
#
# Mirrors the structure of app/main_dist_polaris.py:
#   login-node (default): read YAML, materialize <folder>/params-pretrain.yaml,
#                         generate <folder>/_submit.pbs, qsub it.
#   compute-node (--train_mode): pin XPU tile from PALS local rank,
#                                let init_distributed() pick up PMI/PALS env,
#                                hand off to app.scaffold.main.
#
# The Aurora-specific CCL env block (CCL_PROCESS_LAUNCHER=pmix, CCL_ATL_TRANSPORT=mpi,
# CCL_WORKER_COUNT=1, FI_PROVIDER=cxi, ...) follows the "Production multi-node"
# Aurora oneCCL recommendations from the ALCF user-guides.

import argparse
import os
import sys


def _configure_threading_env():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(key, "1")


_configure_threading_env()


# Defensive: pin per-rank XPU visibility *before* any torch import. Without
# ZE_AFFINITY_MASK pinning, level-zero opens 144 contexts (12 ranks * 12 tiles)
# on a node which trips the L0 device-context limit (known Level Zero limit).
if "--train_mode" in sys.argv:
    for var in ("PALS_LOCAL_RANKID", "PMI_LOCAL_RANK", "MPI_LOCALRANKID",
                "OMPI_COMM_WORLD_LOCAL_RANK", "LOCAL_RANK"):
        if var in os.environ:
            # VJEPA_TILE_OFFSET (default 0) lets multiple independent mpiexec
            # launches share a 12-tile node on disjoint tiles -- e.g. three
            # 4-tile probe seeds packed onto one node at offsets 0/4/8. Offset
            # 0 preserves prior single-launch-per-node behavior exactly.
            _tile = int(os.environ[var]) + int(os.environ.get("VJEPA_TILE_OFFSET", "0"))
            os.environ["ZE_AFFINITY_MASK"] = str(_tile)
            break
    # MP_SOCKET_DIR IS A NO-OP with this torch build -- verified 2026-08-06, the
    # string appears nowhere in the install: 0 hits across the python tree,
    # libshm.so, and the torch_shm_manager binary. It was inherited from the
    # earlier XPU port and credited in comments as an active mitigation for the
    # DataLoader-worker failures, which sent at least one investigation looking
    # past a knob that was never connected to anything.
    #
    # Kept, set-only-if-unset, purely because it is free and some future torch or
    # a wrapper may read it. It must NOT be cited as a fix. The strategy that IS
    # in effect is set_sharing_strategy("file_system") below (~:358): the default
    # file_descriptor sharing exhausts file handles under XPU; file_system stays
    # bounded.
    os.environ.setdefault("MP_SOCKET_DIR", "/tmp")

import copy
import datetime
import pprint
import shutil
import subprocess
import traceback
from pathlib import Path

import yaml

from app.scaffold import main as app_main
from evals.scaffold import main as eval_main
from src.utils.logging import get_logger, git_information

logger = get_logger(force=True)


parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, default="configs.yaml",
                    help="YAML config file to launch.")
parser.add_argument("--folder", type=str, default=None,
                    help="If set, overrides the 'folder' field in the YAML.")
parser.add_argument("--account", type=str, default=os.environ.get("VJEPA_ACCOUNT"),
                    help="PBS account. Defaults to $VJEPA_ACCOUNT. Required.")
parser.add_argument("--partition", type=str, default="debug",
                    help="PBS queue (Aurora: debug ≤2n×1h, debug-scaling 2–256n×1h, "
                         "prod routes to small/medium/large).")
parser.add_argument("--time", type=int, default=60,
                    help="Wall time in minutes.")
parser.add_argument("--filesystems", type=str, default="home:flare",
                    help="PBS -l filesystems= value.")
parser.add_argument("--nodes", type=int, default=None,
                    help="Override 'nodes' field in YAML.")
parser.add_argument("--tasks_per_node", type=int, default=None,
                    help="Override 'tasks_per_node' field (tiles per node; 12 on Aurora).")
parser.add_argument("--cpus_per_task", type=int, default=8,
                    help="mpiexec --depth value. 8 leaves headroom for OMP+dataloader.")
parser.add_argument("--master_port", type=int, default=29500)
parser.add_argument("--stage_data", action="store_true",
                    help="Rsync data.datasets entries to /tmp/vjepa_data/<job> on each node "
                         "before training. Only correct if entries are directories "
                         "(WebDataset shards), not CSV files.")
parser.add_argument("--no_copy_code", action="store_true",
                    help="Skip copying the code tree into <folder>/code (use repo as-is).")
parser.add_argument("--extra_env", action="append", default=[],
                    help="Extra `KEY=VAL` env vars to export in the PBS script (repeatable).")
parser.add_argument("--venv", type=str,
                    default=os.environ.get("PYTHON_BIN_VENV"),
                    help="Optional venv to activate after `module load frameworks`. "
                         "On Aurora the recommended path is no venv — install missing "
                         "packages to --user so the IPEX/oneCCL stack stays consistent.")
parser.add_argument("--depends_on", type=str, default=None,
                    help="PBS job id this job should run after (afterok dependency).")
parser.add_argument("--dry_run", action="store_true",
                    help="Build PBS script and dump it, but don't qsub.")

# compute-node-only flags
parser.add_argument("--train_mode", action="store_true",
                    help="Internal: signals execution on a compute node.")
parser.add_argument("--local_data_root", type=str, default=None,
                    help="Internal: /tmp/vjepa_data/<job> root to remap data.datasets onto.")
parser.add_argument("--params_path", type=str, default=None,
                    help="Internal: path to params-pretrain.yaml dumped by the login node. "
                         "Overrides --fname on the compute node so all ranks read the same file.")


# ----------------------------------------------------------------------------
# Login-node: build PBS script and submit
# ----------------------------------------------------------------------------

FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_PACKAGES = ("app", "src", "evals")


def _is_framework_dir(path):
    return Path(path).resolve() == FRAMEWORK_ROOT


def _git_head(path):
    try:
        cmd = ["git", "-C", path, "rev-parse", "HEAD", "--abbrev-ref", "HEAD"]
        commit, branch = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).split()
    except (OSError, subprocess.CalledProcessError, ValueError):
        return "unknown\n"
    return f"branch: {branch}\ncommit: {commit}\n"


def copy_code_folder(code_folder):
    ignore_patterns = ["__pycache__", ".vscode", ".git", "core", ".runtime_configs",
                       "checkpoints", "head_phases", ".claude"]
    if os.path.exists(code_folder):
        logger.info(f"Removing existing code folder: {code_folder}")
        shutil.rmtree(code_folder)
    ignore = shutil.ignore_patterns(*ignore_patterns)
    if _is_framework_dir("."):
        shutil.copytree(".", code_folder, ignore=ignore)
        return
    # Launched from a domain repo: snapshot the framework packages, then the domain repo beside them.
    clashes = [name for name in FRAMEWORK_PACKAGES if os.path.exists(name)]
    if clashes:
        raise RuntimeError(f"Domain repo has top-level {clashes}, which would hide the framework's. Rename them.")
    shutil.copytree(".", code_folder, ignore=ignore)
    for name in FRAMEWORK_PACKAGES:
        shutil.copytree(FRAMEWORK_ROOT / name, os.path.join(code_folder, name), ignore=ignore)


def maybe_timestamp_folder(params):
    folder = params["folder"]
    load_checkpoint = params.get("meta", {}).get("load_checkpoint", False)
    if not load_checkpoint and Path(folder).exists() and any(Path(folder).iterdir()):
        ts = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        new_folder = folder.rstrip("/") + f"_{ts}"
        logger.info(f"Folder {folder} exists; using {new_folder}")
        params["folder"] = new_folder
    return params


def _wants_expandable_segments(params, tasks_per_node):
    """True only where expandable_segments was shown to help and not to crash.

    Measured on frameworks/2026.1.0: at 12 ranks/node (1 and 2 nodes) it fixes the
    step-time collapse with activation checkpointing off. At 4 ranks/node DDP setup
    segfaulted with it (rank 0 broadcast) and ran without it.
    """
    if params.get("app") != "vjepa_2_1" or "eval_name" in params:
        return False
    if params.get("model", {}).get("use_activation_checkpointing", False):
        return False
    if int(tasks_per_node) != 12:
        logger.warning(
            "use_activation_checkpointing=false at %s ranks/node: not setting expandable_segments "
            "(crashes below 12). Device memory may fill and steps slow down; consider checkpointing.",
            tasks_per_node,
        )
        return False
    return True


def build_pbs_script(folder, job_name, account, partition, walltime_minutes,
                     nodes, tasks_per_node, cpus_per_task, filesystems, master_port,
                     params_path, code_folder, stage_data, dataset_paths, extra_env,
                     venv, alloc_expandable=False):
    nnodes = int(nodes)
    nranks = int(tasks_per_node)
    ndepth = int(cpus_per_task)
    ntotranks = nnodes * nranks

    hours, mins = divmod(int(walltime_minutes), 60)
    walltime = f"{hours:02d}:{mins:02d}:00"

    aurora_env = [
        f"ulimit -S -c {os.environ.get('VJEPA_CORE_LIMIT', '0')}",  # core dumps off; VJEPA_CORE_LIMIT=unlimited to debug
        # Default frameworks (2025.3.1) is the only env where mpi4py + mpich
        # libs are co-loaded — required for the pre-`init_process_group` MPI
        # barrier (needed for production multi-node runs).
        # webdataset+decord+braceexpand are user-installed for python3.12.
        "module load frameworks",
        f"source {venv}/bin/activate" if venv else "",
        # Tile addressing: split each GPU into 2 tiles → 12 tiles/node.
        "export ZE_FLAT_DEVICE_HIERARCHY=FLAT",
        "export MPICH_GPU_SUPPORT_ENABLED=1",
        # oneCCL multi-node block for production multi-node runs.
        # Tested 2026-06-05: CCL_ALLREDUCE=topo + rabenseifner from ALCF
        # docs was ~4% SLOWER than ring at 16n / 192 ranks for our DDP workload
        # (rabenseifner's intra-node fanout overhead exceeds inter-node savings
        # at only 16 nodes — ALCF's "large scale" recs target 64+ nodes).
        "export CCL_PROCESS_LAUNCHER=pmix",
        "export CCL_ATL_TRANSPORT=mpi",
        "export CCL_KVS_MODE=mpi",
        "export CCL_KVS_USE_MPI_RANKS=1",
        "export CCL_CONFIGURATION=cpu_gpu_dpcpp",
        "export CCL_KVS_CONNECTION_TIMEOUT=600",
        "export CCL_OP_SYNC=1",
        # CCL_WORKER_COUNT=4 caused a 48x AllGather regression elsewhere.
        "export CCL_WORKER_COUNT=1",
        "export CCL_ALLREDUCE=ring",
        "export CCL_CHUNK_SIZE=16777216",
        # Slingshot 11 fabric.
        "export FI_PROVIDER=cxi",
        "export PYTHONFAULTHANDLER=1",
        "export TMPDIR=/tmp",
        f"export OMP_NUM_THREADS={ndepth}",
        'export http_proxy="http://proxy.alcf.anl.gov:3128"',
        'export https_proxy="http://proxy.alcf.anl.gov:3128"',
        'export ftp_proxy="http://proxy.alcf.anl.gov:3128"',
    ]
    aurora_env = [line for line in aurora_env if line]
    for kv in extra_env:
        aurora_env.append(f"export {kv}")
    if alloc_expandable:
        # Without this the XPU caching allocator fragments with activation checkpointing
        # off (ViT-L, bs=16: steps went from 3.5 s to 14-73 s). Set after extra_env so a
        # caller's PYTORCH_ALLOC_CONF wins. See _wants_expandable_segments for the limits.
        aurora_env.append(
            'if [[ "${VJEPA_DIST_STRATEGY:-ddp}" == "ddp" ]]; then '
            'export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"; fi'
        )

    master = [
        'if [[ -f "${PBS_NODEFILE:-}" ]]; then',
        '  MASTER_ADDR=$(head -n1 "$PBS_NODEFILE")',
        'else',
        '  MASTER_ADDR=$(hostname)',
        'fi',
        "export MASTER_ADDR",
        f"export MASTER_PORT={master_port}",
        f"export WORLD_SIZE={ntotranks}",
    ]

    staging_block = ""
    local_data_flag = ""
    # ONE plan for the stage list and the runtime remap (run_training): both come
    # from app.staging.dataset_remap, which covers data AND
    # img_data, rejects CSV/file-list entries and basename collisions. The old
    # loop staged only data.datasets while run_training remapped img_data too.
    # `dataset_paths` may be the parsed config (preferred) or a legacy list.
    from app.staging import dataset_remap

    if isinstance(dataset_paths, dict):
        _stage_cfg = dataset_paths
    else:
        _stage_cfg = {"data": {"datasets": list(dataset_paths or [])}}
    stage_plan = dataset_remap(_stage_cfg, "$LOCAL_DATA_DIR") if stage_data else []
    if stage_data and stage_plan:
        stage_script_path = os.path.join(folder, "_stage_data.sh")
        stage_script = ["#!/bin/bash", "set -eo pipefail",
                        'echo "[$HOSTNAME] staging started: $(date)"',
                        f'export LOCAL_DATA_DIR="/tmp/vjepa_data/{job_name}_${{PBS_JOBID}}"',
                        "mkdir -p $LOCAL_DATA_DIR"]
        for ent in stage_plan:
            # No `|| true`: a failed rsync must fail the stage, not leave a
            # partial tree that the remap then points every rank at.
            stage_script.append(
                f'rsync -a --info=progress2 --ignore-existing {ent["src"]}/ {ent["dst"]}/'
            )
        stage_script.append('echo "[$HOSTNAME] staging complete: $(date)"')
        with open(stage_script_path, "w") as f:
            f.write("\n".join(stage_script))
        os.chmod(stage_script_path, 0o755)

        staging_block = "\n".join([
            'echo "--- starting parallel data staging ---"',
            # One process per node, no cpu-bind so rsync has free run of all cores.
            f'mpiexec -n {nnodes} -ppn 1 --cpu-bind none {stage_script_path}',
            f'export LOCAL_DATA_DIR="/tmp/vjepa_data/{job_name}_${{PBS_JOBID}}"',
            'echo "--- staging complete ---"',
        ])
        local_data_flag = "--local_data_root $LOCAL_DATA_DIR"

    script = f"""#!/bin/bash -l
#PBS -N {job_name}
#PBS -l select={nnodes}
#PBS -l walltime={walltime}
#PBS -l filesystems={filesystems}
#PBS -q {partition}
#PBS -A {account}

set -eo pipefail

echo "JOB START: $(date)"
echo "Nodes: {nnodes} Total ranks: {ntotranks} ppn: {nranks} cpus/task: {ndepth}"

cd {code_folder}

{chr(10).join(aurora_env)}

{chr(10).join(master)}

{staging_block}

echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=$WORLD_SIZE"

mpiexec --pmi=pmix -n {ntotranks} -ppn {nranks} \\
    --cpu-bind depth --depth {ndepth} \\
    python -m app.main_dist_aurora --train_mode \\
        --fname {params_path} --params_path {params_path} {local_data_flag}

echo "JOB END: $(date)"
"""
    return script


def submit(args):
    with open(args.fname, "r") as f:
        params = yaml.safe_load(f)

    if args.folder:
        params["folder"] = args.folder
    if args.nodes:
        params["nodes"] = args.nodes
    if args.tasks_per_node:
        params["tasks_per_node"] = args.tasks_per_node

    params = maybe_timestamp_folder(params)

    folder = params["folder"] = os.path.abspath(params["folder"])
    Path(folder).mkdir(parents=True, exist_ok=True)
    job_name = Path(folder.rstrip("/")).name

    code_folder = os.path.join(folder, "code")
    if args.no_copy_code:
        code_folder = os.getcwd()
        if not _is_framework_dir(code_folder):
            args.extra_env = [f"PYTHONPATH={FRAMEWORK_ROOT}:${{PYTHONPATH:-}}"] + list(args.extra_env)
    else:
        copy_code_folder(code_folder)

    params_path = os.path.join(folder, "params-pretrain.yaml")
    with open(params_path, "w") as f:
        yaml.safe_dump(params, f, sort_keys=False)

    with open(os.path.join(folder, "git-info.txt"), "w") as f:
        f.write(git_information())
        if not _is_framework_dir(os.getcwd()):
            f.write("\ndomain repo\n" + _git_head(os.getcwd()))

    dataset_paths = params  # parsed config: build_pbs_script stages data + img_data

    nodes = int(params.get("nodes", 1))
    tasks_per_node = int(params.get("tasks_per_node", 12))
    cpus_per_task = int(params.get("cpus_per_task", args.cpus_per_task))

    pbs = build_pbs_script(
        folder=folder, job_name=job_name, account=args.account,
        partition=args.partition, walltime_minutes=args.time,
        nodes=nodes, tasks_per_node=tasks_per_node, cpus_per_task=cpus_per_task,
        filesystems=args.filesystems, master_port=args.master_port,
        params_path=params_path, code_folder=code_folder,
        stage_data=args.stage_data, dataset_paths=dataset_paths,
        extra_env=args.extra_env, venv=args.venv,
        alloc_expandable=_wants_expandable_segments(params, tasks_per_node),
    )

    pbs_path = os.path.join(folder, "_submit.pbs")
    with open(pbs_path, "w") as f:
        f.write(pbs)
    logger.info(f"PBS script: {pbs_path}")

    if args.dry_run:
        logger.info("dry run — not submitting")
        print(pbs_path)
        return

    qsub_cmd = ["qsub"]
    if args.depends_on:
        qsub_cmd += ["-W", f"depend=afterok:{args.depends_on}"]
    qsub_cmd.append(pbs_path)

    try:
        result = subprocess.run(qsub_cmd, capture_output=True, text=True,
                                check=True, cwd=folder)
        job_id = result.stdout.strip()
        logger.info(f"qsub: {job_id}")
        print(job_id)
    except FileNotFoundError:
        logger.error("qsub not found. Run from an Aurora login node.")
        raise
    except subprocess.CalledProcessError as e:
        logger.error(f"qsub failed: {e.stderr}")
        raise


# ----------------------------------------------------------------------------
# Compute-node: pin XPU tile, init dist, hand off to scaffold.main
# ----------------------------------------------------------------------------

_SHM_PREWARM_TENSOR = None


def _configure_mp_sharing_strategy():
    """Configure torch.multiprocessing sharing strategy BEFORE XPU/XCCL init.

    Default is ``file_descriptor`` (not ``file_system``): on Aurora
    frameworks/2026.1.0, lazy startup of ``torch_shm_manager`` under
    ``file_system`` forks after XCCL initializes and corrupts cached oneCCL
    small-message buffers (jobs 9245168, 9245386, 9247151; see
    docs/aurora-performance/2026-12-21-xccl-stale-allreduce-report.md).
    Measured FD headroom under ``file_descriptor`` is ~410-1960 / 1,048,575
    across 2-64 nodes (parent flat; workers plateau <=33).

    If ``VJEPA_MP_SHARING_STRATEGY=file_system`` is requested, prewarm
    ``torch_shm_manager`` here (before ``init_distributed()``) unless
    ``VJEPA_SHM_PREWARM=0``, keeping a module-level reference alive so the
    manager starts before XCCL opens cached buffers (validated in job 9248448).
    """
    import torch

    global _SHM_PREWARM_TENSOR
    strategy = os.environ.get("VJEPA_MP_SHARING_STRATEGY", "file_descriptor")
    try:
        torch.multiprocessing.set_sharing_strategy(strategy)
    except Exception:
        pass
    if strategy == "file_system" and os.environ.get("VJEPA_SHM_PREWARM", "1") != "0":
        _SHM_PREWARM_TENSOR = torch.arange(4).share_memory_()
    return strategy


def run_training(args):
    from src.utils.distributed import _get_pmi_env, init_distributed
    import torch

    # -- SIGUSR1 -> stack dump, armed HERE rather than in the trainer.
    #
    # train.py:1088 registers the same handler, but only once it reaches the
    # training loop's setup. Everything before that -- import, XPU pin,
    # init_process_group, model build, dataset open -- runs with SIGUSR1
    # UNHANDLED, and the default disposition for SIGUSR1 is to terminate. So the
    # shell watchdog's no-first-iter path (scaling_ladder.sh:387), which exists
    # precisely to photograph a rank that never reached iteration 0, instead
    # killed all 24 of them with rc=138 (128+10) and produced no stacks at all:
    # job 8741955 arm n2_nw2_pf8_rep2, where every rank's last line is
    # scaffold.py's "Running pre-training of app: vjepa_2_1" -- i.e. stalled
    # inside importlib, an import the trainer's own registration sits behind.
    # The forensics were disarmed over exactly the window they were built for.
    #
    # chain=False and no file: dumps to this rank's stderr, which under the
    # ladder's `mpiexec -e rank.%r.err` is already per-rank, so attribution
    # comes free without knowing `folder` yet (we don't at this point). The
    # trainer's later register() simply supersedes this one and redirects to
    # its per-rank file -- registering twice is not an error, last wins.
    #
    # Unconditional, not env-gated: an unhandled SIGUSR1 is lethal whether or
    # not diagnostics are enabled, so making the handler opt-in would leave the
    # lethal default in place for every run that did not opt in.
    try:
        import faulthandler as _fh0
        import signal as _sig0

        _fh0.enable(all_threads=True)
        _fh0.register(_sig0.SIGUSR1, all_threads=True, chain=False)
    except Exception as _e0:  # never let diag setup block a run
        logger.warning(f"early faulthandler.register(SIGUSR1) failed: {_e0}")

    # IPEX provides the XPU primitives + the oneccl_bindings_for_pytorch
    # import side effect required when init_distributed() falls back to ccl.
    try:
        import intel_extension_for_pytorch  # noqa: F401
    except Exception as e:
        logger.warning(f"intel_extension_for_pytorch not importable: {e}")

    # ZE_AFFINITY_MASK was pinned at module load (before torch import) when
    # --train_mode was on sys.argv — see top-of-file note. Don't repin here.
    local_rank = int(_get_pmi_env("LOCAL_RANK") or "0")

    if not os.environ.get("MASTER_ADDR"):
        nodefile = os.environ.get("PBS_NODEFILE")
        if nodefile and os.path.exists(nodefile):
            with open(nodefile) as f:
                os.environ["MASTER_ADDR"] = f.readline().strip()
    os.environ.setdefault("MASTER_PORT", str(args.master_port))

    # Configure sharing strategy BEFORE XPU/XCCL init (see helper docstring).
    _configure_mp_sharing_strategy()

    cfg_path = args.params_path or args.fname
    with open(cfg_path, "r") as f:
        params = yaml.safe_load(f)
    params.setdefault("data", {})

    # Same function that built the stage list (build_pbs_script) and that the remap below uses -- one source of truth.
    if args.local_data_root:
        from app.staging import apply_dataset_remap

        apply_dataset_remap(params, args.local_data_root)

    # Eval probes (CSV-of-clips VideoDataset) carry their data paths under
    # experiment.data.dataset_{train,val}. When clips were staged to node-local
    # /tmp, stage_probe_clips.py wrote prefix-swapped CSVs under
    # <local_data_root>/csv/; repoint the config at those so VideoDataset reads
    # from /tmp. Only rewrite when the local CSV actually exists (staging ran),
    # so an unstaged run is untouched.
    if args.local_data_root and "experiment" in params:
        edata = params.get("experiment", {}).get("data", {})
        for key in ("dataset_train", "dataset_val"):
            csv = edata.get(key)
            if csv:
                local_csv = os.path.join(
                    args.local_data_root, "csv", os.path.basename(csv)
                )
                if os.path.exists(local_csv):
                    edata[key] = local_csv

    # Pin the XPU tile for THIS rank BEFORE init_process_group. Required for
    # both xccl and ccl backends; init_process_group does not accept device_id
    # on XPU multi-node (it hangs DataLoader workers — other XPU trainers table).
    # ZE_AFFINITY_MASK was set at module load (line 32-ish) so torch.xpu only
    # sees the one tile for this rank — the valid device index is 0, NOT
    # local_rank. Passing local_rank here errors "index out of range [0,1)".
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.set_device(0)

    world_size, rank = init_distributed()

    # Ensure the run folder exists before app_main opens log_r{rank}.csv.
    # Normally submit() pre-creates it on the login node, but when --train_mode
    # is launched directly (e.g. via run_train.sh on a held node) nothing has.
    # Rank 0 creates it; other ranks poll the filesystem instead of using
    # dist.barrier() — barrier on XPU here segfaults because init_process_group
    # was called without device_id (deliberately, per other XPU trainers table; passing
    # device_id hangs DataLoader workers on multi-node XPU).
    folder = params.get("folder")
    if folder:
        if rank == 0:
            Path(folder).mkdir(parents=True, exist_ok=True)
        else:
            import time
            for _ in range(600):
                if Path(folder).exists():
                    break
                time.sleep(0.1)

    if rank == 0:
        logger.info(f"World size: {world_size}; loaded params:")
        pprint.PrettyPrinter(indent=2).pprint(params)

    try:
        # Eval YAMLs (e.g. probe configs) carry `eval_name` and route
        # through `evals.scaffold.main`. Pretraining YAMLs carry `app` and route
        # through `app.scaffold.main`. Backward compatible: only the presence of
        # the `eval_name` key changes routing.
        if "eval_name" in params:
            eval_main(params["eval_name"], args_eval=params, resume_preempt=False)
        else:
            app_main(params["app"], args=params, resume_preempt=False)
    finally:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

        # Aurora teardown guard. Job 8739712's num_workers=2 arm did all its work
        # and still never returned: all 24 ranks wrote all 40 CSV rows at 15:46:53
        # and rank 0 finished the 15.0 GB checkpoint at 15:47:12. Ranks 12 and 15
        # had already exited at 15:47:02-03 with an uncaught
        #   terminate called after throwing an instance of 'std::system_error'
        #   what():  No such file or directory
        # thrown from a C++ destructor at interpreter shutdown. The rung then sat
        # until the walltime cap.
        #
        # Read that exception carefully: rank 0 threw the SAME one at 16:25:45,
        # when PBS sent SIGTERM. So it is what an ordinary signal-kill looks like
        # on this stack, not a signature unique to forked DataLoader workers, and
        # it was never traced to a frame -- whether it is causal or itself a
        # symptom of the shutdown path is not established. What IS specific to the
        # nw2 arm is that two ranks left early, on their own, after their work was
        # done; zero nw0 ranks in the same allocation did.
        #
        # TWO mitigations were listed here as "already active, do not re-propose".
        # BOTH claims were wrong, and in the same way -- set, but never reaching
        # the workers:
        #   * MP_SOCKET_DIR=/tmp -- a no-op with this torch build. The string
        #     appears nowhere in the install (see the module-top note).
        #   * set_sharing_strategy("file_system") (~:368) -- process-local, and
        #     does not cross the `spawn` boundary into the workers. Job 8740789
        #     caught them running file_descriptor while the parent was on
        #     file_system (see the scope warning at that call).
        # Neither can be counted as ruled out on the strength of having been set.
        #
        # A SECOND, different nw2 symptom exists and must not be conflated with
        # this one: 8740716/n1_nw2_prof failed at STARTUP, zero iterations, all 12
        # ranks dying in worker spawn with `torch_shm_manager: Invalid argument`
        # (libshm/core.cpp:62). This block is about the opposite case -- ranks that
        # finished all their work and threw on the way out.
        #
        # Symptom (B) now reproduces in a 12-rank toy with no XPU, no distributed
        # and no decode (job 8740789, stage `bare`): 12/12 ranks raise
        #   OSError: AF_UNIX path too long   (multiprocessing/connection.py:608)
        # from Python's resource_sharer -- a DIFFERENT socket from torch's
        # manager.sock, and a longer path. It is raised on the queue feeder
        # THREAD, so it is non-fatal and the loader simply never delivers a
        # batch: the visible failure is a HANG, not that OSError.
        # scripts/repro_nw_exit_throw_pbs.sh bisects both symptoms and carries
        # two fix arms (worker_init_fn strategy vs short TMPDIR).
        #
        # A throw out of a destructor during shutdown cannot be caught in Python,
        # so this does not try. It leaves the interpreter before the destructors
        # run: everything that must be durable (checkpoint, per-rank CSV, logs) is
        # already fsynced by this point, and destroy_process_group() above has
        # released the collectives. os._exit skips atexit handlers and static
        # destructors by design -- that is the entire point here.
        #
        # Opt-out with VJEPA_HARD_EXIT=0 if you need a normal exit to debug the
        # throw (e.g. under gdb, or to let faulthandler dump).
        #
        # The exit CODE must not be hardcoded to 0. This runs in a `finally`, so
        # it also executes while a real exception is propagating -- exiting 0
        # there would turn every crash into a silent success and mpiexec would
        # report rc=0 on a run that trained nothing. sys.exc_info() is still
        # populated during finally-on-exception, so use it to pick the code, and
        # print the traceback first since os._exit skips Python's own handler.
        if os.environ.get("VJEPA_HARD_EXIT", "1") == "1":
            _exc = sys.exc_info()[0]
            if _exc is not None:
                traceback.print_exc()
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(_exit_code_for(_exc))


def _exit_code_for(exc_type):
    """0 on success, 1 on a crash; an exception class may carry `vjepa_exit_code`
    (OptimResumeRefused -> 78, non-retryable for scripts/vitG384_256n_daos.sh)."""
    if exc_type is None:
        return 0
    return int(getattr(exc_type, "vjepa_exit_code", 1))


if __name__ == "__main__":
    args = parser.parse_args()
    if args.train_mode:
        run_training(args)
    else:
        if not args.account:
            parser.error("missing required argument: --account (or env $VJEPA_ACCOUNT)")
        submit(args)
