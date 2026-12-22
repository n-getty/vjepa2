# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
"""Optional HSDP (Hybrid Sharded Data Parallel, FSDP1) wrapping for the V-JEPA
2.1 trainer on Aurora XPU.

WHY THIS EXISTS
---------------
The ViT-G *2B* continued-pretrain wedges under DDP at 16 nodes: each tile holds
the full 2B fp32 params + grads + Adam m/v + a full fp32 target-encoder copy
(~43 GB fixed) and sits at ~90% of the 64 GB tile. At that occupancy Aurora's
CCL has no L0 headroom to absorb its ~10-30 MiB/step external-memory growth
(IPC handles + OFI fabric registrations), so the gradient collective stalls
every backward and the per-iter time climbs monotonically (9s -> 300s).
The 1B model (bs=1) had headroom and ran flat for thousands of iters.

HSDP shards params/grads/optimizer across the 12 intra-node tiles (replicate
across nodes), taking fixed state from ~43 GB -> ~20 GB/tile (~30% occupancy).
That restores the L0 headroom and removes the wedge at its cause. other XPU trainers
measured that sharded parallelism WITHOUT weight-sync grows external memory only
~10 MiB over 100 steps (vs 3000 MiB with GRPO weight-sync); V-JEPA pretraining
has no weight-sync, so HSDP is expected to be stable for long runs with no
checkpoint-restart.

This module is ADDITIVE: it is only imported when VJEPA_DIST_STRATEGY=hsdp.
The DDP path in train.py is untouched and remains the default.

Design references (adapted, not imported):
  - PyTorch FSDP2/FSDP hybrid sharding as validated elsewhere
    (validated on Aurora XPU: _HYBRID_SHARD_ZERO2, 2D device_mesh, transformer
    auto-wrap, backward/forward prefetch).
"""

import os
from functools import partial

import torch

from src.models.utils.modules import Block
from src.utils.distributed import control_all_reduce

# ZERO2 (shard_grad_op) keeps params gathered after forward (no re-AllGather in
# backward) — less comm, a bit more memory than full_shard, but Aurora has ample
# headroom once fixed state drops to ~20 GB. This is the
# default here. FSDP_SHARDING=full_shard opts into
# HYBRID_SHARD (params sharded + re-AllGathered) if ever HBM-constrained.
_DEFAULT_FSDP_SHARDING = "shard_grad_op"


def _local_world_size():
    """Ranks per node (12 tiles on Aurora). Prefer an explicit export, then the
    PALS value mpiexec sets, then a safe default."""
    for k in ("LOCAL_WORLD_SIZE", "PALS_LOCAL_SIZE", "MPI_LOCALNRANKS"):
        v = os.environ.get(k)
        if v:
            try:
                n = int(v)
                if n > 0:
                    return n
            except ValueError:
                pass
    return 12


def build_hsdp_mesh(world_size, device_type="xpu", logger=None):
    """Build a 2D (replicate=nodes, shard=tiles/node) device mesh for HSDP.

    Returns (mesh, num_nodes, local_world_size). Raises if the topology is
    inconsistent (world_size not divisible by local_world_size) rather than
    silently producing a wrong mesh.
    """
    from torch.distributed.device_mesh import init_device_mesh

    lws = _local_world_size()
    if world_size % lws != 0:
        raise ValueError(
            f"HSDP: world_size={world_size} is not divisible by "
            f"local_world_size={lws}; set LOCAL_WORLD_SIZE correctly."
        )
    num_nodes = world_size // lws
    mesh = init_device_mesh(
        device_type,
        (num_nodes, lws),
        mesh_dim_names=("replicate", "shard"),
    )
    if logger is not None:
        logger.info(
            f"[HSDP] device mesh: {num_nodes} nodes x {lws} ranks/node "
            f"(replicate x shard), device_type={device_type}"
        )
    return mesh, num_nodes, lws


def _resolve_sharding(logger=None):
    from torch.distributed.fsdp import ShardingStrategy

    env = os.environ.get("FSDP_SHARDING", _DEFAULT_FSDP_SHARDING).lower()
    if env == "shard_grad_op":
        try:
            return ShardingStrategy._HYBRID_SHARD_ZERO2, "_HYBRID_SHARD_ZERO2 (shard_grad_op intra-node, DDP inter-node)"
        except AttributeError:
            if logger is not None:
                logger.warning(
                    "[HSDP] _HYBRID_SHARD_ZERO2 unavailable; using HYBRID_SHARD"
                )
            return ShardingStrategy.HYBRID_SHARD, "HYBRID_SHARD (fallback)"
    return ShardingStrategy.HYBRID_SHARD, "HYBRID_SHARD (full_shard intra-node, DDP inter-node)"


def _use_toplevel_wrap():
    """Whether to wrap each module as a SINGLE top-level FSDP unit (no
    auto_wrap_policy) vs. per-Block units.

    Other XPU trainers document that PER-MODULE (per-transformer-layer)
    FSDP wrapping causes CATASTROPHIC overhead on Aurora XPU: each wrapped unit
    issues its own inter-node collective, so a 72-Block ViT-G 2B mints ~72
    AllGather/ReduceScatter triples per step instead of ~1. On XPU that is not
    just latency — every collective registers Level-Zero IPC handles keyed by
    buffer VA, so 72x the collectives = 72x the IPC-handle churn rate, which is
    the accumulator behind the observed 16n iter-time drift (8.9s -> 32s over 80
    iters at flat torch-mem).

    For SHARD_GRAD_OP (_HYBRID_SHARD_ZERO2) params stay resident after forward,
    so a single top-level unit does ONE ReduceScatter per backward (like DDP's
    AllReduce) — this is the validated default. Only FULL_SHARD /
    HYBRID_SHARD (params re-AllGathered) NEEDS per-layer units for memory, and
    that path is the slow one on XPU. Default: top-level for
    shard_grad_op, per-layer only for full_shard. Override with HSDP_WRAP=
    {toplevel,perlayer}.
    """
    override = os.environ.get("HSDP_WRAP", "").lower()
    if override in ("toplevel", "top-level", "top_level", "none"):
        return True
    if override in ("perlayer", "per-layer", "per_layer", "block"):
        return False
    env = os.environ.get("FSDP_SHARDING", _DEFAULT_FSDP_SHARDING).lower()
    return env == "shard_grad_op"


def wrap_hsdp(module, mesh, *, requires_grad=True, logger=None, ignored_modules=None):
    """FSDP1-wrap an encoder/predictor/target_encoder for HSDP.

    ``ignored_modules`` (PARTIAL FINE-TUNE): submodules whose params FSDP must
    leave entirely alone -- not sharded, not gathered, not reduced. This is what
    makes last-N unfreeze viable under HSDP. Without it, the frozen blocks land
    in the same flat-param unit as the trainable ones and every step pays a
    FULL-model gradient buffer to reduce a PARTIAL-model gradient (FSDP's own
    `_validate_frozen_params` warns about exactly this), which is why the eval
    path previously refused partial unfreeze and fell back to DDP.

    The ignored params stay dense, replicated, and requires_grad=False on every
    rank -- correct here, since a frozen block is identical everywhere and never
    produces a gradient to reduce.

    - transformer_auto_wrap_policy on the shared `Block` class (encoder AND
      predictor blocks are the same class), so each attention block is its own
      FSDP unit and the inter-node grad ReduceScatter overlaps the next block's
      backward.
    - use_orig_params=True is REQUIRED: the optimizer builds per-parameter WD
      groups (bias/1D -> no weight decay, app/vjepa_2_1/utils.py:init_opt), which
      flat-param mode cannot express. It does NOT make the shape rule work on the
      wrapped module: the live params are 1-D shard views (or size 0), so judged
      by live shape EVERY param is "1-D" and nothing decays. init_opt therefore
      classifies by the PRE-WRAP shape (param_shapes = train.py's
      _pre_wrap_shapes) and refuses FSDP modules without it.
    - sync_module_states=True: all shards start from identical weights (matters
      for the deepcopy'd target_encoder and for resuming from a full checkpoint).
    - mixed_precision bf16 mirrors the trainer autocast; reduce_dtype=bf16 makes
      the gradient collective bf16 (same intent as the DDP bf16 comm hook, which
      we skip on the HSDP path).

    target_encoder MUST be wrapped with the SAME mesh + policy as encoder so the
    EMA `_foreach` ops act on aligned shards (verified by tests/test_hsdp_ema.py).
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    sharding, label = _resolve_sharding(logger=logger)
    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    toplevel = _use_toplevel_wrap()
    kwargs = dict(
        mixed_precision=mp_policy,
        sharding_strategy=sharding,
        device_mesh=mesh,
        use_orig_params=True,
        # NB: sync_module_states=True HANGS at FSDP construction on Aurora
        # xccl (its rank-0 broadcast never completes; isolated on a held node
        # 2026-07-03 — bare/device_id wrap in ~0.2s, sync_module_states hangs
        # >900s). We don't need it: the encoder loads a full checkpoint under
        # FULL_STATE_DICT (every rank applies identical weights) and
        # target_encoder is a deepcopy of encoder before wrap, so all ranks
        # already start from identical module states. so
        # the broadcast is unnecessary.
        #
        # limit_all_gathers (the "rate limiter"): torch's own docstring says it
        # bounds GPU memory to "only two consecutive FSDP instances (the current
        # instance running computation and the next instance whose all-gather is
        # prefetched)". Under the TOP-LEVEL wrap below there is exactly ONE unit,
        # so there are no consecutive instances to bound and the limiter has
        # nothing to do for memory -- but it still runs, and its one action is
        # `event.synchronize()` on an XPU Event popped off _free_event_queue
        # (torch/distributed/fsdp/_runtime_utils.py:297-303).
        #
        # That sync is the crash site in jobs 8922728 / 8923228: at the first
        # checkpoint save, local ranks 1..11 (NOT rank 0 -- under HSDP
        # FSDP's state.rank is the INTRA-NODE rank, so rank0_only=True splits
        # every node) take the early-_reshard branch in
        # _unshard_param_utils.py:206-208, which enqueues an event recorded
        # inside the SUMMON_FULL_PARAMS gather; one iteration later the limiter
        # pops it and the Level-Zero adapter aborts the process with
        # `ur_die: urEventWait must not be called for an internal event`.
        # See docs/TEMPORAL_COOLDOWN_256N_CRASH_ANALYSIS_2026-10-12.md.
        #
        # DEFAULT IS NOW OFF. Confirmed on one node, 12 ranks (job 8923650 +
        # hold node 8923730), A/B through THIS function in a single allocation:
        #   HSDP_LIMIT_ALL_GATHERS=1 -> rc=143, 11 ranks ur_die (local 1..11)
        #   HSDP_LIMIT_ALL_GATHERS=0 -> rc=0,   0 ur_die, 12/12 survived
        # and the env var was separately verified to reach
        # `FSDP state.limit_all_gathers` (True/False), so the A/B is not
        # outcome-inferred. Set HSDP_LIMIT_ALL_GATHERS=1 to restore the old
        # behavior (i.e. to reproduce the crash).
        #
        # Caveat kept deliberately: this removes the only call site that WAITS
        # on these events; it does not fix the bad event itself, and the
        # limiter does throttle CPU-side all-gather issuance in general. Watch
        # peak device memory on the first sustained multi-save run.
        limit_all_gathers=os.environ.get("HSDP_LIMIT_ALL_GATHERS", "0") != "0",
    )
    if ignored_modules:
        # NB: `ignored_modules` (not `ignored_states`). Both exist in this torch,
        # but ignored_modules takes nn.Modules, which is what we have; passing
        # modules to ignored_states would be wrong (it wants params/buffers).
        kwargs["ignored_modules"] = list(ignored_modules)
    if toplevel:
        # TOP-LEVEL wrap: one FSDP unit for the whole module -> ONE ReduceScatter
        # per backward (like DDP AllReduce). No auto_wrap_policy. This is the
        # validated XPU default for shard_grad_op: it avoids the
        # ~72x collective count (and ~72x IPC-handle churn) of per-Block wrapping
        # that drove the 16n iter-time drift. Prefetch is a no-op with a single
        # unit, so it is left off.
        wrap_desc = "top-level (single unit, no auto_wrap_policy)"
    else:
        # PER-LAYER wrap: only for FULL_SHARD/HYBRID_SHARD, where params are
        # re-AllGathered per unit and per-layer granularity is needed for memory.
        # This path is the slow one on XPU; use only when
        # HBM-constrained. Prefetch overlaps the many collectives here.
        kwargs["auto_wrap_policy"] = partial(
            transformer_auto_wrap_policy, transformer_layer_cls={Block}
        )
        from torch.distributed.fsdp import BackwardPrefetch

        if os.environ.get("HSDP_BACKWARD_PREFETCH", "1") == "1":
            kwargs["backward_prefetch"] = BackwardPrefetch.BACKWARD_PRE
        if os.environ.get("HSDP_FORWARD_PREFETCH", "1") == "1":
            kwargs["forward_prefetch"] = True
        wrap_desc = "per-Block (transformer_auto_wrap_policy)"

    wrapped = FSDP(module, **kwargs)
    if not requires_grad:
        for p in wrapped.parameters():
            p.requires_grad = False
    if logger is not None:
        _ign = f", ignored_modules={len(kwargs['ignored_modules'])}" if ignored_modules else ""
        logger.info(
            f"[HSDP] wrapped module: {label}; wrap={wrap_desc} "
            f"(requires_grad={requires_grad}{_ign}, "
            f"limit_all_gathers={kwargs['limit_all_gathers']})"
        )
    return wrapped


def full_state_dict_context(module):
    """Context manager to get/load a FULL (unsharded, rank0) state_dict from an
    FSDP module, so checkpoints stay DDP-compatible and small on disk.

    Usage:
        with full_state_dict_context(encoder):
            sd = encoder.state_dict()          # full on rank0, empty elsewhere
        ...
        with full_state_dict_context(encoder):
            encoder.load_state_dict(sd)        # broadcasts to shards
    """
    from torch.distributed.fsdp import FullStateDictConfig
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType

    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    return FSDP.state_dict_type(module, StateDictType.FULL_STATE_DICT, cfg)


def save_optim_shards(optimizer, path_prefix, logger=None):
    """Persist AdamW moments for an HSDP run as PER-RANK sidecar files.

    WHY THIS EXISTS: without it, a resume-chained run reinitializes the
    optimizer at every link. The FT arm runs ~27 min/epoch, so a 6h link is
    ~13 epochs, and Adam's beta2=0.999 needs ~1/(1-beta2)=1000 steps (~5.2
    epochs at ipe=192) to re-estimate the second moment. A chained run would
    therefore train a large fraction of its steps with a cold optimizer --
    silently degrading exactly the fine-tuning being measured.

    WHY NOT `FSDP.optim_state_dict`: the probe's single AdamW owns TWO param
    groups -- the head (a plain, unsharded module) and the FSDP-sharded
    encoder. FSDP walks EVERY param in the optimizer and looks it up in the
    module's param->FQN map, so the head params raise
    `KeyError: Parameter containing: ...`. That is not hypothetical -- it
    killed all three seeds of a live campaign run at their first
    best-checkpoint save (job 8791652), which is why this function exists in
    this shape.

    WHY SIDECARS AND NOT THE MAIN CHECKPOINT: each rank's Adam moments belong
    to that rank's shard, and only rank 0 writes the main checkpoint. Stuffing
    rank 0's local state into the shared file would hand ranks 1..N-1 the wrong
    moments on resume -- worse than a cold start, because it looks warm. So
    every rank writes its own `<prefix>.optshard_<rank>.pt`.

    NOT collective: every rank writes independently, no barrier needed.

    Same-topology only, and enforced rather than assumed: `load_optim_shards`
    refuses a world_size mismatch and reports a cold start instead of applying
    another rank's moments. A resume chain always keeps geometry fixed (the
    launcher pins nodes-per-seed and ppn), so this is the operative case.
    """
    import torch
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    path = f"{path_prefix}.optshard_{rank}.pt"
    tmp = f"{path}.tmp"
    torch.save(
        {"format": "hsdp-optshard-v1", "world_size": world, "rank": rank,
         "state": optimizer.state_dict()},
        tmp,
    )
    os.replace(tmp, path)   # atomic: a torn shard would silently poison resume
    if logger is not None and rank == 0:
        logger.info("saved optimizer shards -> %s.optshard_*.pt (world=%d)", path_prefix, world)
    return path


def load_optim_shards(optimizer, path_prefix, logger=None):
    """Restore this rank's AdamW moments written by save_optim_shards.

    Returns True if state was applied. Returns False -- loudly -- when the
    shard is missing or was written at a different world size, so the caller
    can report a genuinely cold optimizer rather than assume a warm one.
    """
    import torch
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    path = f"{path_prefix}.optshard_{rank}.pt"
    if not os.path.exists(path):
        if logger is not None and rank == 0:
            logger.warning("no optimizer shard at %s -- optimizer starts COLD.", path)
        return False
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        if logger is not None:
            logger.warning("optimizer shard %s unreadable (%s) -- starting COLD.", path, e)
        return False
    if blob.get("world_size") != world:
        if logger is not None and rank == 0:
            logger.warning(
                "optimizer shard was written at world_size=%s but this run is %d; "
                "per-rank moments do not transfer across topologies -- starting COLD.",
                blob.get("world_size"), world,
            )
        return False
    optimizer.load_state_dict(blob["state"])
    if logger is not None and rank == 0:
        logger.info("restored optimizer shards from %s.optshard_* (Adam moments warm)", path_prefix)
    return True


# --------------------------------------------------------------------------- #
#  HSDP pretraining optimizer resume (replica-0 sidecar shards), WP6.
#
#  A shard file is applied POSITIONALLY (optimizer.load_state_dict maps saved
#  state to live params by index), so "same epoch, same file count" is not
#  enough: a changed param order, group split or shape would silently hand one
#  parameter another's Adam moments. v2 shards therefore carry a layout IDENTITY
#  and a GENERATION id that is also written into the model checkpoint (and into
#  the shard file name). A restore is applied only if every rank's check passes
#  (one int32 SUM all_reduce of a status vector, no *_object collectives).
#
#  WHAT THE IDENTITY COMPARES (anything that changes which element a moment
#  belongs to): optimizer class; local world size; shard index; per param, in
#  optimizer order: FQN, pre-wrap (global) shape, local shard shape and numel,
#  dtype, and the FSDP intra-param slice [start, end] this rank holds; per group:
#  param count, hyperparameter key set, bool/None/str hyperparameter values and
#  the form (scalar / tuple length) of numeric ones. Numeric hyperparameter
#  VALUES (lr, wd, ...) are not compared: the schedulers own them.
#  NOT COMPARED, recorded under "policy" only: FSDP sharding strategy (full_shard
#  vs shard_grad_op), wrap label, use_orig_params. If those change while every
#  per-param slice above is identical, the moments map 1:1 and the restore is
#  exact; if they change the slices, the per-param fields refuse it.
#  A framework upgrade that adds an optimizer hyperparameter key IS a refusal
#  (key sets must match); use the bound cold consent below.
#
#  POLICY (rank-agreed; the decision is identical on every rank):
#    all clean                         -> 'warm', exact.
#    only legacy v1 shards             -> 'warm_legacy' with VJEPA_ALLOW_LEGACY_OPTIM=epoch:<E>.
#    foreign bootstrap and NO shard
#    file found on any reader          -> 'fresh' (a new optimizer by construction).
#    anything else                     -> 'cold' with VJEPA_ALLOW_COLD_OPTIM=epoch:<E>,
#                                         otherwise OptimResumeRefused on every rank.
#  Consent names the resume epoch <E>; any other value (incl. "1") is ignored and
#  refused. The launcher never forwards VJEPA_ALLOW_* to a successor, so consent
#  covers ONE fresh qsub. A refusal exits the trainer with
#  OPTIM_RESUME_REFUSED_RC (78), which the launcher treats as non-retryable.
# --------------------------------------------------------------------------- #

OPTSHARD_FORMAT_V1 = "hsdp-optshard-replica0-v1"
OPTSHARD_FORMAT_V2 = "hsdp-optshard-replica0-v2"
OPTIM_IDENTITY_VERSION = 1
# Exit code of a refused optimizer restore (EX_CONFIG): non-retryable for the launcher.
OPTIM_RESUME_REFUSED_RC = 78
REFUSED_MARKER = ".optim_resume_refused"  # rank 0 writes it in the run folder before raising
# Order is the wire format of the status vector: append only.
_OPT_STATUS = ("missing", "unreadable", "identity", "generation", "epoch", "legacy", "legacy_invalid", "regrouped")
_OPT_STATE_KEYS = ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")


class OptimResumeRefused(RuntimeError):
    """Raised on EVERY rank when the optimizer shards cannot be restored exactly
    and no consent for a cold (or legacy) restore was given."""

    vjepa_exit_code = OPTIM_RESUME_REFUSED_RC


class OptimResume:
    """Rank-agreed outcome. status: 'warm' (exact), 'warm_regrouped' (exact: same
    params, moved between param groups, remapped by FQN), 'warm_legacy' (v1,
    unverified order), 'cold' (fresh Adam, consented), 'fresh' (new optimizer for a
    foreign bootstrap). bool() is True only when moments were applied."""

    def __init__(self, status, reasons=()):
        self.status = status
        self.reasons = tuple(reasons)

    def __bool__(self):
        return self.status in ("warm", "warm_regrouped", "warm_legacy")

    def __repr__(self):
        return f"OptimResume({self.status!r}, reasons={self.reasons})"


def _consent(name, epoch, override):
    """(granted, note). Env consent must be exactly 'epoch:<resume epoch>'."""
    if override is not None:
        return bool(override), ""
    v = os.environ.get(name, "")
    want = f"epoch:{int(epoch)}"
    if not v:
        return False, ""
    if v == want:
        return True, ""
    return False, f"{name}={v!r} ignored: consent must name this resume point ({name}={want})"


def _clean_fqn(name):
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def hsdp_layout(local_world_size):
    """The wrap/shard policy wrap_hsdp actually resolves from the environment."""
    sharding, _ = _resolve_sharding()
    return {
        "sharding_strategy": sharding.name,
        "wrap": "toplevel" if _use_toplevel_wrap() else "perlayer",
        "local_world_size": int(local_world_size),
        "use_orig_params": True,
    }


def _fsdp_shard_offsets(named_modules):
    """{id(orig param): (intra_param_start, intra_param_end) or None} from FSDP1
    flat params (use_orig_params). Empty when the modules are not FSDP-wrapped."""
    out = {}
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except Exception:
        return out
    for mod in named_modules.values():
        try:
            units = FSDP.fsdp_modules(mod)
        except Exception:
            continue
        for u in units:
            fp = getattr(u, "_flat_param", None)
            params, infos = getattr(fp, "_params", None), getattr(fp, "_shard_param_infos", None)
            if not params or infos is None:
                continue
            for p, info in zip(params, infos):
                out[id(p)] = (
                    (int(info.intra_param_start_idx), int(info.intra_param_end_idx)) if info.in_shard else None
                )
    return out


def optim_layout_identity(optimizer, named_modules, *, layout, shard, global_shapes=None, shard_offsets=None):
    """Per-rank identity of the ordered parameter -> optimizer-slot layout.

    named_modules: {root_name: module} used to name the optimizer's params.
    global_shapes: {fqn: shape} captured BEFORE the FSDP wrap. Under
    use_orig_params the live params are 1-D shard views, so only the pre-wrap
    shape distinguishes e.g. (3, 4) from (4, 3). Falls back to the live shape.
    shard_offsets: {fqn: (start, end)} override; by default read from FSDP.
    layout: hsdp_layout(); only local_world_size is compared, the rest is "policy".
    """
    names = {}
    for root, mod in named_modules.items():
        for n, p in mod.named_parameters():
            names.setdefault(id(p), f"{root}.{_clean_fqn(n)}")
    gshapes = global_shapes or {}
    offs_by_id = _fsdp_shard_offsets(named_modules)
    offs_by_fqn = shard_offsets or {}
    params, groups = [], []
    for g in optimizer.param_groups:
        hyper = {k: v for k, v in g.items() if k != "params"}
        groups.append(
            {
                "n_params": len(g["params"]),
                "keys": sorted(hyper),
                "structural": sorted(
                    (k, v) for k, v in hyper.items() if v is None or isinstance(v, (bool, str))
                ),
                "numeric": sorted((k, _numeric_len(v)) for k, v in hyper.items() if _numeric_len(v) is not None),
            }
        )
        for p in g["params"]:
            fqn = names.get(id(p), "<unnamed>")
            offs = offs_by_fqn[fqn] if fqn in offs_by_fqn else offs_by_id.get(id(p))
            params.append(
                (
                    fqn,
                    tuple(gshapes.get(fqn, tuple(p.shape))),
                    tuple(p.shape),
                    int(p.numel()),
                    str(p.dtype),
                    None if offs is None else tuple(offs),
                )
            )
    return {
        "version": OPTIM_IDENTITY_VERSION,
        "optimizer": type(optimizer).__name__,
        "local_world_size": int(layout["local_world_size"]),
        "shard": int(shard),
        "params": params,
        "groups": groups,
        "policy": sorted((k, v) for k, v in layout.items() if k != "local_world_size"),
    }


def _numeric_len(v):
    """0 for a scalar number, len for a tuple/list of numbers, None otherwise."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return 0
    if isinstance(v, (tuple, list)) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        return len(v)
    return None


def _identity_digest(identity):
    import hashlib

    return hashlib.sha256(repr({k: v for k, v in identity.items() if k != "policy"}).encode()).hexdigest()


def _identity_diff(expected, found):
    """'' when the mapping-relevant fields match; "policy" is informational."""
    if not isinstance(found, dict):
        return "no identity in file"
    for k in sorted((set(expected) | set(found)) - {"policy"}):
        a, b = expected.get(k), found.get(k)
        if a == b:
            continue
        if k == "params" and isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                return f"params: {len(b)} in file vs {len(a)} live"
            i = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
            return f"params[{i}]: file {b[i]} vs live {a[i]}"
        return f"{k}: file {b!r} vs live {a!r}"
    return ""


def _optshard_path(prefix, generation, shard):
    return f"{prefix}.optshard-{generation}_{shard}.pt"


def _legacy_optshard_path(prefix, shard):
    return f"{prefix}.optshard_{shard}.pt"


def agree_all_ranks(flag, device):
    """True iff `flag` is True on every rank: one SUM of [failed, 1] on the CONTROL group (COLLECTIVE).

    Agreement requires zero failures AND a head count equal to world_size, so a misread contribution
    FAILS CLOSED (never publishes a model whose shard set is incomplete) instead of passing silently.

    History: the original int32 MIN-of-success on the device backend returned rank-inconsistent results
    in the HSDP end-of-epoch save (D3, 2026-12-20). Its replacement, an int32 SUM of [failed, 1] still on
    xccl, then failed in every RESUMED slice: the last rank got its own input back and the others a
    stale sum, so latest was never republished (5/5 resumed runs). Both are the device-backend defect
    documented at src/utils/distributed.py control_all_reduce; this now runs on the CPU (gloo) group.
    `device` is only used by the VJEPA_CONTROL_BACKEND=device fallback."""
    import torch.distributed as dist

    failed, count = control_all_reduce([0 if flag else 1, 1], dist.ReduceOp.SUM, device)
    want = dist.get_world_size() if dist.is_initialized() else 1
    return failed == 0 and count == want


def new_optim_generation(epoch, device):
    """A save generation id shared by all ranks (COLLECTIVE when initialized).

    Rank 0 draws 62 random bits, the other ranks contribute 0, one MAX on the control group shares it.
    The id is written into every shard file, into its file name and into the model checkpoint
    ("optim_generation"), which is what binds the shards to one specific model file.
    """
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    vals = [0, 0]
    if rank == 0:
        r = int.from_bytes(os.urandom(8), "little")
        vals = [r & 0x7FFFFFFF, (r >> 31) & 0x7FFFFFFF]
    a, b = control_all_reduce(vals, dist.ReduceOp.MAX, device)
    return f"e{int(epoch):04d}-{a:08x}{b:08x}"


def is_foreign_bootstrap(load_path, latest_path, device):
    """Rank-agreed: starting from ANOTHER run's checkpoint (load_path is not this
    run's latest) while this run folder has no latest yet. COLLECTIVE."""
    local = (
        load_path is not None
        and os.path.abspath(load_path) != os.path.abspath(latest_path)
        and not os.path.exists(latest_path)
    )
    return agree_all_ranks(local, device)


def prune_optim_generations(path_prefix, shard, keep):
    """Remove THIS shard's v2 files (and stale temporaries) whose generation is
    not in `keep`. Never touches other shards' files or legacy v1 files."""
    d, base = os.path.split(path_prefix)
    head = f"{base}.optshard-"
    tail = f"_{shard}.pt"
    for name in os.listdir(d or "."):
        if not name.startswith(head):
            continue
        if name.endswith(tail):
            gen = name[len(head) : -len(tail)]
        elif f"{tail}.tmp." in name:
            gen = None  # torn temporary from an interrupted save
        else:
            continue
        if gen not in keep:
            try:
                os.remove(os.path.join(d, name))
            except FileNotFoundError:
                pass


def save_optim_replica0(optimizer, path_prefix, local_world_size, epoch, *, identity, generation, logger=None):
    """Persist AdamW moments for HSDP PRETRAINING: replica 0 writes, all nodes read.

    WHY: HSDP pretraining saved `"opt": None`, so AdamW restarted COLD at every
    resume. A run's recipe then
    silently depends on where the queue happened to cut its slices.

    WHY REPLICA 0 ONLY: HSDP replicates the sharded state across nodes. Every
    replica applies the same all-reduced gradients, so node k's shard-i moments
    equal node 0's shard-i moments. Writing one replica costs ~17 GB for a 2B
    model instead of 256x that. Only ranks [0, local_world_size) write, which
    assumes the (replicate, shard) mesh is row-major: rank = node * lws + shard.
    That is exactly what build_hsdp_mesh constructs.

    The shard layout depends only on local_world_size (and the wrap policy),
    not on the node count. So a resume at a different node count is still
    exact, provided the identity (which records lws and the policy) matches.

    File: <prefix>.optshard-<generation>_<shard>.pt, written to a temporary and
    renamed. Earlier generations are left in place; the caller prunes them once
    the model checkpoint naming the new generation is published.
    """
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank >= local_world_size:
        return None
    path = _optshard_path(path_prefix, generation, rank)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(
        {
            "format": OPTSHARD_FORMAT_V2,
            "local_world_size": int(local_world_size),
            "shard": rank,
            "epoch": int(epoch),
            "generation": generation,
            "identity": identity,
            "state": optimizer.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)
    if logger is not None and rank == 0:
        logger.info(
            "saved optimizer replica-0 shards -> %s.optshard-%s_[0..%d].pt (epoch=%d)",
            path_prefix, generation, local_world_size - 1, int(epoch),
        )
    return path


def hsdp_save_sequence(
    *, epoch, device, local_world_size, prev_generation, save_shards, publish_model, prune, ext=None, logger=None
):
    """save shards -> agree -> publish model -> agree -> prune. COLLECTIVE, same
    sequence on every rank (branches only on agreed values).

    save_shards(gen) runs on every rank (save_optim_replica0 no-ops off node 0);
    publish_model(gen) runs on rank 0 only and writes the model file naming gen;
    prune(keep) runs on shard writers (rank < local_world_size).
    If ANY rank failed its shard, the model is NOT published: latest keeps
    naming prev_generation, whose files are kept, and the partial new set is
    removed. Returns (generation the latest model file names, published_new).
    """
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0

    def _prune(keep):
        if rank < local_world_size:
            try:
                prune(keep)
            except OSError as e:
                if logger is not None:
                    logger.warning(f"[optshard] prune failed on rank {rank}: {e}")

    gen = new_optim_generation(epoch, device)
    ok = True
    try:
        save_shards(gen)
    except Exception as e:
        ok = False
        if logger is not None:
            logger.warning(f"[optshard] shard save failed on rank {rank}: {e}")
    if not agree_all_ranks(ok, device):
        if ext is not None:
            ext.event("optim_save_failed", epoch=int(epoch), kept_generation=prev_generation)
        if logger is not None and rank == 0:
            logger.error(
                f"[optshard] epoch {epoch}: not every rank saved its optimizer shard -> latest NOT published; "
                f"it still names generation {prev_generation!r} (kept)."
            )
        _prune((prev_generation,))
        return prev_generation, False
    published = True
    if rank == 0:
        try:
            publish_model(gen)
        except Exception as e:
            published = False
            if logger is not None:
                logger.error(f"[optshard] epoch {epoch}: model checkpoint publish failed: {e}")
    if agree_all_ranks(published, device):
        _prune((gen,))
        return gen, True
    _prune((gen, prev_generation))
    return prev_generation, False


def _state_schema_problem(optimizer, state, identity):
    """'' if a saved optimizer state_dict can be applied positionally to `optimizer`."""
    try:
        groups = state["param_groups"]
        saved = state["state"]
    except Exception:
        return "state_dict has no state/param_groups"
    live = optimizer.param_groups
    if len(groups) != len(live):
        return f"{len(groups)} param groups in file vs {len(live)} live"
    flat = []
    for gi, (sg, lg) in enumerate(zip(groups, live)):
        if len(sg.get("params", ())) != len(lg["params"]):
            return f"group {gi}: {len(sg.get('params', ()))} params in file vs {len(lg['params'])} live"
        if sorted(k for k in sg if k != "params") != sorted(k for k in lg if k != "params"):
            return f"group {gi}: hyperparameter keys differ"
        for k, v in sg.items():
            if k != "params" and _numeric_len(v) != _numeric_len(lg[k]):
                return f"group {gi}: hyperparameter {k} has a different form"
        flat.extend(zip(sg["params"], lg["params"]))
    for idx, p in flat:
        st = saved.get(idx, {})
        for k, v in st.items():
            if k not in _OPT_STATE_KEYS or not torch.is_tensor(v):
                return f"param {idx}: unsupported state entry {k!r}"
            if k == "step":
                if v.numel() != 1 or v.dtype != torch.float32:
                    return f"param {idx}: step is {tuple(v.shape)} {v.dtype}"
            elif tuple(v.shape) != tuple(p.shape) or v.dtype != p.dtype:
                return f"param {idx}: {k} is {tuple(v.shape)} {v.dtype}, live param {tuple(p.shape)} {p.dtype}"
    return ""


def _read_and_check(optimizer, path_prefix, local_world_size, shard, expect_epoch, identity, generation):
    """Local verdict for one shard file -> (flag name or None, reason, blob).
    Never raises: any exception is an 'unreadable' verdict, so no rank can skip
    the status all_reduce that follows."""
    try:
        return _read_and_check_inner(
            optimizer, path_prefix, local_world_size, shard, expect_epoch, identity, generation
        )
    except Exception as e:
        return "unreadable", f"shard {shard} check raised {type(e).__name__}: {e}", None


def _read_and_check_inner(optimizer, path_prefix, local_world_size, shard, expect_epoch, identity, generation):
    if generation is None:
        path = _legacy_optshard_path(path_prefix, shard)
        if not os.path.exists(path):
            return "missing", f"model checkpoint names no optimizer generation and {path} is missing", None
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:
            return "legacy_invalid", f"unreadable {path}: {e}", None
        if not isinstance(blob, dict) or blob.get("format") != OPTSHARD_FORMAT_V1:
            return "legacy_invalid", f"{path}: format {blob.get('format') if isinstance(blob, dict) else None!r}", None
        for key, want in (("local_world_size", local_world_size), ("shard", shard), ("epoch", int(expect_epoch))):
            if blob.get(key) != want:
                return "legacy_invalid", f"{path}: {key} {blob.get(key)} != {want}", None
        why = _state_schema_problem(optimizer, blob["state"], identity)
        if why:
            return "legacy_invalid", f"{path}: {why}", None
        return "legacy", f"{path}: legacy v1 shard (no layout identity)", blob

    path = _optshard_path(path_prefix, generation, shard)
    if not os.path.exists(path):
        return "missing", f"missing {path}", None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # torn/corrupt file
        return "unreadable", f"unreadable {path}: {e}", None
    if not isinstance(blob, dict) or blob.get("format") != OPTSHARD_FORMAT_V2:
        return "unreadable", f"{path}: format {blob.get('format') if isinstance(blob, dict) else None!r}", None
    if blob.get("generation") != generation:
        return "generation", f"{path}: generation {blob.get('generation')!r} != model's {generation!r}", None
    if blob.get("epoch") != int(expect_epoch):
        return "epoch", f"{path}: epoch {blob.get('epoch')} != checkpoint epoch {int(expect_epoch)}", None
    why = _identity_diff(identity, blob.get("identity"))
    if why:
        regrouped = _regroup_by_fqn(optimizer, blob, identity)
        if regrouped is not None:
            return "regrouped", f"{path}: param groups changed ({why[:200]}); moments remapped by FQN", regrouped
    if not why:
        why = _state_schema_problem(optimizer, blob["state"], identity)
    if why:
        return "identity", f"{path}: layout identity mismatch: {why}", None
    return None, "", blob


_WD_GROUP_ROOTS = ("encoder.", "predictor.", "encoder.", "predictor.")  # init_opt's 4 groups


def _is_prefix_wd_migration(fg, lg, fp, lp):
    """True only for the pre-fix HSDP weight-decay grouping -> fixed init_opt grouping:
    groups [enc decay, pred decay, enc excluded, pred excluded]; in the FILE both decay
    groups are empty and each excluded group holds only its own module's params; LIVE,
    every param stays in its own module's groups and decays iff the fixed rule says so
    ("bias" not in FQN and pre-wrap shape not 1-D)."""
    if len(lg) != 4 or [("WD_exclude", True) in g.get("structural", ()) for g in lg] != [False, False, True, True]:
        return False
    if fg[0]["n_params"] or fg[1]["n_params"]:
        return False

    def split(params, groups):
        out, j = [], 0
        for g in groups:
            out.append(params[j : j + g["n_params"]])
            j += g["n_params"]
        return out

    fsplit, lsplit = split(fp, fg), split(lp, lg)
    for gi, root in enumerate(_WD_GROUP_ROOTS):
        if not all(e[0].startswith(root) for e in fsplit[gi]):
            return False
        for e in lsplit[gi]:
            decays = ("bias" not in e[0]) and len(e[1]) != 1
            if not e[0].startswith(root) or decays != (gi < 2):
                return False
    return True


def _regroup_by_fqn(optimizer, blob, identity):
    """Remap a PRE-FIX HSDP shard set (no param in a weight-decay group) onto the fixed
    weight-decay grouping, or None. Any other regrouping is not accepted here and stays
    an 'identity' refusal (cold only with the epoch-bound consent).

    Accepted only if the identity differs in nothing but group membership (same groups
    and hyperparameter structure, same params with the same FQN, global shape, local
    shape, numel, dtype and shard offsets), the move is exactly the WD migration
    (_is_prefix_wd_migration), and each live group keeps the file's relative order.
    Adam moments belong to parameters, groups only carry hyperparameters, so moving
    each saved per-param state to the live index of the same FQN is exact. Group
    hyperparameters are taken positionally from the file, as load_state_dict does.
    """
    found = blob.get("identity")
    if not isinstance(found, dict) or not isinstance(blob.get("state"), dict):
        return None
    if any(found.get(k) != identity.get(k) for k in (set(found) | set(identity)) - {"params", "groups", "policy"}):
        return None
    fg, lg = found.get("groups"), identity.get("groups")
    if not isinstance(fg, list) or not isinstance(lg, list) or len(fg) != len(lg):
        return None
    if [{k: v for k, v in g.items() if k != "n_params"} for g in fg] != [
        {k: v for k, v in g.items() if k != "n_params"} for g in lg
    ]:
        return None
    fp, lp = found.get("params"), identity.get("params")
    if not isinstance(fp, list) or not isinstance(lp, list):
        return None
    f_by, l_by = {e[0]: e for e in fp}, {e[0]: e for e in lp}
    if len(f_by) != len(fp) or len(l_by) != len(lp) or "<unnamed>" in l_by or f_by != l_by:
        return None
    try:
        saved, sgroups = blob["state"]["state"], blob["state"]["param_groups"]
        if [i for g in sgroups for i in g["params"]] != list(range(len(fp))):
            return None
        pos = {e[0]: i for i, e in enumerate(fp)}
        # Only the PARTITION may change: inside every live group the params keep the
        # file's relative order (a reordered optimizer stays a refusal, as WP6 pins).
        j = 0
        for g in lg:
            idx = [pos[e[0]] for e in lp[j : j + g["n_params"]]]
            j += g["n_params"]
            if idx != sorted(idx):
                return None
        if not _is_prefix_wd_migration(fg, lg, fp, lp):
            return None
        new_state = {j: saved[pos[e[0]]] for j, e in enumerate(lp) if pos[e[0]] in saved}
        groups, j = [], 0
        for sg, live in zip(sgroups, optimizer.param_groups):
            d = {k: v for k, v in sg.items() if k != "params"}
            d["params"] = list(range(j, j + len(live["params"])))
            j += len(live["params"])
            groups.append(d)
    except Exception:
        return None
    new = {"state": new_state, "param_groups": groups}
    if _state_schema_problem(optimizer, new, identity):
        return None
    return dict(blob, state=new)


# EXPERIMENTAL (replica0 read mode only). Elements per payload chunk: one staging buffer of
# this size (fp32: 64 MiB) is allocated once and reused for every chunk broadcast.
FANOUT_CHUNK_ELEMS = 16 << 20


def _distribute_state(optimizer, state, group, src, device, chunk_elems=FANOUT_CHUNK_ELEMS):
    """Replica-0 read mode payload (EXPERIMENTAL): broadcast one shard's optimizer
    state from its reader (global rank `src`) to the rest of its replication group.

    Only called after the world agreed the restore is valid, so every member
    issues the same, FIXED collective sequence: a header (state-key bitmask per
    param), one float64 vector of numeric group hyperparameters, then
    ceil(total / chunk) broadcasts of ONE reused fp32 staging buffer of fixed shape.
    Not one collective per tensor: XPU gate 9237170 crashed (xccl SIGSEGV in the
    next replicate-group collective, +3 GB host RSS) after ~180 per-tensor
    broadcasts on fresh buffers, although the schedule was rank-symmetric
    (tests/test_hsdp_optimizer_resume.py pins both properties on gloo).
    Temp device memory: one staging buffer; final tensors are allocated once.
    """
    import torch.distributed as dist

    flat = [p for g in optimizer.param_groups for p in g["params"]]
    if any(p.dtype != torch.float32 for p in flat):
        raise ValueError("replica0 read mode supports fp32 optimizer params only")
    is_src = dist.get_rank() == src
    if is_src:
        saved = state["state"]
        mask = [sum(1 << j for j, k in enumerate(_OPT_STATE_KEYS) if k in saved.get(i, {})) for i in range(len(flat))]
        header = torch.tensor(mask, dtype=torch.int32, device=device)
    else:
        header = torch.zeros(len(flat), dtype=torch.int32, device=device)
    dist.broadcast(header, src=src, group=group)
    mask = [int(x) for x in header.tolist()]

    live_groups = optimizer.param_groups
    slots = []  # (group index, key, length) in a rank-invariant order
    for gi, g in enumerate(live_groups):
        for k in sorted(g):
            n = None if k == "params" else _numeric_len(g[k])
            if n is not None:
                slots.append((gi, k, n))
    width = sum(max(n, 1) for _, _, n in slots)
    if is_src:
        vals = []
        for gi, k, n in slots:
            v = state["param_groups"][gi][k]
            vals.extend([float(x) for x in v] if n else [float(v)])
        hp = torch.tensor(vals, dtype=torch.float64, device=device)
    else:
        hp = torch.zeros(width, dtype=torch.float64, device=device)
    if width:
        dist.broadcast(hp, src=src, group=group)

    # Segments (numel, receive view, send view) of the flat payload, identical in
    # numel order on every member (mask + live shapes). The reader allocates nothing.
    segs, new_state = [], {}
    for i, p in enumerate(flat):
        entry = {}
        for j, k in enumerate(_OPT_STATE_KEYS):
            if not (mask[i] >> j) & 1:
                continue
            numel = 1 if k == "step" else p.numel()
            if is_src:
                dst, srct = None, state["state"][i][k].reshape(-1)
            else:
                shape = () if k == "step" else p.shape
                dst, srct = torch.empty(shape, dtype=torch.float32, device=device), None
                entry[k] = dst
            if numel:
                segs.append((numel, None if dst is None else dst.reshape(-1), srct))
        if entry:
            new_state[i] = entry
    total = sum(n_ for n_, _, _ in segs)
    if total:
        n = min(int(chunk_elems), total)
        buf = torch.empty(n, dtype=torch.float32, device=device)
        si, off = 0, 0  # cursor: segment index, offset inside it
        for c0 in range(0, total, n):
            used = min(n, total - c0)
            plan, pos, si2, off2 = [], 0, si, off
            while pos < used:
                numel = segs[si2][0]
                take = min(numel - off2, used - pos)
                plan.append((si2, off2, pos, take))
                pos, off2 = pos + take, off2 + take
                if off2 == numel:
                    si2, off2 = si2 + 1, 0
            if is_src:
                for k_, o_, b_, t_ in plan:
                    buf[b_ : b_ + t_].copy_(segs[k_][2][o_ : o_ + t_])
            dist.broadcast(buf, src=src, group=group)
            if not is_src:
                for k_, o_, b_, t_ in plan:
                    segs[k_][1][o_ : o_ + t_].copy_(buf[b_ : b_ + t_])
            si, off = si2, off2
        del buf
    for entry in new_state.values():
        if "step" in entry:
            entry["step"] = entry["step"].cpu()
    if is_src:
        return state
    hpl = hp.tolist()
    groups, pos, idx = [], 0, 0
    for gi, g in enumerate(live_groups):
        d = {k: v for k, v in g.items() if k != "params"}
        for sgi, k, n in slots:
            if sgi != gi:
                continue
            if n:
                d[k] = type(g[k])(type(x)(hpl[pos + m]) for m, x in enumerate(g[k]))
                pos += n
            else:
                d[k] = type(g[k])(hpl[pos])
                pos += 1
        d["params"] = list(range(idx, idx + len(g["params"])))
        idx += len(g["params"])
        groups.append(d)
    return {"state": new_state, "param_groups": groups}


def load_optim_replica0(
    optimizer,
    path_prefix,
    local_world_size,
    expect_epoch,
    device,
    *,
    identity,
    generation,
    allow_cold=None,
    allow_legacy=None,
    foreign_bootstrap=False,
    read_mode=None,
    replicate_group=None,
    replicate_src=None,
    fanout_chunk_elems=FANOUT_CHUNK_ELEMS,
    ext=None,
    logger=None,
):
    """Restore AdamW moments written by save_optim_replica0, or refuse, on ALL ranks.

    Every reader computes a local verdict for shard `rank % local_world_size`
    (format, generation == the model checkpoint's, epoch, layout identity,
    applicable state schema); ONE int32 SUM all_reduce of the status vector gives
    the world-agreed verdict and per-reason rank counts. Only then is anything
    applied; the policy is in the block comment above.

    allow_cold / allow_legacy: None reads VJEPA_ALLOW_COLD_OPTIM / VJEPA_ALLOW_LEGACY_OPTIM,
    which must equal 'epoch:<expect_epoch>'; a bool overrides (tests, tools).
    foreign_bootstrap: the caller established (is_foreign_bootstrap) that this run
    starts from another run's checkpoint and has no latest of its own.

    read_mode (default VJEPA_OPTSHARD_READ, else 'independent'):
      'independent' every rank reads its shard file (control; file read nodes x).
      'replica0'    EXPERIMENTAL (not for production until the XPU gate passes):
                    only node 0 (ranks < lws) reads; the state is broadcast in each
                    replication group after the verdict, in chunks of
                    fanout_chunk_elems through one reused buffer. Needs replicate_group
                    (the mesh's "replicate" group containing this rank) when world > lws.
    """
    import torch.distributed as dist

    allow_cold, cold_note = _consent("VJEPA_ALLOW_COLD_OPTIM", expect_epoch, allow_cold)
    allow_legacy, legacy_note = _consent("VJEPA_ALLOW_LEGACY_OPTIM", expect_epoch, allow_legacy)
    if read_mode is None:
        read_mode = os.environ.get("VJEPA_OPTSHARD_READ", "independent")
    if read_mode not in ("independent", "replica0"):
        raise ValueError(f"VJEPA_OPTSHARD_READ={read_mode!r}: expected 'independent' or 'replica0'")
    init = dist.is_initialized()
    rank = dist.get_rank() if init else 0
    world = dist.get_world_size() if init else 1
    shard = rank % local_world_size
    fanout = read_mode == "replica0" and world > local_world_size
    if fanout and replicate_group is None:
        raise ValueError("read_mode='replica0' needs the replicate process group")
    src = shard if replicate_src is None else replicate_src
    reader = (not fanout) or rank == src
    n_readers = min(world, local_world_size) if fanout else world

    flags = [0] * len(_OPT_STATUS)
    flag, reason, blob = (None, "", None)
    if reader:
        flag, reason, blob = _read_and_check(
            optimizer, path_prefix, local_world_size, shard, expect_epoch, identity, generation
        )
        if flag is not None:
            flags[_OPT_STATUS.index(flag)] = 1
    if fanout:
        # Non-readers never open the file, so their own layout must equal the
        # reader's: compare a 28-bit identity digest across the replication group.
        try:
            d = int(_identity_digest(identity)[:7], 16)
        except Exception:
            d = 0
        dd = torch.tensor([d, -d], dtype=torch.int32, device=device)
        dist.all_reduce(dd, op=dist.ReduceOp.MAX, group=replicate_group)
        hi, neg_lo = (int(x) for x in dd.tolist())
        if d == 0 or hi != d or -neg_lo != d:
            flags[_OPT_STATUS.index("identity")] = 1
            reason = reason or "layout identity differs from this shard's reader in the replication group"
    flags = control_all_reduce(flags, dist.ReduceOp.SUM, device)  # control group (see agree_all_ranks)
    counts = dict(zip(_OPT_STATUS, flags))
    agreed = tuple(n for n in _OPT_STATUS if counts[n])
    epoch = int(expect_epoch)

    if not agreed:
        status = "warm"
    elif agreed == ("regrouped",):
        status = "warm_regrouped"
    elif foreign_bootstrap and agreed == ("missing",) and counts["missing"] == n_readers:
        status = "fresh"
    elif agreed == ("legacy",) and allow_legacy:
        status = "warm_legacy"
    elif allow_cold:
        status = "cold"
    else:
        status = "refused"

    def _event():
        if ext is not None:
            ext.event(
                "optim_resume",
                status="fresh_from_foreign_checkpoint" if status == "fresh" else status,
                exact=(status in ("warm", "warm_regrouped")),
                reasons=list(agreed),
                epoch=epoch,
                generation=generation,
                read_mode=read_mode,
            )

    if status == "refused":
        _event()
        notes = "; ".join(n for n in (cold_note, legacy_note) if n)
        msg = (
            f"[optshard] optimizer restore REFUSED on all ranks: agreed reasons={list(agreed)} "
            f"(rank {rank}: {reason or 'ok locally'}).{' ' + notes + '.' if notes else ''} Resuming would either "
            f"misapply Adam moments or silently restart Adam cold. Fix the shards, or opt in for THIS resume "
            f"point only, in ONE fresh qsub (VJEPA_ALLOW_* is not forwarded to successors): "
            f"VJEPA_ALLOW_COLD_OPTIM=epoch:{epoch} (cold Adam, NOT an exact resume)"
            + (
                f"; or VJEPA_ALLOW_LEGACY_OPTIM=epoch:{epoch} (apply v1 shards, order unverified)"
                if agreed == ("legacy",)
                else ""
            )
            + (
                f". Pre-WP6 v1 shards whose layout no longer matches (e.g. saved under the pre-fix HSDP "
                f"weight-decay grouping) carry no identity to remap by and can only resume cold: "
                f"VJEPA_ALLOW_COLD_OPTIM=epoch:{epoch}"
                if "legacy_invalid" in agreed
                else ""
            )
        )
        if logger is not None:
            logger.error(msg)
        raise OptimResumeRefused(msg)

    if status in ("cold", "fresh"):
        _event()
        if logger is not None:
            if reason and status == "cold":
                logger.warning("[optshard] rank %d: %s", rank, reason)
            if rank == 0 and status == "cold":
                logger.warning(
                    "[optshard] COLD ADAM on ALL ranks (consented: VJEPA_ALLOW_COLD_OPTIM=epoch:%d). "
                    "Agreed reasons=%s. This is NOT an exact resume.", epoch, list(agreed),
                )
            elif rank == 0:
                logger.warning(
                    "[optshard] fresh optimizer: bootstrapping from another run's checkpoint %s (epoch %d) "
                    "that has no optimizer shards; this run has no latest yet. Not a resume.", path_prefix, epoch,
                )
        return OptimResume(status, agreed)

    state = blob["state"] if blob is not None else None
    if fanout:
        state = _distribute_state(optimizer, state, replicate_group, src, device, fanout_chunk_elems)
    optimizer.load_state_dict(state)
    _event()
    if logger is not None and rank == 0:
        if status == "warm":
            logger.info(
                "[optshard] restored optimizer shards %s.optshard-%s_* (epoch=%d, layout identity verified, "
                "read_mode=%s): exact resume", path_prefix, generation, epoch, read_mode,
            )
        elif status == "warm_regrouped":
            logger.warning(
                "[optshard] REGROUPED optimizer restore %s.optshard-%s_* (epoch=%d, read_mode=%s): the shards were "
                "saved with a different param-group split (e.g. the pre-fix HSDP weight-decay grouping, where no "
                "param decayed). Same params, shapes and shard slices; Adam moments remapped by FQN, exact. From "
                "this resume on, the WD groups decay.", path_prefix, generation, epoch, read_mode,
            )
        else:
            logger.warning(
                "[optshard] restored LEGACY v1 optimizer shards (epoch=%d, consented: "
                "VJEPA_ALLOW_LEGACY_OPTIM=epoch:%d). Group sizes and moment shapes match, but parameter ORDER "
                "is unverified.", epoch, epoch,
            )
    return OptimResume(status, agreed)


def full_state_dict_context_multi(modules):
    """Combined FULL_STATE_DICT context over several FSDP modules at once.

    load_pretrained / load_checkpoint call .load_state_dict on encoder,
    predictor and target_encoder internally, so all three must be in the
    FULL_STATE_DICT state-dict type simultaneously for the load to broadcast
    correctly to shards. Uses a load-oriented config (rank0_only=False,
    broadcast) so every rank ends up with the loaded weights.
    """
    import contextlib as _ctx

    from torch.distributed.fsdp import FullStateDictConfig
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType

    # rank0_only=False so the full dict is materialized/broadcast to every rank
    # during load_state_dict (offload_to_cpu keeps peak memory bounded).
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
    es = _ctx.ExitStack()
    for m in modules:
        if m is not None:
            es.enter_context(
                FSDP.state_dict_type(m, StateDictType.FULL_STATE_DICT, cfg)
            )
    return es
