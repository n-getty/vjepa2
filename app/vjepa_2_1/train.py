# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import json
import os
import socket

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import copy
import gc
import itertools
import random
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from app.vjepa_2_1.accumulation import accumulate_backward
from app.vjepa_2_1.models.utils.masks_dist import compute_mask_distance
from app.vjepa_2_1 import step_metrics as sm
from app.vjepa_2_1.models.utils.modules import Lambda_LinearWarmupHold
from app.vjepa_2_1.transforms import make_transforms
from app.vjepa_2_1.utils import (
    init_opt,
    init_teacher_encoder,
    init_video_model,
    load_checkpoint,
    load_pretrained,
    normalize_nested,
    optim_group_summary,
)
from src.datasets.data_manager import init_data
from src.datasets.loader_options import resolve_shuffle_buffer
from src.masks.multiseq_multiblock3d import MaskCollator
from src.masks.utils import apply_masks
from src.utils import health as hlth
from src.utils import sample_resume as sr
from src.utils.aurora_metrics import ExtMetricsLogger
from src.utils.distributed import clamp_encoder_bucket_mb, init_distributed
from src.utils.logging import AverageMeter, CSVLogger, PhaseTimer, get_logger, gpu_timer
from src.utils.mup import MupConfig, mup_init_
from src.utils.sample_schedule import ScheduleConfig, replace_cfg
from src.utils.sample_schedule import state as sched_state
from src.utils.step_guard import StepEnd, StepGuard, StepGuardAbort
from torch.nn.parallel import DistributedDataParallel


log_timings = True
log_freq = 10
CHECKPOINT_FREQ = 1
GARBAGE_COLLECT_ITR_FREQ = 50
MAX_REPEAT_COUNTS = 10

# Keeps the training DataLoader reachable past main()'s return.
#
# `unsupervised_loader` and its iterator are LOCALS of main(). When main()
# returns, CPython drops their refcount to zero right there and
# _MultiProcessingDataLoaderIter.__del__ -> _shutdown_workers runs INSIDE
# app_main -- upstream of app/main_dist_aurora.py's `finally`, so the
# VJEPA_HARD_EXIT os._exit() in that finally can never get in front of it.
#
# That teardown is where job 8739914's nw=2 arm lost 31 s and threw
# `std::system_error: No such file or directory` on 2 of 24 ranks, with every
# rank's 40th CSV row already written. Retaining the loader here means the
# destructor never runs at return; the process leaves through the hard exit
# instead, and the daemonic workers are reaped by the kernel.
#
# THIS ONLY WORKS WITH persistent_workers=True, and that is not a style
# preference -- the two changes are one fix. The worker pool does not hang off
# the DataLoader, it hangs off `DataLoader._iterator`, and
# `DataLoader.__iter__` only stores the iterator there when
# `persistent_workers and num_workers > 0` (torch/utils/data/dataloader.py:485).
# At persistent_workers=False every `iter()` returns a fresh, unreferenced
# iterator, so retaining the loader retains nothing that owns a worker and the
# destructor still fires at main()'s return. Verified empirically through the
# real _LenWrapper -> WebLoader -> DataLoader chain, not inferred.
#
# Pinned by tests/test_loader_teardown_survival.py, including that coupling.
# Also requires VJEPA_HARD_EXIT=1 (the default) -- on a normal interpreter exit
# module globals are cleared and the destructor runs anyway, just later.
_LOADER_KEEPALIVE = []

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = get_logger(__name__, force=True)


def _host_mem_mib():
    """(MemAvailable, this process's RSS) in MiB, or (-1, -1) if unreadable.

    Called once per iteration from log_stats. Two small /proc reads, both
    served from kernel memory with no I/O, so the hot-path cost is a few
    microseconds -- but it must never raise, hence the blanket excepts.

    Why this is worth a column on Aurora specifically: /tmp is tmpfs, so
    staged shards, the page cache and process RSS all draw on the same
    ~960 GiB. MemAvailable is a NODE-wide number (every rank on a node logs
    the same value), while RSS is per rank -- together they separate "this
    loader is growing" from "the node is filling up".
    """
    avail = rss = -1.0
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = float(line.split()[1]) / 1024.0  # kB -> MiB
                    break
    except Exception:
        pass
    try:
        with open("/proc/self/statm") as f:
            # field 1 is resident set size in pages
            rss = float(f.read().split()[1]) * _PAGE_SIZE / 1024.0**2
    except Exception:
        pass
    return avail, rss


_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def main(args, resume_preempt=False):
    _main_start_s = time.time()
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    folder = args.get("folder")
    cfgs_meta = args.get("meta")
    load_model = cfgs_meta.get("load_checkpoint") or resume_preempt
    r_file = cfgs_meta.get("read_checkpoint", None)
    p_file = cfgs_meta.get("pretrain_checkpoint", None)
    load_predictor = cfgs_meta.get("load_predictor", True)
    context_encoder_key = cfgs_meta.get("context_encoder_key", "encoder")
    target_encoder_key = cfgs_meta.get("target_encoder_key", "target_encoder")
    seed = cfgs_meta.get("seed", _GLOBAL_SEED)
    save_every_freq = cfgs_meta.get("save_every_freq", -1)
    skip_batches = cfgs_meta.get("skip_batches", -1)
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    sync_gc = cfgs_meta.get("sync_gc", False)
    logger.info(f"LD_PRELOAD: {os.environ.get('LD_PRELOAD')}")
    which_dtype = cfgs_meta.get("dtype")
    logger.info(f"{which_dtype=}")
    if which_dtype.lower() == "bfloat16":
        dtype = torch.bfloat16
        mixed_precision = True
    elif which_dtype.lower() == "float16":
        dtype = torch.float16
        mixed_precision = True
    else:
        dtype = torch.float32
        mixed_precision = False

    # -- MASK
    cfgs_mask = args.get("mask")

    # -- MODEL
    cfgs_model = args.get("model")
    compile_model = cfgs_model.get("compile_model", False)
    use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    uniform_power = cfgs_model.get("uniform_power", False)
    use_mask_tokens = cfgs_model.get("use_mask_tokens", False)
    zero_init_mask_tokens = cfgs_model.get("zero_init_mask_tokens", True)
    use_rope = cfgs_model.get("use_rope", False)
    use_silu = cfgs_model.get("use_silu", False)
    use_pred_silu = cfgs_model.get("use_pred_silu", False)
    wide_silu = cfgs_model.get("wide_silu", True)
    is_causal = cfgs_model.get("is_causal", False)
    pred_is_causal = cfgs_model.get("pred_is_causal", False)
    init_type = cfgs_model.get("init_type", "default")
    img_temporal_dim_size = cfgs_model.get("img_temporal_dim_size", None)
    n_registers = cfgs_model.get("n_registers", 0)
    has_cls_first = cfgs_model.get("has_cls_first", False)
    interpolate_rope = cfgs_model.get("interpolate_rope", False)
    lambda_value_img = cfgs_model.get("lambda_value_img", 0.0)
    lambda_value_vid = cfgs_model.get("lambda_value_vid", 0.0)
    n_registers_predictor = cfgs_model.get("n_registers_predictor", 0)
    lambda_progressive = cfgs_model.get("lambda_progressive", True)
    normalize_predictor = cfgs_model.get("normalize_predictor", False)
    modality_embedding = cfgs_model.get("modality_embedding", False)
    levels_predictor = cfgs_model.get("levels_predictor", 4)

    # -- DISTILLATION (V-JEPA 2.1 App. B). Absent block = upstream self-distillation,
    # byte-identical. Present: a FROZEN teacher replaces the EMA target in the loss;
    # loss on the teacher's last layer only (no deep supervision); predictor output
    # heads sized to the teacher's width. The EMA `target_encoder` is still kept and
    # updated -- it is the student's Polyak average (the model Meta releases), just
    # no longer the loss target.
    cfgs_distill = args.get("distillation", None)
    distill = cfgs_distill is not None
    teacher_embed_dim = None
    if distill:
        _TEACHER_DIMS = {"vit_large": 1024, "vit_giant_xformers": 1408, "vit_gigantic_xformers": 1664}
        _tname = cfgs_distill.get("teacher_model_name", "vit_gigantic_xformers")
        teacher_embed_dim = int(cfgs_distill.get("teacher_embed_dim", _TEACHER_DIMS.get(_tname, 0)))
        if not cfgs_distill.get("teacher_checkpoint"):
            raise ValueError("distillation.teacher_checkpoint is required")
        if teacher_embed_dim <= 0:
            raise ValueError(f"distillation.teacher_embed_dim unknown for {_tname}; set it")
        if levels_predictor != 1:
            raise ValueError(
                "distillation requires model.levels_predictor: 1 (last-layer-only loss); "
                f"got {levels_predictor}"
            )
        if normalize_predictor:
            raise ValueError("distillation + normalize_predictor is unsupported (normalizes at student dim)")
    # Student encoder output levels. None = upstream default (4-level deep supervision).
    # Distillation forces 1 (last layer). Setting model.n_output_distillation: 1 WITHOUT a
    # distillation block gives the matched self-EMA control (single-level target).
    n_output_distillation = cfgs_model.get("n_output_distillation", 1 if distill else None)
    if distill and n_output_distillation != 1:
        raise ValueError("distillation requires model.n_output_distillation: 1")
    if n_output_distillation is not None and n_output_distillation != levels_predictor:
        raise ValueError(
            f"model.n_output_distillation ({n_output_distillation}) must equal "
            f"model.levels_predictor ({levels_predictor})"
        )
    # Provisional encoder embed_dim by name (kept for the 3 canonical sizes); the AUTHORITATIVE value
    # is read from the built encoder right after init_video_model (below) so ANY ladder size works.
    # Without that, unknown sizes (tiny/small/base — used by the scaling sweep) left this unbound and
    # crashed at forward_target's `embed_dim=embed_dim_encoder` default (NameError). See scaling study.
    if model_name == "vit_large":
        embed_dim_encoder = 1024
    elif model_name == "vit_giant_xformers":
        embed_dim_encoder = 1408
    elif model_name == "vit_gigantic_xformers":
        embed_dim_encoder = 1664
    else:
        embed_dim_encoder = None  # set authoritatively from the built encoder below

    # -- DATA
    cfgs_data = args.get("data")
    dataset_type = cfgs_data.get("dataset_type", "videodataset")
    dataset_paths = cfgs_data.get("datasets", [])
    datasets_weights = cfgs_data.get("datasets_weights")
    # Per-sample source-selection temperature for WebDataset RandomMix.
    # 1.0 = size-proportional (uniform over true corpus); 0.5 = sqrt-size
    # (default, down-weights tiny sets without erasing them); 0.0 = the old
    # uniform-per-source behavior that catastrophically oversampled tiny sets.
    sampling_temperature = cfgs_data.get("sampling_temperature", 0.5)
    # Degenerate-clip reject floor (raw 0-255 per-pixel std). None -> use the
    # webdataset module default (env VJEPA_MIN_CLIP_STD, default 1.0). Drops
    # pure-black/frozen clips (e.g. one source's ~19% byte-identical black mp4)
    # before they enter a batch. Set 0 in config to disable.
    min_clip_std = cfgs_data.get("min_clip_std")
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    batch_size = cfgs_data.get("batch_size")
    # Gradient accumulation (VJEPA_GRAD_ACCUM, default 1 = unchanged). Splits the
    # per-rank batch into `grad_accum` microbatches processed sequentially, with
    # DDP gradient sync deferred to the final microbatch (no_sync on the rest) so
    # the optimizer still sees the full-batch gradient in ONE allreduce per step.
    # On Aurora XPU this lowers the per-microbatch activation peak, buying back L0
    # headroom so CCL's ~10-30 MiB/step external-memory growth (the ViT-G 2B
    # backward-wedge; see docs/vitG_2B_spike_investigation.md) has room to breathe.
    # LR/wd/EMA/momentum still step ONCE per optimizer step, so schedules are
    # unchanged. Validated below to divide batch_size and keep micro-bs >= 1.
    grad_accum = int(os.environ.get("VJEPA_GRAD_ACCUM", "1"))
    # TRUE gradient accumulation (VJEPA_TRUE_ACCUM, default 1 = unchanged). Distinct
    # from VJEPA_GRAD_ACCUM above: that one SLICES a single loader batch into
    # microbatches (lowers activation peak, effective batch unchanged, same #collectives
    # /step). VJEPA_TRUE_ACCUM fetches `true_accum` SEPARATE loader batches per optimizer
    # step, runs fwd/bwd on each with the inter-node collective deferred (no_sync) to the
    # LAST one — so there is ONE ReduceScatter/AllReduce per optimizer step instead of
    # true_accum, halving (at N=2) the inter-node collective FREQUENCY. This is the real
    # fabric-contention lever (the §4g host-side collective stalls scale with collective
    # count). Effective global batch scales by N (192*bs2*N). LR kept unchanged (see
    # memory true-accum-lr-decision: a 2x-larger, less-noisy gradient at fixed LR is more
    # conservative per-sample, and LR-hotness is this model's known collapse mode).
    # no_sync ON is affordable here (2B bf16 grad ~4GB vs ~15GB free L0); this
    # model is fabric-bound, not memory-bound. LR/wd/EMA/momentum still step ONCE per optimizer step.
    true_accum = int(os.environ.get("VJEPA_TRUE_ACCUM", "1"))
    # Distributed strategy: "ddp" (default, unchanged) or "hsdp" (FSDP1
    # HYBRID_SHARD; shards params/grads/optimizer intra-node to buy back L0
    # headroom on Aurora and remove the 2B backward wedge). See app/vjepa_2_1/hsdp.py.
    dist_strategy = os.environ.get("VJEPA_DIST_STRATEGY", "ddp").lower()
    # The teacher is an unwrapped frozen replica with no collectives, so it is independent of
    # how encoder/predictor/target_encoder are wrapped. hsdp is the validated 256n path
    # (DDP hung at 256n: jobs 9104522/9104523).
    if distill and dist_strategy not in ("ddp", "hsdp"):
        raise ValueError(f"distillation supports VJEPA_DIST_STRATEGY=ddp|hsdp, got {dist_strategy}")

    # The config decides activation checkpointing. Under DDP a very large model
    # with it off can run out of memory, so say how to fix that.
    if (not use_activation_checkpointing) and dist_strategy == "ddp" and any(s in (model_name or "") for s in ("giant", "gigantic")):
        logger.warning(
            "use_activation_checkpointing=false with %s under DDP may run out of memory. If it does, "
            "set it to true or use VJEPA_DIST_STRATEGY=hsdp.", model_name
        )

    tubelet_size = cfgs_data.get("tubelet_size")
    fps = cfgs_data.get("fps")
    crop_size = cfgs_data.get("crop_size", 224)
    patch_size = cfgs_data.get("patch_size")
    grid_size = crop_size // patch_size
    pin_mem = cfgs_data.get("pin_mem", False)
    num_workers = cfgs_data.get("num_workers", 1)
    # Env override for the dataloader worker count. Needed for the HSDP path:
    # init_device_mesh creates inter-node xccl subgroup PGs, and forking
    # persistent DataLoader workers AFTER that can inherit broken xccl state and
    # deadlock on the first batch read. Set
    # VJEPA_NUM_WORKERS=0 to fork no workers on the HSDP path. Default: config.
    _nw_override = os.environ.get("VJEPA_NUM_WORKERS")
    if _nw_override is not None:
        num_workers = int(_nw_override)
    # persistent_workers. Every other trainer in the repo passes this
    # (app/vjepa/train.py:116, app/vjepa_droid/train.py:117); 2.1 was the only
    # one that dropped it, so init_data's signature default (False, see
    # src/datasets/data_manager.py) silently won and the worker pool was torn
    # down and re-forked at every epoch boundary --- i.e. at exactly the moment
    # train.py re-creates the iterator (:872, :1030). Forking after
    # init_device_mesh has built the inter-node xccl subgroups is the known
    # fork-after-init hazard the VJEPA_NUM_WORKERS override above exists to dodge, so
    # doing it repeatedly mid-run is the worst version of it. True keeps one
    # pool for the life of the run. Downstream this is ANDed with
    # (num_workers > 0) (src/datasets/webdataset.py:787), so it is inert at nw=0.
    persistent_workers = cfgs_data.get("persistent_workers", True)
    _pw_override = os.environ.get("VJEPA_PERSISTENT_WORKERS")
    if _pw_override is not None:
        persistent_workers = _pw_override == "1"
    # Env override for pin_memory — a Mode-A (DataLoader shm-crash) isolation knob.
    # VJEPA_PIN_MEM=0 disables the pinned-host-memory staging buffer.
    _pin_override = os.environ.get("VJEPA_PIN_MEM")
    if _pin_override is not None:
        pin_mem = _pin_override == "1"

    # -- IMG DATA
    cfgs_img_data = args.get("img_data")
    img_rank_ratio = 0.25
    img_mask = None
    if cfgs_img_data is not None:
        img_dataset_type = cfgs_img_data.get("dataset_type", "imagenet")
        img_dataset_paths = cfgs_img_data.get("datasets", [])
        img_dataset_weights = cfgs_img_data.get("datasets_weights", [])
        img_dataset_fpcs = cfgs_img_data.get("dataset_fpcs")
        img_dataset_batch_size = cfgs_img_data.get("batch_size")
        img_rank_ratio = cfgs_img_data.get("rank_ratio", img_rank_ratio)
        img_num_workers = cfgs_img_data.get("num_workers", num_workers)

        img_mask = args.get("img_mask", img_mask)

    # -- DATA AUGS
    cfgs_data_aug = args.get("data_aug")
    ar_range = cfgs_data_aug.get("random_resize_aspect_ratio", [3 / 4, 4 / 3])
    rr_scale = cfgs_data_aug.get("random_resize_scale", [0.3, 1.0])
    motion_shift = cfgs_data_aug.get("motion_shift", False)
    reprob = cfgs_data_aug.get("reprob", 0.0)
    use_aa = cfgs_data_aug.get("auto_augment", False)

    # -- LOSS
    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp")
    shift_by_n = cfgs_loss.get("shift_by_n")
    predict_all = cfgs_loss.get("predict_all", True)
    weight_distance_loss = cfgs_loss.get("weight_distance_loss", False)
    offset_context_loss = cfgs_loss.get("offset_context_loss", False)
    _sadl_reg_cfg = cfgs_loss.get("sadl_reg") or {}
    sadl_reg_enabled = bool(_sadl_reg_cfg.get("enabled", False))
    sadl_reg_type = str(_sadl_reg_cfg.get("type", "sigreg")).lower()
    sadl_reg_coeff = float(_sadl_reg_cfg.get("coeff", 0.01))
    sadl_reg_n_slices = int(_sadl_reg_cfg.get("n_slices", 256))
    if sadl_reg_enabled and sadl_reg_type != "sigreg":
        raise ValueError(f"unsupported loss.sadl_reg.type={sadl_reg_type!r} (expected 'sigreg')")

    # -- OPTIMIZATION
    cfgs_opt = args.get("optimization")
    is_anneal = cfgs_opt.get("is_anneal", False)
    anneal_ckpt = cfgs_opt.get("anneal_ckpt", None)
    if is_anneal and anneal_ckpt is None:
        raise ValueError("Must specify anneal_ckpt if is_anneal is True")
    resume_anneal = cfgs_opt.get("resume_anneal", False) or (
        is_anneal and resume_preempt
    )
    ipe = cfgs_opt.get("ipe", None)
    ipe_scale = cfgs_opt.get("ipe_scale", 1.0)
    wd = float(cfgs_opt.get("weight_decay"))
    final_wd = float(cfgs_opt.get("final_weight_decay"))
    num_epochs = cfgs_opt.get("epochs")
    warmup = cfgs_opt.get("warmup")
    start_lr = cfgs_opt.get("start_lr")
    lr = cfgs_opt.get("lr")
    final_lr = cfgs_opt.get("final_lr")
    ema = cfgs_opt.get("ema")
    use_radamw = cfgs_opt.get("use_radamw", False)
    betas = cfgs_opt.get("betas", (0.9, 0.999))
    eps = cfgs_opt.get("eps", 1.0e-8)
    loss_reg_std_mult = cfgs_opt.get("loss_reg_std_mult", None)
    loss_reg_num_tracking_steps = cfgs_opt.get("loss_reg_num_tracking_steps", 300)
    loss_reg_min_epoch = cfgs_opt.get("loss_reg_min_epoch", 50)
    if loss_reg_std_mult is not None:
        logger.info("Loss regulation activated")

    # -- JEPA scaling v3 extensions (docs/JEPA_SCALING_V3_PLAN.md WP3b/WP4/WP7). Every key
    # defaults to OFF; with none of them present this trainer behaves exactly as before.
    #   optimization.mup: {enabled, base_width, base_depth, ...}   µP/CompleteP groups + init
    #   optimization.schedule: sample + top-level `schedule:` (ScheduleConfig fields)
    #   meta.branch_from / D_total / branch_points / trunk_end_samples
    #   health: {enabled, every_steps, heldout_csv|k700_batch, heldout_clips, gns}
    mup_cfg = MupConfig.from_cfg(cfgs_opt.get("mup"))
    sample_mode = str(cfgs_opt.get("schedule") or "").lower() == "sample"
    health_cfg = hlth.HealthConfig.from_cfg(args.get("health"))
    branch_from = cfgs_meta.get("branch_from")
    meta_D_total = cfgs_meta.get("D_total")
    branch_points = cfgs_meta.get("branch_points")
    trunk_end_samples = cfgs_meta.get("trunk_end_samples")
    if not sample_mode:
        for _k, _v in (
            ("meta.branch_from", branch_from),
            ("meta.D_total", meta_D_total),
            ("meta.branch_points", branch_points),
            ("meta.trunk_end_samples", trunk_end_samples),
            ("schedule", args.get("schedule")),
        ):
            if _v is not None:
                raise ValueError(f"{_k} requires optimization.schedule: sample")
        if health_cfg.enabled:
            raise ValueError("health.enabled requires optimization.schedule: sample")
    else:
        # The latest.pth.tar of this run folder always wins (same precedence as the legacy
        # resume); branch_from is only the bootstrap of a fresh branch run.
        if branch_from:
            r_file = branch_from
            load_model = True
        if os.path.exists(os.path.join(folder, "latest.pth.tar")):
            load_model = True
    # ----------------------------------------------------------------------- #

    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    data_world_size, data_rank = world_size, rank
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    # Record the RESOLVED throughput knobs and the global batch they imply. These
    # arrive as env vars through `mpiexec --env`, so a launcher typo or a failed
    # propagation silently degrades to the defaults -- and an A/B that infers the
    # accum value from timing cannot tell "accum ran" from "accum didn't". Logging
    # the effective global batch makes a matched-global-batch comparison checkable
    # after the fact instead of assumed.
    # act-ckpt and WDS_LOCAL_SLICING are here for the same reason: both are
    # silent when wrong. ckpt-off is worth +22% at 16n but train.py force-flips
    # it back on under DDP (below), so the config value is not what ran;
    # WDS_LOCAL_SLICING=1 on DAOS makes every node compute the SAME 12 slices --
    # N-fold data duplication with no error, invisible in the loss curve. Logging
    # the RESOLVED values makes a degraded run diagnosable from rank 0's first 50
    # lines instead of by inferring it from throughput weeks later.
    logger.info(
        f"THROUGHPUT KNOBS: true_accum={true_accum} grad_accum={grad_accum} "
        f"dist_strategy={dist_strategy} "
        f"act_ckpt={use_activation_checkpointing} "
        f"wds_local_slicing={os.environ.get('WDS_LOCAL_SLICING', '0')} "
        f"xpu_flash={os.environ.get('VJEPA_USE_XPU_FLASH', '1')} "
        # num_workers/pin_mem are RESOLVED values (config, possibly overridden by
        # VJEPA_NUM_WORKERS / VJEPA_PIN_MEM above). Logged because the override is
        # otherwise invisible: params-pretrain.yaml records only the CONFIG value,
        # so a finished run's worker count is unrecoverable from its own artifacts
        # -- you have to find its launcher at its submit-time git revision. That
        # cost us the baseline row of a scaling table (2026-08-06): a "1n, fast
        # dataload" run turned out to be nw=2, and every nw=0 run shows ~1 s in
        # dataload-time purely because decode runs inline instead of prefetched.
        f"num_workers={num_workers} pin_mem={pin_mem} "
        f"persistent_workers={persistent_workers} "
        # VJEPA_SHUFFLE_BUFFER: per-source WDS shuffle buffer depth, RESOLVED by the
        # same function the loader uses (src/datasets/loader_options.py; code default
        # 1000). Logged for the same reason as num_workers: an env-only override that
        # data_manager.py never threads through is otherwise unrecoverable from
        # params-pretrain.yaml. Format `shuffle_buffer=<int>` is load-bearing for
        # tooling that reads this line.
        f"shuffle_buffer={resolve_shuffle_buffer()[0]} "
        # GOPEN_BUFFER sets the read() size webdataset uses to stream shards:
        # gopen falls through to open(url, "rb", buffering=int($GOPEN_BUFFER or
        # -1)) for scheme-less paths, and at -1 CPython uses the mount's
        # st_blksize. Unset is therefore NOT "no buffering" -- it is "whatever
        # this filesystem reports", which differs between Lustre and DAOS and is
        # invisible in the config. Logged for the same reason as num_workers: an
        # env-only knob that changes I/O cost and leaves no trace in
        # params-pretrain.yaml is unrecoverable from a finished run's artifacts.
        f"gopen_buffer={os.environ.get('GOPEN_BUFFER', 'unset(-1=st_blksize)')} "
        # TMPDIR AS THE RANK SEES IT, which is not what the launcher exported:
        # PALS appends a per-mpiexec-launch /<uuid>/tmp, adding ~41 chars. At
        # num_workers>0 that is load-bearing -- python multiprocessing builds an
        # AF_UNIX listener at TMPDIR + 32 chars against a 107-byte cap, so a
        # TMPDIR over 75 chars makes the loader silently never deliver a batch
        # (the OSError lands on a non-fatal feeder thread; the run just hangs).
        # PBS's default is 68 and becomes 109 under PALS. Logged for the same
        # reason as num_workers above: otherwise a hung run's TMPDIR is
        # unrecoverable from its own artifacts.
        f"tmpdir={os.environ.get('TMPDIR', '')!r}"
        f"({len(os.environ.get('TMPDIR', ''))}"
        f"{'>75 AF_UNIX RISK at nw>0' if len(os.environ.get('TMPDIR', '')) > 75 else ''}) "
        # OMP_NUM_THREADS AS THE RANK SEES IT. Decode is CPU work and 12 ranks
        # share 104 cores, so this is a throughput knob -- but the reason it is
        # logged is that it is the one knob that was WRONG for months without
        # anyone being able to tell. PBS exports OMP_NUM_THREADS into every job
        # script set to the node's logical CPU count (208 on Aurora), so
        # `${OMP_NUM_THREADS:-16}` never fired and six launchers silently ran
        # 208 while two ran 16. It was invisible precisely because nothing
        # printed it; a knob that is never echoed is a knob nobody is actually
        # setting. Flags the PBS value specifically, since inheriting it is
        # never deliberate.
        f"omp_threads={os.environ.get('OMP_NUM_THREADS', 'unset')}"
        f"{' (=PBS node CPU count -- INHERITED, not set)' if os.environ.get('OMP_NUM_THREADS') == '208' else ''} "
        f"-> effective global batch "
        f"{world_size * batch_size * true_accum} "
        f"({world_size} ranks x bs {batch_size} x accum {true_accum})"
    )
    img_world_size = 0

    # make adjustments to batch size for image data
    model_fpcs = dataset_fpcs
    model_cfgs_mask = cfgs_mask
    model_tubelet_size = tubelet_size
    if cfgs_img_data is not None:
        img_world_size = int(world_size * img_rank_ratio)
        num_video_ranks = world_size - img_world_size
        img_total_batch_size = img_dataset_batch_size * world_size
        video_total_batch_size = batch_size * world_size

        if img_total_batch_size % img_world_size != 0:
            raise ValueError(
                f"img_total_batch_size ({img_total_batch_size}) must be divisible by num_img_ranks ({img_world_size})"
            )
        # Allow explicit `per_video_rank_batch_size: true` so video-dominant ratios
        # (e.g. rank_ratio=1/12 -> 11/12 video ranks at bs=1/rank for 32f/64f) can
        # keep `batch_size` directly per video rank without forcing bs*12/11 integer!
        if cfgs_data.get("per_video_rank_batch_size", False):
            video_total_batch_size = batch_size * num_video_ranks
        elif video_total_batch_size % num_video_ranks != 0:
            raise ValueError(
                f"video_total_batch_size ({video_total_batch_size}) must be divisible by num_video_ranks ({num_video_ranks})"
            )
        else:
            batch_size = video_total_batch_size // num_video_ranks

        if rank < int(world_size * img_rank_ratio):
            crop_size = cfgs_img_data.get("crop_size", 512)
            grid_size = crop_size // patch_size

        if rank < int(world_size * img_rank_ratio):
            logger.info(
                f"On rank {rank}, updating dataset with dataset type {img_dataset_type}"
            )
            if img_temporal_dim_size is not None:
                if img_dataset_fpcs[0] != 1:
                    raise NotImplementedError(
                        "Image loader only supports 1 frame per clip with img_temporal_dim_size=1"
                    )
                tubelet_size = 1
            else:
                tubelet_size = tubelet_size

            dataset_type = img_dataset_type
            dataset_paths = img_dataset_paths
            datasets_weights = img_dataset_weights
            dataset_fpcs = img_dataset_fpcs
            batch_size = img_dataset_batch_size
            num_workers = img_num_workers
            if img_mask is not None:
                logger.info("Using image mask")
                cfgs_mask = img_mask

            data_rank = rank
            data_world_size = img_world_size
            lambda_value = lambda_value_img  # We select a different lambda value depending on video vs. image
        else:
            data_rank = rank - img_world_size
            data_world_size = world_size - img_world_size
            lambda_value = lambda_value_vid  # We select a different lambda value depending on video vs. image

        logger.info(
            f"For rank {rank} with world size {world_size}, "
            f"we have total image batch size {img_total_batch_size}, total video batch size {video_total_batch_size}, "
            f"image ranks: {img_world_size}, video ranks: {num_video_ranks}, "
            f"using the following params: "
            f"dataset_type: {dataset_type}, "
            f"dataset_paths: {dataset_paths}, "
            f"datasets_weights: {datasets_weights}, "
            f"dataset_fpcs: {dataset_fpcs}, "
            f"batch_size: {batch_size}, "
            f"num_workers: {num_workers}, "
            f"data_rank: {data_rank}, "
            f"data_world_size: {data_world_size}"
            f"lambda_value for the context loss: {lambda_value}"
        )
    else:
        lambda_value = lambda_value_vid

    # -- set device
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        # Aurora / Intel Max: ZE_AFFINITY_MASK was set by the launcher before
        # torch import, so torch.xpu only sees one tile (index 0).
        device = torch.device("xpu:0")
        torch.xpu.set_device(device)
    else:
        device = torch.device("cpu")

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_file = "latest.pth.tar"
    latest_path = os.path.join(folder, latest_file)

    load_path = None
    if load_model:
        if is_anneal:
            if os.path.exists(latest_path) and resume_anneal:
                load_path = latest_path
            else:
                load_path = anneal_ckpt
                resume_anneal = False
        else:
            # Resume precedence: a latest.pth.tar in the run folder is an
            # in-progress resume and must WIN over read_checkpoint (r_file).
            # r_file is only a BOOTSTRAP (e.g. resume-from-another-run's e19);
            # if we keep preferring it, every chained slice reloads the bootstrap
            # and re-does the same epoch forever (observed: cresume stuck at ep21).
            if os.path.exists(latest_path):
                load_path = latest_path
            else:
                load_path = r_file if r_file is not None else latest_path
        if not os.path.exists(load_path):
            load_path = None
            load_model = False

    # -- ensure the run folder exists before ANY rank opens its log_r<rank>.csv. With large worlds
    #    (e.g. 1536-rank HSDP) all ranks reach CSVLogger simultaneously; if the folder is fresh, the
    #    non-zero ranks race ahead of whoever would create it and die with FileNotFoundError. Rank 0
    #    makedirs, then a barrier holds the others until the directory is visible. (Observed: a fresh
    #    gigantic 1e20 cell crashed at startup this way while giant on the same job won the race.)
    if rank == 0:
        os.makedirs(folder, exist_ok=True)
    if world_size > 1:
        try:
            torch.distributed.barrier()
        except Exception:
            pass

    # -- v3 sample-indexed schedule setup. Needs world_size / batch_size, hence after the
    #    distributed init and the image-batch adjustment above.
    sched_cfg = None
    sample_blob = None  # sample_state of the checkpoint this run resumes from (or None)
    samples_seen = global_step = n_fetches = resume_itr = 0
    fetch_B = data_world_size * batch_size  # samples per loader fetch
    global_B = fetch_B * true_accum  # samples per optimizer step
    branch_tgts = {}
    end_samples = None
    if sample_mode:
        if cfgs_img_data is not None:
            raise ValueError("optimization.schedule: sample does not support img_data")
        if not ipe:
            raise ValueError("optimization.schedule: sample needs optimization.ipe (steps per logged epoch)")
        sched_cfg = ScheduleConfig.from_dict(args.get("schedule"))
        if meta_D_total is not None:
            sched_cfg = replace_cfg(sched_cfg, D_total=float(meta_D_total))
        if branch_from and load_path is None:
            raise FileNotFoundError(f"meta.branch_from={branch_from} does not exist")
        if load_path is not None:
            sample_blob = sr.peek_sample_state(load_path)
            if sample_blob is None:
                raise ValueError(
                    f"{load_path} has no sample_state: sample mode only resumes from v3 "
                    "checkpoints (use meta.pretrain_checkpoint to bootstrap weights)"
                )
        if branch_from:
            if sched_cfg.D_total is None:
                raise ValueError("meta.branch_from needs meta.D_total (or schedule.D_total)")
            # A branch's own latest.pth.tar carries s_c; the trunk checkpoint it forks from
            # does not -- there s_c is the checkpoint's samples_seen.
            _sc = sample_blob.get("s_c")
            sched_cfg = sr.make_branch_cfg(
                sched_cfg,
                sched_cfg.D_total,
                int(sample_blob["samples_seen"]) if _sc is None else int(_sc),
            )
            if branch_points:
                raise ValueError("meta.branch_points belongs to a trunk run, not a branch")
        end_samples = sr.run_end_samples(sched_cfg, branch_points, trunk_end_samples)
        branch_tgts = sr.branch_targets(sched_cfg, branch_points) if branch_points else {}
        if sample_blob is not None:
            samples_seen = int(sample_blob["samples_seen"])
            global_step = int(sample_blob["global_step"])
            n_fetches = int(sample_blob["samples_seen"]) // fetch_B
            resume_itr = global_step % ipe
            if sample_blob.get("s_c") is not None and sched_cfg.D_total is not None:
                assert int(sample_blob["s_c"]) == int(
                    sched_cfg.s_c if sched_cfg.s_c is not None else sr.cooldown_start(sched_cfg)
                ), "checkpoint s_c disagrees with this run's cooldown start"
        _st0 = sched_state(samples_seen, sched_cfg)
        if _st0["B"] != global_B:
            raise ValueError(
                f"topology/schedule mismatch: schedule has B={_st0['B']} at s={samples_seen} but "
                f"this launch runs {data_world_size} ranks x bs {batch_size} x accum {true_accum} "
                f"= {global_B}. Relaunch at the width in switch.json."
            )
        logger.info(
            f"SAMPLE SCHEDULE: hash={sr.schedule_hash(sched_cfg)} s={samples_seen} step={global_step} "
            f"end={end_samples} B={global_B} D_total={sched_cfg.D_total} "
            f"branch_targets={sorted(branch_tgts.items())} resume_from={load_path}"
        )
        if samples_seen >= end_samples:
            logger.info("sample schedule already complete at this checkpoint; nothing to do")
            torch.distributed.barrier()
            import logging as _logging

            _logging.shutdown()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        if rank == 0:
            _stale = os.path.join(folder, "switch.json")
            if os.path.exists(_stale):
                os.replace(_stale, f"{_stale}.consumed_s{samples_seen}")

    _extra_csv_cols = []
    if sample_mode:
        _extra_csv_cols += [
            ("%d", "samples-seen"),
            ("%d", "sched-B"),
            ("%.8e", "sched-eta"),
            ("%.8f", "sched-rho"),
            ("%.8f", "sched-beta2"),
            ("%.6f", "sched-lam"),
        ]
    if health_cfg.enabled:
        _extra_csv_cols += [("%.6g", _c) for _c in health_cfg.active_columns()]

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%d", "iter-time(ms)"),
        ("%d", "gpu-time(ms)"),
        ("%d", "dataload-time(ms)"),
        ("%.2f", "fwd-target-ms"),
        ("%.2f", "fwd-context-ms"),
        ("%.2f", "backward-ms"),
        ("%.2f", "opt-step-ms"),
        ("%.2f", "ema-ms"),
        ("%.5f", "loss-pred"),
        ("%.5f", "loss-context"),
        ("%.5f", "lambda"),
        # L0 free-memory probe (memory probe): external CCL/OFI growth is
        # INVISIBLE to torch's reserved/allocated — it lives in the L0 driver's
        # free pool. external = l0_used - torch_alloc. If l0-free creeps DOWN as
        # the backward floor creeps UP -> inter-node CCL/OFI registration
        # accumulation (the static-buffer/registration fix path). If l0-free is
        # FLAT while backward spikes cohort-wide -> pure fabric contention
        # (grad_accum is then the legitimate mitigation, not a band-aid).
        ("%.1f", "l0-free-mib"),
        ("%.1f", "l0-ext-mib"),
        # Rank-skew probe, populated only when VJEPA_SCALE_PROBE=1 (else 0.0).
        # APPENDED, never inserted: every reader indexes positionally into 0..15
        # (scripts/scaling_efficiency.py p[3], scripts/weak_scaling_report.py
        # parts[3]/parts[5]), so a 17th column is backward-compatible and an
        # inserted one would silently corrupt them.
        ("%.1f", "barrier-ms"),
        # Host-memory probe. The device probe above cannot see this, and on
        # Aurora it is the resource most likely to be scarce: /tmp is TMPFS
        # (504 GiB of the node's ~960 GiB), so staged shards, the page cache
        # and process RSS all draw on one pool. The within-run dataload rise
        # resets at an allocation boundary and not at an epoch boundary --
        # i.e. it tracks accumulating per-node state -- and host memory was
        # the one candidate with no column. Columns 17/18, appended.
        #   host-avail-mib: MemAvailable, node-wide (all 12 ranks see the same
        #     number; it is a NODE statistic that happens to be logged per rank)
        #   rss-mib: this rank's own RSS, to separate "the loader is growing"
        #     from "something else on the node is eating memory"
        ("%.1f", "host-avail-mib"),
        ("%.1f", "rss-mib"),
        # Drift-investigation columns 19-22 (docs/THROUGHPUT_RECIPE_AURORA.md,
        # "backward drift episode"). APPENDED, never inserted -- same
        # positional contract as columns 16-18 above; every existing reader
        # indexes low, fixed offsets, so this is backward-compatible.
        #   gap-ms: wall time between THIS row's iter_elapsed_time_ms stamp and
        #     the NEXT iteration's itr_start_time -- log_stats() and
        #     _watchdog_disarm() run in that window and no other column times
        #     it. Reported on the FOLLOWING row (it isn't known until then), so
        #     row 0 of a run/resume always logs 0.0.
        #   log-io-ms: the csv_logger.log() call's own wall time in isolation,
        #     to separate "the gap is the Lustre open/append/close" from "the
        #     gap is something else in that window." Same one-row deferral.
        #   fwd-context-encoder-ms / fwd-context-predictor-ms: splits the
        #     existing fwd-context-ms (col 7, kept as their SUM for backward
        #     compatibility) into the context ENCODER forward and the
        #     PREDICTOR forward. A 2n reproduction caught a 140s fwd-context
        #     stall with flat device memory; a single black-box column cannot
        #     say which half it was in.
        ("%.2f", "gap-ms"),
        ("%.2f", "log-io-ms"),
        ("%.2f", "fwd-context-encoder-ms"),
        ("%.2f", "fwd-context-predictor-ms"),
        # Column 23, appended. Job 8744917 (validating the CSVLogger fix that
        # removed the per-iteration Lustre open/close, see src/utils/logging.py)
        # found gap-ms still elevated on iterations immediately after a
        # log_freq boundary even with log-io-ms near zero -- the periodic
        # logger.info() call (also a per-rank Lustre write, `rank.%r.out`) is
        # the other candidate in the untimed gap window. loginfo-ms isolates
        # it the same way log-io-ms isolates the CSV write.
        ("%.2f", "loginfo-ms"),
        # v3 columns (sample mode / health only) are appended AFTER loginfo-ms: columns only grow.
        *_extra_csv_cols,
    )
    # WP1 extended metrics (metrics_v1_r<rank>.jsonl beside log_r<rank>.csv). No-op, and no
    # file, unless VJEPA_EXT_METRICS=1; legacy CSV above is unchanged either way.
    _ext = ExtMetricsLogger(folder, rank, world_size)

    # -- init model
    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        use_mask_tokens=use_mask_tokens,
        num_mask_tokens=int(len(model_cfgs_mask) * len(model_fpcs)),
        zero_init_mask_tokens=zero_init_mask_tokens,
        device=device,
        patch_size=patch_size,
        max_num_frames=max_num_frames,
        tubelet_size=model_tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        is_causal=is_causal,
        pred_is_causal=pred_is_causal,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
        return_all_tokens=predict_all,
        chop_last_n_tokens=shift_by_n,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        n_registers_predictor=n_registers_predictor,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
        n_output_distillation=n_output_distillation,
        teacher_embed_dim=teacher_embed_dim,
    )
    if mup_cfg.enabled:
        # Before the target deepcopy so the EMA target starts from the same (µP) weights.
        # No-op at the reference width/depth and consumes no RNG.
        _mup_scaled = mup_init_(encoder, predictor, mup_cfg)
        logger.info(f"mup_init_: rescaled tensors per class {_mup_scaled}")
    target_encoder = copy.deepcopy(encoder)

    # Frozen teacher: an unwrapped replica on every rank (no grads -> nothing for DDP
    # to reduce; no optimizer state). Architecture flags default to the student's and
    # can be overridden per key under `distillation:`.
    teacher = None
    if distill:
        _tf = lambda k, d: cfgs_distill.get(k, d)  # noqa: E731
        teacher = init_teacher_encoder(
            device=device,
            r_path=cfgs_distill["teacher_checkpoint"],
            model_name=cfgs_distill.get("teacher_model_name", "vit_gigantic_xformers"),
            checkpoint_key=cfgs_distill.get("teacher_key", "target_encoder"),
            patch_size=patch_size,
            max_num_frames=max_num_frames,
            tubelet_size=model_tubelet_size,
            crop_size=crop_size,
            uniform_power=_tf("uniform_power", uniform_power),
            use_sdpa=use_sdpa,
            use_rope=_tf("use_rope", use_rope),
            use_silu=_tf("use_silu", use_silu),
            wide_silu=_tf("wide_silu", wide_silu),
            is_causal=_tf("is_causal", is_causal),
            img_temporal_dim_size=img_temporal_dim_size,
            n_registers=_tf("n_registers", n_registers),
            has_cls_first=has_cls_first,
            interpolate_rope=_tf("interpolate_rope", interpolate_rope),
            modality_embedding=_tf("modality_embedding", modality_embedding),
        )
        if teacher.backbone.embed_dim != teacher_embed_dim:
            raise ValueError(
                f"teacher embed_dim {teacher.backbone.embed_dim} != distillation.teacher_embed_dim {teacher_embed_dim}"
            )
        logger.info(
            "DISTILLATION ON: frozen teacher %s (%d-d) is the loss target; target_encoder "
            "= student EMA (released model, not in the loss)",
            cfgs_distill["teacher_checkpoint"], teacher_embed_dim,
        )

    # Authoritative encoder embed_dim from the built model (single source of truth; supports any ladder
    # size, not just the 3 hardcoded above). forward_target/forward_context use this as their default.
    embed_dim_encoder = encoder.backbone.embed_dim

    # -- scaling-law sidecar: if the config carries a `scaling:` stamp (written by
    # scaling/gen_configs.py), dump run identity + measured param counts to a rank-0
    # JSON next to the loss CSV. The collector (scaling/collect.py) joins this with
    # log_r0.csv; keeping it a static sidecar means ZERO edits to the training hot path.
    if rank == 0 and args.get("scaling") is not None:
        try:
            _sc = dict(args.get("scaling"))
            _sc["n_params_encoder"] = sum(p.numel() for p in encoder.parameters())
            _sc["n_params_predictor"] = sum(p.numel() for p in predictor.parameters())
            _sc["n_params_measured"] = _sc["n_params_encoder"] + _sc["n_params_predictor"]
            _sc["model_name"] = model_name
            _sc["world_size"] = world_size
            with open(os.path.join(folder, "scaling.json"), "w") as _f:
                json.dump(_sc, _f, indent=2)
        except Exception as _e:  # never let logging break training
            logger.warning(f"[scaling] sidecar write failed: {_e}")

    if compile_model:
        logger.info("Compiling encoder, target_encoder, and predictor.")
        torch._dynamo.config.optimize_ddp = False
        encoder.compile()
        target_encoder.compile()
        predictor.compile()

    mask_collator = MaskCollator(
        cfgs_mask=cfgs_mask,
        dataset_fpcs=dataset_fpcs,
        crop_size=crop_size,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
    )

    transform = make_transforms(
        random_horizontal_flip=True,
        random_resize_aspect_ratio=ar_range,
        random_resize_scale=rr_scale,
        reprob=reprob,
        auto_augment=use_aa,
        motion_shift=motion_shift,
        crop_size=crop_size,
    )

    # -- init data-loaders/samplers
    # Real per-epoch/whole-run sample budget, threaded through so the
    # reps/clip/epoch tripwire (src/datasets/webdataset.py) measures the
    # CONFIGURED epoch (ipe * world_size * batch_size * true_accum) rather
    # than the corpus size -- the two differ by 1.75x on prod_9M. `ipe` here
    # is the config's declared value (None on configs that omit it); the
    # tripwire falls back to its old corpus-size wording when it is.
    total_budget_samples = (
        ipe * data_world_size * batch_size * true_accum * num_epochs
        if ipe and num_epochs
        else None
    )
    (unsupervised_loader, unsupervised_sampler) = init_data(
        data=dataset_type,
        root_path=dataset_paths,
        batch_size=batch_size,
        training=True,
        # clip_len=clip_len,
        dataset_fpcs=dataset_fpcs,
        fps=fps,
        transform=transform,
        rank=data_rank,
        world_size=data_world_size,
        datasets_weights=datasets_weights,
        sampling_temperature=sampling_temperature,
        min_clip_std=min_clip_std,
        collator=mask_collator,
        num_workers=num_workers,
        pin_mem=pin_mem,
        persistent_workers=persistent_workers,
        log_dir=None,
        ipe=ipe,
        total_budget_samples=total_budget_samples,
        num_epochs=num_epochs,
        # Sample mode: world-size-invariant stream consumed via a batch_sampler. The sampler
        # advances by the per-FETCH global batch (true_accum fetches make one optimizer step);
        # the loader is unbounded, the trainer owns samples_seen, and a relaunch seeks to it.
        global_stream_cfg=(
            dict(
                seed=seed,
                epoch_length=cfgs_data.get("stream_epoch_length"),
                global_batch=data_world_size * batch_size,
                start_samples=samples_seen,
            )
            if sample_mode
            else None
        ),
    )
    # See _LOADER_KEEPALIVE at module top: without this the loader dies at
    # main()'s return and its worker-shutdown destructor runs before any exit
    # path we control.
    _LOADER_KEEPALIVE.append(unsupervised_loader)
    # Effective loader options (shuffle depth + source, workers, prefetch, per-source counts,
    # RSS) as a `loader_config` ext event, plus `loader_tail` events. No-op unless
    # VJEPA_EXT_METRICS=1; only the WebDataset loader has the hook.
    _attach = getattr(unsupervised_loader, "attach_ext_metrics", None)
    if callable(_attach):
        _attach(_ext)
    try:
        _dlen = len(unsupervised_loader)
    except Exception:
        try:
            _dlen = unsupervised_loader.num_batches
        except Exception:
            _dlen = -1
    if ipe is None:
        ipe = _dlen
    logger.info(f"Using batch size of {batch_size}, fpcs of {dataset_fpcs}")
    logger.info(f"iterations per epoch/dataset length: {ipe}/{_dlen}")

    # zizi

    # -- distributed wrap + optimizer.
    # Two strategies, selected by VJEPA_DIST_STRATEGY (default "ddp" = unchanged):
    #   ddp  : build the optimizer on the RAW modules, THEN DDP-wrap (the original
    #          order; DDP keeps the same Parameter objects so this is equivalent
    #          and preserved byte-for-byte).
    #   hsdp : FSDP1 HYBRID_SHARD wrap FIRST, then build the optimizer on the
    #          wrapped modules. With use_orig_params=True the optimizer must see
    #          the FSDP-managed params, so ordering is reversed. See app/vjepa_2_1/
    #          hsdp.py for why (2B L0-headroom starvation under DDP on Aurora).

    def _make_opt(param_shapes=None):
        return init_opt(
            is_anneal=is_anneal,
            encoder=encoder,
            predictor=predictor,
            use_radamw=use_radamw,
            wd=wd,
            final_wd=final_wd,
            start_lr=start_lr,
            ref_lr=lr,
            final_lr=final_lr,
            iterations_per_epoch=ipe,
            warmup=warmup,
            num_epochs=num_epochs,
            ipe_scale=ipe_scale,
            mixed_precision=mixed_precision,
            dtype=dtype,
            device=device,
            betas=betas,
            eps=eps,
            param_shapes=param_shapes,
            mup=mup_cfg if mup_cfg.enabled else None,
        )

    def _log_optim_groups(param_shapes=None):
        # Proves on a live run which params decay (HSDP built the groups on 1-D shard views
        # before the pre-wrap-shape fix and decayed nothing). numel_global = full param size.
        _groups = optim_group_summary(optimizer, {"encoder": encoder, "predictor": predictor}, param_shapes)
        _ext.event("optim_groups", dist_strategy=dist_strategy, groups=_groups)
        if rank == 0:
            for _g in _groups:
                logger.info(
                    "[optim] group %d (%s): %d params, %d elements (%d on this rank), WD_exclude=%s",
                    _g["group"], ("encoder", "predictor")[_g["group"] % 2], _g["n_params"], _g["numel_global"],
                    _g["numel_local"], _g["WD_exclude"],
                )

    # HSDP loads model weights into the RAW (unwrapped) modules FIRST, then wraps.
    # Loading AFTER an FSDP wrap requires a FULL_STATE_DICT gather; with
    # rank0_only=False that all-gathers the full 22GB to every one of 192 ranks
    # with a redundant CPU copy per rank (torch warns of exactly this) — it wedged
    # a 16n run for 40min with 0 iters. Loading pre-wrap: every rank reads the .pt
    # from Lustre independently (as the DDP path effectively does), then FSDP
    # shards the already-loaded params. No cross-rank gather. `start_epoch` is
    # captured here for HSDP and the post-wrap load blocks below are skipped.
    start_epoch = 0
    _hsdp_loaded = False
    _ext.event("load_start", dist_strategy=dist_strategy, load_path=load_path, p_file=p_file)
    gns_acc = None  # set when the DDP GNS comm hook is registered (health.gns, DDP only)
    _sample_state_in = {}  # filled by load_checkpoint from the checkpoint's sample_state
    if dist_strategy == "hsdp":
        from app.vjepa_2_1.hsdp import build_hsdp_mesh, wrap_hsdp

        # 1) bootstrap from a pretrained checkpoint (e.g. Meta ViT-G e40)
        if p_file:
            encoder, predictor, target_encoder = load_pretrained(
                r_path=p_file,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                context_encoder_key=context_encoder_key,
                target_encoder_key=target_encoder_key,
                load_predictor=load_predictor,
                load_encoder=True,
            )
        # 2) resume model weights + epoch from an in-progress run (optimizer state
        #    is restored after the wrap from the replica-0 shards, below).
        _ckpt_meta = {"optim_generation": None}
        if load_model or os.path.exists(latest_path):
            print("Loadind checkpoint from: ", load_path)
            (encoder, predictor, target_encoder, _, _, start_epoch, _ckpt_meta) = load_checkpoint(
                r_path=load_path,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                opt=None,
                scaler=None,
                is_anneal=is_anneal and not resume_anneal,
                return_meta=True,
                sample_state_out=_sample_state_in if sample_mode else None,
                strict_keys=sample_mode,
            )
            if sample_mode:
                logger.warning(
                    "HSDP + sample schedule: Adam moments are NOT saved or restored (optimizer "
                    "reinitialised on resume/branch). Exact-resume and branch-exactness hold only "
                    "under DDP; use HSDP for throughput runs, not for the branch-exactness cells."
                )
        _hsdp_loaded = True
        _ext.event("load_model_done", start_epoch=start_epoch)

        _hsdp_mesh, _hsdp_nodes, _hsdp_lws = build_hsdp_mesh(
            world_size, device_type=device.type, logger=logger
        )
        # Pre-wrap shapes for the optimizer layout identity AND the weight-decay
        # grouping (post-wrap params are 1-D shard views under use_orig_params).
        _pre_wrap_shapes = {
            f"{_root}.{_n}": tuple(_p.shape)
            for _root, _m in (("encoder", encoder), ("predictor", predictor))
            for _n, _p in _m.named_parameters()
        }
        # target_encoder MUST use the SAME mesh + policy so EMA _foreach ops act
        # on aligned shards (verified by tests/test_hsdp_ema.py).
        encoder = wrap_hsdp(
            encoder, _hsdp_mesh, requires_grad=True, logger=logger
        )
        predictor = wrap_hsdp(
            predictor, _hsdp_mesh, requires_grad=True, logger=logger
        )
        target_encoder = wrap_hsdp(
            target_encoder, _hsdp_mesh, requires_grad=False, logger=logger
        )
        # Build optimizer AFTER wrapping (use_orig_params=True), grouped by PRE-WRAP shape.
        optimizer, scaler, scheduler, wd_scheduler = _make_opt(_pre_wrap_shapes)
        _log_optim_groups(_pre_wrap_shapes)
        # Restore AdamW moments on resume (replica-0 sidecar shards, see hsdp.py).
        # The shards are bound to the resumed model file by its optim_generation and
        # validated against this run's layout identity; any failure REFUSES on all
        # ranks (exit 78, non-retryable in the launcher) unless the bound consent
        # VJEPA_ALLOW_COLD_OPTIM=epoch:<start_epoch> (or ..._LEGACY_OPTIM) is set.
        # Starting from ANOTHER run's checkpoint with no shards next to it, while this
        # run has no latest yet, is a fresh optimizer, not a resume (hsdp.py policy).
        # VJEPA_HSDP_OPTSHARD=0 is the explicit opt-out (no save, cold resume).
        from app.vjepa_2_1.hsdp import hsdp_layout, optim_layout_identity

        _optshard_on = os.environ.get("VJEPA_HSDP_OPTSHARD", "1") != "0"
        _optim_identity = optim_layout_identity(
            optimizer,
            {"encoder": encoder, "predictor": predictor},
            layout=hsdp_layout(_hsdp_lws),
            shard=rank % _hsdp_lws,
            global_shapes=_pre_wrap_shapes,
        )
        _optim_gen = {"published": None}  # generation named by THIS run's latest model file
        if _optshard_on and start_epoch > 0:
            from app.vjepa_2_1.hsdp import (
                REFUSED_MARKER,
                OptimResumeRefused,
                is_foreign_bootstrap,
                load_optim_replica0,
            )

            _ckpt_gen = _ckpt_meta["optim_generation"]
            if load_path == latest_path:
                _optim_gen["published"] = _ckpt_gen
            # VJEPA_OPTSHARD_READ=replica0 is DISABLED in the trainer: it SEGFAULTS inside the xccl
            # replicate-group collectives on Aurora (XPU gates 9237170 and 9237761, both after the
            # chunked-staging rework). The independent read is the validated path (0.08 s, 4 MiB at 2x12).
            # The function stays in hsdp.py for gate work only; selecting it here is refused on every
            # rank identically (an env var, so no rank can diverge) before any collective runs.
            _replica0_read = os.environ.get("VJEPA_OPTSHARD_READ", "independent") == "replica0"
            if _replica0_read:
                raise RuntimeError(
                    "VJEPA_OPTSHARD_READ=replica0 is disabled: it segfaults in xccl replicate-group "
                    "collectives on Aurora (gates 9237170, 9237761). Unset it to use the validated independent read."
                )
            _ext.event("load_optim_start", generation=_ckpt_gen)
            try:
                load_optim_replica0(
                    optimizer,
                    load_path,
                    _hsdp_lws,
                    start_epoch,
                    device,
                    identity=_optim_identity,
                    generation=_ckpt_gen,
                    foreign_bootstrap=is_foreign_bootstrap(load_path, latest_path, device),
                    replicate_group=_hsdp_mesh["replicate"].get_group() if _replica0_read else None,
                    ext=_ext,
                    logger=logger,
                )
            except OptimResumeRefused as _e:
                if rank == 0:  # the launcher's non-retryable signal even if mpiexec masks rc 78
                    with open(os.path.join(folder, REFUSED_MARKER), "w") as _f:
                        _f.write(str(_e) + "\n")
                raise
            _ext.event("load_optim_done")
        elif start_epoch > 0:
            _ext.event("optim_resume", status="cold", exact=False, reasons=["optshard_disabled"], epoch=start_epoch)
            if rank == 0:
                logger.warning(
                    f"[optshard] HSDP resume at epoch {start_epoch} with a COLD optimizer "
                    f"(VJEPA_HSDP_OPTSHARD=0, load_path={load_path}). This is NOT an exact resume."
                )
    else:
        # -- init optimizer and scheduler (on raw modules, as upstream) --
        optimizer, scaler, scheduler, wd_scheduler = _make_opt()
        _log_optim_groups()
        # Allow tuning DDP gradient bucket size via env. Default 25MB; larger
        # buckets reduce collective count, helpful on Aurora xccl where backward
        # appears to be AllReduce-dominated.
        _bucket_mb = int(os.environ.get("VJEPA_DDP_BUCKET_MB", "25"))
        _enc_bytes = sum(p.numel() * p.element_size() for p in encoder.parameters() if p.requires_grad)
        _enc_mb = _enc_bytes / 2**20
        _enc_bucket_mb = clamp_encoder_bucket_mb(_bucket_mb, _enc_bytes)
        if _enc_bucket_mb != _bucket_mb:
            logger.info(f"DDP encoder bucket_cap_mb {_bucket_mb} -> {_enc_bucket_mb} (encoder grads {_enc_mb:.1f} MB)")
        encoder = DistributedDataParallel(
            encoder, static_graph=True, bucket_cap_mb=_enc_bucket_mb,
        )
        # Predictor static_graph=True has crashed on Polaris.
        # On Aurora this may behave differently — VJEPA_PRED_STATIC=1 opts in.
        _pred_static = os.environ.get("VJEPA_PRED_STATIC") == "1"
        predictor = DistributedDataParallel(
            predictor,
            static_graph=_pred_static,
            find_unused_parameters=not _pred_static,
            bucket_cap_mb=_bucket_mb,
        )
        # Optional bf16 gradient-compression comm hook (VJEPA_BF16_COMM=1). Casts
        # gradients to bf16 before the AllReduce and back to fp32 after — halves the
        # collective payload, which is the dominant cost in the AllReduce-bound
        # backward on Aurora xccl (esp. for ViT-g's ~3.3x params). Off by default so
        # baseline runs are bit-for-bit unchanged; enable only after a loss-curve
        # sanity check. Params are already bf16-autocast in compute, so the extra
        # precision loss is on the reduced gradients only.
        if health_cfg.enabled and health_cfg.gns and scaler is None:
            # GNS needs the per-rank gradient norm BEFORE the all-reduce. DDP takes ONE comm
            # hook per module, so this hook wraps the plain/bf16 all-reduce itself.
            gns_acc = hlth.GnsAccumulator()
            _gns_bf16 = os.environ.get("VJEPA_BF16_COMM") == "1"
            hlth.register_gns_hook(encoder, gns_acc, bf16=_gns_bf16)
            hlth.register_gns_hook(predictor, gns_acc, bf16=_gns_bf16)
            logger.info(f"DDP GNS comm hook registered (encoder+predictor, bf16={_gns_bf16})")
        elif os.environ.get("VJEPA_BF16_COMM") == "1":
            from torch.distributed.algorithms.ddp_comm_hooks import (
                default_hooks as _ddp_hooks,
            )
            _pg = None  # default process group
            encoder.register_comm_hook(_pg, _ddp_hooks.bf16_compress_hook)
            predictor.register_comm_hook(_pg, _ddp_hooks.bf16_compress_hook)
            logger.info("DDP bf16_compress_hook registered (encoder+predictor)")
        target_encoder = DistributedDataParallel(target_encoder)
        for p in target_encoder.parameters():
            p.requires_grad = False

    # µP multipliers as this run's config defines them (Optimizer.load_state_dict below would
    # overwrite them with the checkpoint's).
    _mup_mults = {
        g.get("name"): (g["lr_mult"], g["wd_mult"])
        for g in optimizer.param_groups
        if "lr_mult" in g
    }

    # DDP path: bootstrap from pretrained checkpoint (HSDP already loaded pre-wrap).
    if p_file and not _hsdp_loaded:
        encoder, predictor, target_encoder = load_pretrained(
            r_path=p_file,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            context_encoder_key=context_encoder_key,
            target_encoder_key=target_encoder_key,
            load_predictor=load_predictor,
            load_encoder=True,
        )

    # -- momentum schedule
    momentum_scheduler = (
        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs) + 1)
    )
    # Context-loss (lambda) warmup-hold schedule. Defaults match Meta's published
    # ~300k-iter run (ramp iters 15k->30k); for short CPT runs those bounds never
    # fire, so allow the YAML to override them (model.lambda_start_iter /
    # model.lambda_end_iter) to keep the same proportional ramp on fewer iters.
    _lambda_start = int(cfgs_model.get("lambda_start_iter", 15_000))
    _lambda_end = int(cfgs_model.get("lambda_end_iter", 30_000))
    lambda_sched = Lambda_LinearWarmupHold(
        lambda_value=lambda_value, start_iter=_lambda_start, end_iter=_lambda_end
    )
    logger.info(
        f"Lambda_LinearWarmupHold: value={lambda_value} ramp "
        f"[{_lambda_start}, {_lambda_end}] iters (progressive)"
    )

    # -- load training checkpoint (DDP path; HSDP already resumed pre-wrap above)
    if not _hsdp_loaded and (load_model or os.path.exists(latest_path)):
        print("Loadind checkpoint from: ", load_path)
        from app.vjepa_2_1.hsdp import REFUSED_MARKER, OptimResumeRefused, is_foreign_bootstrap

        try:
            (
                encoder,
                predictor,
                target_encoder,
                optimizer,
                scaler,
                start_epoch,
            ) = load_checkpoint(
                r_path=load_path,
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                opt=optimizer,
                scaler=scaler,
                is_anneal=is_anneal and not resume_anneal,
                sample_state_out=_sample_state_in if sample_mode else None,
                strict_keys=sample_mode,
                # Another run's checkpoint with no latest here yet is a fresh start, not a resume.
                require_optim=not is_foreign_bootstrap(load_path, latest_path, device),
            )
        except OptimResumeRefused as _e:
            if rank == 0:  # the launcher's non-retryable signal, as on the HSDP path
                with open(os.path.join(folder, REFUSED_MARKER), "w") as _f:
                    _f.write(str(_e) + "\n")
            raise
    if sample_mode and _sample_state_in:
        # ---- sample-mode resume checks (the peeked blob and the loaded one are the same file)
        sr.check_sample_state(_sample_state_in, cfg=sched_cfg, stream=unsupervised_sampler)
        if _sample_state_in.get("D_total") is not None:  # a trunk checkpoint (D_total None) may seed a branch
            assert sched_cfg.D_total is not None and float(_sample_state_in["D_total"]) == float(
                sched_cfg.D_total
            ), (
                f"D_total mismatch on resume: ckpt={_sample_state_in.get('D_total')} "
                f"config={sched_cfg.D_total}"
            )
        # load_state_dict overwrites param-group hyperparameters (lr_mult/wd_mult/betas...) with
        # the checkpoint's; the schedule rewrites lr/wd/beta2 every step, but the µP multipliers
        # must be the ones this run's config implies.
        if not _hsdp_loaded:
            for _g in optimizer.param_groups:
                if "lr_mult" in _g:
                    _expect = _mup_mults.get(_g.get("name"))
                    assert _expect is not None and (_g["lr_mult"], _g["wd_mult"]) == _expect, (
                        f"µP multipliers changed across resume for group {_g.get('name')}: "
                        f"ckpt={(_g['lr_mult'], _g['wd_mult'])} config={_expect}"
                    )
    if (load_model or os.path.exists(latest_path)) and not sample_mode:
        if not is_anneal or resume_anneal:
            for _ in range(start_epoch * ipe):
                scheduler.step()
                wd_scheduler.step()
                next(momentum_scheduler)
                mask_collator.step()
    _ext.event("load_done", start_epoch=start_epoch)

    def _atomic_torch_save(obj, path):
        # Write to a temp file in the SAME directory, then os.replace() (atomic
        # rename on POSIX). Guarantees `path` is never a truncated half-write when
        # walltime SIGTERM lands mid-save. Without this, the chain resumes from a
        # corrupt latest.pth.tar ("failed finding central directory") and stalls.
        # Larger cells (bigger ckpt = longer write) hit the kill window more often.
        tmp = f"{path}.tmp.{os.getpid()}"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _sample_blob(opt_saved):
        if not sample_mode:
            return None
        return sr.build_sample_state(
            samples_seen=samples_seen,
            global_step=global_step,
            itr_in_epoch=global_step % ipe,
            B=global_B,
            cfg=sched_cfg,
            stream=unsupervised_sampler,
            # Loader fetches the TRAINER has consumed (the workers run ahead by the prefetch
            # depth, so the counter inside the collator is not the right number).
            collator_calls=samples_seen // fetch_B,
            rng=sr.capture_rng(device.type),
            opt_saved=opt_saved,
            true_accum=true_accum,
        )

    _ctl = {}

    def _all_ok(ok):
        """Unconditional all-rank AND of a success flag; every rank must call it (new_group is collective).

        Runs on a CPU gloo group, not the device backend: after rank 0 alone spends seconds writing a
        checkpoint, a tiny XCCL all_reduce returned partial sums (5 or 1 of 8) while the save had succeeded.
        """
        if world_size == 1:
            return bool(ok)
        if "pg" not in _ctl:
            _ctl["pg"] = torch.distributed.new_group(backend="gloo")
        t = torch.tensor([1 if ok else 0], dtype=torch.int64)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM, group=_ctl["pg"])
        n_ok = float(t.item())
        if n_ok != float(world_size):
            print(
                f"[_all_ok] MISMATCH rank={rank} local_ok={bool(ok)} sum={n_ok} world={world_size} "
                f"host={socket.gethostname()}",
                flush=True,
            )
        return n_ok == float(world_size)

    def save_checkpoint(epoch, path, no_overwrite=False):
        if dist_strategy == "hsdp":
            # FULL_STATE_DICT is a COLLECTIVE: every rank must enter the context
            # and call .state_dict() (rank0 receives the full dict, others empty).
            # Only rank0 writes. Model + EMA target round-trip fully and remain
            # DDP-compatible / topology-independent. Optimizer (Adam m/v) is not in
            # this file (the shared optimizer spans two FSDP roots); it is saved as
            # replica-0 sidecar shards bound to this file by "optim_generation".
            from app.vjepa_2_1.hsdp import full_state_dict_context

            with full_state_dict_context(encoder):
                enc_sd = encoder.state_dict()
            with full_state_dict_context(predictor):
                pred_sd = predictor.state_dict()
            with full_state_dict_context(target_encoder):
                tgt_sd = target_encoder.state_dict()
            # Optimizer moments: replica-0 sidecars next to latest.pth.tar only
            # (archives eNN.pth.tar are for probing; they record optim_generation=None;
            # what resuming from one does is the hsdp.py policy).
            # Collectives below run on every rank (path/env are rank-invariant).
            def _publish(gen):
                if rank != 0:
                    return
                save_dict = (
                    {
                        "encoder": enc_sd,
                        "predictor": pred_sd,
                        "opt": None,  # moments live in <path>.optshard-<optim_generation>_<i>.pt (replica 0)
                        "optim_generation": gen,
                        "scaler": None if scaler is None else scaler.state_dict(),
                        "target_encoder": tgt_sd,
                        "epoch": epoch,
                        "loss": loss_meter.avg,
                        "batch_size": batch_size,
                        "world_size": world_size,
                        "lr": lr,
                        "dist_strategy": "hsdp",
                    }
                )
                if sample_mode:
                    save_dict["sample_state"] = _sample_blob(opt_saved=gen is not None)
                _atomic_torch_save(save_dict, path)

            if no_overwrite and os.path.exists(path):  # same path on every rank
                logger.info(f"stable checkpoint {path} already exists; keeping it")
                return True

            if path == latest_path and _optshard_on:
                from app.vjepa_2_1.hsdp import hsdp_save_sequence, prune_optim_generations, save_optim_replica0

                # If any rank fails its shard, latest is NOT republished (it keeps naming
                # the previous complete generation); see hsdp_save_sequence.
                _optim_gen["published"], published = hsdp_save_sequence(
                    epoch=epoch,
                    device=device,
                    local_world_size=_hsdp_lws,
                    prev_generation=_optim_gen["published"],
                    save_shards=lambda g: save_optim_replica0(
                        optimizer, latest_path, _hsdp_lws, epoch, identity=_optim_identity, generation=g,
                        logger=logger,
                    ),
                    publish_model=_publish,
                    prune=lambda keep: prune_optim_generations(latest_path, rank, keep),
                    ext=_ext,
                    logger=logger,
                )
                return published
            else:
                try:
                    _publish(None)  # archives / optshard off: names no generation
                except Exception as e:
                    logger.info(f"Encountered exception when saving checkpoint: {e}")
                    return False
            return True

        if rank != 0:
            return True
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "epoch": epoch,
            "loss": loss_meter.avg,
            "batch_size": batch_size,
            "world_size": world_size,
            "lr": lr,
        }
        if sample_mode:
            save_dict["sample_state"] = _sample_blob(opt_saved=True)
        if no_overwrite and os.path.exists(path):
            logger.info(f"stable checkpoint {path} already exists; keeping it")
            return True
        try:
            _atomic_torch_save(save_dict, path)
        except Exception as e:
            logger.info(f"Encountered exception when saving checkpoint: {e}")
            return False
        return True

    logger.info("Initializing loader...")
    if sample_mode:
        # The stream (a batch_sampler) was seeked to samples_seen at construction; the mask
        # generators seed their block size from a shared call counter, so put it where an
        # uninterrupted run would be. This must precede iter(loader) (workers start there).
        sr.collator_calls_set(mask_collator, n_fetches)
        if sample_blob is not None:
            if rank == 0 and sample_blob.get("rng") is not None:
                sr.restore_rng(sample_blob["rng"], device.type)
            else:
                sr.reseed_rank(seed, rank, samples_seen)
    else:
        unsupervised_sampler.set_epoch(start_epoch)
    loader = iter(unsupervised_loader)

    if skip_batches > 0:
        logger.info(f"Skip {skip_batches} batches")

        for itr in range(skip_batches):
            if itr % 10 == 0:
                logger.info(f"Skip {itr}/{skip_batches} batches")
            try:
                _ = next(loader)
            except Exception:
                loader = iter(unsupervised_loader)
                _ = next(loader)

    if sync_gc:
        gc.disable()
        gc.collect()

    # -- validate grad accumulation config (fail loud, never silently wrong)
    if grad_accum > 1:
        if batch_size % grad_accum != 0:
            raise ValueError(
                f"VJEPA_GRAD_ACCUM={grad_accum} must divide per-rank batch_size="
                f"{batch_size}"
            )
        if loss_reg_std_mult is not None:
            raise ValueError(
                "VJEPA_GRAD_ACCUM>1 is not supported together with loss "
                "regulation (loss_reg_std_mult); the per-step skip logic is not "
                "threaded through microbatches. Disable one."
            )
        logger.info(
            f"Gradient accumulation ON: grad_accum={grad_accum}, "
            f"per-rank batch={batch_size} -> micro-batch={batch_size // grad_accum}"
        )

    # -- validate TRUE accumulation config (fail loud) --
    if true_accum > 1:
        if grad_accum > 1:
            raise ValueError(
                "VJEPA_TRUE_ACCUM>1 and VJEPA_GRAD_ACCUM>1 are mutually exclusive "
                "(one accumulates across loader batches, the other slices one batch). "
                "Set exactly one."
            )
        if loss_reg_std_mult is not None:
            raise ValueError(
                "VJEPA_TRUE_ACCUM>1 is not supported together with loss regulation "
                "(loss_reg_std_mult); the per-step skip logic is not threaded through "
                "accumulation. Disable one."
            )
        logger.info(
            f"TRUE gradient accumulation ON: true_accum={true_accum}, "
            f"per-rank batch={batch_size} -> effective per-rank batch="
            f"{batch_size * true_accum}; ONE inter-node collective per {true_accum} "
            f"backwards (no_sync on non-final). LR unchanged."
        )


    # Drift-investigation gap probe (plan: docs/THROUGHPUT_RECIPE_AURORA.md
    # "backward drift episode"). The stall found in job 8744159 lives entirely
    # in the wall time between one iteration's `iter_elapsed_time_ms` stamp and
    # the NEXT iteration's `itr_start_time` -- log_stats()'s CSVLogger.log() and
    # _watchdog_disarm() run in that gap and nothing times it. `_prev_iter_end`
    # carries the previous iteration's end-of-timed-work timestamp forward so
    # the gap can be measured and logged on the FOLLOWING row (it cannot be
    # known until that row's itr_start_time exists). None on the very first
    # iteration of the run, where there is no prior row to attribute a gap to.
    _prev_iter_end = None
    # log-io-ms companion: csv_logger.log() cannot time its own call (the value
    # would have to be an argument to itself), so it is measured during
    # iteration N and reported on row N+1's gap_ms -- both describe the same
    # untimed window, and log-io-ms isolates how much of it is the Lustre write.
    _prev_log_io_ms = 0.0
    # loginfo-ms: the periodic logger.info() call (every log_freq=10 iters)
    # writes to this rank's own stdout file, ALSO on Lustre
    # (scripts/scaling_ladder.sh's `-o "$dir/rank.%r.out"`). Job 8744917 (the
    # CSVLogger fix's own validation run) found gap-ms still elevated on 4 of
    # 8 flagged 128n transitions even with log-io-ms near zero -- and every one
    # of those 4 had its gap attributed to the iteration immediately AFTER a
    # log_freq boundary, i.e. exactly when this call fires. Measuring it
    # directly separates "the CSV write is fine but stdout isn't" from an
    # unexplained residual in the gap.
    _prev_loginfo_ms = 0.0

    # -- Per-rank HANG WATCHDOG (diagnostic; env-gated, default OFF so the proven
    # recipe is untouched unless VJEPA_ITER_WATCHDOG_S is set). Ported/upgraded from
    # a step watchdog: each rank
    # arms a faulthandler timer at the top of every iter; if the iter exceeds the
    # timeout the offending rank DUMPS ITS OWN PYTHON STACK to stderr (showing the
    # exact line/collective it is blocked on) — the attribution we lacked when we
    # blindly pkill'd. Rank+host prefix lets us cross-map to a bad node. Motivation:
    # our 16n Mode-B hangs were killed blind with ZERO forensics; other large trainers instrument the stuck rank rather than guessing. This is the missing
    # evidence-collection, NOT a fix.
    import faulthandler as _fh
    import signal as _sig
    _iter_watchdog_s = float(os.environ.get("VJEPA_ITER_WATCHDOG_S", "0"))
    _watchdog_on = _iter_watchdog_s > 0
    _dump_fh = None  # per-rank stack dump file; set below when watchdog is on
    if _watchdog_on:
        # Register SIGUSR1 -> dump ALL-THREAD stacks of THIS rank AND CONTINUE (does not
        # abort — verified). The shell watchdog (capacity.sh capture_hang_forensics) sends
        # SIGUSR1 to every rank on a true hang, so each of the 192 ranks prints exactly where
        # it is blocked (which collective/line) to stderr -> job log, then the shell pkill -9
        # does the actual kill. (SIGABRT cannot be faulthandler-registered on this build:
        # "signal 6 cannot be registered" — verified; SIGUSR1 is the correct trigger.)
        # Per-rank dump FILE. faulthandler writes raw stacks with NO rank/host prefix, so
        # when all 192 ranks dump into the shared job stdout they are un-attributable — we
        # cannot tell WHICH node the stalled ranks are on (the exact question ALCF needs to
        # answer whether the deadlock is a same-PG order divergence or a cross-PG straggler
        # cascade). Give each rank its own file so `grep -l _pre_forward_unshard` maps the
        # stalled ranks to hosts. Kept in hang_diag/ alongside the nodefile the shell captures.
        _hang_dir = os.path.join(folder, "hang_diag") if folder else None
        if _hang_dir:
            try:
                os.makedirs(_hang_dir, exist_ok=True)
                _dump_path = os.path.join(
                    _hang_dir, f"stack_rank{rank:04d}_{socket.gethostname()}.txt"
                )
                _dump_fh = open(_dump_path, "a", buffering=1)  # line-buffered, append
            except Exception as _e:
                logger.warning(f"[hang-watchdog] per-rank dump file open failed: {_e}")
        try:
            _fh.enable(all_threads=True)
            # SIGUSR1 dump goes to the per-rank file if we have one, else stderr.
            _fh.register(_sig.SIGUSR1, file=_dump_fh, all_threads=True, chain=False)
        except Exception as _e:  # never let diag setup break training
            logger.warning(f"[hang-watchdog] faulthandler.register(SIGUSR1) failed: {_e}")
        # dump_traceback_later prints ALL threads' stacks after the timeout unless
        # cancelled first; repeat=False so a single dump per arm. We re-arm each iter.
        logger.info(
            f"[hang-watchdog] per-rank iter watchdog ON: {_iter_watchdog_s}s "
            f"(rank={rank} host={socket.gethostname()}); dumps stack if an iter stalls, "
            f"and on SIGUSR1 from the shell watchdog."
            + (f" per-rank dumps -> {_hang_dir}/stack_rank*.txt" if _dump_fh else "")
        )

    # -- SCALE PROBE (diagnostic; env-gated, default OFF, same contract as the
    # watchdog above: the proven recipe must be byte-identical unless asked).
    # Why it exists: target_encoder is HSDP-wrapped, so the first collective of an
    # iteration is an FSDP all-gather INSIDE forward. Any rank skew accumulated
    # during dataload is therefore paid inside fwd-target-ms, and a single slow
    # loader rank manufactures an apparent forward blowup on all 768 ranks. With
    # the probe on, an explicit pre-step barrier moves that wait into its own
    # column: per rank, barrier-ms is how much EARLIER it arrived than the last
    # rank, so min-over-ranks ~ 0 and MAX-over-ranks is the skew. After it the
    # step begins synchronized and the phase columns measure compute.
    _scale_probe = os.environ.get("VJEPA_SCALE_PROBE") == "1"
    if _scale_probe:
        logger.info(
            "[scale-probe] VJEPA_SCALE_PROBE=1: explicit pre-step barrier ON. "
            "Adds a real collective per iteration -- diagnostic only, do NOT "
            "leave it on for production throughput runs."
        )

    def _watchdog_arm():
        if _watchdog_on:
            if _dump_fh is not None:
                _fh.dump_traceback_later(
                    _iter_watchdog_s, repeat=False, exit=False, file=_dump_fh
                )
            else:
                # file omitted -> faulthandler defaults to sys.stderr (-> job stdout)
                _fh.dump_traceback_later(_iter_watchdog_s, repeat=False, exit=False)

    def _watchdog_disarm():
        if _watchdog_on:
            _fh.cancel_dump_traceback_later()

    # -- v3 health diagnostics: fixed held-out batch (separate mask collator so the training
    # collator's call counter / RNG are untouched) and cross-step holders.
    heldout_sample, heldout_n = None, 0
    _fwd_hold = {}
    _gns_hold = {}
    _NAN = float("nan")
    if health_cfg.enabled:
        _held_collator = MaskCollator(
            cfgs_mask=cfgs_mask,
            dataset_fpcs=[dataset_fpcs[0]],
            crop_size=crop_size,
            patch_size=patch_size,
            tubelet_size=tubelet_size,
        )
        heldout_sample, heldout_n = hlth.build_heldout(
            health_cfg,
            rank=rank,
            world_size=world_size,
            fps=fps,
            fpc=dataset_fpcs[0],
            crop_size=crop_size,
            mask_collator=_held_collator,
        )
        # Symmetric availability: if ANY rank failed, nobody runs the held-out forward
        # (its collectives would otherwise mismatch).
        if not _all_ok(heldout_sample is not None):
            heldout_sample, heldout_n = None, 0
        logger.info(
            f"health: every {health_cfg.every_steps} steps, held-out clips={heldout_n}, "
            f"gns={'on' if gns_acc is not None else 'off'}"
        )

    # Consecutive non-finite-guard skips. The guard below is a SURVIVABILITY measure for
    # rare transients (~1/400 steps, a different rank each time). A rank that is NaN on
    # EVERY step (bad tile: job 9104522 rank 895 / x4208c4s7b0n0, NaN from itr 0) makes
    # the symmetric guard skip every optimizer step on every rank -- the run "trains"
    # for hours with loss flat and nothing learned, while EMA/schedule keep advancing.
    # The counter lives in StepGuard (src/utils/step_guard.py). It is updated from the
    # GLOBAL flags of one world all_reduce, so it is identical on every rank, and every
    # rank raises on the same step with no collective mismatch.
    _nonfinite_max_streak = int(os.environ.get("VJEPA_NONFINITE_MAX_STREAK", "20"))
    # VJEPA_PHASE_TIMING=0 disables the per-step device events (default ON, unchanged).
    _phase_timing = sm.phase_timing_enabled()
    _first_step_done = False
    # Spike breaker: abort after > MAX_REPEAT_COUNTS CONSECUTIVE spike rejections. A spike
    # streak resets on an accepted step, and non-finite skips don't count; this matches
    # the A trainer. Pre-WP2 it was a lifetime counter that never reset and also counted
    # non-finite skips, so effectively a cap of 10 skips per run. Latent: no P config
    # enables loss_reg today. A spike is the OR of per-rank k-sigma tests, each rank
    # against its own trailing history. That is a protocol choice whose false-positive
    # rate grows with world size (see StepEnd).
    _step_guard = StepGuard(
        nonfinite_max_streak=_nonfinite_max_streak, spike_max_streak=MAX_REPEAT_COUNTS, device=device
    )
    # End-of-step sequence (guard -> apply -> zero_grad; EMA + spike history). P keeps
    # its schedule semantics: EMA on EVERY step (ema_on_reject=True), and the spike
    # gate is epoch > loss_reg_min_epoch.
    _step_end = StepEnd(
        _step_guard,
        ema_on_reject=True,
        loss_reg_std_mult=loss_reg_std_mult,
        num_tracking_steps=loss_reg_num_tracking_steps,
        min_epoch=loss_reg_min_epoch,
        epoch_inclusive=False,
    )

    # -- TRAINING LOOP
    if sample_mode:
        # The run is bounded by samples (end_samples), not by num_epochs; an "epoch" is ipe steps.
        start_epoch = global_step // ipe
    for epoch in (itertools.count(start_epoch) if sample_mode else range(start_epoch, num_epochs)):
        _itr0, resume_itr = resume_itr, 0  # first epoch after a mid-epoch resume starts at itr0
        logger.info("Epoch %d" % (epoch + 1))

        loss_meter = AverageMeter()
        mask_meters = {fpc: AverageMeter() for fpc in dataset_fpcs}
        iter_time_meter = AverageMeter()
        gpu_time_meter = AverageMeter()
        data_elapsed_time_meter = AverageMeter()

        def fetch_sample():
            # One loader batch with the upstream StopIteration-refresh + retry logic.
            # Factored out of the loop so TRUE accumulation can pull N batches per step.
            nonlocal loader
            iter_retries = 0
            while True:
                try:
                    return next(loader)
                except StopIteration:
                    if sample_mode:
                        raise RuntimeError(
                            "global-stream loader exhausted: the batch_sampler must be unbounded"
                        )
                    logger.info("Exhausted data loaders. Refreshing...")
                    if "airstore" in dataset_type.lower():
                        unsupervised_sampler.increase_epoch()
                    else:
                        unsupervised_sampler.set_epoch(epoch)
                    loader = iter(unsupervised_loader)
                except Exception as e:
                    NUM_RETRIES = 5
                    if iter_retries < NUM_RETRIES:
                        logger.warning(
                            f"Encountered exception when loading data (num retries {iter_retries}):\n{e}"
                        )
                        iter_retries += 1
                        time.sleep(5)
                    else:
                        _ext.abort("data_retries", epoch=epoch + 1, retries=iter_retries)
                        raise RuntimeError(
                            f"Exceeded max retries ({NUM_RETRIES}) when loading data."
                        ) from e

        for itr in range(_itr0, ipe):
            itr_start_time = time.time()
            # gap-ms: wall time since the PREVIOUS iteration's timed work ended
            # (its iter_elapsed_time_ms stamp) -- i.e. everything log_stats() and
            # _watchdog_disarm() did in between. None -> 0.0 attributes no gap to
            # the first iteration of a run/resume, which has no prior row.
            gap_ms = (
                (itr_start_time - _prev_iter_end) * 1000.0
                if _prev_iter_end is not None
                else 0.0
            )
            # log-io-ms for THIS row reports the PREVIOUS iteration's
            # csv_logger.log() duration -- same deferred-by-one-row reasoning
            # as gap_ms: the call that would time row N cannot also be inside
            # row N (it is what writes that row).
            log_io_ms = _prev_log_io_ms
            # loginfo-ms: same deferred-by-one-row reasoning, for the periodic
            # logger.info() call (see _prev_loginfo_ms above).
            loginfo_ms = _prev_loginfo_ms
            _watchdog_arm()  # per-rank hang stack-dump (no-op unless VJEPA_ITER_WATCHDOG_S set)

            # -- v3: the whole optimisation state is a pure function of samples_seen.
            if sample_mode:
                st = sched_state(samples_seen, sched_cfg)
                lambda_iter = sr.lambda_ctx_iter(samples_seen, sched_cfg)
            else:
                st = None
                lambda_iter = epoch * ipe + itr

            sample = fetch_sample()

            for _fpc_sample in sample:
                bs, fpc = _fpc_sample[0][-1][0].size()
                mask_meters[fpc].update(bs / batch_size)

            def load_clips(_sample=None):
                _sample = sample if _sample is None else _sample
                all_clips, all_masks_enc, all_masks_pred = [], [], []
                for fpc_sample in _sample:
                    udata, masks_enc, masks_pred = fpc_sample
                    all_clips += [udata[0][0].to(device, non_blocking=True)]
                    all_masks_enc += [
                        [m.to(device, non_blocking=True) for m in masks_enc]
                    ]
                    all_masks_pred += [
                        [m.to(device, non_blocking=True) for m in masks_pred]
                    ]
                return all_clips, all_masks_enc, all_masks_pred

            clips, masks_enc, masks_pred = load_clips()
            data_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0

            # Pre-step barrier (no-op unless VJEPA_SCALE_PROBE=1). Placed OUTSIDE
            # train_step so the true_accum path -- which fetches its extra batches
            # mid-step -- is unaffected. Synchronize the device first: without it
            # this would time the drain of our own async H2D copies rather than the
            # wait for other ranks. Safe on XPU mid-training (train.py already
            # barriers during startup); the known XPU barrier hazard is early
            # bootstrap before device pinning.
            barrier_ms = 0.0
            if _scale_probe and world_size > 1:
                if device.type == "xpu":
                    torch.xpu.synchronize()
                elif device.type == "cuda":
                    torch.cuda.synchronize()
                _b0 = time.time()
                torch.distributed.barrier()
                barrier_ms = (time.time() - _b0) * 1000.0

            if sync_gc and (itr + 1) % GARBAGE_COLLECT_ITR_FREQ == 0:
                logger.info("Running garbage collection...")
                gc.collect()

            phase_timer = PhaseTimer(enabled=_phase_timing)
            # Host-side per-step facts for the ext record; train_step only WRITES here.
            _step_info = {}
            # WP1 finer marks are recorded only on ext-resolved steps, so default runs
            # enqueue exactly the legacy device events.
            _want_ext_phases = _ext.want_phases()
            _fine_mark = phase_timer.mark if _want_ext_phases else sm.no_mark

            # Health-step flags are pure functions of global_step (identical on every rank).
            _health_now = sample_mode and hlth.is_health_step(global_step + 1, health_cfg)
            _gns_now = bool(_health_now and gns_acc is not None)
            if _gns_now:
                gns_acc.arm(device)

            def train_step():
                if sample_mode:
                    sr.apply_schedule_state(optimizer, st)
                    _new_lr, _new_wd = st["eta"], st["lam"]
                else:
                    _new_lr = scheduler.step()
                    _new_wd = wd_scheduler.step()
                phase_timer.mark("start")

                def forward_target(c, embed_dim=embed_dim_encoder):
                    with torch.no_grad():
                        _tgt_net = teacher if distill else target_encoder
                        h = _tgt_net(c, gram_mode=False, training_mode=True)
                        new_h = []
                        for hi in h:
                            if levels_predictor > 1:
                                hi_0 = F.layer_norm(hi[:, :, :embed_dim], (embed_dim,))
                                hi_1 = F.layer_norm(
                                    hi[:, :, embed_dim : embed_dim * 2],
                                    (embed_dim,),
                                )
                                hi_2 = F.layer_norm(
                                    hi[:, :, embed_dim * 2 : embed_dim * 3],
                                    (embed_dim,),
                                )
                                hi_3 = F.layer_norm(hi[:, :, -embed_dim:], (embed_dim,))
                                hi_norm = torch.cat([hi_0, hi_1, hi_2, hi_3], dim=2)
                                new_h.append(hi_norm)
                            else:
                                new_h.append(F.layer_norm(hi, (hi.size(-1),)))
                        return new_h

                def forward_context(clips, masks_enc, masks_pred, embed_dim=embed_dim_encoder,
                                     mark_fwd=False, return_enc=False):
                    modality = "video"
                    if img_temporal_dim_size is not None:
                        if clips[0].shape[2] == img_temporal_dim_size:
                            modality = "image"
                    z = encoder(clips, masks_enc, gram_mode=False, training_mode=True)
                    # §7 of the drift investigation caught a 140s fwd-context stall
                    # on 2n with flat device memory -- a single black-box column
                    # cannot say whether that time is in the context ENCODER or the
                    # PREDICTOR. This mark splits them; mark_fwd follows the same
                    # micro-batch-0-only convention as fwd_target_done/fwd_context_done.
                    if mark_fwd:
                        phase_timer.mark("fwd_context_encoder_done")
                    z_pred, z_context = predictor(
                        z, masks_enc, masks_pred, mod=modality
                    )
                    if normalize_predictor:
                        z_pred = normalize_nested(z_pred, embed_dim)

                        if predict_all:
                            z_context = normalize_nested(z_context, embed_dim)
                    if return_enc:
                        return z_pred, z_context, z
                    return z_pred, z_context

                def loss_fn(z, h, masks_to_apply, cls_loss, d_weights):
                    if cls_loss:
                        h_cls = [hi[:, 0].unsqueeze(1) for hi in h]
                        h = [
                            apply_masks(hi[:, 1:], mi, concat=False)
                            for hi, mi in zip(h, masks_to_apply)
                        ]
                        loss, n = 0, 0
                        for zi, hi, hi_cls in zip(z, h, h_cls):
                            for zij, hij in zip(zi, hi):
                                h_term = torch.cat([hi_cls, hij], dim=1)
                                loss += (
                                    torch.mean(torch.abs(zij - h_term) ** loss_exp)
                                    / loss_exp
                                )
                                n += 1

                        loss /= n
                        return loss
                    else:
                        h = [
                            apply_masks(hi, mi, concat=False)
                            for hi, mi in zip(h, masks_to_apply)
                        ]

                        if d_weights is not None:
                            loss, n = 0, 0
                            for zi, hi, d_i in zip(z, h, d_weights):
                                for zij, hij, d_ij in zip(zi, hi, d_i):
                                    # clamp_min(1.0): d_ij is a grid distance; the smallest
                                    # NONZERO value is 1.0 (adjacent cell, offset_context_loss
                                    # False). d_ij CAN be 0 when an enc token shares a grid
                                    # (d,h,w) with a pred token (masks not disjoint) -> 1/0 = inf
                                    # -> NaN. Flooring at 1.0 treats a coincident token like a
                                    # nearest-neighbor (weight 1.0) and is a NO-OP for all
                                    # legitimate d_ij >= 1.0. Secondary backstop to the loader's
                                    # non-finite gate. NOTE: assumes offset_context_loss=False
                                    # (our config); if that's enabled, revisit the floor value.
                                    loss_n = torch.abs(zij - hij) ** loss_exp * (
                                        1 / d_ij.unsqueeze(2).clamp_min(1.0)
                                    )
                                    loss += torch.mean(loss_n) / loss_exp
                                    n += 1
                            loss /= n
                            return loss
                        else:
                            loss, n = 0, 0
                            for zi, hi in zip(z, h):
                                for zij, hij in zip(zi, hi):
                                    loss += (
                                        torch.mean(torch.abs(zij - hij) ** loss_exp)
                                        / loss_exp
                                    )
                                    n += 1
                            loss /= n
                            return loss

                # Step 1. Forward for one (micro)batch — device-agnostic autocast
                # so XPU/CUDA both take the bf16 path. torch.cuda.amp.autocast
                # silently disables autocast when CUDA is absent (measured on
                # Aurora), falling back to fp32 and tanking throughput.
                # `mark_fwd`: only the FIRST micro-batch is timed (callers pass
                # j == 0), matching the pre-existing convention that fwd-* columns
                # describe micro-batch 0 while backward-ms covers the whole step.
                def _forward_losses(clips_mb, menc_mb, mpred_mb, mark_fwd=True):
                    with torch.amp.autocast(device_type=device.type, dtype=dtype,
                                            enabled=mixed_precision):
                        h = forward_target(clips_mb)
                        # Split the forward here rather than after it. Every caller
                        # used to fire fwd_target_done and fwd_context_done on
                        # adjacent lines AFTER this function returned, so
                        # fwd-context-ms was always ~0 and fwd-target-ms silently
                        # held the ENTIRE forward. That made "the forward blew up at
                        # 64n" un-attributable between the target encoder and the
                        # context encoder + predictor. NOTE FOR HISTORICAL CSVs:
                        # old fwd-target-ms == new (fwd-target-ms + fwd-context-ms).
                        if mark_fwd:
                            phase_timer.mark("fwd_target_done")
                        if sadl_reg_enabled and sadl_reg_coeff > 0.0:
                            z_pred, z_context, z_enc = forward_context(
                                clips_mb, menc_mb, mpred_mb, mark_fwd=mark_fwd, return_enc=True
                            )
                        else:
                            z_pred, z_context = forward_context(
                                clips_mb, menc_mb, mpred_mb, mark_fwd=mark_fwd
                            )
                            z_enc = None
                        if mark_fwd:
                            _fine_mark("fwd_predictor_done")
                        loss_pred = loss_fn(
                            z_pred, h, mpred_mb, cls_loss=has_cls_first, d_weights=None
                        )
                        loss = loss_pred
                        loss_context = torch.zeros((), device=loss_pred.device)
                        lambda_value_step = 0.0
                        if predict_all:
                            distance_weights = compute_mask_distance(
                                mpred_mb, menc_mb, grid_size, offset_context_loss
                            )
                            d_weights = (
                                distance_weights if weight_distance_loss else None
                            )
                            loss_context = loss_fn(
                                z_context, h, menc_mb, cls_loss=False,
                                d_weights=d_weights,
                            )
                            if lambda_progressive:
                                lambda_value_step = lambda_sched.value(lambda_iter)
                            else:
                                lambda_value_step = lambda_value
                            loss = loss + loss_context * lambda_value_step
                        if z_enc is not None:
                            # Optional SIGReg stabilization on final-layer visible encoder tokens Z_last
                            _z_toks = [
                                zij[:, :, -embed_dim_encoder:]
                                for zi in z_enc
                                for zij in zi
                            ]
                            _z_cat = torch.cat([t.reshape(-1, embed_dim_encoder) for t in _z_toks], dim=0)
                            loss = loss + sadl_reg_coeff * hlth.sigreg_loss(
                                _z_cat, n_slices=sadl_reg_n_slices
                            )
                    if mark_fwd:
                        phase_timer.mark("fwd_context_done")
                    return loss, loss_pred, loss_context, lambda_value_step

                _fwd_hold["losses"] = _forward_losses
                _fwd_hold["target"] = forward_target

                # Step 2. Backward & step.
                #
                # Every rank runs the IDENTICAL forward/backward/collective sequence,
                # spiking or not (a spike only sets a flag). Exactly one world
                # all_reduce(MAX) of [bad_loss, bad_grad, spike] (StepGuard.decide)
                # then decides step/skip/abort for ALL ranks together.
                spike = False
                if true_accum > 1:
                    # -- TRUE accumulation path (VJEPA_TRUE_ACCUM>1) --
                    # Process `true_accum` SEPARATE loader batches; defer the inter-node
                    # collective (no_sync on encoder+predictor) to the LAST one, so there
                    # is ONE ReduceScatter/AllReduce per optimizer step instead of
                    # true_accum. This is the real fabric lever (fewer collectives =
                    # fewer §4g host-side stall opportunities). Each sub-batch's loss is
                    # /true_accum so the summed gradient is the mean over the enlarged
                    # effective batch. Batch 0 is the already-loaded `clips`; batches
                    # 1..N-1 are fetched here. no_sync ON is affordable (2B bf16 grad
                    # ~4GB << ~15GB free L0).
                    # accumulate_backward puts the FORWARD and the backward of each
                    # non-final batch inside no_sync. Under DDP, a no_sync around the
                    # backward alone still all-reduced every batch (tests/
                    # test_accumulation_sync.py).
                    def _true_accum_mb(j):
                        if j == 0:
                            c_j = (clips, masks_enc, masks_pred)
                        else:
                            _tf0 = time.time()
                            c_j = load_clips(fetch_sample())
                            _tf_ms = (time.time() - _tf0) * 1000.0
                            _step_info["accum_fetch_ms"] = _step_info.get("accum_fetch_ms", 0.0) + _tf_ms
                        _cv, _ci = sm.count_clips(c_j[0], img_temporal_dim_size)
                        _step_info["clips_local"] = _step_info.get("clips_local", 0) + _cv
                        _step_info["images"] = _step_info.get("images", 0) + _ci
                        _fine_mark(f"mb{j}_start")
                        return c_j

                    def _accum_fwd(mb, j):
                        out = _forward_losses(*mb, mark_fwd=(j == 0))
                        _fine_mark(f"mb{j}_fwd_done")
                        return out

                    _outs = accumulate_backward(
                        true_accum,
                        _true_accum_mb,
                        _accum_fwd,
                        (encoder, predictor),
                        scaler=scaler,
                        on_backward_done=lambda j: _fine_mark(f"mb{j}_bwd_done"),
                    )
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    phase_timer.mark("backward_done")
                    loss = sum(float(o[0]) for o in _outs) / true_accum
                    loss_pred = sum(float(o[1]) for o in _outs) / true_accum
                    loss_context = sum(float(o[2]) for o in _outs) / true_accum
                    lambda_value_step = _outs[-1][3]
                elif grad_accum <= 1:
                    # -- single-batch path (default; behavior unchanged) --
                    _fine_mark("mb0_start")
                    loss, loss_pred, loss_context, lambda_value_step = _forward_losses(
                        clips, masks_enc, masks_pred
                    )
                    if loss_reg_std_mult is not None and _step_end.is_spike(loss, epoch):
                        # Rank-LOCAL evidence only. The skip is decided globally below.
                        spike = True
                        meanval, stdval, _ = _step_end.last_bound
                        logger.info(
                            f"Loss {loss} is above bound {meanval} + {loss_reg_std_mult} * {stdval}. Skipping step (all ranks)."
                        )
                    # Same (scaled) backward on spike and non-spike ranks. Before WP2 a
                    # spiking rank ran an UNSCALED loss.backward() while its peers ran
                    # scaled ones (FP16), mixing scales inside one gradient reduction.
                    # Branch on the scaler's presence, not on mixed_precision:
                    # scaler is None for bf16 (no loss scaling) and non-None
                    # only for fp16. Using `mixed_precision` would call
                    # scaler.scale() on None under bf16.
                    _fine_mark("mb0_fwd_done")
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                    _fine_mark("mb0_bwd_done")
                    phase_timer.mark("backward_done")
                    loss = float(loss)
                    loss_pred = float(loss_pred)
                    loss_context = float(loss_context)
                else:
                    # -- gradient-accumulation path (VJEPA_GRAD_ACCUM>1) --
                    # Slice each fpc slot's batch dim into grad_accum microbatches;
                    # defer DDP gradient sync (no_sync) until the final microbatch
                    # so the optimizer sees the full-batch gradient in ONE allreduce.
                    # Loss is divided by grad_accum so the summed gradient equals the
                    # full-batch mean gradient (bit-equivalent to bs=batch_size up to
                    # microbatch-boundary numerics). Timing note: fwd-* marks reflect
                    # microbatch 0; backward-ms covers all microbatches' fwd+bwd.
                    # FP16: each microbatch backward is scaled, then ONE unscale_ (before
                    # WP2 this path ran a bare l.backward() and never unscaled).
                    mb = batch_size // grad_accum

                    def _grad_accum_mb(j):
                        sl = slice(j * mb, (j + 1) * mb)
                        clips_mb = [c[sl] for c in clips]
                        menc_mb = [[m[sl] for m in mm] for mm in masks_enc]
                        mpred_mb = [[m[sl] for m in mm] for mm in masks_pred]
                        _fine_mark(f"mb{j}_start")
                        return clips_mb, menc_mb, mpred_mb

                    def _gaccum_fwd(mb_, j):
                        out = _forward_losses(*mb_, mark_fwd=(j == 0))
                        _fine_mark(f"mb{j}_fwd_done")
                        return out

                    _outs = accumulate_backward(
                        grad_accum,
                        _grad_accum_mb,
                        _gaccum_fwd,
                        (encoder, predictor),
                        scaler=scaler,
                        on_backward_done=lambda j: _fine_mark(f"mb{j}_bwd_done"),
                    )
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    phase_timer.mark("backward_done")
                    loss = sum(float(o[0]) for o in _outs) / grad_accum
                    loss_pred = sum(float(o[1]) for o in _outs) / grad_accum
                    loss_context = sum(float(o[2]) for o in _outs) / grad_accum
                    lambda_value_step = _outs[-1][3]

                # -- Rank-symmetric step guard (WP2; SURVIVABILITY, not a root-cause fix).
                # A rare bf16 transient can make ONE rank's loss non-finite (observed ~1/400
                # steps, always a distinct rank/host = stochastic). We skip the opt step on
                # ALL ranks together (grads discarded via zero_grad, continue). NO grad
                # clipping (Meta's recipe uses none; bounded L1/L2-to-EMA loss).
                #
                # The pre-WP2 guard added NO collective: it trusted the FSDP reduction to
                # spread NaN to every rank. That is not true in three cases: a NaN in one
                # parameter chunk only reaches that chunk's shard ranks; a non-finite loss
                # can still have finite grads; and the rank-local loss-spike skip never
                # propagates at all. In each case some ranks stepped while others did not,
                # which corrupts the sharded update. Now: local [bad_loss, bad_grad, spike]
                # flags (the same single fused grad scan as before) feed ONE world
                # all_reduce(MAX), run unconditionally on every rank before any branch.
                # Added cost: one 3-int all_reduce per optimizer step. The host sync is
                # shared with the grad scan.
                #
                # SCHEDULE SEMANTICS (preserved, not changed by WP2): LR/WD schedulers
                # step at the top of train_step (they follow ATTEMPTED steps), and the
                # EMA momentum update below runs on every step, accepted or rejected.
                # So a rejected step advances schedule + EMA position, and EMA pulls the
                # target toward the unchanged encoder. Changing this needs its own run.
                # StepEnd.step = guard decide -> apply -> zero_grad. It never calls
                # scaler.step() on a globally rejected step, and FP16 back-off is applied
                # identically on every rank (StepGuard.apply).
                # v3 gradient-noise-scale ingredients: per-rank (pre-reduce) vs all-reduced |g|^2.
                # Must run before the step guard, which zeroes the gradients.
                if _gns_now:
                    _gns_hold["small_sq"] = gns_acc.disarm()
                    _gns_hold["big_sq"] = hlth.reduced_grad_sq(
                        list(encoder.parameters()) + list(predictor.parameters())
                    )

                _dec = _step_end.step(
                    loss=loss,
                    params=list(encoder.parameters()) + list(predictor.parameters()),
                    spike=spike,
                    optimizer=optimizer,
                    scaler=scaler,
                    context=f"(epoch={epoch + 1} itr={itr} rank={rank} host={socket.gethostname()})",
                )
                run_step = not _dec.reject
                # GLOBAL decision flags (identical on all ranks) for the ext reject reasons.
                _step_info["guard_flags"] = (bool(_dec.bad_loss), bool(_dec.bad_grad), bool(_dec.spike))
                _fine_mark("guard_done")  # guard decide + apply + zero_grad (one StepEnd call)
                if _dec.nonfinite and (rank == 0 or _dec.local[0] or _dec.local[1]):
                    # rank 0 plus the origin rank(s): a couple of lines, not 192
                    logger.warning(
                        "NON-FINITE guard FIRED epoch=%d itr=%d rank=%d host=%s "
                        "local(bad_loss,bad_grad,spike)=%s global(bad_loss,bad_grad)=(%s,%s) "
                        "-- SKIPPING optimizer step on ALL ranks (grads discarded, "
                        "EMA/schedule advance). Survivability guard; root-cause TBD. "
                        "loss=%s loss_pred=%s loss_ctx=%s"
                        % (epoch + 1, itr, rank, socket.gethostname(), _dec.local,
                           _dec.bad_loss, _dec.bad_grad, loss, loss_pred, loss_context)
                    )
                elif _dec.spike and rank == 0:
                    logger.info(
                        "loss-spike guard: some rank's loss exceeded its bound at epoch %d itr %d "
                        "-- skipping step on ALL ranks" % (epoch + 1, itr)
                    )
                phase_timer.mark("opt_step_done")

                # Step 3. momentum update of target encoder (every step: ema_on_reject=True),
                # then the spike-history bookkeeping (accepted + finite losses only).
                def _ema_update():
                    m = st["rho"] if sample_mode else min(next(momentum_scheduler), ema[1])
                    _step_info["ema_m"] = m
                    with torch.no_grad():
                        params_k = []
                        params_q = []
                        for param_q, param_k in zip(
                            encoder.parameters(), target_encoder.parameters()
                        ):
                            params_k.append(param_k)
                            params_q.append(param_q)
                        torch._foreach_mul_(params_k, m)
                        torch._foreach_add_(params_k, params_q, alpha=1 - m)

                _step_end.finish(_dec, loss, ema_fn=_ema_update)
                phase_timer.mark("ema_done")

                return (
                    float(loss),
                    float(loss_pred),
                    float(loss_context),
                    float(lambda_value_step),
                    _new_lr,
                    _new_wd,
                    run_step,
                )

            try:
                (
                    loss,
                    loss_pred_val,
                    loss_context_val,
                    lambda_value_step_val,
                    _new_lr,
                    _new_wd,
                    run_step,
                ), gpu_etime_ms = gpu_timer(train_step)
            except StepGuardAbort as _e:
                # Synchronized guard abort (non-finite or spike streak; identical on every rank).
                _ext.abort("step_guard", epoch=epoch + 1, itr=itr, message=str(_e)[:200])
                raise
            _iter_end_time = time.time()
            iter_elapsed_time_ms = (_iter_end_time - itr_start_time) * 1000.0
            # Stamp now so the NEXT iteration's gap_ms measures from here, not
            # from after log_stats()/_watchdog_disarm() run below.
            _prev_iter_end = _iter_end_time
            # Legacy columns resolved over the SAME outer boundaries as the old adjacent
            # pairs (finer marks now sit between them) -- see app/vjepa_2_1/step_metrics.py.
            _n_mb = true_accum if true_accum > 1 else max(1, grad_accum)
            _legacy_ph, _ext_ph, _mb_ph = sm.resolve_phases(
                phase_timer, _n_mb, want_ext=_want_ext_phases,
                # WP2: spike ranks now run the same backward AFTER mb0_fwd_done, so the
                # microbatch-0 fwd/bwd split is valid on every step.
                mb0_split_valid=True,
            )
            phase_fwd_target = _legacy_ph["fwd-target-ms"]
            # The fwd_context_encoder_done mark splits what used to be one
            # "fwd_target_done->fwd_context_done" pair into two adjacent ones.
            # phase_fwd_context is kept as their SUM so the existing
            # fwd-context-ms column (readers already index it positionally)
            # keeps its historical meaning: the whole context-encoder +
            # predictor phase, not just the new sub-slice.
            phase_fwd_context_encoder = _legacy_ph["fwd-context-encoder-ms"]
            phase_fwd_context_predictor = _legacy_ph["fwd-context-predictor-ms"]
            phase_fwd_context = phase_fwd_context_encoder + phase_fwd_context_predictor
            phase_backward = _legacy_ph["backward-ms"]
            phase_opt_step = _legacy_ph["opt-step-ms"]
            phase_ema = _legacy_ph["ema-ms"]
            loss_meter.update(loss)
            iter_time_meter.update(iter_elapsed_time_ms)
            gpu_time_meter.update(gpu_etime_ms)
            data_elapsed_time_meter.update(data_elapsed_time_ms)

            # -- v3 WP7 health step. Every rank enters every collective below on every health
            # step (the gate is a pure function of global_step; availability of the held-out
            # batch was made symmetric at setup). Diagnostics never stop a run.
            health_vals = {c: _NAN for c in health_cfg.active_columns()}
            if _health_now:
                _h0 = time.time()
                if _gns_now:
                    _ss, _bs_ = _gns_hold.get("small_sq"), _gns_hold.get("big_sq")
                    _sm, _bg = hlth.mean_over_ranks(
                        [_NAN if _ss is None else float(_ss), _NAN if _bs_ is None else float(_bs_)],
                        device,
                        world_size,
                    )
                    _g = hlth.gns_estimate(_sm, _bg, batch_size * true_accum, global_B)
                    health_vals["h-gns-g2"] = _g["g2"]
                    health_vals["h-gns-s"] = _g["s"]
                    health_vals["h-bnoise"] = _g["bnoise"]
                _gns_hold.clear()
                if heldout_sample is not None:
                    with torch.no_grad():
                        _hc, _hme, _hmp = load_clips(heldout_sample)
                        _per = _hc[0].shape[0]
                        _lsum, _feats = 0.0, []
                        if health_cfg.sadl:
                            _sadl_sx = torch.zeros(embed_dim_encoder, dtype=torch.float64, device=device)
                            _sadl_sxx = torch.zeros(
                                (embed_dim_encoder, embed_dim_encoder), dtype=torch.float64, device=device
                            )
                            _sadl_n = 0.0
                        for _j0 in range(0, _per, batch_size):
                            _sl = slice(_j0, _j0 + batch_size)
                            _c = [x[_sl] for x in _hc]
                            _me = [[m_[_sl] for m_ in mm] for mm in _hme]
                            _mp = [[m_[_sl] for m_ in mm] for mm in _hmp]
                            _out = _fwd_hold["losses"](_c, _me, _mp, mark_fwd=False)
                            _lsum += float(_out[1]) * _c[0].shape[0]
                            with torch.amp.autocast(
                                device_type=device.type, dtype=dtype, enabled=mixed_precision
                            ):
                                _hh = _fwd_hold["target"](_c)
                            _last = _hh[0][:, :, -embed_dim_encoder:]
                            _feats.append(_last.float().mean(1))
                            if health_cfg.sadl:
                                _ptok = hlth.sample_strided_patch_tokens(
                                    _last, health_cfg.sadl_tokens_per_clip
                                )
                                _sadl_sx += _ptok.sum(dim=0)
                                _sadl_sxx += _ptok.T @ _ptok
                                _sadl_n += float(_ptok.shape[0])
                    health_vals["h-heldout-loss"] = hlth.mean_over_ranks(
                        [_lsum / _per], device, world_size
                    )[0]
                    _X = hlth.gather_rows(torch.cat(_feats, 0), world_size)
                    if rank == 0:
                        _fm = hlth.feature_metrics(hlth.assemble(_X, heldout_n).cpu().numpy())
                        health_vals["h-rankme"] = _fm["rankme"]
                        health_vals["h-featvar"] = _fm["featvar"]
                        health_vals["h-featvar-min"] = _fm["featvar_min"]
                        health_vals["h-spec-top1"] = _fm["spec_top1"]
                        health_vals["h-spec-pr"] = _fm["spec_pr"]
                    if health_cfg.sadl:
                        # Unconditional all_reduce(SUM) entered by every rank on health steps
                        _gsx, _gsxx, _gn = hlth.reduce_sadl_moments(
                            _sadl_sx, _sadl_sxx, _sadl_n, world_size
                        )
                        if rank == 0:
                            _sm_sadl = hlth.sadl_from_moments(
                                _gsx, _gsxx, _gn, gamma=health_cfg.sadl_gamma
                            )
                            health_vals["h-sadl-fh"] = _sm_sadl["sadl_fh"]
                            health_vals["h-sadl-fexc"] = _sm_sadl["sadl_fexc"]
                            health_vals["h-patch-rankme"] = _sm_sadl["patch_rankme"]
                logger.info(
                    f"[health] step {global_step + 1} s={samples_seen}: "
                    + " ".join(f"{k}={v:.5g}" for k, v in health_vals.items())
                    + f" ({time.time() - _h0:.1f}s)"
                )
            _fwd_hold.clear()

            # Row values appended after loginfo-ms. samples-seen / sched-* describe the state
            # APPLIED in this step (s at step start); health columns are NaN off health steps.
            _extra_csv_vals = []
            if sample_mode:
                _extra_csv_vals += [
                    samples_seen, st["B"], st["eta"], st["rho"], st["beta2"], st["lam"],
                ]
            if health_cfg.enabled:
                _extra_csv_vals += [health_vals[c] for c in health_cfg.active_columns()]

            # -- Logging
            def log_stats():
                nonlocal _prev_log_io_ms
                # -- L0 free-memory probe (per rank, per iter). external =
                # l0_used - torch_alloc catches CCL/OFI growth reserved can't see.
                l0_free_mib = -1.0
                l0_ext_mib = -1.0
                if device.type == "xpu":
                    try:
                        free_b, total_b = torch.xpu.mem_get_info()
                        l0_free_mib = free_b / 1024.0**2
                        l0_ext_mib = (
                            (total_b - free_b) - torch.xpu.memory_allocated()
                        ) / 1024.0**2
                    except Exception:
                        pass  # NotImplementedError under pluggable allocator, etc.

                host_avail_mib, rss_mib = _host_mem_mib()

                _log_io_start = time.time()
                csv_logger.log(
                    epoch + 1,
                    itr,
                    loss,
                    iter_elapsed_time_ms,
                    gpu_etime_ms,
                    data_elapsed_time_ms,
                    phase_fwd_target,
                    phase_fwd_context,
                    phase_backward,
                    phase_opt_step,
                    phase_ema,
                    loss_pred_val,
                    loss_context_val,
                    lambda_value_step_val,
                    l0_free_mib,
                    l0_ext_mib,
                    barrier_ms,
                    host_avail_mib,
                    rss_mib,
                    gap_ms,
                    log_io_ms,
                    phase_fwd_context_encoder,
                    phase_fwd_context_predictor,
                    loginfo_ms,
                    *_extra_csv_vals,
                )
                # Isolates the Lustre open/append/close from the rest of the
                # untimed gap; reported on the NEXT row (see log_io_ms above).
                _prev_log_io_ms = (time.time() - _log_io_start) * 1000.0
                nonlocal _prev_loginfo_ms
                _loginfo_start = time.time()
                if (
                    (itr % log_freq == 0)
                    or (itr == ipe - 1)
                    or np.isnan(loss)
                    or np.isinf(loss)
                ):
                    logger.info(
                        "[%d, %5d] loss: %.3f (pred=%.3f ctx=%.3f λ=%.3f) "
                        "masks: %s "
                        "[wd: %.2e] [lr: %.2e] "
                        "[mem: %.2e] [resv: %.2e] "
                        "[l0free: %.0f] [l0ext: %.0f] "
                        "[iter: %.1f ms] "
                        "[gpu: %.1f ms] "
                        "[data: %.1f ms]"
                        % (
                            epoch + 1,
                            itr,
                            loss_meter.avg,
                            loss_pred_val,
                            loss_context_val,
                            lambda_value_step_val,
                            "["
                            + ", ".join(
                                [
                                    f"{k}: " + "%.1f" % mask_meters[k].avg
                                    for k in mask_meters
                                ]
                            )
                            + "]",
                            _new_wd,
                            _new_lr,
                            (torch.xpu.max_memory_allocated() if device.type == "xpu"
                             else torch.cuda.max_memory_allocated()) / 1024.0**2,
                            # RESERVED (segment pool) — the counter that actually tests
                            # the "allocator touches new segments -> CCL mints new MRs"
                            # hypothesis. max_memory_allocated (above) is BYTES in use and
                            # says nothing about segment count. If resv is flat -> segment-
                            # growth story is FALSE; if it climbs -> allocator implicated.
                            (torch.xpu.memory_reserved() if device.type == "xpu"
                             else torch.cuda.memory_reserved()) / 1024.0**2,
                            l0_free_mib,
                            l0_ext_mib,
                            iter_time_meter.avg,
                            gpu_time_meter.avg,
                            data_elapsed_time_meter.avg,
                        )
                    )
                    if sample_mode:
                        logger.info(
                            "[sched] s=%d step=%d B=%d eta=%.4e rho=%.6f beta2=%.5f lam=%.4f phase=%s"
                            % (samples_seen, global_step, st["B"], st["eta"], st["rho"],
                               st["beta2"], st["lam"], st["phase"])
                        )
                # Isolates the periodic logger.info() stdout write (also on
                # Lustre, per-rank `rank.%r.out`) from the rest of the untimed
                # gap; reported on the NEXT row, same one-row deferral as
                # log-io-ms. Zero on iterations where the `if` above didn't
                # fire, which is the expected/common case.
                _prev_loginfo_ms = (time.time() - _loginfo_start) * 1000.0

            log_stats()
            # clips_local = VIDEO clips only (2.1 image-branch batches -> counts.images);
            # physical_batch = samples per forward of microbatch 0 as actually loaded.
            _clips_v, _clips_i = sm.count_clips(clips, img_temporal_dim_size)
            # Ext step record on EVERY attempted step (no-op unless VJEPA_EXT_METRICS=1). After
            # log_stats() so log-io-ms is untouched; its write lands in the next row's gap-ms.
            sm.write_step(
                _ext, epoch=epoch + 1, itr=itr, run_step=run_step, loss=loss, step_info=_step_info,
                clips_local=_step_info.get("clips_local", _clips_v), images=_step_info.get("images", _clips_i),
                t0=itr_start_time, t1=_iter_end_time, lr=_new_lr, wd=_new_wd,
                legacy=_legacy_ph if _ext_ph is not None else None, ext_phases=_ext_ph, mb=_mb_ph,
                counts={"microbatches": _n_mb, "true_accum": true_accum, "grad_accum": grad_accum},
                physical_batch=(_clips_v + _clips_i) // max(1, grad_accum), true_accum=true_accum, grad_accum=grad_accum,
            )
            if not _first_step_done:
                _first_step_done = True
                _ext.event("first_step", epoch=epoch + 1, itr=itr)
            _watchdog_disarm()  # iter completed within the deadline — cancel the stack-dump timer

            if sample_mode:
                # samples_seen is trainer-owned; everything below is a pure function of
                # (s_prev, samples_seen, sched_cfg) so every rank takes the same branch.
                s_prev = samples_seen
                samples_seen += global_B
                global_step += 1
                n_fetches += true_accum
                _ep_done = global_step // ipe

                # (1) trunk: stable, never-deleted checkpoint at each s_c(D_k) = 0.85*D_k
                for _sc, _D in sr.branch_hits(s_prev, samples_seen, branch_tgts):
                    _bp = os.path.join(folder, sr.branch_ckpt_name(_sc, _D))
                    if not _all_ok(save_checkpoint(_ep_done, _bp, no_overwrite=True)):
                        raise RuntimeError(f"failed to write branch checkpoint {_bp}")
                    logger.info(f"BRANCH CKPT s_c={_sc} (D={int(_D)}): {_bp}")

                # (2) end of run
                if samples_seen >= end_samples:
                    if samples_seen != end_samples:
                        logger.warning(
                            f"run ended at samples_seen={samples_seen} != end_samples={end_samples}"
                        )
                    if not _all_ok(save_checkpoint(_ep_done, latest_path)):
                        raise RuntimeError("failed to write the final checkpoint")
                    torch.distributed.barrier()
                    logger.info(f"SAMPLE RUN COMPLETE at s={samples_seen} (step {global_step})")
                    import logging as _logging

                    _logging.shutdown()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(0)

                # (3) batch switch: checkpoint exactly at the threshold, record it, exit 42.
                # The relaunch (new topology) seeks the stream to samples_seen; B is NEVER
                # changed in a live process.
                _tpn = int(os.environ.get("PALS_LOCAL_SIZE") or os.environ.get("LOCAL_WORLD_SIZE") or 12)
                _plan = sr.plan_switch(s_prev, samples_seen, sched_cfg, batch_size * true_accum, _tpn)
                if _plan is not None:
                    if not _all_ok(save_checkpoint(_ep_done, latest_path)):
                        raise RuntimeError("failed to write the batch-switch checkpoint")
                    if rank == 0:
                        sr.write_switch_json(os.path.join(folder, "switch.json"), _plan, latest_path)
                    torch.distributed.barrier()
                    logger.info(f"BATCH SWITCH at s={samples_seen}: {_plan}; exiting {sr.EXIT_SWITCH}")
                    import logging as _logging

                    _logging.shutdown()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(sr.EXIT_SWITCH)
            # NOTE: the old hard `assert not np.isnan(loss)` is intentionally removed.
            # A non-finite loss is now handled SYMMETRICALLY above (all-reduce MIN finite
            # flag -> every rank skips the step together) instead of crashing the job. The
            # event is logged with rank/host/itr for later root-cause. Re-adding an assert
            # here would reintroduce the fatal single-rank crash the guard exists to prevent.

        # -- Save Checkpoint
        logger.info("avg. loss %.3f" % loss_meter.avg)
        if sample_mode or (epoch + 1) % CHECKPOINT_FREQ == 0 or epoch == (num_epochs - 1):
            _ext.event("save_start", epoch=epoch + 1, path=latest_path)
            _saved = save_checkpoint(epoch + 1, latest_path)
            if sample_mode and not _all_ok(_saved):
                raise RuntimeError("failed to write the epoch checkpoint")
            _ext.event("save_done", epoch=epoch + 1, path=latest_path)
            if save_every_freq > 0 and (epoch + 1) % save_every_freq == 0:
                save_every_file = f"e{epoch}.pth.tar"
                save_every_path = os.path.join(folder, save_every_file)
                _ext.event("save_start", epoch=epoch + 1, path=save_every_path)
                save_checkpoint(epoch + 1, save_every_path)
                _ext.event("save_done", epoch=epoch + 1, path=save_every_path)
            # On a short-walltime chained slice (debug-scaling), a partial next epoch
            # would be discarded (next slice resumes from the last complete
            # checkpoint), so exiting AT A CHECKPOINT is safe while exiting mid-epoch
            # is not. Opt-in via VJEPA_EXIT_AFTER_CKPT=1 so the capacity/long runs
            # (which SHOULD keep going) are unaffected.
            #
            # BUDGET-AWARE (2026-07-22): originally this always exited after exactly
            # ONE epoch, regardless of how much walltime remained. Measured: staging
            # ~3-5min + one ipe=30 epoch ~18-22min against a 1h debug-scaling slice
            # left 35+ min of allocated compute idle on EVERY slice (observed over a
            # night of chain jobs 8686098/8686202/8686671/8687026, each exiting at
            # ~23-25min total). Fixed to keep training additional epochs within the
            # same slice as long as, based on this run's own measured avg epoch
            # duration, another epoch is likely to finish before the slice's
            # walltime budget (VJEPA_SLICE_BUDGET_S, set by the launcher from its
            # own #PBS walltime minus a safety margin). If the budget var isn't set,
            # falls back to the original always-exit-after-1-epoch behavior so any
            # other caller is unaffected.
            if os.environ.get("VJEPA_EXIT_AFTER_CKPT") == "1" and (sample_mode or (epoch + 1) < num_epochs):
                _budget_s = float(os.environ.get("VJEPA_SLICE_BUDGET_S", "0") or 0)
                if _budget_s <= 0:
                    logger.info(
                        f"VJEPA_EXIT_AFTER_CKPT: saved epoch {epoch + 1}, exiting "
                        f"slice cleanly (chain will resume from latest.pth.tar)."
                    )
                    _ext.close()
                    return
                _elapsed_s = time.time() - _main_start_s
                _epochs_done_this_run = epoch + 1 - start_epoch
                _avg_epoch_s = _elapsed_s / max(_epochs_done_this_run, 1)
                if _elapsed_s + _avg_epoch_s > _budget_s:
                    logger.info(
                        f"VJEPA_EXIT_AFTER_CKPT: saved epoch {epoch + 1}, "
                        f"elapsed={_elapsed_s:.0f}s + avg_epoch={_avg_epoch_s:.0f}s "
                        f"would exceed budget={_budget_s:.0f}s -- exiting slice cleanly "
                        f"(chain will resume from latest.pth.tar)."
                    )
                    _ext.close()
                    return
                logger.info(
                    f"VJEPA_EXIT_AFTER_CKPT: saved epoch {epoch + 1}, "
                    f"elapsed={_elapsed_s:.0f}s + avg_epoch={_avg_epoch_s:.0f}s "
                    f"fits budget={_budget_s:.0f}s -- continuing this slice."
                )
    _ext.close()
