# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS. On Aurora/PBS this is a no-op (the
    # --          launcher sets ZE_AFFINITY_MASK before torch import instead).
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import copy
import gc
import random
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from app.vjepa_2_1.models.utils.modules import Lambda_LinearWarmupHold
from app.vjepa_droid.kinematic_losses import (
    InverseDynamicsHead,
    average_head_grads,
    action_ranking_loss,
    inverse_dynamics_loss,
)
from app.vjepa_droid.hsdp_clip import clip_grad_norm_hsdp
from app.vjepa_droid.runtime_options import (
    StepMemPeaks,
    ac_ckpt_every,
    clip_and_grad_norm,
    ddp_wrap_kwargs,
    device_mem_api,
    grad_norm_mode,
    hsdp_grad_norm_note,
    maybe_register_bf16_compress,
)
from app.vjepa_droid.droid import init_data
from app.vjepa_droid.transforms import make_transforms
from app.vjepa_droid.unfreeze import (
    EMAUpdater,
    assert_unfreeze_is_live,
    encoder_ignored_modules,
    select_trainable_encoder_params,
)
from app.vjepa_droid.utils import (
    agree_resume_source,
    agree_save_status,
    checkpoint_restores_all_weights,
    init_opt,
    init_video_model,
    load_optim_shard,
    load_pretrained,
    new_generation,
    prune_optim_shard_generations,
    publish_checkpoint,
    read_training_checkpoint,
    resolve_resume_source,
    restore_training_checkpoint,
    save_optim_shard,
)
from src.utils.aurora_metrics import ExtMetricsLogger
from src.models.intact_head import CausalHistoryAdapter, INTACTInverseHead
from src.utils.distributed import init_distributed
from src.utils.health import reduce_sadl_moments, sadl_from_moments, sample_strided_patch_tokens, sigreg_loss
from src.utils.logging import AverageMeter, CSVLogger, PhaseTimer, get_logger, gpu_timer
from src.utils.probe_seed import probe_seed, set_probe_seed
from src.utils.step_guard import StepEnd, StepGuard, StepGuardAbort

try:  # optional domain loader, not part of this repository
    from app.vjepa_droid.openh_ac import init_data as init_ac_data
except ModuleNotFoundError as e:
    if e.name != "app.vjepa_droid.openh_ac":
        raise
    init_ac_data = None

# --
log_timings = True
log_freq = 10
CHECKPOINT_FREQ = 1
GARBAGE_COLLECT_ITR_FREQ = 50
# Lifetime, not per-incident, cap on the loss-spike guard's consecutive skips
# (see loss_reg_std_mult below) -- ported from app/vjepa_2_1/train.py, whose
# step_count never reset on a successful step despite a comment claiming
# otherwise (Stage 5 plan §3.1). Fixed here: step_count resets to 0 on every
# successful (non-skipped) step, so this really is "N skips in a row."
MAX_REPEAT_COUNTS = 10
# --

# Keeps the training DataLoader reachable past main()'s return; see
# app/vjepa_2_1/train.py's identical guard for the full incident writeup
# (job 8739914: teardown-order race with the launcher's hard-exit finally).
# Requires persistent_workers=True + VJEPA_HARD_EXIT=1 (the launcher default).
_LOADER_KEEPALIVE = []

_GLOBAL_SEED = 0
random.seed(_GLOBAL_SEED)
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True


logger = get_logger(__name__, force=True)


def _xpu_mem_probe(device):
    """Level-Zero free/external-growth memory probe. -1.0 sentinels off-XPU or
    on failure (e.g. NotImplementedError under a pluggable allocator)."""
    if device.type != "xpu":
        return -1.0, -1.0
    try:
        free_b, total_b = torch.xpu.mem_get_info()
        l0_free_mib = free_b / 1024.0**2
        l0_ext_mib = ((total_b - free_b) - torch.xpu.memory_allocated()) / 1024.0**2
        return l0_free_mib, l0_ext_mib
    except Exception:
        return -1.0, -1.0


_MEMTRACE = os.environ.get("VJEPA_MEM_TRACE", "0") == "1"


# Legacy CSV phase columns: (start mark, end mark). Boundaries are FROZEN -- finer marks
# are inserted between them and these are resolved with PhaseTimer.spans().
_LEGACY_PHASES = (
    ("start", "fwd_target_done"),  # fwd-target-ms
    ("fwd_target_done", "fwd_context_done"),  # fwd-context-ms (context encoder + predictor tf/rollout)
    ("fwd_context_done", "backward_done"),  # backward-ms (losses + AUX FORWARDS + guard decision + backward)
    ("backward_done", "opt_step_done"),  # opt-step-ms (guard all_reduce, head sync, calib, clip, step)
    ("opt_step_done", "ema_done"),  # ema-ms
)
# Ext-metrics fine phases (label, start mark, end mark); resolved only when ext wants phases.
_FINE_PHASES = (
    ("fwd_target", "start", "fwd_target_done"),
    ("ctx_encoder", "fwd_target_done", "ctx_enc_done"),
    ("pred_teacher_forced", "ctx_enc_done", "pred_tf_done"),
    ("pred_rollout", "pred_tf_done", "fwd_context_done"),
    ("loss_main", "fwd_context_done", "loss_main_done"),
    ("inv_dyn", "loss_main_done", "inv_dyn_done"),
    ("act_rank", "inv_dyn_done", "act_rank_done"),
    ("act_rank_pos", "inv_dyn_done", "act_rank_pos_done"),
    ("act_rank_neg", "act_rank_pos_done", "act_rank_neg_done"),
    ("act_rank_tail", "act_rank_neg_done", "act_rank_done"),
    ("loss_to_backward", "act_rank_done", "bwd_start"),
    ("backward", "bwd_start", "backward_done"),
    # WP2 order: head-grad average, then StepEnd (guard decide -> clip -> apply). The
    # guard/clip/opt fine spans exist on ACCEPTED steps only (null when rejected).
    ("head_grad_sync", "backward_done", "head_sync_done"),
    ("guard_allreduce", "head_sync_done", "guard_done"),
    ("grad_norm_calib", "guard_done", "gn_calib_done"),
    ("clip", "gn_calib_done", "clip_done"),
    ("opt_step", "clip_done", "opt_step_done"),
    ("ema", "opt_step_done", "ema_done"),
    ("step_total", "start", "ema_done"),
)


def _stochastic_submodules(module):
    """Names of submodules that would make two forwards on identical inputs differ in train mode."""
    out = []
    for name, m in module.named_modules():
        if isinstance(m, torch.nn.modules.dropout._DropoutNd) and m.p > 0:
            out.append(name)
        elif (getattr(m, "drop_prob", None) or 0.0) > 0:  # DropPath (ours or timm's)
            out.append(name)
        elif (getattr(m, "proj_drop_prob", None) or 0.0) > 0:  # ACRoPEAttention's SDPA dropout_p
            out.append(name)
    return out


def _no_mark(name):
    """Stand-in for PhaseTimer.mark when fine phases are not being resolved this step."""


def _phase_timing_enabled():
    """Device-event phase timing (legacy *-ms CSV columns). Default ON; VJEPA_PHASE_TIMING=0
    disables it entirely (columns then read -1, as they do off-accelerator). Never touches the
    update guard."""
    return os.environ.get("VJEPA_PHASE_TIMING", "1") != "0"


def _mt(tag, reset=True):
    """Opt-in (VJEPA_MEM_TRACE=1) per-stage XPU memory trace, rank 0 only. No-op when off."""
    if not _MEMTRACE or not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return
    if int(os.environ.get("PALS_RANKID", os.environ.get("PMI_RANK", "0"))) != 0:
        return
    torch.xpu.synchronize()
    g = 2**30
    free_b, _ = torch.xpu.mem_get_info()
    print(
        f"[MEMTRACE] {tag:36s} alloc={torch.xpu.memory_allocated() / g:6.2f} "
        f"peak_since_last={torch.xpu.max_memory_allocated() / g:6.2f} "
        f"reserved={torch.xpu.memory_reserved() / g:6.2f} l0free={free_b / g:6.2f} GiB",
        flush=True,
    )
    # Not under VJEPA_EXT_METRICS=1: the ext step record's mem_peak_*_b and the [mem:] running max
    # own the peak stats there, so peak_since_last then reads "since step start" instead.
    if reset and os.environ.get("VJEPA_EXT_METRICS", "0") != "1":
        torch.xpu.reset_peak_memory_stats()


def _mt_block_hooks(module, attr, label):
    """Log allocated memory after a few blocks' forward (grad-enabled only). Shows whether
    activation checkpointing is actually freeing per-layer activations."""
    if not _MEMTRACE:
        return
    blocks = getattr(getattr(module, "module", module), attr, None)
    if blocks is None:
        return
    n = len(blocks)
    for i in sorted({0, 1, n // 2, max(n - 5, 0), n - 1}):
        blocks[i].register_forward_hook(
            lambda m, a, o, i=i: _mt(f"{label} block {i}/{n} fwd", reset=False) if torch.is_grad_enabled() else None
        )


def main(args, resume_preempt=False):
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    folder = args.get("folder")
    cfgs_meta = args.get("meta")
    r_file = cfgs_meta.get("resume_checkpoint", None)
    p_file = cfgs_meta.get("pretrain_checkpoint", None)
    load_predictor = cfgs_meta.get("load_predictor", False)
    context_encoder_key = cfgs_meta.get("context_encoder_key", "encoder")
    target_encoder_key = cfgs_meta.get("target_encoder_key", "target_encoder")
    load_encoder = cfgs_meta.get("load_encoder", True)
    seed = cfgs_meta.get("seed", _GLOBAL_SEED)
    save_every_freq = cfgs_meta.get("save_every_freq", -1)
    skip_batches = cfgs_meta.get("skip_batches", -1)
    use_sdpa = cfgs_meta.get("use_sdpa", False)
    sync_gc = cfgs_meta.get("sync_gc", False)
    which_dtype = cfgs_meta.get("dtype")
    eval_freq = cfgs_meta.get("eval_freq", 0)
    val_auto_steps = cfgs_meta.get("val_auto_steps", None)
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

    # -- MODEL
    cfgs_model = args.get("model")
    compile_model = cfgs_model.get("compile_model", False)
    use_activation_checkpointing = cfgs_model.get("use_activation_checkpointing", False)
    model_name = cfgs_model.get("model_name")
    pred_depth = cfgs_model.get("pred_depth")
    pred_num_heads = cfgs_model.get("pred_num_heads", None)
    pred_embed_dim = cfgs_model.get("pred_embed_dim")
    pred_is_frame_causal = cfgs_model.get("pred_is_frame_causal", True)
    uniform_power = cfgs_model.get("uniform_power", False)
    use_rope = cfgs_model.get("use_rope", False)
    use_silu = cfgs_model.get("use_silu", False)
    use_pred_silu = cfgs_model.get("use_pred_silu", False)
    wide_silu = cfgs_model.get("wide_silu", True)
    use_extrinsics = cfgs_model.get("use_extrinsics", False)
    n_embodiments = cfgs_model.get("n_embodiments", 0)
    if use_extrinsics:
        # openh_ac.py emits 16-dim zero extrinsics while ac_predictor builds a
        # 15-dim extrinsics encoder -- a silent shape mismatch (plan E.3).
        raise ValueError(
            "model.use_extrinsics: true is unsupported: the dataset emits 16-dim "
            "extrinsics but the predictor's extrinsics encoder is 15-dim."
        )
    action_embed_dim = cfgs_model.get("action_embed_dim", 7)
    # -- Backbone unfreezing (default 0 == historical fully-frozen behavior).
    # Read app/vjepa_droid/unfreeze.py before enabling: the trainable encoder is
    # NOT in the forward graph by default, so this flag alone would train
    # nothing. It is honored together with the forward_context path below.
    unfreeze_last_n = cfgs_model.get("unfreeze_last_n", 0)
    train_final_norm = cfgs_model.get("train_final_norm", True)
    # -- app/vjepa_2_1 encoder-class kwargs (CLAUDE.md §0.7). Defaults preserve
    # upstream/pre-existing droid-config behavior (all off); the AC
    # configs set these to match the pretrained checkpoint they init from.
    is_causal = cfgs_model.get("is_causal", False)
    init_type = cfgs_model.get("init_type", "default")
    img_temporal_dim_size = cfgs_model.get("img_temporal_dim_size", None)
    n_registers = cfgs_model.get("n_registers", 0)
    has_cls_first = cfgs_model.get("has_cls_first", False)
    interpolate_rope = cfgs_model.get("interpolate_rope", False)
    modality_embedding = cfgs_model.get("modality_embedding", False)

    # -- DATA
    cfgs_data = args.get("data")
    dataset_type = cfgs_data.get("dataset_type", "droid")
    datasets = cfgs_data.get("datasets", [])
    dataset_path = datasets[0]
    val_dataset_path = cfgs_data.get("val_datasets", [None])[0]
    dataset_fpcs = cfgs_data.get("dataset_fpcs")
    max_num_frames = max(dataset_fpcs)
    camera_frame = cfgs_data.get("camera_frame", False)
    camera_views = cfgs_data.get("camera_views", ["left_mp4_path"])
    stereo_view = cfgs_data.get("stereo_view", False)
    batch_size = cfgs_data.get("batch_size")
    tubelet_size = cfgs_data.get("tubelet_size")
    fps = cfgs_data.get("fps")
    crop_size = cfgs_data.get("crop_size", 256)
    patch_size = cfgs_data.get("patch_size")
    pin_mem = cfgs_data.get("pin_mem", False)
    num_workers = cfgs_data.get("num_workers", 1)
    persistent_workers = cfgs_data.get("persistent_workers", True)
    # openh_ac only: override where norm_stats.json is read from (see
    # app/vjepa_droid/openh_ac.py's OpenHACVideoDataset docstring). None for
    # every other dataset_type; passed through _ignored there.
    norm_stats_root = cfgs_data.get("norm_stats_root")
    # openh_ac only: emit the state conditioning as pose relative to the
    # window's first frame rather than absolute pose. MUST be paired with a
    # norm_stats_root built for that representation
    # (scripts/build_relative_state_norm_stats.py) -- absolute-pose moments do
    # not describe it and would silently mis-center every channel.
    relative_state = cfgs_data.get("relative_state", False)
    # openh_ac only, default OFF (docs/VISION_ACTION_DIAG2_ACTION_SEMANTICS_2026-10-23.md):
    # action_norm "physical" = one shared affine for all corpora instead of
    # per-corpus z-scoring (requires relative_state); model.n_embodiments > 0 adds an
    # embodiment-id embedding to the predictor and makes the dataset stamp the id.
    action_norm = cfgs_data.get("action_norm", "per_corpus")
    embodiment_id_map = cfgs_data.get("embodiment_id_map")
    if n_embodiments > 0:
        from app.vjepa_droid.openh_ac import EMBODIMENT_IDS

        _ids = {**EMBODIMENT_IDS, **dict(embodiment_id_map or {})}
        if max(_ids.values()) >= n_embodiments:
            raise ValueError(f"model.n_embodiments={n_embodiments} too small for embodiment ids {_ids}")
        if dataset_type != "openh_ac":
            raise ValueError("model.n_embodiments > 0 requires data.dataset_type: openh_ac")
    # Env overrides mirroring app/vjepa_2_1/train.py: needed on the HSDP path,
    # where forking persistent DataLoader workers AFTER init_device_mesh builds
    # inter-node xccl subgroup PGs can inherit broken xccl state and deadlock
    # on the first batch read.
    _nw_override = os.environ.get("VJEPA_NUM_WORKERS")
    if _nw_override is not None:
        num_workers = int(_nw_override)
    _pw_override = os.environ.get("VJEPA_PERSISTENT_WORKERS")
    if _pw_override is not None:
        persistent_workers = _pw_override == "1"
    _pin_override = os.environ.get("VJEPA_PIN_MEM")
    if _pin_override is not None:
        pin_mem = _pin_override == "1"

    # -- DATA AUGS
    cfgs_data_aug = args.get("data_aug")
    horizontal_flip = cfgs_data_aug.get("horizontal_flip", False)
    ar_range = cfgs_data_aug.get("random_resize_aspect_ratio", [3 / 4, 4 / 3])
    rr_scale = cfgs_data_aug.get("random_resize_scale", [0.3, 1.0])
    motion_shift = cfgs_data_aug.get("motion_shift", False)
    reprob = cfgs_data_aug.get("reprob", 0.0)
    use_aa = cfgs_data_aug.get("auto_augment", False)

    # -- LOSS
    cfgs_loss = args.get("loss")
    loss_exp = cfgs_loss.get("loss_exp")
    normalize_reps = cfgs_loss.get("normalize_reps")
    auto_steps = min(cfgs_loss.get("auto_steps", 1), max_num_frames)
    if val_auto_steps is None:
        val_auto_steps = auto_steps
    # -- Kinematics-targeting auxiliary terms (both default 0.0 == off, so
    # existing configs are byte-identical). See app/vjepa_droid/kinematic_losses.py
    # for why the dense latent L1 alone does not ask the representation to
    # carry motion, and why VICReg/SIGReg-style regularizers are NOT the lever.
    inv_dyn_coeff = float(cfgs_loss.get("inv_dyn_coeff", 0.0))
    act_rank_coeff = float(cfgs_loss.get("act_rank_coeff", 0.0))
    act_rank_negatives = int(cfgs_loss.get("act_rank_negatives", 3))
    act_rank_temperature = float(cfgs_loss.get("act_rank_temperature", 0.1))
    # Coherent negatives (default off => old runs reproduce): permute each
    # negative's STATES with its actions so the rank loss cannot be satisfied
    # by an action-vs-state consistency check (plan T6 / R1).
    act_rank_coherent = bool(cfgs_loss.get("act_rank_coherent", False))
    # Ramp the aux terms in over [start, end] iterations so they cannot
    # destabilize early training; same shape as app/vjepa_2_1's context loss.
    aux_warmup_start = int(cfgs_loss.get("aux_warmup_start_iter", 0))
    aux_warmup_end = int(cfgs_loss.get("aux_warmup_end_iter", 1))
    # -- Lab-robotics options, all off by default (existing configs are unchanged).
    open_loop_ar = bool(cfgs_loss.get("open_loop_ar", False))  # rollouts see only the first state
    sigreg_coeff = float(cfgs_loss.get("sigreg_coeff", 0.0))
    # YAML reads a bare `off` as False, so treat any false value as "off".
    intact_mode = str(cfgs_model.get("intact_mode") or "off").lower()  # off | shared | detached
    if intact_mode not in ("off", "shared", "detached"):
        raise ValueError(f"Invalid model.intact_mode={intact_mode!r}; expected off|shared|detached")
    intact_coeff = float(cfgs_loss.get("intact_coeff", 0.1 if intact_mode != "off" else 0.0))
    intact_goal_weight = float(cfgs_loss.get("intact_goal_weight", 0.6))
    use_history_adapter = bool(cfgs_model.get("use_history_adapter", False)) or intact_mode == "shared"
    residual_prediction = bool(cfgs_model.get("residual_prediction", False))
    health_every_steps = int(cfgs_meta.get("health_every_steps", 0))
    strict_pretrain = bool(cfgs_meta.get("strict_pretrain", False))
    # --
    tokens_per_frame = int((crop_size // patch_size) ** 2)

    # -- OPTIMIZATION
    cfgs_opt = args.get("optimization")
    ipe = cfgs_opt.get("ipe", None)
    wd = float(cfgs_opt.get("weight_decay"))
    final_wd = float(cfgs_opt.get("final_weight_decay"))
    num_epochs = cfgs_opt.get("epochs")
    anneal = cfgs_opt.get("anneal")
    warmup = cfgs_opt.get("warmup")
    start_lr = cfgs_opt.get("start_lr")
    lr = cfgs_opt.get("lr")
    final_lr = cfgs_opt.get("final_lr")
    enc_lr_scale = cfgs_opt.get("enc_lr_scale", 1.0)
    # -- EMA target momentum [m_start, m_end]. Required whenever the backbone
    # trains: with a moving context encoder and a static deepcopy target, the
    # two representations drift apart and the prediction loss starts measuring
    # that drift instead of prediction quality. None == static target
    # (historical behavior, correct only while the encoder is frozen).
    ema = cfgs_opt.get("ema", None)
    betas = cfgs_opt.get("betas", (0.9, 0.999))
    eps = cfgs_opt.get("eps", 1.0e-8)
    lr_schedule = cfgs_opt.get("lr_schedule", "wsd")
    freeze_encoder = any(bool(c.get("freeze_encoder", False)) for c in (cfgs_meta, cfgs_model, cfgs_opt))
    if freeze_encoder and unfreeze_last_n > 0:
        raise ValueError("freeze_encoder and model.unfreeze_last_n > 0 contradict each other")
    # -- Stage 5 plan: this trainer had NO gradient clipping (grep-verified,
    # matching the upstream V-JEPA recipe) and no non-finite/loss-spike skip
    # of any kind, unlike app/vjepa_2_1/train.py. Both are opt-in (None ==
    # off, unchanged behavior) so existing configs are unaffected.
    clip_grad = cfgs_opt.get("clip_grad", None)
    loss_reg_std_mult = cfgs_opt.get("loss_reg_std_mult", None)
    loss_reg_num_tracking_steps = cfgs_opt.get("loss_reg_num_tracking_steps", 300)
    loss_reg_min_epoch = cfgs_opt.get("loss_reg_min_epoch", 0)
    # Calibration-only: log the pre-clip float64 grad norm every log_freq
    # iterations so `clip_grad` can be set from a measured healthy-run
    # distribution rather than guessed (clip-grad-norm-destroys-the-evidence:
    # measure BEFORE clipping mutates the grads). Independent of clip_grad --
    # can run with clip_grad=None purely to gather the baseline.
    log_grad_norm = cfgs_opt.get("log_grad_norm", False)
    # WP7 opt-in runtime knobs (app/vjepa_droid/runtime_options.py); parsed here so a bad value
    # fails before any model build. Defaults reproduce the pre-WP7 behaviour exactly.
    _gn_mode = grad_norm_mode()
    _ckpt_every = ac_ckpt_every()
    # Distributed strategy: "ddp" (default, unchanged) or "hsdp". See
    # app/vjepa_2_1/hsdp.py for the Aurora 2B L0-headroom rationale.
    dist_strategy = os.environ.get("VJEPA_DIST_STRATEGY", "ddp").lower()
    # -- MATCHED-COMPUTE CONTROL. Permutes the action sequence across the batch
    # on every TRAIN step, so the arm sees identical data, identical trainable
    # layers and an identical schedule, but no usable action conditioning.
    # Without this arm, a downstream win for an action-conditioned run is
    # equally well explained by "it got more gradient steps on the same video".
    # Env rather than YAML so one config file serves both arms and the two
    # cannot silently diverge in any other respect.
    shuffle_actions = os.environ.get("VJEPA_AC_SHUFFLE_ACTIONS", "0") == "1"
    # -- ACTION-BLIND BASELINE. Zeros the action vector before it reaches
    # self.action_encoder (src/models/ac_predictor.py:147), so the predictor
    # still receives an action TOKEN at the same position with the same
    # shape -- only the action-dependent information pathway is cut, via the
    # encoder's learned bias. Unlike VJEPA_AC_SHUFFLE_ACTIONS this is NOT a
    # matched-compute control for an action-conditioned run's extra gradient
    # steps -- it is the F11 missing-baseline arm (does conditioning on the
    # TRUE action beat a shape-identical blind input), and it is compatible
    # with the kinematic aux losses: the true action is still a valid
    # inverse-dynamics TARGET even though it is not an input (see the guard
    # below, which is why this does not reuse VJEPA_AC_SHUFFLE_ACTIONS's).
    blind_actions = os.environ.get("VJEPA_AC_BLIND_ACTIONS", "0") == "1"
    if shuffle_actions and blind_actions:
        raise ValueError(
            "VJEPA_AC_SHUFFLE_ACTIONS=1 and VJEPA_AC_BLIND_ACTIONS=1 are mutually "
            "exclusive controls (matched-compute-shuffled vs. action-blind) -- set "
            "at most one."
        )
    # ----------------------------------------------------------------------- #
    # ----------------------------------------------------------------------- #

    np.random.seed(seed)
    torch.manual_seed(seed)
    set_probe_seed(seed, source="config")
    torch.backends.cudnn.benchmark = True
    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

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
    latest_path = os.path.join(folder, "latest.pt")
    # Fails HERE (before any model build) on a missing explicit resume_checkpoint, or an explicit
    # one beside a different latest.pt. Every rank votes its choice; any failure or disagreement
    # raises on all ranks (no rank trains from a different start than its peers).
    _src_err = None
    try:
        resume_path, resume_source = resolve_resume_source(folder, r_file)
    except (FileNotFoundError, RuntimeError) as e:
        _src_err, resume_path, resume_source = e, None, None
    try:
        agree_resume_source(resume_source, device)
    except RuntimeError:
        if _src_err is not None:
            raise _src_err
        raise
    if rank == 0:
        logger.info(f"resume source (agreed by all {world_size} ranks): {resume_source} ({resume_path})")

    # -- make csv_logger
    # Columns for optional features, appended after the legacy ones.
    _lab_columns = [("%.5f", "intact_loss")] if intact_mode != "off" else []
    if health_every_steps > 0:
        _lab_columns += [("%.5f", "sadl_fexc"), ("%.5f", "sadl_fh")]
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%d", "iter-time(ms)"),
        ("%d", "gpu-time(ms)"),
        ("%d", "dataload-time(ms)"),
        ("%d", "fwd-target-ms"),
        ("%d", "fwd-context-ms"),
        ("%d", "backward-ms"),
        ("%d", "opt-step-ms"),
        ("%d", "ema-ms"),
        ("%d", "l0-free-mib"),
        ("%d", "l0-ext-mib"),
        # jloss/sloss were previously metered but only ever reached the human
        # log line, so no post-hoc analysis could separate the 1-step and
        # rollout components. The aux terms are logged for the same reason.
        ("%.5f", "jloss"),
        ("%.5f", "sloss"),
        ("%.5f", "inv-dyn-loss"),
        ("%.5f", "act-rank-loss"),
        ("%.6f", "ema-m"),
        *_lab_columns,
        mode="+a",
    )
    # Optional versioned metrics BESIDE the legacy CSV (no-op unless VJEPA_EXT_METRICS=1).
    ext = ExtMetricsLogger(folder, rank, world_size)
    _phase_timing = _phase_timing_enabled()
    ext.event("load_start")
    # Per-step peak reserved/allocated memory in the ext step record (ext on only; default untouched).
    _mem_peaks = StepMemPeaks(ext.on, device_mem_api(device) if ext.on else None)
    _gn_note = hsdp_grad_norm_note(_gn_mode, dist_strategy)
    if _gn_note and rank == 0:
        logger.warning(_gn_note)
    if ext.on:
        ext.event("device_memory", **_mem_peaks.startup_fields())

    # -- init model
    logger.info(f"[rank {rank}] building encoder+predictor ({model_name})...")
    encoder, predictor = init_video_model(
        uniform_power=uniform_power,
        device=device,
        patch_size=patch_size,
        # BUG (inherited from upstream droid.py, dormant there): this was a
        # hardcoded 512, DISCONNECTED from max_num_frames = max(dataset_fpcs)
        # used everywhere else in this function. Harmless for the encoder
        # (RoPE/pos-embed don't precompute anything sized by num_frames), but
        # fatal for the AC predictor's is_frame_causal=True path:
        # build_action_block_causal_attention_mask builds an O(T^2) boolean
        # mask where T = num_frames // tubelet_size. At 512 frames / tubelet 2
        # = T=256, N_T=2+24*24=578 (384px/16 patch), N=T*N_T=147,968 ->
        # a 147968x147968 bool tensor = ~21.9 GB, PLUS an O(T^2)=65,536-
        # iteration Python double-loop of tensor slice-assigns to build it --
        # per rank. At 12 ranks/node this reproducibly killed 1-node XPU
        # smoke tests (signal 9, ~3-7 min after predictor construction
        # started, no traceback since SIGKILL can't be caught). Use the
        # REAL max_num_frames (== max(dataset_fpcs), e.g. 16) so T stays
        # small (16//2=8, mask ~5.3M elements) as the dataset guarantees.
        max_num_frames=max_num_frames,
        tubelet_size=tubelet_size,
        model_name=model_name,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_num_heads=pred_num_heads,
        pred_embed_dim=pred_embed_dim,
        action_embed_dim=action_embed_dim,
        pred_is_frame_causal=pred_is_frame_causal,
        use_extrinsics=use_extrinsics,
        n_embodiments=n_embodiments,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        use_pred_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_rope=use_rope,
        use_activation_checkpointing=use_activation_checkpointing,
        is_causal=is_causal,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
        encoder_version=cfgs_model.get("encoder_version"),
        encoder_family=cfgs_model.get("encoder_family"),
        n_output_distillation=cfgs_model.get("n_output_distillation"),
        residual_prediction=residual_prediction,
    )
    if _ckpt_every != 1:
        predictor.activation_checkpoint_every = _ckpt_every
        logger.info(
            f"[rank {rank}] VJEPA_AC_CKPT_EVERY={_ckpt_every}: predictor recomputes blocks i % {_ckpt_every} == 0 "
            f"(activation checkpointing {'ON' if use_activation_checkpointing else 'OFF -> knob inert'})"
        )
    logger.info(f"[rank {rank}] encoder+predictor built; deep-copying target_encoder...")
    target_encoder = copy.deepcopy(encoder)
    logger.info(f"[rank {rank}] target_encoder copied.")
    _mt("built + target copied")

    # -- Backbone unfreeze selection. MUST happen before init_opt (which builds
    # param groups from encoder.named_parameters() with no requires_grad filter)
    # and before any DDP/FSDP wrap (FSDP fixes flat-param layout at wrap time).
    unfreeze_info = select_trainable_encoder_params(
        encoder, unfreeze_last_n, train_final_norm=train_final_norm,
    )
    logger.info(f"[rank {rank}] encoder unfreeze: {unfreeze_info}")
    if unfreeze_last_n > 0 and ema is None:
        raise ValueError(
            "unfreeze_last_n > 0 requires optimization.ema=[m_start, m_end]. A trainable "
            "context encoder against a STATIC target diverges from it with nothing pulling "
            "them together, and the prediction loss then measures that drift rather than "
            "prediction quality. See app/vjepa_droid/unfreeze.py."
        )
    if unfreeze_last_n > 0 and dist_strategy == "hsdp":
        raise ValueError(
            "VJEPA_DIST_STRATEGY=hsdp with unfreeze_last_n > 0 is not supported yet: the EMA update "
            "(app/vjepa_droid/unfreeze.py EMAUpdater.step) crashed with a tensor-size mismatch "
            "(1664 vs 0) when the frozen blocks are ignored by FSDP and the rest are sharded. The "
            "frozen arm (unfreeze_last_n=0, no EMA) is validated under HSDP; the unfrozen arms are not. "
            "Use VJEPA_DIST_STRATEGY=ddp for them."
        )
    if unfreeze_last_n > 0 and enc_lr_scale >= 1.0:
        logger.warning(
            f"unfreeze_last_n={unfreeze_last_n} with enc_lr_scale={enc_lr_scale}: the "
            f"pretrained backbone will take the SAME lr as the freshly-initialized "
            f"predictor. The CPT encoder is this project's only downstream-validated "
            f"asset; a value well below 1.0 is strongly advised."
        )

    # -- Inverse-dynamics head (only built when its term is on, so the
    # parameter count and optimizer state are unchanged for existing configs).
    inv_dyn_head = None
    if inv_dyn_coeff > 0:
        inv_dyn_head = InverseDynamicsHead(
            embed_dim=encoder.embed_dim, action_dim=action_embed_dim,
        ).to(device)
        logger.info(
            f"[rank {rank}] inverse-dynamics head: embed_dim={encoder.embed_dim} "
            f"action_dim={action_embed_dim} coeff={inv_dyn_coeff}"
        )
    aux_lambda = Lambda_LinearWarmupHold(1.0, start_iter=aux_warmup_start, end_iter=aux_warmup_end)

    history_adapter = None
    if use_history_adapter:
        history_adapter = CausalHistoryAdapter(
            embed_dim=encoder.embed_dim, hidden_dim=cfgs_model.get("history_adapter_hidden_dim"),
        ).to(device)
    intact_head = None
    if intact_mode != "off":
        intact_head = INTACTInverseHead(
            embed_dim=encoder.embed_dim,
            action_dim=action_embed_dim,
            d_z=int(cfgs_model.get("intact_d_z", 512)),
            hidden_dim=int(cfgs_model.get("intact_hidden_dim", 1024)),
            n_queries=int(cfgs_model.get("intact_n_queries", 8)),
        ).to(device)
    for _head in (history_adapter, intact_head):
        if _head is not None and world_size > 1:
            for p in _head.parameters():
                torch.distributed.broadcast(p.data, src=0)
    # Heads outside DDP/FSDP: their gradients are averaged explicitly each step.
    aux_heads = [m for m in (inv_dyn_head, history_adapter, intact_head) if m is not None]

    if compile_model:
        logger.info("Compiling encoder, target_encoder, and predictor.")
        torch._dynamo.config.optimize_ddp = False
        encoder.compile()
        target_encoder.compile()
        predictor.compile()

    video_collator = torch.utils.data.default_collate
    transform = make_transforms(
        random_horizontal_flip=horizontal_flip,
        random_resize_aspect_ratio=ar_range,
        random_resize_scale=rr_scale,
        reprob=reprob,
        auto_augment=use_aa,
        motion_shift=motion_shift,
        crop_size=crop_size,
    )
    # Val windows must be deterministic across epochs/arms so val noise doesn't
    # swamp the signal — no augmentation, fixed seed downstream via probe_seed().
    val_transform = make_transforms(
        random_horizontal_flip=False,
        random_resize_aspect_ratio=(1.0, 1.0),
        random_resize_scale=(1.0, 1.0),
        reprob=0.0,
        auto_augment=False,
        motion_shift=False,
        crop_size=crop_size,
    )

    if dataset_type == "openh_ac" and init_ac_data is None:
        raise RuntimeError("dataset_type 'openh_ac' needs app/vjepa_droid/openh_ac.py, which is not in this repository")
    _init_data_fn = init_ac_data if dataset_type == "openh_ac" else init_data

    # -- init data-loaders/samplers
    (unsupervised_loader, unsupervised_sampler) = _init_data_fn(
            action_embed_dim=action_embed_dim,
        data_path=dataset_path,
        batch_size=batch_size,
        frames_per_clip=max_num_frames,
        tubelet_size=1,
        fps=fps,
        camera_views=camera_views,
        camera_frame=camera_frame,
        stereo_view=stereo_view,
        transform=transform,
        collator=video_collator,
        num_workers=num_workers,
        world_size=world_size,
        pin_mem=pin_mem,
        persistent_workers=persistent_workers,
        rank=rank,
        norm_stats_root=norm_stats_root,
        relative_state=relative_state,
        action_norm=action_norm,
        embodiment_ids=n_embodiments > 0,
        embodiment_id_map=embodiment_id_map,
    )
    # See _LOADER_KEEPALIVE at module top: without this the loader dies at
    # main()'s return and its worker-shutdown destructor runs before any exit
    # path we control.
    _LOADER_KEEPALIVE.append(unsupervised_loader)
    _dlen = len(unsupervised_loader)
    if ipe is None:
        ipe = _dlen
    logger.info(f"iterations per epoch/dataset length: {ipe}/{_dlen}")

    val_loader = None
    if val_dataset_path is not None and eval_freq > 0:
        (val_loader, val_sampler) = _init_data_fn(
            action_embed_dim=action_embed_dim,
            data_path=val_dataset_path,
            batch_size=batch_size,
            frames_per_clip=max_num_frames,
            tubelet_size=1,
            fps=fps,
            camera_views=camera_views,
            camera_frame=camera_frame,
            stereo_view=stereo_view,
            transform=val_transform,
            collator=video_collator,
            num_workers=min(1, num_workers),
            world_size=world_size,
            pin_mem=pin_mem,
            persistent_workers=False,
            rank=rank,
            shuffle=False,
            norm_stats_root=norm_stats_root,
            relative_state=relative_state,
            action_norm=action_norm,
            embodiment_ids=n_embodiments > 0,
            embodiment_id_map=embodiment_id_map,
        )
        _LOADER_KEEPALIVE.append(val_loader)
        logger.info(f"val dataset length: {len(val_loader)}")

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        enc_lr_scale=enc_lr_scale,
        iterations_per_epoch=ipe,
        anneal=anneal,
        warmup=warmup,
        num_epochs=num_epochs,
        mixed_precision=mixed_precision,
        dtype=dtype,
        device=device,
        betas=betas,
        eps=eps,
        freeze_encoder=freeze_encoder,
        lr_schedule=lr_schedule,
        extra_modules=[history_adapter, intact_head],
    )

    # The aux head is new parameters with no pretrained counterpart, so it gets
    # the predictor's (unscaled) lr rather than enc_lr_scale. Appended as its
    # own group so the WSD/WD schedulers treat it like the predictor.
    if inv_dyn_head is not None:
        optimizer.add_param_group(
            {"params": [p for n, p in inv_dyn_head.named_parameters()
                        if ("bias" not in n) and (len(p.shape) != 1)]}
        )
        optimizer.add_param_group(
            {"params": [p for n, p in inv_dyn_head.named_parameters()
                        if ("bias" in n) or (len(p.shape) == 1)],
             "WD_exclude": True, "weight_decay": 0}
        )

    if dist_strategy == "hsdp":
        from app.vjepa_2_1.hsdp import build_hsdp_mesh, wrap_hsdp

        _hsdp_mesh, _hsdp_nodes, _hsdp_lws = build_hsdp_mesh(world_size, device_type=device.type, logger=logger)
        # target_encoder MUST use the SAME mesh + policy so EMA _foreach ops
        # act on aligned shards.
        # Under a partial unfreeze the frozen blocks go in `ignored_modules`:
        # otherwise they share a flat-param unit with the trainable tail and
        # every step pays a FULL-model gradient buffer to reduce a PARTIAL-model
        # gradient (see wrap_hsdp's docstring; tests/test_hsdp_partial_unfreeze.py).
        _enc_ignored = encoder_ignored_modules(encoder, unfreeze_last_n)
        encoder = wrap_hsdp(
            encoder, _hsdp_mesh, requires_grad=unfreeze_last_n > 0, logger=logger,
            ignored_modules=_enc_ignored or None,
        )
        predictor = wrap_hsdp(predictor, _hsdp_mesh, requires_grad=True, logger=logger)
        target_encoder = wrap_hsdp(target_encoder, _hsdp_mesh, requires_grad=False, logger=logger)
    else:
        logger.info(f"[rank {rank}] DDP-wrapping trainable modules and target_encoder...")
        _ddp_kw = ddp_wrap_kwargs()  # {"bucket_cap_mb": 25} unless VJEPA_DDP_BUCKET_MB / _GRAD_AS_BUCKET_VIEW
        logger.info(f"[rank {rank}] DDP kwargs: {_ddp_kw}")
        # static_graph=True is only valid while the encoder never participates
        # in the backward. Once the tail trains, the graph has a real (and, with
        # frozen blocks, partially-unused) parameter set -- keep DDP honest.
        if unfreeze_last_n > 0:
            encoder = DistributedDataParallel(
                encoder, static_graph=False, find_unused_parameters=True, **_ddp_kw,
            )
            if maybe_register_bf16_compress(encoder):
                logger.info(f"[rank {rank}] DDP bf16_compress_hook registered on encoder (LOSSY comm, opt-in)")
        else:
            logger.info(
                f"[rank {rank}] encoder is fully frozen; leaving it outside DDP "
                "(DDP rejects modules with no trainable parameters)."
            )
        predictor = DistributedDataParallel(
            predictor, static_graph=False, find_unused_parameters=True, **_ddp_kw,
        )
        if os.environ.get("VJEPA_BF16_COMM") == "1" and os.environ.get("VJEPA_DDP_BF16_COMPRESS") != "1":
            logger.warning("VJEPA_BF16_COMM is ignored by the AC trainer; set VJEPA_DDP_BF16_COMPRESS=1 instead.")
        if maybe_register_bf16_compress(predictor):
            logger.info(f"[rank {rank}] DDP bf16_compress_hook registered on predictor (LOSSY comm, opt-in)")
        target_encoder = DistributedDataParallel(target_encoder)
        for p in target_encoder.parameters():
            p.requires_grad = False
        logger.info(f"[rank {rank}] DDP wrap done.")

    # -- training checkpoint: deserialized ONCE; pretrained init is skipped only when the
    # checkpoint provably overwrites every encoder/predictor/target_encoder key.
    _ck, _skip_pretrained = None, False
    if resume_path is not None:
        _ck = read_training_checkpoint(resume_path)
        _skip_pretrained, _why = checkpoint_restores_all_weights(_ck, encoder, predictor, target_encoder)
        logger.info(f"[rank {rank}] resume checkpoint coverage: {_why}")

    # -- looad pretrained weights
    if _skip_pretrained:
        logger.info(f"[rank {rank}] skipping pretrained init ({p_file}): full restore from {resume_path}")
    else:
        logger.info(f"[rank {rank}] loading pretrained checkpoint from {p_file}...")
        encoder, predictor, target_encoder = load_pretrained(
            r_path=p_file,
            encoder=encoder,
            predictor=predictor,
            context_encoder_key=context_encoder_key,
            target_encoder_key=target_encoder_key,
            target_encoder=target_encoder,
            load_predictor=load_predictor,
            load_encoder=load_encoder,
            strict=strict_pretrain,
        )
        logger.info(f"[rank {rank}] pretrained checkpoint loaded.")
    _mt("DDP-wrapped + pretrained loaded")
    _mt_block_hooks(encoder, "blocks", "enc")
    _mt_block_hooks(predictor, "predictor_blocks", "pred")

    start_epoch = 0
    resumed_ema_step = None
    # -- load training checkpoint
    if _ck is not None:
        # Aux head and EMA position are restored from the SAME deserialize (they reset
        # silently without it).
        _info = restore_training_checkpoint(
            _ck, encoder, predictor, target_encoder, opt=optimizer, scaler=scaler, inv_dyn_head=inv_dyn_head,
            r_path=resume_path,
        )
        for _name, _head in (("history_adapter", history_adapter), ("intact_head", intact_head)):
            if _head is not None:
                if _ck.get(_name) is None:
                    logger.warning(f"checkpoint has no {_name}: it starts from scratch")
                else:
                    _head.load_state_dict(_ck[_name])
        del _ck
        start_epoch = _info["epoch"]
        # HSDP writes optimizer state as per-rank sidecars beside the main file
        # (see save_checkpoint); the main checkpoint only ever holds opt=None there.
        if dist_strategy == "hsdp":
            if _info["optshard_generation"] is not None:
                load_optim_shard(optimizer, resume_path, _info["optshard_generation"], device)
            else:  # pre-generation checkpoint: legacy <path>.optshard_<rank>.pt sidecars
                from app.vjepa_2_1.hsdp import load_optim_shards

                load_optim_shards(optimizer, resume_path, logger=logger)
        resumed_ema_step = _info["ema_step"]
        _ck_unfreeze = _info["unfreeze_last_n"]
        if _ck_unfreeze is not None and _ck_unfreeze != unfreeze_last_n:
            logger.warning(
                f"checkpoint was written with unfreeze_last_n={_ck_unfreeze} but this run "
                f"uses {unfreeze_last_n}; the trainable parameter set has changed mid-chain."
            )
        for _ in range(start_epoch * ipe):
            scheduler.step()
            wd_scheduler.step()
    if ext.on:
        ext.event(
            "load_done", start_epoch=start_epoch, resumed=resume_path is not None, resume_source=resume_source,
            pretrained_skipped=_skip_pretrained,
        )

    # Per-step predictor forward count (ext metrics only). Hooked on the INNER module so it
    # counts real predictor executions through the DDP/FSDP wrapper; activation checkpointing
    # recomputes blocks, not the top-level forward, so it does not inflate the count.
    _pred_calls = [0]
    _positive_reused = [0]
    if ext.on:

        def _count_pred_call(_mod, _inp):
            _pred_calls[0] += 1

        getattr(predictor, "module", predictor).register_forward_pre_hook(_count_pred_call)

    def save_checkpoint(epoch, path, numbered_path=None):
        """Serialize ONCE and publish as `path` (+ `numbered_path`); see publish_checkpoint.

        The outcome is rank-agreed: every rank runs one tiny all_reduce(MAX) of its local
        failure flag (unconditionally), and on failure all ranks raise, after rank 0 drops a
        `.save_failed` marker that stops the launcher's chain from training a successor.
        """
        err, _pub, gen = None, {}, None
        if dist_strategy == "hsdp":
            from app.vjepa_2_1.hsdp import full_state_dict_context

            # Collective gathers: outside the try so every rank reaches them identically.
            with full_state_dict_context(encoder):
                enc_sd = encoder.state_dict()
            with full_state_dict_context(predictor):
                pred_sd = predictor.state_dict()
            with full_state_dict_context(target_encoder):
                tgt_sd = target_encoder.state_dict()
            # Per-rank Adam moments as shards under optshards/<generation>/, written by EVERY rank.
            # The main file records the generation, so latest.pt and e<N>.pt (and a superseded
            # e<N>.pt) each resolve to exactly the shards written with them, never a newer set.
            #
            # Why this is no longer optional: the chain scripts resubmit on the
            # hour, so a deferred optimizer state meant Adam restarted cold at
            # every link. beta2=0.999 needs ~1000 steps (>5 epochs at ipe=192)
            # to re-estimate the second moment, so a chained run spent much of
            # its budget on a cold optimizer. Harmless-ish while only the
            # predictor trained; actively destructive for a pretrained backbone,
            # which would take large mis-scaled steps at every resume.
            gen = new_generation(epoch, device)
            try:
                save_optim_shard(optimizer, folder, gen, pinned=numbered_path is not None)
            except Exception as e:
                err = e
            # All shards must be on disk before rank 0 publishes a main file that points at them.
            if agree_save_status(err, device) and err is None:
                err = RuntimeError("optimizer shard save failed on another rank")
        if rank == 0 and err is None:
            try:
                if dist_strategy == "hsdp":
                    save_dict = {
                        "encoder": enc_sd,
                        "predictor": pred_sd,
                        # Optimizer state spans two FSDP roots, so it cannot go in this
                        # shared file (only rank 0 writes it, and rank 0's local moments
                        # are wrong for every other rank -- worse than cold, because it
                        # looks warm). It lives in optshards/<generation>/r<rank>.pt instead.
                        "opt": None,
                        "optshard_generation": gen,
                        "dist_strategy": "hsdp",
                    }
                else:
                    save_dict = {
                        "encoder": encoder.state_dict(),
                        "predictor": predictor.state_dict(),
                        "opt": optimizer.state_dict(),
                    }
                save_dict.update({
                    "scaler": None if scaler is None else scaler.state_dict(),
                    "target_encoder": tgt_sd if dist_strategy == "hsdp" else target_encoder.state_dict(),
                    "epoch": epoch,
                    "loss": loss_meter.avg,
                    "batch_size": batch_size,
                    "world_size": world_size,
                    "lr": lr,
                    # Without these, an hourly-chained resume silently restarts the aux
                    # head from scratch and rewinds the EMA momentum ramp to m_start.
                    "inv_dyn_head": None if inv_dyn_head is None else inv_dyn_head.state_dict(),
                    "history_adapter": None if history_adapter is None else history_adapter.state_dict(),
                    "intact_head": None if intact_head is None else intact_head.state_dict(),
                    "residual_prediction": residual_prediction,
                    "intact_mode": intact_mode,
                    "ema_step": None if ema_updater is None else ema_updater.step_idx,
                    "unfreeze_last_n": unfreeze_last_n,
                    "shuffle_actions": shuffle_actions,
                    "blind_actions": blind_actions,
                    "act_rank_coherent": act_rank_coherent,
                })
                _pub = publish_checkpoint(save_dict, path, numbered_path)
                del save_dict
                logger.info(
                    f"saved epoch {epoch} -> {path} + {numbered_path} ({_pub['numbered_mode']}): "
                    f"{_pub['bytes'] / 2**30:.2f} GiB, serialize {_pub['save_s']:.1f}s, "
                    f"publish {_pub['publish_s']:.1f}s; superseded kept: {_pub['superseded_count']} "
                    f"({_pub['superseded_bytes'] / 2**30:.2f} GiB)"
                )
            except Exception as e:
                err = e
        if agree_save_status(err, device):
            msg = f"checkpoint save failed at epoch {epoch} ({path}, numbered={numbered_path}) on >=1 rank"
            logger.error(f"[rank {rank}] {msg}; local error: {err!r}")
            if rank == 0:
                try:
                    with open(os.path.join(folder, ".save_failed"), "w") as f:
                        f.write(f"{msg}\nrank0 error: {err!r}\n")
                except Exception:
                    pass
            ext.abort("save_failed", epoch=epoch)
            raise RuntimeError(f"{msg}; local error: {err!r}")
        if gen is not None and rank == 0:
            prune_optim_shard_generations(folder, keep=gen)
        return _pub

    def _prepare_clips(c):
        """[B,C,T,H,W] -> per-frame images for the encoder.

        Each frame is duplicated along T (`repeat(1,1,2,1,1)`) so the
        tubelet_size=2 Conv3d patch-embed emits one token group per RAW frame.
        Factored out of forward_target so the context and target encoders are
        provably fed identical input -- if these two ever diverge, the loss
        silently measures preprocessing skew rather than prediction error.
        """
        return c.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2).repeat(1, 1, 2, 1, 1)

    def _reshape_tokens(h):
        h = h.view(batch_size, max_num_frames, -1, h.size(-1)).flatten(1, 2)
        if normalize_reps:
            h = F.layer_norm(h, (h.size(-1),))
        return h

    def forward_target(c):
        with torch.no_grad():
            return _reshape_tokens(target_encoder(_prepare_clips(c)))

    def forward_context(c):
        """Trainable-encoder forward, WITH grad.

        This is the piece whose absence made the backbone unfreezable by flag:
        historically the predictor consumed the TARGET encoder's output, so no
        gradient could reach the context encoder no matter what requires_grad
        said. When unfreeze_last_n == 0 we deliberately return None and the
        caller reuses `h`, keeping the frozen path bit-identical to before
        (and avoiding a second 1.8B forward that would buy nothing).
        """
        if unfreeze_last_n <= 0:
            return None
        return _reshape_tokens(encoder(_prepare_clips(c)))

    # Optional phase-mark callback for the boundary INSIDE forward_predictions (teacher-forced
    # step done, rollout not started). Set only by train_step; validation leaves it None.
    _fp_mark = [None]

    def forward_predictions(z, actions, states, extrinsics, n_auto_steps):
        def _step_predictor(_z, _a, _s, _e):
            _z = predictor(_z, _a, _s, _e)
            if normalize_reps:
                _z = F.layer_norm(_z, (_z.size(-1),))
            return _z

        # -- one step of predictor with teacher forcing
        _z, _a, _s, _e = z[:, :-tokens_per_frame], actions, states[:, :-1], extrinsics[:, :-1]
        z_tf = _step_predictor(_z, _a, _s, _e)
        if _fp_mark[0] is not None:
            _fp_mark[0]("pred_tf_done")

        # -- full auto-regressive rollouts of predictor
        _z = torch.cat([z[:, :tokens_per_frame], z_tf[:, :tokens_per_frame]], dim=1)
        for n in range(1, n_auto_steps):
            _a = actions[:, : n + 1]
            if open_loop_ar:
                _s = states[:, :1].expand(-1, n + 1, -1)
                _e = extrinsics[:, :1].expand(-1, n + 1, -1)
            else:
                _s, _e = states[:, : n + 1], extrinsics[:, : n + 1]
            _z_nxt = _step_predictor(_z, _a, _s, _e)[:, -tokens_per_frame:]
            _z = torch.cat([_z, _z_nxt], dim=1)
        z_ar = _z[:, tokens_per_frame:]

        return z_tf, z_ar

    def loss_fn(z, h):
        _h = h[:, tokens_per_frame : z.size(1) + tokens_per_frame]
        return torch.mean(torch.abs(z - _h) ** loss_exp) / loss_exp

    @torch.no_grad()
    def run_validation(epoch):
        """Workstream 0: the load-bearing shuffled-action control.

        Three metrics per batch, averaged over the val set: val_jloss (1-step
        teacher-forced latent L1), val_sloss (k-step autoregressive rollout
        L1), val_sloss_shuffled (identical, but with the action sequence
        permuted across the batch). Delta = sloss_shuffled - sloss is the only
        number here that distinguishes "learned an action-conditioned world
        model" from "learned to extrapolate video and ignore the action
        tokens" -- a model with excellent sloss and Delta ~ 0 is a failure
        every other metric here reports as a success. Also logs a frozen-frame
        floor (predict z_t for all t+k); if sloss doesn't beat it, nothing
        else matters.
        """
        if val_loader is None:
            return
        encoder.eval()
        predictor.eval()
        jloss_m, sloss_m, sloss_shuf_m, frozen_m = (
            AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter(),
        )
        val_iter = iter(val_loader)
        for sample in val_iter:
            clips = sample[0].to(device, non_blocking=True)
            actions = sample[1].to(device, dtype=torch.float, non_blocking=True)
            states = sample[2].to(device, dtype=torch.float, non_blocking=True)
            extrinsics = sample[3].to(device, dtype=torch.float, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=mixed_precision):
                h = forward_target(clips)
                # Must mirror train_step: feed the predictor the CONTEXT
                # encoder's tokens when the backbone trains. Validating the
                # target path instead would report metrics for a model that is
                # not the one being trained -- and would look completely normal.
                z_in = forward_context(clips)
                if z_in is None:
                    z_in = h
                if history_adapter is not None:
                    z_in = history_adapter(z_in)
                val_predictor_actions = torch.zeros_like(actions) if blind_actions else actions
                z_tf, z_ar = forward_predictions(z_in, val_predictor_actions, states, extrinsics, val_auto_steps)
                jloss = loss_fn(z_tf, h)
                sloss = loss_fn(z_ar, h)

                # Shuffled-action control: permute the batch dim of the action
                # sequence only (states/extrinsics unchanged), forcing the
                # predictor to condition on another sample's actions. Must be
                # a DERANGEMENT (no index maps to itself): plain randperm is
                # the identity with probability 1/B! -- at B=1 it is ALWAYS
                # the identity (only one permutation exists at all), silently
                # making delta=sloss_shuffled-sloss exactly 0.0000 every time
                # regardless of whether the predictor uses action
                # conditioning. Caught on job 8807656's smoke test: bs=1
                # smoke config produced delta=0.0000 across all 12 ranks --
                # not because the model ignores actions, but because the
                # "shuffle" never perturbed anything. B=1 has no valid
                # derangement and is refused outright rather than silently
                # producing a meaningless delta.
                B = actions.size(0)
                if B < 2:
                    raise RuntimeError(
                        f"shuffled-action control requires batch_size >= 2 to form a "
                        f"derangement (got {B}); delta would be spuriously 0.0000"
                    )
                # Random cyclic shift by a nonzero offset: sigma(i) = (i + c) mod B
                # with c in [1, B-1]. Fixed-point-free by construction (sigma(i)=i
                # would require c%B==0, impossible for c in [1,B-1]) -- unlike
                # composing a random permutation with a shift, which does NOT
                # guarantee zero fixed points.
                c = int(torch.randint(1, B, (1,)).item())
                perm = (torch.arange(B, device=actions.device) + c) % B
                actions_shuf = actions[perm]
                _, z_ar_shuf = forward_predictions(z_in, actions_shuf, states, extrinsics, val_auto_steps)
                sloss_shuf = loss_fn(z_ar_shuf, h)

                # Frozen-frame floor: predict z_t for every t+k (no predictor).
                z0 = h[:, :tokens_per_frame].repeat(1, h.size(1) // tokens_per_frame, 1)
                frozen = loss_fn(z0[:, tokens_per_frame:], h)

            jloss_m.update(float(jloss))
            sloss_m.update(float(sloss))
            sloss_shuf_m.update(float(sloss_shuf))
            frozen_m.update(float(frozen))

        encoder.train()
        predictor.train()

        # DistributedSampler(shuffle=False) gives each rank a DISJOINT slice of
        # the val set; averaging only rank-local meters would silently report
        # one rank's partial slice as "the" val metric. All-reduce (sum,count)
        # so every rank logs the identical, true global average -- this is the
        # load-bearing Δ metric (§Verification.6's go/no-go), so it must not be
        # a per-rank artifact.
        def _global_avg(meter):
            t = torch.tensor([meter.sum, float(meter.count)], device=device, dtype=torch.float64)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
            return float(t[0] / t[1].clamp(min=1))

        jloss_avg = _global_avg(jloss_m)
        sloss_avg = _global_avg(sloss_m)
        sloss_shuf_avg = _global_avg(sloss_shuf_m)
        frozen_avg = _global_avg(frozen_m)

        delta = sloss_shuf_avg - sloss_avg
        # delta is the one load-bearing number in this function (see docstring)
        # and its true magnitude varies over orders of magnitude across
        # training -- an undertrained predictor barely uses the action tokens
        # yet (measured 2.4e-7 on a 10-iteration smoke checkpoint via a direct
        # probe against real val data/weights, job 8807656), while a converged
        # one should show a much larger, more visually-obvious delta. ANY
        # fixed-decimal format (%.4f, even %.7f) rounds a small-enough true
        # value to all-zeros, which reads identically to "the predictor
        # ignores actions" whether or not that's true -- %e sidesteps the
        # question of how many decimals are "enough" by always showing the
        # true order of magnitude. sloss/sloss_shuffled keep %.7f since their
        # absolute values matter more than delta's relative scale.
        logger.info(
            "[val epoch %d] jloss=%.4f sloss=%.7f sloss_shuffled=%.7f "
            "delta=%.3e frozen_floor=%.4f beats_floor=%s"
            % (epoch, jloss_avg, sloss_avg, sloss_shuf_avg, delta,
               frozen_avg, sloss_avg < frozen_avg)
        )
        return {
            "val_jloss": jloss_avg,
            "val_sloss": sloss_avg,
            "val_sloss_shuffled": sloss_shuf_avg,
            "val_delta": delta,
            "val_frozen_floor": frozen_avg,
        }

    logger.info("Initializing loader...")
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

    if clip_grad is not None:
        logger.info(f"gradient clipping enabled: clip_grad={clip_grad}")
    # Rank-symmetric step guard + end-of-step sequence (src/utils/step_guard.py). It
    # rejects non-finite loss / grads, or any rank's loss spike, on every rank together.
    # Both streaks abort on every rank at the same step. The spike breaker is the guard's
    # spike_streak: > MAX_REPEAT_COUNTS CONSECUTIVE spike rejections, reset on an
    # accepted step, non-finite skips not counted (the old step_count semantics). A
    # spike is the OR of per-rank k-sigma tests, a protocol choice whose rate grows with
    # world size. A keeps its schedule semantics: EMA on ACCEPTED steps only
    # (ema_on_reject=False), and the spike gate is epoch >= loss_reg_min_epoch.
    _step_guard = StepGuard(
        nonfinite_max_streak=int(os.environ.get("VJEPA_NONFINITE_MAX_STREAK", "20")),
        spike_max_streak=MAX_REPEAT_COUNTS,
        device=device,
    )
    _step_end = StepEnd(
        _step_guard,
        ema_on_reject=False,
        loss_reg_std_mult=loss_reg_std_mult,
        num_tracking_steps=loss_reg_num_tracking_steps,
        min_epoch=loss_reg_min_epoch,
        epoch_inclusive=True,
    )
    # Absolute iteration index, resumed correctly so the aux-term ramp and the
    # EMA momentum schedule continue where the previous chain link left off
    # rather than restarting at 0 every hourly resubmission.
    global_iter = start_epoch * ipe
    _unfreeze_checked = False
    ema_updater = None
    if ema is not None:
        # Prefer the checkpoint's own recorded EMA position over the
        # epoch-derived estimate: skipped steps mean the two can disagree, and
        # the recorded value is the one that actually happened.
        _ema_start = resumed_ema_step if resumed_ema_step is not None else global_iter
        ema_updater = EMAUpdater(ema, total_steps=int(ipe * num_epochs), start_step=_ema_start)
        logger.info(
            f"EMA target enabled: m {ema[0]} -> {ema[1]} over {int(ipe * num_epochs)} steps "
            f"(resuming at step {_ema_start})"
        )
    if inv_dyn_coeff > 0 or act_rank_coeff > 0:
        logger.info(
            f"kinematic aux losses: inv_dyn_coeff={inv_dyn_coeff} act_rank_coeff={act_rank_coeff} "
            f"(ramp {aux_warmup_start}->{aux_warmup_end} iters, negatives={act_rank_negatives})"
        )
    if act_rank_coeff > 0 and batch_size - 1 < act_rank_negatives:
        logger.warning(
            f"act_rank_negatives={act_rank_negatives} but per-rank batch_size={batch_size} "
            f"caps in-batch negatives at {batch_size - 1}. The ranking loss will sit near "
            f"ln({batch_size}) = {float(np.log(batch_size)):.5f} and carry little signal -- "
            f"at bs=2 that is a 1-in-2 choice. Rely on inv_dyn_coeff, or implement "
            f"cross-rank/banked negatives (see action_ranking_loss's docstring)."
        )
    # -- Positive reuse (WP4): the ranking loss's TRUE-action candidate is exactly forward_predictions'
    # teacher-forced z_tf (same z_in[:, :-tpf], predictor_actions, states[:, :-1], extrinsics[:, :-1],
    # same layer_norm, same autocast region), so it is scored from z_tf instead of a second identical
    # predictor forward. Only valid for a deterministic predictor (auto-disabled otherwise).
    # DEFAULT ON since 2026-12-20 (user decision, perf ledger "WP4 reuse TOST"): -24.7% step time;
    # 20-pair XPU test non-inferior on val_jloss/val_sloss/action sensitivity (the predeclared
    # two-sided TOST failed on val_jloss only on the reuse-better side, one control outlier).
    # Kill switch: VJEPA_AC_REUSE_POSITIVE=0 restores the separate positive forward.
    reuse_positive = os.environ.get("VJEPA_AC_REUSE_POSITIVE", "1") != "0"
    if act_rank_coeff > 0:
        _stoch = _stochastic_submodules(getattr(predictor, "module", predictor))
        if reuse_positive and _stoch:
            reuse_positive = False
            logger.warning(f"act_rank positive reuse OFF: stochastic predictor layers {_stoch[:4]}")
        logger.info(f"act_rank positive reuse: {'ON' if reuse_positive else 'OFF'}")
    if shuffle_actions:
        logger.warning(
            "VJEPA_AC_SHUFFLE_ACTIONS=1 -- TRAIN actions are permuted across the batch every "
            "step. This is the MATCHED-COMPUTE CONTROL arm; it is deliberately unable to learn "
            "action conditioning. Do not read its checkpoint as a world model."
        )
        if inv_dyn_coeff > 0 or act_rank_coeff > 0:
            raise ValueError(
                "VJEPA_AC_SHUFFLE_ACTIONS=1 with a kinematic aux loss enabled: both terms "
                "regress/rank against the SHUFFLED actions, so the control arm would be "
                "optimizing an objective that is not merely uninformative but actively wrong. "
                "Set inv_dyn_coeff and act_rank_coeff to 0 for the control arm."
            )
    if blind_actions:
        logger.warning(
            "VJEPA_AC_BLIND_ACTIONS=1 -- the predictor's action input is zeroed every step "
            "(token shape/position unchanged). This is the F11 action-blind baseline arm; "
            "it can still learn from video dynamics and from the aux losses' TRUE-action "
            "targets, it just cannot condition on which action produced a transition. "
            "Do not read its checkpoint as an action-conditioned world model."
        )
    if loss_reg_std_mult is not None:
        logger.info(
            f"loss-spike guard enabled: loss_reg_std_mult={loss_reg_std_mult} "
            f"num_tracking_steps={loss_reg_num_tracking_steps} min_epoch={loss_reg_min_epoch} "
            f"MAX_REPEAT_COUNTS={MAX_REPEAT_COUNTS}"
        )

    _first_step_logged = False
    _lab_stats = {"intact": float("nan"), "sadl_fexc": float("nan"), "sadl_fh": float("nan")}
    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d" % (epoch + 1))

        loss_meter = AverageMeter()
        jloss_meter = AverageMeter()
        sloss_meter = AverageMeter()
        iter_time_meter = AverageMeter()
        gpu_time_meter = AverageMeter()
        data_elapsed_time_meter = AverageMeter()

        for itr in range(ipe):
            itr_start_time = time.time()

            iter_retries = 0
            iter_successful = False
            while not iter_successful:
                try:
                    sample = next(loader)
                    iter_successful = True
                except StopIteration:
                    logger.info("Exhausted data loaders. Refreshing...")
                    unsupervised_sampler.set_epoch(epoch)
                    loader = iter(unsupervised_loader)
                except Exception as e:
                    NUM_RETRIES = 5
                    if iter_retries < NUM_RETRIES:
                        logger.warning(f"Encountered exception when loading data (num retries {iter_retries}):\n{e}")
                        iter_retries += 1
                        time.sleep(5)
                    else:
                        logger.warning(f"Exceeded max retries ({NUM_RETRIES}) when loading data. Skipping batch.")
                        raise e

            def load_clips():
                clips = sample[0].to(device, non_blocking=True)  # [B C T H W]
                actions = sample[1].to(device, dtype=torch.float, non_blocking=True)  # [B T-1 A]
                states = sample[2].to(device, dtype=torch.float, non_blocking=True)  # [B T A]
                extrinsics = sample[3].to(device, dtype=torch.float, non_blocking=True)  # [B T A]
                return (clips, actions, states, extrinsics)

            clips, actions, states, extrinsics = load_clips()
            if shuffle_actions:
                # Nonzero cyclic shift: fixed-point-free by construction, unlike
                # a random permutation which can map a row to itself (see the
                # same reasoning in run_validation's shuffled-action control).
                _B = actions.size(0)
                if _B < 2:
                    raise RuntimeError(
                        f"VJEPA_AC_SHUFFLE_ACTIONS=1 needs batch_size >= 2 to form a "
                        f"derangement (got {_B}); at B=1 the 'shuffle' is the identity "
                        f"and the control arm would silently be the treatment arm."
                    )
                _c = int(torch.randint(1, _B, (1,)).item())
                actions = actions[(torch.arange(_B, device=actions.device) + _c) % _B]
            # inv_dyn_loss/action_ranking_loss below read `actions` as their
            # TARGET, not as predictor input -- zero AFTER this point would
            # zero the aux-loss target too and silently turn both terms into
            # "recover zero", so this assignment must stay the only
            # consumer-facing effect: everything downstream of load_clips()
            # that is not the predictor's input sees the TRUE action.
            predictor_actions = torch.zeros_like(actions) if blind_actions else actions
            data_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0

            if sync_gc and (itr + 1) % GARBAGE_COLLECT_ITR_FREQ == 0:
                logger.info("Running garbage collection...")
                gc.collect()

            def train_step():
                _mem_peaks.start()  # ext on only: reset peak stats so the record holds THIS step's peak
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                # --

                phase_timer = PhaseTimer(enabled=_phase_timing)
                # Fine marks only when this step's phases will be resolved into the ext record;
                # the default path records exactly the legacy marks (no extra device events).
                _want = ext.want_phases() and phase_timer.enabled
                _fmark = phase_timer.mark if _want else _no_mark
                _pred_calls[0] = 0
                _positive_reused[0] = 0
                phase_timer.mark("start")
                _mt("step start")

                # Step 1. Forward — device-agnostic autocast so XPU/CUDA both
                # take the bf16 path (the CUDA-only autocast silently
                # disables autocast when CUDA is absent, tanking throughput).
                with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=mixed_precision):
                    h = forward_target(clips)
                    phase_timer.mark("fwd_target_done")
                    _mt("after fwd_target (no_grad)")
                    # The predictor's INPUT comes from the trainable context
                    # encoder (when unfrozen); its TARGET stays the no-grad
                    # target encoder's `h`. While frozen, z_in is h -- the two
                    # encoders are the same weights, so this is identical to
                    # the historical path at one forward instead of two.
                    z_in = forward_context(clips)
                    if z_in is None:
                        z_in = h
                    _fmark("ctx_enc_done")
                    if history_adapter is not None:
                        z_in = history_adapter(z_in)  # zero-initialised residual
                    _fp_mark[0] = _fmark if _want else None
                    z_tf, z_ar = forward_predictions(z_in, predictor_actions, states, extrinsics, auto_steps)
                    _fp_mark[0] = None
                    phase_timer.mark("fwd_context_done")
                    _mt("after fwd_context + predictor")
                    jloss = loss_fn(z_tf, h)
                    sloss = loss_fn(z_ar, h)
                    loss = jloss + sloss
                    _fmark("loss_main_done")

                    # -- Kinematics-targeting aux terms (off unless configured).
                    _lam = aux_lambda.value(global_iter)
                    idloss = torch.zeros((), device=device)
                    arloss = torch.zeros((), device=device)
                    if inv_dyn_head is not None and _lam > 0:
                        # Target, not predictor input -- recovers the TRUE action
                        # from the latent transition regardless of blind_actions,
                        # since inv_dyn_head never touches the predictor's
                        # action_encoder (see blind_actions comment above).
                        idloss = inverse_dynamics_loss(
                            inv_dyn_head, z_in, actions, tokens_per_frame,
                        )
                        loss = loss + inv_dyn_coeff * _lam * idloss
                    _fmark("inv_dyn_done")
                    _ar_calls = [0]
                    if act_rank_coeff > 0 and _lam > 0:
                        # One extra teacher-forced predictor step per candidate.
                        # The (shared) encoder forward is NOT repeated.
                        def _tf_predict(_acts, _states=None):
                            _st = states if _states is None else _states
                            _z, _s, _e = z_in[:, :-tokens_per_frame], _st[:, :-1], extrinsics[:, :-1]
                            _out = predictor(_z, _acts, _s, _e)
                            _out = F.layer_norm(_out, (_out.size(-1),)) if normalize_reps else _out
                            # action_ranking_loss scores the positive first, then each negative.
                            _ar_calls[0] += 1
                            _fmark("act_rank_pos_done" if _ar_calls[0] == 1 else "act_rank_neg_done")
                            return _out

                        if reuse_positive:
                            # z_tf IS _tf_predict(predictor_actions, states) (see reuse_positive).
                            # Not detached: the ranking gradient flows through it.
                            _ar_calls[0] = 1
                            _positive_reused[0] = 1
                            _fmark("act_rank_pos_done")

                        # predictor_actions, not actions: _tf_predict feeds its
                        # argument through the same action_encoder as the main
                        # forward_predictions call, so blind_actions must zero
                        # this path too or the arm leaks true actions into the
                        # predictor's shared weights via this loss's gradient.
                        # When blind, true/negative candidates become identical
                        # (both zeroed) and this term goes fully inert -- a
                        # stronger version of the bs=2 near-inert note in
                        # kinematic_losses.py, not a new failure mode.
                        arloss = action_ranking_loss(
                            _tf_predict, h, predictor_actions, tokens_per_frame,
                            n_negatives=act_rank_negatives, temperature=act_rank_temperature,
                            states=states if act_rank_coherent else None,
                            positive_prediction=z_tf if reuse_positive else None,
                        )
                        loss = loss + act_rank_coeff * _lam * arloss
                    _fmark("act_rank_done")

                    if intact_head is not None and intact_coeff > 0:
                        # shared: gradients reach the history adapter; detached: they stop at z_in
                        iloss, _ = intact_head.compute_loss(
                            h_hist=z_in if intact_mode == "shared" else z_in.detach(),
                            h_end=h.detach(),
                            actions=actions,
                            tokens_per_frame=tokens_per_frame,
                            goal_weight=intact_goal_weight,
                        )
                        loss = loss + intact_coeff * iloss
                        _lab_stats["intact"] = iloss.detach()
                    if sigreg_coeff > 0:
                        loss = loss + sigreg_coeff * sigreg_loss(z_tf)

                # Step 2. Backward & step. Branch on `scaler is not None`, NOT
                # `mixed_precision`: bf16 sets mixed_precision=True but has no
                # GradScaler (init_opt only builds one for fp16 -- bf16's
                # exponent range needs no loss scaling). Branching on
                # mixed_precision here crashes every bf16 run with
                # AttributeError: 'NoneType' object has no attribute 'scale'
                # (caught on job 8807581's XPU smoke test -- same class of bug
                # already fixed once in app/vjepa_2_1/train.py per
                # aurora-port-latent-ops-bugs).
                spike = False
                loss_val = float(loss)
                # -- Loss-spike backstop (opt-in, Stage 5 plan §3): a
                # sustained basin-transition (quaternion-normalization-
                # poisons-optimizer) rides well above a trailing healthy-loss
                # bound for MANY consecutive iterations once it lands in the
                # new basin, not just at onset -- so this is a circuit
                # breaker (RuntimeError past MAX_REPEAT_COUNTS consecutive
                # skips), not a mechanism that prevents the collapse. clip_grad
                # (below) is the actual bound on each step; this just turns a
                # silent collapse into a loud one before it burns more
                # node-hours.
                if loss_reg_std_mult is not None and _step_end.is_spike(loss_val, epoch):
                    meanval, stdval, max_bound = _step_end.last_bound
                    spike = True  # local evidence; the skip is decided globally below
                    logger.warning(
                        "loss-spike guard: loss %.4f above bound %.4f (mean %.4f + %s*std %.4f) "
                        "at epoch %d itr %d -- skipping step on ALL ranks"
                        % (loss_val, max_bound, meanval, loss_reg_std_mult, stdval, epoch + 1, itr)
                    )

                _mt("before backward")
                _fmark("bwd_start")
                try:
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                    else:
                        loss.backward()
                except torch.OutOfMemoryError:
                    if _MEMTRACE and int(os.environ.get("PALS_RANKID", "0")) == 0:
                        print("[MEMTRACE] OOM in backward; allocator summary:\n"
                              + torch.xpu.memory_summary(abbreviated=True), flush=True)
                    raise
                phase_timer.mark("backward_done")
                _mt("after backward")

                # First-step gate: a run configured to unfreeze but whose
                # encoder never receives gradient is INDISTINGUISHABLE from a
                # healthy run in the loss, the throughput and the checkpoint
                # size. Check once, loudly, rather than discovering it from a
                # bit-identity test after the node-hours are gone.
                nonlocal _unfreeze_checked
                if not _unfreeze_checked:
                    info = assert_unfreeze_is_live(
                        encoder, unfreeze_last_n, where=f"[rank {rank}] ",
                    )
                    logger.info(f"[rank {rank}] unfreeze liveness: {info}")
                    _unfreeze_checked = True

                _all_grad_params = [p for p in encoder.parameters() if p.grad is not None] + [
                    p for p in predictor.parameters() if p.grad is not None
                ]
                # The heads are not inside DDP/FSDP, so their grads are per-rank until averaged here.
                # Must precede the grad-norm log and clip_grad_norm_ below.
                if inv_dyn_head is not None:
                    average_head_grads(inv_dyn_head, world_size)
                    _all_grad_params += [p for p in inv_dyn_head.parameters() if p.grad is not None]
                for _head in (history_adapter, intact_head):
                    if _head is not None:
                        average_head_grads(_head, world_size)
                        _all_grad_params += [p for p in _head.parameters() if p.grad is not None]
                _fmark("head_sync_done")

                # -- Rank-symmetric step guard (WP2). The pre-WP2 guard was a local
                # `loss_val > max_bound` test. That is False for NaN, so the step was
                # taken with NaN grads (clip_grad cannot bound a NaN norm), and NaN then
                # entered trailing_losses, which made the bound NaN and the spike guard
                # dead for the rest of the run. Its all_reduce(MAX) also only ran when
                # loss_reg was configured. Now: local [bad_loss, bad_grad, spike] flags
                # go through ONE world all_reduce(MAX), run UNCONDITIONALLY on every rank,
                # after DDP's grad reduction and the head-grad average, and before
                # logging, clipping, the optimizer step or any skip/abort branch.
                # Spike ranks have already run the same backward as everyone else.
                # Added cost: one 3-int all_reduce per step. That is new when loss_reg is
                # off; with loss_reg on, it replaces the old one.
                # Runs only on a globally ACCEPTED step, inside StepEnd.step and before the
                # optimizer step. The decision is rank-agreed, so the HSDP clip's shard-group
                # collective stays matched.
                def _clip_and_log():
                    _fmark("guard_done")  # decision taken (accepted steps only reach here)
                    if dist_strategy != "hsdp" and _gn_mode != "legacy":
                        # WP7 opt-in: one host sync; 'reuse' logs clip_grad_norm_'s pre-clip norm.
                        _gn = clip_and_grad_norm(
                            _all_grad_params, clip_grad, log_now=log_grad_norm and (itr % log_freq == 0),
                            mode=_gn_mode, mark=_fmark,
                        )
                        if _gn is not None:
                            # same tag as legacy when the value IS the FP64 norm; 'clipret' = clip's own norm
                            _tag = "fp64" if (_gn_mode == "fp64" or clip_grad is None) else "clipret"
                            logger.info(
                                f"[grad-norm-calib] epoch={epoch + 1} itr={itr} pre_clip_grad_norm_{_tag}={_gn:.4f}"
                            )
                        _fmark("clip_done")
                        return
                    if log_grad_norm and (itr % log_freq == 0) and dist_strategy != "hsdp":
                        # float64 accumulation (clip-grad-norm-destroys-the-evidence):
                        # a naive fp32 norm-of-norms can overflow on wide layers well
                        # before any real instability, reporting a spurious inf.
                        with torch.no_grad():
                            _sq = sum(float(torch.linalg.vector_norm(p.grad.double()) ** 2) for p in _all_grad_params)
                        logger.info(f"[grad-norm-calib] epoch={epoch + 1} itr={itr} pre_clip_grad_norm_fp64={_sq ** 0.5:.4f}")
                    _fmark("gn_calib_done")

                    if clip_grad is not None:
                        if dist_strategy == "hsdp":
                            # FSDP grads are per-rank SHARDS: torch's clip would use each rank's local shard norm
                            # (measured 0.61..1.15 vs a true global 2.568 on one node). Use the true global norm:
                            # shard-group-summed sharded sq-norms + the replicated head counted once.
                            _sharded_g = [p for p in encoder.parameters() if p.grad is not None] + [
                                p for p in predictor.parameters() if p.grad is not None
                            ]
                            _repl_g = [p for m in aux_heads for p in m.parameters() if p.grad is not None]
                            _gn = clip_grad_norm_hsdp(
                                _sharded_g, _repl_g, clip_grad, shard_group=_hsdp_mesh["shard"].get_group()
                            )
                            if log_grad_norm and (itr % log_freq == 0):
                                logger.info(f"[grad-norm-calib] epoch={epoch + 1} itr={itr} pre_clip_grad_norm_fp64={_gn:.4f}")
                        else:
                            torch.nn.utils.clip_grad_norm_(_all_grad_params, max_norm=clip_grad)
                    _fmark("clip_done")

                # StepEnd.step = guard decide -> clip (accepted only) -> apply -> zero_grad.
                # It never calls scaler.step() on a globally rejected step, and FP16
                # back-off is applied identically on every rank (StepGuard.apply).
                # fp16 only, ext only (get_scale() is a host sync): an ACCEPTED step whose
                # scale still dropped means GradScaler itself skipped the update.
                _scale0 = scaler.get_scale() if (scaler is not None and ext.on) else None
                _dec = _step_end.step(
                    loss=loss_val,
                    params=_all_grad_params,
                    spike=spike,
                    optimizer=optimizer,
                    scaler=scaler,
                    clip_fn=_clip_and_log,
                    context=f"(epoch={epoch + 1} itr={itr} rank={rank})",
                )
                run_step = not _dec.reject
                _scaler_skipped = bool(run_step and _scale0 is not None and scaler.get_scale() < _scale0)
                _guard_flags = (bool(_dec.bad_loss), bool(_dec.bad_grad), bool(_dec.spike))
                if _dec.nonfinite and (rank == 0 or _dec.local[0] or _dec.local[1]):
                    logger.warning(
                        "NON-FINITE guard FIRED epoch=%d itr=%d rank=%d local(bad_loss,bad_grad,spike)=%s "
                        "global(bad_loss,bad_grad)=(%s,%s) loss=%s -- SKIPPING step on ALL ranks "
                        "(no EMA update; LR/WD schedule still advances)"
                        % (epoch + 1, itr, rank, _dec.local, _dec.bad_loss, _dec.bad_grad, loss_val)
                    )
                phase_timer.mark("opt_step_done")
                _mt("after opt step")

                # -- EMA target update, AFTER a successful optimizer step only.
                # Skipping it on a skipped step keeps the target from tracking a
                # student state that was rejected as a loss spike.
                # SCHEDULE SEMANTICS (preserved by WP2; it differs from the P trainer):
                # LR/WD follow ATTEMPTED steps (they step at the top of train_step), while
                # the EMA position follows ACCEPTED steps only (ema_updater's counter does
                # not advance on a rejected step).
                # StepEnd.finish: EMA per policy (accepted only), then spike-history
                # bookkeeping (accepted + finite losses only).
                _m = _step_end.finish(
                    _dec,
                    loss_val,
                    ema_fn=(lambda: ema_updater.step(encoder, target_encoder)) if ema_updater is not None else None,
                )
                _m = -1.0 if _m is None else _m
                phase_timer.mark("ema_done")

                # Periodic embedding-health (SADL) moments; every rank enters on the same step.
                if health_every_steps > 0 and (global_iter == 0 or (global_iter + 1) % health_every_steps == 0):
                    with torch.no_grad():
                        toks = sample_strided_patch_tokens(z_tf.detach(), k=16)
                        g_sx, g_sxx, g_nt = reduce_sadl_moments(
                            toks.sum(dim=0), toks.T @ toks, float(toks.shape[0]), world_size
                        )
                        sm = sadl_from_moments(g_sx, g_sxx, g_nt)
                    _lab_stats["sadl_fexc"], _lab_stats["sadl_fh"] = sm["sadl_fexc"], sm["sadl_fh"]

                # Legacy CSV columns keep their exact outer boundaries (formerly adjacent pairs
                # via to_dict(); finer marks now sit between them, so resolve them as spans).
                # Fine phases ride the SAME single device sync, only when ext wants them.
                _pairs = [(f"{a}->{b}", a, b) for a, b in _LEGACY_PHASES]
                if _want:
                    _pairs += _FINE_PHASES
                _sp = phase_timer.spans(_pairs, default=None) if phase_timer.enabled else {}
                phases = {k: v for k, v in _sp.items() if v is not None and "->" in k}
                ext_phases = None
                if _want:
                    ext_phases = {k: v for k, v in _sp.items() if "->" not in k}
                    # Absent work is null, not a ~0 ms span between adjacent marks.
                    if inv_dyn_head is None or _lam <= 0:
                        ext_phases["inv_dyn"] = None
                    if not (act_rank_coeff > 0 and _lam > 0):
                        for _k in ("act_rank", "act_rank_pos", "act_rank_neg", "act_rank_tail"):
                            ext_phases[_k] = None
                    elif _positive_reused[0]:
                        ext_phases["act_rank_pos"] = None  # no positive forward ran
                    if not aux_heads:
                        ext_phases["head_grad_sync"] = None
                ext_counts = {
                    "predictor_calls": _pred_calls[0],
                    "positive_reused": _positive_reused[0],
                    "microbatches": 1,
                }

                return (
                    loss_val,
                    float(jloss),
                    float(sloss),
                    float(idloss),
                    float(arloss),
                    _m,
                    _new_lr,
                    _new_wd,
                    phases,
                    run_step,
                    ext_phases,
                    ext_counts,
                    _scaler_skipped,
                    _guard_flags,
                )

            try:
                (
                    loss,
                    jloss,
                    sloss,
                    idloss,
                    arloss,
                    _m,
                    _new_lr,
                    _new_wd,
                    phases,
                    run_step,
                    ext_phases,
                    ext_counts,
                    _scaler_skipped,
                    _guard_flags,
                ), gpu_etime_ms = gpu_timer(train_step)
            except StepGuardAbort as _e:
                # Synchronized guard abort (non-finite or spike streak; identical on every rank).
                ext.abort("step_guard", epoch=epoch + 1, itr=itr, message=str(_e)[:200])
                raise
            _step_t1 = time.time()
            global_iter += 1
            iter_elapsed_time_ms = (time.time() - itr_start_time) * 1000.0
            # Ext record on EVERY attempted step (after iter-time is taken, so the legacy column
            # never includes this write). epoch is 1-based to join with log_r<rank>.csv rows.
            # t0 = iteration start INCLUDING the data load (shared contract). Rejections: the
            # GLOBAL guard decision flags (WP2 StepGuard), or (fp16) GradScaler skipping an
            # accepted update.
            if not run_step:
                _reject = tuple(r for r, f in zip(("nonfinite_loss", "nonfinite_grad", "spike"), _guard_flags) if f)
                _reject = _reject or ("other:unclassified",)
            else:
                _reject = ("other:scaler_skip",) if _scaler_skipped else ()
            ext.step(
                epoch=epoch + 1, itr=itr, accepted=not _reject, reject=_reject,
                clips_local=clips.size(0), t0=itr_start_time, t1=_step_t1,
                physical_batch=batch_size, true_accum=1,
                lr=float(_new_lr), wd=float(_new_wd),
                ema_m=float(_m) if (ema_updater is not None and run_step) else None,
                phases=ext_phases, counts=ext_counts, **_mem_peaks.fields(),
            )
            if not _first_step_logged:
                ext.event("first_step", epoch=epoch + 1, itr=itr)
                _first_step_logged = True
            loss_meter.update(loss)
            jloss_meter.update(jloss)
            sloss_meter.update(sloss)
            iter_time_meter.update(iter_elapsed_time_ms)
            gpu_time_meter.update(gpu_etime_ms)
            data_elapsed_time_meter.update(data_elapsed_time_ms)

            phase_fwd_target = phases.get("start->fwd_target_done", -1)
            phase_fwd_context = phases.get("fwd_target_done->fwd_context_done", -1)
            phase_backward = phases.get("fwd_context_done->backward_done", -1)
            phase_opt_step = phases.get("backward_done->opt_step_done", -1)
            phase_ema = phases.get("opt_step_done->ema_done", -1)
            l0_free_mib, l0_ext_mib = _xpu_mem_probe(device)

            # -- Logging
            def log_stats():
                _lab_values = [float(_lab_stats["intact"])] if intact_mode != "off" else []
                if health_every_steps > 0:
                    _lab_values += [_lab_stats["sadl_fexc"], _lab_stats["sadl_fh"]]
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
                    l0_free_mib,
                    l0_ext_mib,
                    jloss,
                    sloss,
                    idloss,
                    arloss,
                    _m,
                    *_lab_values,
                )
                if (itr % log_freq == 0) or (itr == ipe - 1) or np.isnan(loss) or np.isinf(loss) or not run_step:
                    _mem = (
                        _mem_peaks.max_allocated_since_start() if _mem_peaks.on  # per-step resets under ext
                        else torch.xpu.max_memory_allocated() if device.type == "xpu"
                        else torch.cuda.max_memory_allocated() if device.type == "cuda"
                        else 0
                    )
                    logger.info(
                        "[%d, %5d]%s loss: %.3f [%.2f, %.2f] "
                        "[wd: %.2e] [lr: %.2e] "
                        "[mem: %.2e] "
                        "[l0free: %.0f] [l0ext: %.0f] "
                        "[iter: %.1f ms] "
                        "[gpu: %.1f ms] "
                        "[data: %.1f ms]"
                        % (
                            epoch + 1,
                            itr,
                            "" if run_step else " [SKIPPED]",
                            loss_meter.avg,
                            jloss_meter.avg,
                            sloss_meter.avg,
                            _new_wd,
                            _new_lr,
                            _mem / 1024.0**2,
                            l0_free_mib,
                            l0_ext_mib,
                            iter_time_meter.avg,
                            gpu_time_meter.avg,
                            data_elapsed_time_meter.avg,
                        )
                    )

            log_stats()
            assert not np.isnan(loss), "loss is nan"

        # -- Validation (workstream 0)
        if eval_freq > 0 and val_loader is not None and ((epoch + 1) % eval_freq == 0):
            ext.event("val_start", epoch=epoch + 1)
            run_validation(epoch + 1)
            ext.event("val_done", epoch=epoch + 1)

        # -- Save Checkpoint
        logger.info("avg. loss %.3f" % loss_meter.avg)
        # -- Save Last
        if epoch % CHECKPOINT_FREQ == 0 or epoch == (num_epochs - 1):
            ext.event("save_start", epoch=epoch + 1)
            # e<epoch>.pt (0-indexed name) holds epoch+1; serialized once with latest.pt.
            save_every_path = None
            if save_every_freq > 0 and epoch % save_every_freq == 0:
                save_every_path = os.path.join(folder, f"e{epoch}.pt")
            _pub = save_checkpoint(epoch + 1, latest_path, save_every_path)
            ext.event("save_done", epoch=epoch + 1, **_pub)  # bytes/save_s/publish_s on rank 0 only

    ext.close()  # writes the "teardown" event; no-op when ext metrics are off
