# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
# On CUDA we pin one GPU per process via CUDA_VISIBLE_DEVICES. On Aurora/XPU
# the launcher (app/main_dist_aurora) already pins a single tile per rank via
# ZE_AFFINITY_MASK before import, so we must NOT set CUDA_VISIBLE_DEVICES there.
try:
    local_rank = os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID"))
    _xpu_pinned = bool(os.environ.get("ZE_AFFINITY_MASK"))
    if local_rank is not None and not _xpu_pinned:
        os.environ["CUDA_VISIBLE_DEVICES"] = local_rank
except Exception:
    pass

import contextlib
import json
import logging
import math
import pprint
import time
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from evals.video_classification_frozen.models import encoder_block_list, init_module
from evals.video_classification_frozen.utils import make_transforms
from src.datasets.backbone_feature_cache import make_backbone_feature_cache, read_cache_pooled
from src.datasets.data_manager import init_data
from src.models.attentive_pooler import AttentiveClassifier
from src.utils.checkpoint_loader import (
    load_encoder_state_dict,
    robust_checkpoint_loader,
    strip_encoder_prefixes,
)
from src.utils.distributed import AllReduce, init_distributed
from src.utils.logging import AverageMeter, CSVLogger
from src.utils.probe_seed import probe_seed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

_GLOBAL_SEED = probe_seed()
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
logger.warning("PROBE SEED = %d (VJEPA_PROBE_SEED=%s)",
               _GLOBAL_SEED, os.environ.get("VJEPA_PROBE_SEED", "<unset, default 0>"))
torch.backends.cudnn.benchmark = True

pp = pprint.PrettyPrinter(indent=4)


def unwrap_module(module):
    return module.module if isinstance(module, DistributedDataParallel) else module


class _MultiHeadModule(torch.nn.Module):
    """Holds the N probe heads (an LR sweep) in one module so a SINGLE DDP wrap
    covers all of them. Its forward returns the per-head outputs as a list,
    matching the old `[c(x) for c in classifiers]` shape.

    Why: each head was previously its own DistributedDataParallel module, so a
    training step ran N serialized backward passes and N separate gradient
    all-reduces. Profiling (job 8654575) showed backward = 97% of iter time,
    dominated by that per-head grad-allreduce across 24 ranks. Wrapping the heads
    in one DDP module + summing the losses for ONE backward collapses N reduce
    passes into one bucketed reduce over all heads' grads. Numerically identical
    (independent params, summed loss = per-head loss for each head's grads).
    """

    def __init__(self, heads):
        super().__init__()
        self.heads = torch.nn.ModuleList(heads)

    def __len__(self):
        return len(self.heads)

    def __getitem__(self, i):
        return self.heads[i]

    def __iter__(self):
        return iter(self.heads)

    def forward(self, x):
        return [head(x) for head in self.heads]


def is_main_process():
    return (
        (not torch.distributed.is_available())
        or (not torch.distributed.is_initialized())
        or torch.distributed.get_rank() == 0
    )


def maybe_sync(device, enabled):
    if not enabled:
        return
    dev = str(device)
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif dev.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize(device)


def max_mem_mb(device):
    """Peak allocated memory in MiB for the active accelerator, 0.0 on CPU."""
    dev = str(device)
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024.0**2
    if dev.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.xpu.max_memory_allocated() / 1024.0**2
    return 0.0


def _compute_metrics(preds, labels, num_classes):
    """Sklearn-free per-class precision/recall/F1 + macro/weighted.

    Mirrors `per_class_metrics` in eval_perclass_f1.py so training-time
    numbers line up with the standalone evaluator. Returns a dict with
    scalar keys 'accuracy', 'macro_f1', 'weighted_f1', 'macro_recall'.
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if preds.size:
        # Vectorised confusion-matrix accumulation.
        valid = (labels >= 0) & (labels < num_classes) & (preds >= 0) & (preds < num_classes)
        if valid.any():
            np.add.at(cm, (labels[valid], preds[valid]), 1)

    tp = np.diag(cm).astype(np.float64)
    pred_sum = cm.sum(axis=0).astype(np.float64)
    true_sum = cm.sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred_sum > 0, tp / pred_sum, 0.0)
        recall = np.where(true_sum > 0, tp / true_sum, 0.0)
        f1 = np.where((precision + recall) > 0,
                      2 * precision * recall / (precision + recall), 0.0)
    accuracy = tp.sum() / max(cm.sum(), 1)
    macro_f1 = float(f1.mean())
    weighted_f1 = float((f1 * true_sum).sum() / max(true_sum.sum(), 1))
    macro_recall = float(recall.mean())
    return {
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_recall": macro_recall,
    }


_CPU_GATHER_PG = None
_CPU_GATHER_PG_INIT = False


def _cpu_gather_group():
    """Lazily create (once) a gloo process group for CPU-side collectives.

    The main PG is xccl (XPU/oneCCL), whose all_gather corrupts on the live
    probe's epoch-end gather. gloo runs collectives on CPU over TCP and is
    reliable for these tiny once-per-epoch gathers. Falls back to the default
    (xccl) group if gloo can't be created, so single-backend setups still run.
    """
    global _CPU_GATHER_PG, _CPU_GATHER_PG_INIT
    if _CPU_GATHER_PG_INIT:
        return _CPU_GATHER_PG
    _CPU_GATHER_PG_INIT = True
    try:
        _CPU_GATHER_PG = torch.distributed.new_group(backend="gloo")
        logger.info("created gloo side-group for CPU epoch-end gathers")
    except Exception as e:
        logger.warning(
            f"could not create gloo group ({e}); falling back to default PG for "
            "epoch-end gathers (may hit the xccl all_gather corruption)"
        )
        _CPU_GATHER_PG = None  # None -> default group
    return _CPU_GATHER_PG


def _gather_1d_int(arr_np, device):
    """Robustly all-gather a variable-length 1-D int array across ranks.

    Uses FIXED-SHAPE tensor collectives (all_gather of padded int64 tensors)
    instead of all_gather_object. On Aurora oneCCL/XPU, all_gather_object
    (pickle-over-collective) CORRUPTS large Python-object payloads -> the probe
    crashes at the epoch-end gather with
        _pickle.UnpicklingError: invalid load key, '\x00'
    once the per-rank pred array grows (e.g. the live/augmented path with
    sequence_labels). Padding to the global-max length and gathering fixed-size
    tensors avoids the object path entirely and is what oneCCL handles reliably.
    Returns the concatenated array (in rank order) on ALL ranks.
    """
    # Gather on CPU via a gloo side-group, NOT the XPU/xccl main group. The
    # fixed-shape xccl all_gather (even of a tiny [1] length tensor) returns
    # CORRUPTED values on Aurora's live probe path -> garbage maxlen ->
    # "Storage size calculation overflowed". Confirmed with a diagnostic guard:
    # ranks that sent 0 came back as identical garbage (6698...833) across slots,
    # i.e. the oneCCL collective itself is broken here, not a stream race (a
    # torch.xpu.synchronize before it did NOT help). The cached path stays under
    # whatever triggers it. This op is tiny + once/epoch, so routing it through
    # CPU/gloo is free and sidesteps the oneCCL bug entirely.
    # See memory: xpu-allgatherobject-corrupts (this is the same class, now hit
    # even by the fixed-shape tensor path).
    pg = _cpu_gather_group()
    t = torch.as_tensor(np.asarray(arr_np).reshape(-1), dtype=torch.int64, device="cpu")
    n_local = int(t.numel())
    ws = torch.distributed.get_world_size(group=pg)
    # 1) gather per-rank lengths (fixed shape [1]) on CPU/gloo.
    n = torch.tensor([n_local], dtype=torch.int64, device="cpu")
    lens = [torch.zeros(1, dtype=torch.int64, device="cpu") for _ in range(ws)]
    torch.distributed.all_gather(lens, n, group=pg)
    lens = [int(x.item()) for x in lens]
    maxlen = max(lens) if lens else 0
    # Guard kept as a tripwire: if even gloo returns garbage, fail loudly.
    if maxlen < n_local or maxlen < 0 or maxlen > (1 << 34):
        raise RuntimeError(
            f"_gather_1d_int: corrupt lengths from all_gather: "
            f"local_numel={n_local}, gathered lens={lens}"
        )
    # 2) pad to global max, gather fixed-size [maxlen] CPU tensors on gloo.
    if n_local < maxlen:
        t = torch.cat([t, torch.zeros(maxlen - n_local, dtype=torch.int64)])
    bufs = [torch.zeros(maxlen, dtype=torch.int64, device="cpu") for _ in range(ws)]
    torch.distributed.all_gather(bufs, t, group=pg)
    # 3) trim each rank's buffer back to its real length, concat in rank order.
    parts = [bufs[r][: lens[r]].numpy() for r in range(ws)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def _gather_preds_labels(preds_np, labels_np, world_size, rank):
    """All-gather per-rank numpy arrays of preds/labels onto every rank.

    Returns concatenated (preds, labels) on rank 0, and (None, None) on others.
    Uses fixed-shape tensor all_gather (see _gather_1d_int) — NOT
    all_gather_object, which corrupts large payloads on Aurora XPU/oneCCL.
    """
    if world_size <= 1 or not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return preds_np, labels_np
    # device for the collective: prefer the current XPU/CUDA device.
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        dev = torch.device("xpu:0")
    elif torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    else:
        dev = torch.device("cpu")
    all_preds = _gather_1d_int(preds_np, dev)
    all_labels = _gather_1d_int(labels_np, dev)
    if rank == 0:
        return all_preds, all_labels
    return None, None


def _gather_2d_float(arr_np, num_cols, world_size, rank):
    """All-gather variable-row [N_local, num_cols] float32 arrays on CPU/gloo."""
    arr_np = np.asarray(arr_np, dtype=np.float32).reshape(-1, num_cols)
    if world_size <= 1 or not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return arr_np
    pg = _cpu_gather_group()
    ws = torch.distributed.get_world_size(group=pg)
    t = torch.as_tensor(arr_np.reshape(-1), dtype=torch.float32, device="cpu")
    n_local = int(t.numel())
    n = torch.tensor([n_local], dtype=torch.int64, device="cpu")
    lens = [torch.zeros(1, dtype=torch.int64, device="cpu") for _ in range(ws)]
    torch.distributed.all_gather(lens, n, group=pg)
    lens = [int(x.item()) for x in lens]
    maxlen = max(lens) if lens else 0
    if n_local < maxlen:
        t = torch.cat([t, torch.zeros(maxlen - n_local, dtype=torch.float32)])
    bufs = [torch.zeros(maxlen, dtype=torch.float32, device="cpu") for _ in range(ws)]
    torch.distributed.all_gather(bufs, t, group=pg)
    if rank != 0:
        return None
    parts = [bufs[r][: lens[r]].numpy().reshape(-1, num_cols) for r in range(ws)]
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, num_cols), dtype=np.float32)


def _compute_ovr_map(probs, labels, num_classes):
    """Exact one-vs-rest macro mAP."""
    from sklearn.metrics import average_precision_score

    valid = (labels >= 0) & (labels < num_classes)
    probs, labels = probs[valid], labels[valid]
    if labels.size == 0:
        return 0.0
    aps = []
    for c in range(num_classes):
        y_true = (labels == c).astype(np.int64)
        if y_true.sum() == 0:
            continue
        aps.append(float(average_precision_score(y_true, probs[:, c])))
    return float(np.mean(aps)) if aps else 0.0


def adapt_state_dict_for_model(model, state_dict):
    model_keys = list(model.state_dict().keys())
    ckpt_keys = list(state_dict.keys())

    if not model_keys or not ckpt_keys:
        return state_dict

    model_has_module_prefix = all(k.startswith("module.") for k in model_keys)
    ckpt_has_module_prefix = all(k.startswith("module.") for k in ckpt_keys)

    if ckpt_has_module_prefix and not model_has_module_prefix:
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    if model_has_module_prefix and not ckpt_has_module_prefix:
        return {f"module.{k}": v for k, v in state_dict.items()}
    return state_dict


def main(args_eval, resume_preempt=False):

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- VAL ONLY
    val_only = args_eval.get("val_only", False)
    if val_only:
        logger.info("VAL ONLY")

    # -- EXPERIMENT
    pretrain_folder = args_eval.get("folder", None)
    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt
    eval_tag = args_eval.get("tag", None)
    num_workers = args_eval.get("num_workers", 12)

    # -- PRETRAIN
    args_pretrain = args_eval.get("model_kwargs")
    checkpoint = args_pretrain.get("checkpoint")
    module_name = args_pretrain.get("module_name")
    args_model = args_pretrain.get("pretrain_kwargs")
    args_wrapper = args_pretrain.get("wrapper_kwargs")

    args_exp = args_eval.get("experiment")

    # -- CLASSIFIER
    args_classifier = args_exp.get("classifier")
    classifier_name = args_classifier.get("name", "attentive")
    num_probe_blocks = args_classifier.get("num_probe_blocks", 1)
    num_heads = args_classifier.get("num_heads", 16)

    # -- DATA
    args_data = args_exp.get("data")
    dataset_type = args_data.get("dataset_type", "VideoDataset")
    num_classes = args_data.get("num_classes")
    sequence_labels = args_data.get("sequence_labels", False)
    class_weights = args_data.get("class_weights", None)
    train_data_path = [args_data.get("dataset_train")]
    val_data_path = [args_data.get("dataset_val")]
    train_cache_root = args_data.get("train_cache_root", None)
    val_cache_root = args_data.get("val_cache_root", None)
    cache_num_workers = args_data.get("cache_num_workers", 1)
    cache_require_complete = args_data.get("cache_require_complete", True)
    # Low-shot probing: keep a deterministic random `train_frac` fraction of the TRAIN
    # set (val always full). Applies to both the live and cached train dataloaders.
    train_frac = args_data.get("train_frac", 1.0)
    subset_seed = args_data.get("subset_seed", 0)
    resolution = args_data.get("resolution", 224)
    num_segments = args_data.get("num_segments", 1)
    frames_per_clip = args_data.get("frames_per_clip", 16)
    frame_step = args_data.get("frame_step", 4)
    duration = args_data.get("clip_duration", None)
    num_views_per_segment = args_data.get("num_views_per_segment", 1)
    normalization = args_data.get("normalization", None)
    # Predict-on-subwindow variant: when set to [s, e] the trainer keeps the
    # full clip sequence flowing through the head (so the temporal head sees
    # the same causal context as the unrestricted run) but slices both
    # `outputs[:, s:e, :]` and `labels[:, s:e]` BEFORE the loss / smoothing /
    # accuracy / F1 pipeline. Default None preserves every existing config.
    supervise_token_range = args_data.get("supervise_token_range", None)
    if supervise_token_range is not None:
        if not sequence_labels:
            raise ValueError(
                "supervise_token_range requires experiment.data.sequence_labels=true"
            )
        if (
            not isinstance(supervise_token_range, (list, tuple))
            or len(supervise_token_range) != 2
        ):
            raise ValueError(
                f"supervise_token_range must be [start, end], got {supervise_token_range!r}"
            )
        _stok, _etok = int(supervise_token_range[0]), int(supervise_token_range[1])
        _ttot = int(num_segments) * (int(frames_per_clip) // 2)
        if not (0 <= _stok < _etok <= _ttot):
            raise ValueError(
                f"supervise_token_range=[{_stok},{_etok}] out of bounds for "
                f"num_segments*frames_per_clip//2={_ttot}"
            )
        supervise_token_range = (_stok, _etok)
        logger.info(
            "supervise_token_range=[%d,%d] applied (T %d -> %d)",
            _stok, _etok, _ttot, _etok - _stok,
        )

    # -- OPTIMIZATION
    args_opt = args_exp.get("optimization")
    batch_size = args_opt.get("batch_size")
    num_epochs = args_opt.get("num_epochs")
    use_bfloat16 = args_opt.get("use_bfloat16")
    profile_timing = args_opt.get("profile_timing", False)
    profile_log_interval = args_opt.get("profile_log_interval", 10)
    profile_warmup_iters = args_opt.get("profile_warmup_iters", 5)
    profile_cuda_sync = args_opt.get("profile_cuda_sync", True)
    # MS-TCN-style truncated-MSE smoothing loss on adjacent log-
    # probabilities. Zero (the default) is a no-op, so behaviour is unchanged
    # for every existing config. Enable for dense per-frame segmentation
    # tasks like action recognition, where it reduces over-segmentation.
    loss_smoothing_weight = float(args_opt.get("loss_smoothing_weight", 0.0))
    loss_smoothing_threshold = float(args_opt.get("loss_smoothing_threshold", 4.0))
    # Grad accumulation: reduce+step every accum_steps microbatches. Default 1 =
    # unchanged. >1 cuts grad all-reduces ~accum_steps x but multiplies effective
    # batch -> scale head LRs accordingly in the config.
    accum_steps = int(args_opt.get("accum_steps", 1))
    grad_clip = float(args_opt.get("grad_clip", 0.0))
    # -- PARTIAL ENCODER UNFREEZE (additive, OFF by default). When >0, the last N
    # encoder blocks are fine-tuned end-to-end with the head. Requires the LIVE
    # path (cache has no graph). encoder_lr* set the (low) LR for the encoder
    # param group -- keep it 10-50x below the head LR to avoid washing out
    # pretrained features. Default 0 => frozen path bit-identical.
    encoder_unfreeze_last_n = int(args_opt.get("encoder_unfreeze_last_n", 0))
    encoder_lr = float(args_opt.get("encoder_lr", 1.0e-5))
    encoder_start_lr = float(args_opt.get("encoder_start_lr", 1.0e-6))
    encoder_final_lr = float(args_opt.get("encoder_final_lr", 1.0e-6))
    encoder_weight_decay = float(args_opt.get("encoder_weight_decay", 0.0))
    encoder_warmup = float(args_opt.get("encoder_warmup", 0.05))

    # Opt-in early stop on val macro-F1 (already computed natively). None disables.
    # log_val_f1 is accepted for harness symmetry; F1 is always logged here so it's a no-op.
    early_stop_patience = args_eval.get("early_stop_patience", None)
    _ = args_eval.get("log_val_f1", False)
    # -- Clean probe hygiene (opt-in so legacy runs remain bit-identical):
    #   1) per_head_best_ckpt: track and assemble EACH head's own peak-epoch state_dict
    #      independently into `best_per_head.pt` (and optionally `best.pt` when
    #      select_by_map is enabled), eliminating cross-head overwrite pollution when
    #      3 LR heads peak at different epochs.
    #   2) select_by_map: compute exact one-vs-rest val mAP on gathered probabilities
    #      at epoch end (deduplicating any DistributedSampler tail-padded rows) and
    #      drive per-head / overall best checkpointing on mAP instead of val_macro_f1
    #      (which has Spearman rho = -0.09 with mAP in one measured case).
    #   3) exclude_1d_wd: exclude 1D LayerNorm / bias / SpatialAttentionPool.query
    #      parameters from AdamW weight decay (matching V-JEPA pretraining).
    #   4) head_param_bcast: broadcast probe head params from rank 0 after each step
    #      (guards against Aurora oneCCL world=48 rank 1..11 DDP reduction drift).
    per_head_best_ckpt = bool(args_eval.get("per_head_best_ckpt", False))
    select_by_map = bool(args_eval.get("select_by_map", False))
    select_by_acc = bool(args_eval.get("select_by_acc", False))
    exclude_1d_wd = bool(args_opt.get("exclude_1d_wd", False))
    head_param_bcast = bool(
        args_opt.get("head_param_bcast", os.environ.get("VJEPA_PROBE_HEAD_PARAM_BCAST", "0") == "1")
    )
    # Sub-epoch save: persist head + opt every N iters so a preemption mid-epoch
    # doesn't wipe all progress. Resume re-trains the same epoch from iter 0 with
    # the loaded weights (true iter-resume isn't cheap). 0 / None = disabled.
    save_every_iters = args_eval.get("save_every_iters", None)
    # -- Slim per-epoch checkpoints (opt-in). When true, also write a tiny
    # head-only `ep{N}.pt` (just classifier weights + epoch, no 5.5GB optimizer
    # state) after every epoch. Lets us keep ALL epochs and select the promoted
    # checkpoint by an external live-eval metric later (a downstream scorer only
    # needs the "classifiers" key). Decouples selection from the noisy cached
    # `best.pt`. Default false = unchanged behaviour.
    slim_checkpoints = args_eval.get("slim_checkpoints", False)
    # -- RUN DISCIPLINE (opt-in). When true, the eval writes a STATUS.json
    # under `folder`, saves a single rotating `best.pt` instead of separate
    # `best_val_acc.pt` + `best_val_f1.pt`. Default false preserves prior
    # behavior (existing best_val_*.pt files keep being written too in the
    # legacy path).
    write_status_json = args_eval.get("write_status_json", False)
    opt_kwargs = [
        dict(
            ref_wd=kwargs.get("weight_decay"),
            final_wd=kwargs.get("final_weight_decay"),
            start_lr=kwargs.get("start_lr"),
            ref_lr=kwargs.get("lr"),
            final_lr=kwargs.get("final_lr"),
            warmup=kwargs.get("warmup"),
        )
        for kwargs in args_opt.get("multihead_kwargs")
    ]
    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # Device selection: prefer XPU (Aurora) then CUDA then CPU. On XPU the
    # launcher pins one tile per rank via ZE_AFFINITY_MASK before import, so the
    # only valid index is 0 (xpu:0), NOT local_rank — mirror app/main_dist_aurora.
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu:0")
        torch.xpu.set_device(0)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "video_classification_frozen/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"log_r{rank}.csv")
    latest_path = os.path.join(folder, "latest.pt")
    best_path = os.path.join(folder, "best.pt")

    # -- STATUS.json + run banner (opt-in via write_status_json).
    status_io = None
    if write_status_json:
        try:
            import status_io as _status_io
            status_io = _status_io
        except Exception as _e:
            logger.warning("write_status_json=true but status_io import failed (%s); skipping", _e)
    if status_io is not None and rank == 0:
        try:
            if not resume_checkpoint:
                _archived = status_io.archive_dir_on_fresh_start(folder)
                if _archived:
                    logger.info("Auto-archived prior run dir -> %s", _archived)
            status_io.init_status(
                run_dir=folder,
                stage=f"probe/{eval_tag or 'main'}",
                backbone=eval_tag or "?",
                total_epochs_target=int(num_epochs),
                best_metric_name="val_macro_f1",
            )
        except Exception as _e:
            logger.warning("status_io init failed (%s); STATUS.json updates disabled", _e)
            status_io = None

    # -- make csv_logger
    # Extended schema (newsplit run, 2026-06): also track macro F1, weighted F1
    # and macro recall on both train and val, and which epoch produced the
    # current best val_acc / best val_macro_f1 checkpoints.
    if rank == 0:
        csv_logger = CSVLogger(
            log_file,
            ("%d", "epoch"),
            ("%.5f", "train_loss"),
            ("%.5f", "train_acc"),
            ("%.5f", "train_macro_f1"),
            ("%.5f", "train_weighted_f1"),
            ("%.5f", "train_macro_recall"),
            ("%.5f", "val_loss"),
            ("%.5f", "val_acc"),
            ("%.5f", "val_macro_f1"),
            ("%.5f", "val_weighted_f1"),
            ("%.5f", "val_macro_recall"),
            ("%d", "best_val_acc_epoch"),
            ("%d", "best_val_f1_epoch"),
            ("%.5f", "best_val_acc"),
            ("%.5f", "best_val_f1"),
        )

    # Initialize model

    # -- init models
    encoder = init_module(
        module_name=module_name,
        frames_per_clip=frames_per_clip,
        resolution=resolution,
        checkpoint=checkpoint,
        model_kwargs=args_model,
        wrapper_kwargs=args_wrapper,
        device=device,
        unfreeze_last_n=encoder_unfreeze_last_n,
    )
    encoder_finetune = encoder_unfreeze_last_n > 0
    if encoder_finetune and args_eval.get("export_cache", False):
        raise ValueError(
            "encoder_unfreeze_last_n>0 is incompatible with export_cache "
            "(fine-tuning needs the live path with a live graph, not a static cache)."
        )
    # -- EXPORT FEATURE CACHE mode: run frozen encoder once over train+val,
    # write a backbone-feature cache, then exit (no head training). Enables fast
    # subsequent probes that read cached features. Opt-in via export_cache: true.
    if args_eval.get("export_cache", False):
        norm = args_data.get("normalization", None)
        # Fast-probe (opt-in): mean-pool the spatial token axis at export so the
        # cache is ~S(576)x smaller. This drops the head's LEARNABLE spatial
        # attention pool (replaced by a fixed mean) -- an accuracy tradeoff, off
        # by default. The head must be told to skip its spatial pool for a
        # pooled cache; the manifest records pooled="mean" so that stays honest.
        export_pool_spatial = args_eval.get("export_pool_spatial", "none")
        if export_pool_spatial not in ("none", "mean"):
            raise ValueError(
                f"export_pool_spatial must be 'none' or 'mean', got "
                f"{export_pool_spatial!r}"
            )
        # tokens_per_clip needed to reshape TS -> (tokens_per_clip, S) when
        # pooling; matches the head's default (frames_per_clip // 2).
        _clf_kwargs = args_classifier.get(f"{classifier_name}_kwargs", {}) or {}
        export_tokens_per_clip = _clf_kwargs.get(
            "tokens_per_clip", frames_per_clip // 2
        )
        for split, dpath, croot in (
            ("train", train_data_path, args_data.get("train_cache_root")),
            ("val", val_data_path, args_data.get("val_cache_root")),
        ):
            if not croot:
                raise ValueError(f"export_cache: missing {split}_cache_root in config")
            logger.info(f"[export] {split}: {dpath} -> {croot}")
            export_feature_cache(
                encoder=encoder,
                cache_root=croot,
                dataset_type=dataset_type,
                root_path=dpath,
                resolution=resolution,
                frames_per_clip=frames_per_clip,
                frame_step=frame_step,
                num_segments=num_segments,
                num_views_per_segment=num_views_per_segment,
                allow_segment_overlap=args_data.get("allow_segment_overlap", True),
                sequence_labels=sequence_labels,
                normalization=norm,
                batch_size=batch_size,
                num_workers=num_workers,
                world_size=world_size,
                rank=rank,
                device=device,
                use_bfloat16=args_opt.get("use_bfloat16", True),
                pool_spatial=export_pool_spatial,
                tokens_per_clip=export_tokens_per_clip,
                provenance={
                    "checkpoint": checkpoint,
                    "module_name": module_name,
                    "interpolate_rope": bool((args_model or {}).get("encoder", {}).get("interpolate_rope", False)),
                    "readout_layer": (args_wrapper or {}).get("readout_layer", None),
                    "return_hierarchical": bool((args_wrapper or {}).get("return_hierarchical", False)),
                    "resolution": int(resolution),
                    "frames_per_clip": int(frames_per_clip),
                    "frame_step": int(frame_step),
                },
            )
        logger.info("[export] feature cache export complete; exiting.")
        return

    # If reading a spatially-pooled cache (fast-probe), the head must SKIP its
    # own spatial pool -- the export already reduced S to 1. Detect from the
    # cache manifest so accuracy-max (unpooled) caches are never affected.
    cache_pooled = read_cache_pooled(train_cache_root)
    spatial_prepooled = cache_pooled == "mean"
    if spatial_prepooled:
        logger.info(
            "[cache] pooled='mean' detected -> head spatial pool DISABLED "
            "(fast-probe path; learnable spatial pool replaced by export-time mean)"
        )

    # -- init classifier
    if classifier_name in ("attentive", None):
        classifiers = [
            AttentiveClassifier(
                embed_dim=encoder.embed_dim,
                num_heads=num_heads,
                depth=num_probe_blocks,
                num_classes=num_classes,
                use_activation_checkpointing=True,
            ).to(device)
            for _ in opt_kwargs
        ]
    else:
        raise ValueError(
            f"Unknown classifier.name={classifier_name!r} "
            "(expected 'attentive')"
        )
    use_ddp = world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized()
    # `classifiers` stays a plain list of the RAW head modules: per-head
    # optimizers, checkpoint save/load, and metrics all index it directly. For
    # DDP we wrap ALL heads in ONE _MultiHeadModule -> ONE DistributedDataParallel
    # so a training step does a single bucketed grad all-reduce over every head,
    # not N serialized reduces (backward was 97% of iter time; see profiling
    # note on _MultiHeadModule). The forward loop routes through `heads_ddp`;
    # everything else keeps using `classifiers`.
    heads_ddp = None
    if use_ddp:
        _bucket_mb = int(args_opt.get("ddp_bucket_cap_mb", 100))
        # static_graph=True is the fast path, but it records a fixed reduction
        # schedule on iter 0; grad accumulation (no_sync on non-boundary iters)
        # deliberately varies reduction, so disable it when accum>1. The
        # pretrain trainer combines both fine on torch 2.10, but keeping this
        # guard matches the known caution about static_graph fragility.
        _accum = int(args_opt.get("accum_steps", 1))
        heads_ddp = DistributedDataParallel(
            _MultiHeadModule(classifiers),
            static_graph=(_accum == 1),
            bucket_cap_mb=_bucket_mb,
        )
        # bf16 gradient compression: OFF by default. It is genuinely LOSSY (casts
        # grads to bf16 before all-reduce) and measurably perturbs the F1 curve
        # (job 8654966: ep1 valF1 48.5 with it vs 49.6 baseline / 49.57 without
        # it -- see the single-DDP-only run 8655019 which matches baseline to
        # 0.04). Opt in via ddp_bf16_compress: true when the extra ~throughput is
        # worth the small accuracy cost; the result-neutral default is single-DDP
        # + big buckets alone.
        if args_opt.get("ddp_bf16_compress", False):
            try:
                from torch.distributed.algorithms.ddp_comm_hooks import (
                    default_hooks as _ddp_hooks,
                )
                heads_ddp.register_comm_hook(None, _ddp_hooks.bf16_compress_hook)
                logger.info("DDP bf16_compress_hook registered on probe heads (LOSSY, opt-in)")
            except Exception as e:
                logger.warning(f"could not register bf16_compress_hook: {e}")
        logger.info(
            f"Using single DDP over {len(classifiers)} probe heads "
            f"(bucket_cap_mb={_bucket_mb})"
        )
    else:
        logger.info("Running probe classifiers without DistributedDataParallel")
    print(classifiers[0])

    # -- PARTIAL UNFREEZE: DDP-wrap the encoder so grads on the unfrozen blocks
    # are all-reduced. Only the trainable (last-N) blocks have requires_grad=True;
    # frozen params are not reduced. find_unused_parameters=True because the frozen
    # early blocks / patch_embed produce no grad (DDP must tolerate that). XPU:
    # NO device_id kwarg (hangs on multi-node XPU -- oneCCL guidance).
    encoder_ddp = None
    if encoder_finetune and use_ddp:
        encoder_ddp = DistributedDataParallel(
            encoder,
            static_graph=False,
            find_unused_parameters=True,
            bucket_cap_mb=int(args_opt.get("ddp_bucket_cap_mb", 100)),
        )
        logger.info(
            "Encoder DDP wrap enabled (partial fine-tune, last %d blocks).",
            encoder_unfreeze_last_n,
        )

    train_loader, train_sampler, train_uses_cached_features = make_probe_dataloader(
        dataset_type=dataset_type,
        root_path=train_data_path,
        img_size=resolution,
        frames_per_clip=frames_per_clip,
        frame_step=frame_step,
        eval_duration=duration,
        num_segments=num_segments,
        num_views_per_segment=1,
        allow_segment_overlap=True,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        training=True,
        num_workers=num_workers,
        normalization=normalization,
        cache_root=train_cache_root,
        cache_num_workers=cache_num_workers,
        cache_require_complete=cache_require_complete,
        sequence_labels=sequence_labels,
        train_frac=train_frac,
        subset_seed=subset_seed,
    )
    val_loader, _, val_uses_cached_features = make_probe_dataloader(
        dataset_type=dataset_type,
        root_path=val_data_path,
        img_size=resolution,
        frames_per_clip=frames_per_clip,
        frame_step=frame_step,
        num_segments=num_segments,
        eval_duration=duration,
        num_views_per_segment=num_views_per_segment,
        allow_segment_overlap=True,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        training=False,
        num_workers=num_workers,
        normalization=normalization,
        cache_root=val_cache_root,
        cache_num_workers=cache_num_workers,
        cache_require_complete=cache_require_complete,
        sequence_labels=sequence_labels,
    )
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")
    logger.info(f"Offline train cache enabled: {train_uses_cached_features}")
    logger.info(f"Offline val cache enabled: {val_uses_cached_features}")

    # -- optimizer and scheduler
    encoder_params = None
    encoder_sched = None
    if encoder_finetune:
        # Fine-tuning needs a SINGLE head: the training loop sums all heads' losses
        # into one backward, so a shared trainable encoder would be pulled by every
        # head's (different) LR at once. Enforce one head (use the winning LR).
        if len(classifiers) != 1:
            raise ValueError(
                f"encoder_unfreeze_last_n>0 requires exactly ONE head "
                f"(multihead_kwargs len must be 1), got {len(classifiers)}. "
                "Set a single winning LR schedule for fine-tune runs."
            )
        src = encoder_ddp if encoder_ddp is not None else encoder
        encoder_params = [p for p in src.parameters() if p.requires_grad]
        encoder_sched = dict(
            warmup=encoder_warmup,
            start_lr=encoder_start_lr,
            ref_lr=encoder_lr,
            final_lr=encoder_final_lr,
            ref_wd=encoder_weight_decay,
            final_wd=encoder_weight_decay,
        )
        logger.info(
            "Fine-tune: %d trainable encoder tensors added to optimizer.",
            len(encoder_params),
        )
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        classifiers=classifiers,
        opt_kwargs=opt_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_bfloat16=use_bfloat16,
        encoder_params=encoder_params,
        encoder_sched=encoder_sched,
        exclude_1d_wd=exclude_1d_wd,
    )
    # Parsed by scaling/v3/eval/log_assert.py: the launcher checks gb / warmup / LRs from the LOG.
    logger.warning(
        "PROBE GB = %s (batch_size=%s x world_size=%d)",
        (batch_size or 0) * world_size, batch_size, world_size,
    )
    logger.warning(
        "PROBE WARMUP STEPS = %s (ipe=%d)",
        [int((k.get("warmup") or 0) * ipe) for k in opt_kwargs], ipe,
    )
    logger.warning("PROBE HEAD LRS = %s", [k.get("ref_lr") for k in opt_kwargs])

    # -- load training checkpoint
    # Best-checkpoint bookkeeping (rank 0 only writes; all ranks track to keep
    # logic simple). On a fresh run start_epoch=0 and both bests start at -inf.
    best_val_acc = float("-inf")
    best_val_acc_epoch = 0
    best_val_f1 = float("-inf")
    best_val_f1_epoch = 0
    best_acc_path = os.path.join(folder, "best_val_acc.pt")
    best_f1_path = os.path.join(folder, "best_val_f1.pt")
    best_per_head_path = os.path.join(folder, "best_per_head.pt")
    import copy as _copy_ph
    def _cpu_state_dict(sd):
        return {k: (v.detach().cpu().clone() if torch.is_tensor(v) else _copy_ph.deepcopy(v)) for k, v in sd.items()}
    per_head_best_vals = [float("-inf")] * len(classifiers)
    per_head_best_epochs = [0] * len(classifiers)
    # Keep per-head best snapshots in host RAM (CPU), never XPU HBM —
    # deepcopy on XPU tensors duplicates multi-GB 6656-d hier heads in VRAM and OOMs.
    per_head_best_sds = [_cpu_state_dict(unwrap_module(c).state_dict()) for c in classifiers]

    start_epoch = 0
    # Pick best of {latest.pt, best.pt} by epoch field on resume.
    def _epoch_of(p):
        if not p or not os.path.exists(p) or os.path.getsize(p) == 0:
            return -1
        try:
            return int(torch.load(p, map_location="cpu", weights_only=False).get("epoch", -1))
        except Exception:
            return -1
    resume_path = latest_path
    # When val_only=True, prefer best_per_head.pt -> best.pt -> latest.pt so held-out test
    # evaluation always scores the validation-selected head weights rather than the final epoch!
    if val_only:
        for _cand in (best_per_head_path, best_path, best_f1_path, best_acc_path, latest_path):
            if os.path.exists(_cand) and os.path.getsize(_cand) > 0:
                resume_path = _cand
                break
    elif resume_checkpoint and write_status_json and not (per_head_best_ckpt or select_by_map) and os.path.exists(best_path):
        best_ep = _epoch_of(best_path)
        latest_ep = _epoch_of(latest_path)
        if best_ep > latest_ep:
            logger.info("Resume: best.pt(ep=%d) > latest.pt(ep=%d); resuming from best.pt", best_ep, latest_ep)
            resume_path = best_path
    if resume_checkpoint and os.path.exists(resume_path):
        # Snapshot fresh state before load -- load_checkpoint can partially
        # mutate classifiers (head N raises after heads 0..N-1 loaded). On
        # failure we restore so the fresh-start path keeps clean weights.
        import copy as _copy
        _pre_clf = [_cpu_state_dict(c.state_dict()) for c in classifiers]
        _pre_opt = [_copy.deepcopy(o.state_dict()) for o in optimizer]
        _pre_scaler = [_copy.deepcopy(s.state_dict()) if s is not None else None for s in (scaler or [])]
        # Only hand the encoder to the loader for fine-tune runs (frozen runs never
        # persist an "encoder" key, and reloading a frozen encoder is a no-op anyway).
        _resume_enc = (encoder_ddp.module if encoder_ddp is not None else encoder) if encoder_finetune else None
        _pre_enc = _cpu_state_dict(unwrap_module(_resume_enc).state_dict()) if _resume_enc is not None else None
        try:
            classifiers, optimizer, scaler, start_epoch, ckpt_bests = load_checkpoint(
                device=device,
                r_path=resume_path,
                classifiers=classifiers,
                opt=optimizer,
                scaler=scaler,
                val_only=val_only,
                encoder=_resume_enc,
            )
            if ckpt_bests is not None:
                best_val_acc, best_val_acc_epoch, best_val_f1, best_val_f1_epoch = ckpt_bests
            if (per_head_best_ckpt or select_by_map) and os.path.exists(best_per_head_path):
                try:
                    _ph_ck = robust_checkpoint_loader(best_per_head_path, map_location=torch.device("cpu"))
                    if len(_ph_ck.get("classifiers", [])) == len(classifiers):
                        per_head_best_sds = [_copy_ph.deepcopy(s) for s in _ph_ck["classifiers"]]
                        per_head_best_vals = [float(v) for v in _ph_ck.get("per_head_best_vals", per_head_best_vals)]
                        per_head_best_epochs = [int(e) for e in _ph_ck.get("per_head_best_epochs", per_head_best_epochs)]
                        logger.info(
                            "Restored per-head best trackers from %s (epochs=%s vals=%s)",
                            best_per_head_path, per_head_best_epochs, [round(v, 2) for v in per_head_best_vals],
                        )
                except Exception as _phe:
                    logger.warning("Could not restore best_per_head.pt (%s); continuing.", _phe)
            for _ in range(start_epoch * ipe):
                [s.step() for s in scheduler]
                [wds.step() for wds in wd_scheduler]
        except Exception as e:
            raise RuntimeError(
                f"Resume from {resume_path} failed. Fix or move the checkpoint; starting "
                f"over would overwrite it."
            ) from e

    # RUN START banner (after resume so start_epoch is known).
    if status_io is not None and rank == 0:
        try:
            status_io.write_run_banner(
                run_dir=folder,
                jid=os.environ.get("PBS_JOBID", "?"),
                start_epoch=start_epoch,
                resume_from=(resume_path if (resume_checkpoint and os.path.exists(resume_path)) else "fresh"),
            )
        except Exception as _e:
            logger.warning("write_run_banner failed: %s", _e)

    def _build_save_dict(epoch):
        all_classifier_dicts = [unwrap_module(c).state_dict() for c in classifiers]
        all_opt_dicts = [o.state_dict() for o in optimizer]
        d = {
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scaler is None else [s.state_dict() for s in scaler],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            # Persist best-tracking state so resumed runs don't lose history.
            "best_val_acc": best_val_acc,
            "best_val_acc_epoch": best_val_acc_epoch,
            "best_val_f1": best_val_f1,
            "best_val_f1_epoch": best_val_f1_epoch,
        }
        # Partial fine-tune: persist the FULL encoder state so resume/scoring can
        # restore the trained blocks (frozen params are cheap and kept for a clean
        # reload). Only added when fine-tuning -> frozen-run checkpoints unchanged.
        if encoder_finetune:
            enc_src = encoder_ddp.module if encoder_ddp is not None else encoder
            d["encoder"] = unwrap_module(enc_src).state_dict()
        return d

    def _atomic_torch_save(obj, path):
        # Atomic save with rotating backup. tmp + rename so a kill mid-write
        # (PBS preemption) can't leave a 0-byte file. Existing target is
        # rotated to .bak first so robust_checkpoint_loader can fall back if
        # the next save is also killed mid-write.
        tmp = path + ".tmp"
        bak = path + ".bak"
        torch.save(obj, tmp)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            os.replace(path, bak)
        os.replace(tmp, path)

    def save_checkpoint(epoch):
        if rank != 0:
            return
        _atomic_torch_save(_build_save_dict(epoch), latest_path)

    def save_slim_epoch(epoch):
        # Per-epoch slim checkpoint for post-hoc F1@10 selection. Saves classifier
        # heads (always) + encoder state (when fine-tuning). Skips optimizer state so
        # ~5-15MB for frozen probes vs ~1-2GB for FT runs (vs ~5-10GB full w/ Adam).
        # eval_segmental_f1.py loads both keys; frozen probes only have "classifiers".
        if rank != 0 or not slim_checkpoints:
            return
        slim = {
            "classifiers": [unwrap_module(c).state_dict() for c in classifiers],
            "epoch": epoch,
        }
        if encoder_finetune:
            enc_src = encoder_ddp.module if encoder_ddp is not None else encoder
            slim["encoder"] = unwrap_module(enc_src).state_dict()
        _atomic_torch_save(slim, os.path.join(folder, f"ep{epoch}.pt"))

    def save_best_acc(epoch):
        if rank != 0:
            return
        sd = _build_save_dict(epoch)
        sd["best_metric"] = "val_acc"
        sd["best_metric_value"] = best_val_acc
        _atomic_torch_save(sd, best_acc_path)
        logger.info(f"  ↳ new best val_acc={best_val_acc:.4f} at epoch {epoch} -> {best_acc_path}")

    def save_best_f1(epoch):
        if rank != 0:
            return
        sd = _build_save_dict(epoch)
        sd["best_metric"] = "val_macro_f1"
        sd["best_metric_value"] = best_val_f1
        _atomic_torch_save(sd, best_f1_path)
        logger.info(f"  ↳ new best val_macro_f1={best_val_f1:.4f} at epoch {epoch} -> {best_f1_path}")

    # TRAIN LOOP
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d" % (epoch + 1))
        train_sampler.set_epoch(epoch)
        if val_only:
            train_acc = -1.0
            train_loss = -1.0
            train_per_head_preds_local = [np.zeros(0, dtype=np.int64) for _ in classifiers]
            train_labels_local = np.zeros(0, dtype=np.int64)
        else:
            train_acc, train_loss, train_per_head_preds_local, train_labels_local = run_one_epoch(
                device=device,
                training=True,
                encoder=encoder,
                classifiers=classifiers,
                heads_ddp=heads_ddp,
                encoder_ddp=encoder_ddp,
                encoder_finetune=encoder_finetune,
                accum_steps=accum_steps,
                scaler=scaler,
                optimizer=optimizer,
                scheduler=scheduler,
                wd_scheduler=wd_scheduler,
                data_loader=train_loader,
                use_bfloat16=use_bfloat16,
                use_cached_features=train_uses_cached_features,
                profile_timing=profile_timing,
                profile_log_interval=profile_log_interval,
                profile_warmup_iters=profile_warmup_iters,
                profile_cuda_sync=profile_cuda_sync,
                sequence_labels=sequence_labels,
                class_weights=class_weights,
                loss_smoothing_weight=loss_smoothing_weight,
                loss_smoothing_threshold=loss_smoothing_threshold,
                supervise_token_range=supervise_token_range,
                sub_epoch_save_fn=(lambda: save_checkpoint(epoch)) if save_every_iters else None,
                save_every_iters=save_every_iters,
                head_param_bcast=head_param_bcast,
                grad_clip=grad_clip,
            )

        val_out = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifiers=classifiers,
            encoder_ddp=encoder_ddp,
            encoder_finetune=encoder_finetune,
            scaler=scaler,
            optimizer=optimizer,
            scheduler=scheduler,
            wd_scheduler=wd_scheduler,
            data_loader=val_loader,
            use_bfloat16=use_bfloat16,
            use_cached_features=val_uses_cached_features,
            profile_timing=profile_timing,
            profile_log_interval=profile_log_interval,
            profile_warmup_iters=profile_warmup_iters,
            profile_cuda_sync=profile_cuda_sync,
            sequence_labels=sequence_labels,
            class_weights=class_weights,
            loss_smoothing_weight=loss_smoothing_weight,
            loss_smoothing_threshold=loss_smoothing_threshold,
            supervise_token_range=supervise_token_range,
            collect_probs=select_by_map,
        )
        if select_by_map:
            val_acc, val_loss, val_per_head_preds_local, val_labels_local, val_per_head_probs_local, val_paths_local = val_out
        else:
            val_acc, val_loss, val_per_head_preds_local, val_labels_local = val_out
            val_per_head_probs_local, val_paths_local = None, None

        # -- gather preds/labels across ranks and compute F1/recall on rank 0
        # Labels are identical across heads; gather them once.
        _, train_labels_all = _gather_preds_labels(
            np.zeros(0, dtype=np.int64), train_labels_local, world_size, rank
        )
        _, val_labels_all = _gather_preds_labels(
            np.zeros(0, dtype=np.int64), val_labels_local, world_size, rank
        )
        # Then gather each head's predictions (and probabilities when select_by_map=True).
        train_per_head_preds_all = []
        val_per_head_preds_all = []
        val_per_head_probs_all = []
        val_row_ids_all = None
        if select_by_map and val_paths_local is not None:
            _, val_row_ids_all = _gather_preds_labels(
                np.zeros(0, dtype=np.int64), val_paths_local, world_size, rank
            )
        for hi in range(len(classifiers)):
            tp, _ = _gather_preds_labels(
                train_per_head_preds_local[hi], np.zeros(0, dtype=np.int64), world_size, rank
            )
            vp, _ = _gather_preds_labels(
                val_per_head_preds_local[hi], np.zeros(0, dtype=np.int64), world_size, rank
            )
            train_per_head_preds_all.append(tp)
            val_per_head_preds_all.append(vp)
            if select_by_map and val_per_head_probs_local is not None:
                vprob = _gather_2d_float(
                    val_per_head_probs_local[hi], num_classes, world_size, rank
                )
                val_per_head_probs_all.append(vprob)

        # Default fallbacks (used on non-rank-0 OR if no predictions accumulated).
        train_metrics = {"accuracy": train_acc / 100.0, "macro_f1": 0.0,
                         "weighted_f1": 0.0, "macro_recall": 0.0}
        val_metrics = {"accuracy": val_acc / 100.0, "macro_f1": 0.0,
                       "weighted_f1": 0.0, "macro_recall": 0.0, "mAP": 0.0}
        if rank == 0:
            # Deduplicate any DistributedSampler tail-padded tokens when row_ids exist
            dedup_mask = None
            if select_by_map and val_row_ids_all is not None and val_labels_all is not None:
                if val_row_ids_all.size == val_labels_all.size and (val_row_ids_all >= 0).any():
                    _, first_idx = np.unique(val_row_ids_all, return_index=True)
                    dedup_mask = np.zeros(val_labels_all.size, dtype=bool)
                    dedup_mask[first_idx] = True

            # Compute per-head metrics, then pick the winning head by val mAP (if
            # select_by_map=True) or val macro-F1 (legacy default).
            best_head = 0
            best_head_score = -1.0
            val_metrics_per_head = []
            any_per_head_improved = False
            for hi in range(len(classifiers)):
                vm = _compute_metrics(val_per_head_preds_all[hi], val_labels_all, num_classes) \
                    if (val_per_head_preds_all[hi] is not None and val_per_head_preds_all[hi].size) \
                    else dict(val_metrics)
                if select_by_map and hi < len(val_per_head_probs_all) and val_per_head_probs_all[hi] is not None:
                    pr = val_per_head_probs_all[hi]
                    lb = val_labels_all
                    if dedup_mask is not None and pr.shape[0] == dedup_mask.size:
                        pr = pr[dedup_mask]
                        lb = lb[dedup_mask]
                    vm["mAP"] = _compute_ovr_map(pr, lb, num_classes)
                else:
                    vm["mAP"] = vm["macro_f1"]
                val_metrics_per_head.append(vm)
                if select_by_map:
                    head_sel = vm["mAP"]
                elif select_by_acc:
                    head_sel = vm["accuracy"]
                else:
                    head_sel = vm["macro_f1"]
                if head_sel > best_head_score:
                    best_head_score = head_sel
                    best_head = hi
                if (per_head_best_ckpt or select_by_map or select_by_acc) and (100.0 * head_sel > per_head_best_vals[hi]):
                    per_head_best_vals[hi] = 100.0 * head_sel
                    per_head_best_epochs[hi] = epoch + 1
                    per_head_best_sds[hi] = _cpu_state_dict(unwrap_module(classifiers[hi]).state_dict())
                    any_per_head_improved = True

            val_metrics = val_metrics_per_head[best_head]
            if is_main_process() and len(classifiers) > 1:
                _lrs = [k.get("ref_lr", k.get("lr")) for k in opt_kwargs]
                if select_by_map:
                    _f1s = [
                        f"h{hi}(lr={_lrs[hi]}):mAP={100.0*val_metrics_per_head[hi]['mAP']:.2f}/F1={100.0*val_metrics_per_head[hi]['macro_f1']:.2f}(best={per_head_best_vals[hi]:.2f}@ep{per_head_best_epochs[hi]})"
                        for hi in range(len(classifiers))
                    ]
                else:
                    _f1s = [f"h{hi}(lr={_lrs[hi]}):{100.0*val_metrics_per_head[hi]['macro_f1']:.2f}"
                            for hi in range(len(classifiers))]
                logger.info(
                    f"[head-sweep ep{epoch + 1}] best=h{best_head} "
                    f"(lr={_lrs[best_head]}) | " + " ".join(_f1s)
                )
            if train_per_head_preds_all[best_head] is not None and train_per_head_preds_all[best_head].size:
                train_metrics = _compute_metrics(
                    train_per_head_preds_all[best_head], train_labels_all, num_classes
                )

            if (per_head_best_ckpt or select_by_map or select_by_acc) and any_per_head_improved:
                ph_dict = {
                    "classifiers": per_head_best_sds,
                    "epoch": max(per_head_best_epochs),
                    "per_head_best_epochs": list(per_head_best_epochs),
                    "per_head_best_vals": list(per_head_best_vals),
                    "selection_metric": "val_mAP" if select_by_map else ("val_acc" if select_by_acc else "val_macro_f1"),
                }
                _atomic_torch_save(ph_dict, best_per_head_path)
                logger.info(
                    "Saved decoupled per-head best -> best_per_head.pt (epochs=%s vals=%s)",
                    per_head_best_epochs, [round(v, 2) for v in per_head_best_vals],
                )

            # Update best trackers using the FRESH val_metrics.
            cur_val_acc = 100.0 * val_metrics["accuracy"]   # match CSV %-scale
            cur_val_f1 = 100.0 * (
                val_metrics["mAP"] if select_by_map else (val_metrics["accuracy"] if select_by_acc else val_metrics["macro_f1"])
            )
            improved_f1 = cur_val_f1 > best_val_f1
            if cur_val_acc > best_val_acc:
                best_val_acc = cur_val_acc
                best_val_acc_epoch = epoch + 1
                if not write_status_json:
                    save_best_acc(epoch + 1)
            if improved_f1 or (any_per_head_improved and per_head_best_ckpt):
                if improved_f1:
                    best_val_f1 = cur_val_f1
                    best_val_f1_epoch = epoch + 1
                elif any_per_head_improved:
                    # Extend patience when ANY head sets a new personal best so slower
                    # LR heads aren't cut off early by a fast head's early spike.
                    best_val_f1_epoch = max(best_val_f1_epoch, epoch + 1)
                if not write_status_json and improved_f1:
                    save_best_f1(epoch + 1)
            if write_status_json and (improved_f1 or (any_per_head_improved and per_head_best_ckpt)):
                sd_best = _build_save_dict(epoch + 1)
                if per_head_best_ckpt and not encoder_finetune:
                    # Assemble each head at its OWN best epoch inside best.pt too so
                    # downstream scorers get clean
                    # decoupled heads with zero CLI changes!
                    sd_best["classifiers"] = [_copy_ph.deepcopy(s) for s in per_head_best_sds]
                    sd_best["per_head_best_epochs"] = list(per_head_best_epochs)
                    sd_best["per_head_best_vals"] = list(per_head_best_vals)
                _atomic_torch_save(sd_best, best_path)
                logger.info(
                    "Saved best ckpt -> best.pt: %s=%.4f at epoch %d (per_head_eps=%s)",
                    "val_mAP" if select_by_map else "val_macro_f1",
                    best_val_f1, epoch + 1, per_head_best_epochs if (per_head_best_ckpt or select_by_map) else "shared",
                )

        logger.info(
            "[%5d] train: acc %.3f%% f1 %.3f%% rec %.3f%% (loss: %.3f) | "
            "val: acc %.3f%% f1 %.3f%% rec %.3f%% (loss: %.3f) | "
            "best_val_acc %.3f%% @ep%d  best_val_f1 %.3f%% @ep%d"
            % (epoch + 1,
               100.0 * train_metrics["accuracy"],
               100.0 * train_metrics["macro_f1"],
               100.0 * train_metrics["macro_recall"],
               train_loss,
               100.0 * val_metrics["accuracy"],
               100.0 * val_metrics["macro_f1"],
               100.0 * val_metrics["macro_recall"],
               val_loss,
               best_val_acc, best_val_acc_epoch,
               best_val_f1, best_val_f1_epoch)
        )
        if rank == 0:
            csv_logger.log(
                epoch + 1,
                train_loss,
                100.0 * train_metrics["accuracy"],
                100.0 * train_metrics["macro_f1"],
                100.0 * train_metrics["weighted_f1"],
                100.0 * train_metrics["macro_recall"],
                val_loss,
                100.0 * val_metrics["accuracy"],
                100.0 * val_metrics["macro_f1"],
                100.0 * val_metrics["weighted_f1"],
                100.0 * val_metrics["macro_recall"],
                best_val_acc_epoch,
                best_val_f1_epoch,
                best_val_acc,
                best_val_f1,
            )

        if val_only:
            return

        save_checkpoint(epoch + 1)
        save_slim_epoch(epoch + 1)

        # STATUS.json per-epoch update (rank 0 only; best_val_* set above).
        if status_io is not None and rank == 0:
            try:
                status_io.update_epoch(
                    run_dir=folder,
                    epoch=epoch + 1,
                    val_f1=float(best_val_f1),
                    val_acc=float(best_val_acc),
                    saved_best=(best_val_f1_epoch == epoch + 1),
                    best_ckpt_path=best_path if (best_val_f1_epoch == epoch + 1) else None,
                )
            except Exception as _e:
                logger.warning("status_io.update_epoch failed: %s", _e)

        if early_stop_patience is not None:
            # Best-epoch tracking lives only on rank 0 (see above). Broadcast it
            # to every rank so the early-stop decision is unanimous and DDP
            # doesn't deadlock with some ranks looping and others breaking.
            import torch.distributed as dist
            best_ep_t = torch.tensor([best_val_f1_epoch], dtype=torch.long, device=device)
            if dist.is_available() and dist.is_initialized():
                dist.broadcast(best_ep_t, src=0)
            cur_best_ep = int(best_ep_t.item())
            no_improve = (epoch + 1) - cur_best_ep
            if no_improve >= early_stop_patience:
                if rank == 0:
                    logger.info(
                        "Early stop at epoch %d: val_macro_f1 did not improve for %d epochs "
                        "(best=%.3f%% @ep%d)",
                        epoch + 1,
                        early_stop_patience,
                        best_val_f1,
                        cur_best_ep,
                    )
                if status_io is not None and rank == 0:
                    try:
                        status_io.mark_done(folder, f"Early stop at epoch {epoch+1}")
                    except Exception:
                        pass
                break
    else:
        # Loop completed all num_epochs without early-stop break.
        if status_io is not None and rank == 0:
            try:
                status_io.mark_done(folder, "DONE all epochs")
            except Exception:
                pass


def run_one_epoch(
    device,
    training,
    encoder,
    classifiers,
    scaler,
    optimizer,
    scheduler,
    wd_scheduler,
    data_loader,
    use_bfloat16,
    heads_ddp=None,
    accum_steps=1,
    use_cached_features=False,
    profile_timing=False,
    profile_log_interval=10,
    profile_warmup_iters=5,
    profile_cuda_sync=True,
    sequence_labels=False,
    class_weights=None,
    loss_smoothing_weight=0.0,
    loss_smoothing_threshold=4.0,
    supervise_token_range=None,
    sub_epoch_save_fn=None,
    save_every_iters=None,
    encoder_ddp=None,
    encoder_finetune=False,
    head_param_bcast=False,
    collect_probs=False,
    grad_clip=0.0,
):

    for c in classifiers:
        c.train(mode=training)

    # Partial fine-tune: toggle the trainable encoder blocks' train/eval mode with
    # the pass (BN/dropout etc.). Frozen params are unaffected. When not
    # fine-tuning the encoder stays in eval() (set at build time) -- unchanged.
    if encoder_finetune:
        enc_mod = encoder_ddp.module if encoder_ddp is not None else encoder
        _blocks, _owner = encoder_block_list(enc_mod)
        for blk in _blocks:
            if any(p.requires_grad for p in blk.parameters()):
                blk.train(mode=training)
        _norms_block = getattr(_owner, "norms_block", None)
        if _norms_block is not None and len(_norms_block) > 0:
            if any(p.requires_grad for p in _norms_block[-1].parameters()):
                _norms_block[-1].train(mode=training)
        else:
            for _na in ("norm", "fc_norm", "layernorm", "post_layernorm"):
                _nm = getattr(_owner, _na, None)
                if _nm is not None and isinstance(_nm, torch.nn.Module) and any(p.requires_grad for p in _nm.parameters()):
                    _nm.train(mode=training)
                    break

    use_smoothing = sequence_labels and loss_smoothing_weight > 0.0

    weight_tensor = None
    if class_weights is not None:
        weight_tensor = torch.tensor(list(class_weights), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    top1_meters = [AverageMeter() for _ in classifiers]
    loss_meters = [AverageMeter() for _ in classifiers]
    # Per-rank, per-classifier flat int64 accumulators of predicted vs true
    # token labels. We track every classifier (not just the first) because
    # the existing `_agg_top1.max()` already picks the best head — keeping F1
    # parallel means the F1 we report and use for best-checkpoint selection
    # corresponds to the SAME head whose accuracy is logged.
    preds_chunks: list[list] = [[] for _ in classifiers]
    probs_chunks: list[list] = [[] for _ in classifiers]
    labels_chunks: list = []
    row_id_chunks: list = []
    timing_meters = {
        "data": AverageMeter(),
        "transfer": AverageMeter(),
        "encoder": AverageMeter(),
        "head": AverageMeter(),
        "loss": AverageMeter(),
        "backward": AverageMeter(),
        "total": AverageMeter(),
    }
    prev_iter_end_time = time.perf_counter()
    for itr, data in enumerate(data_loader):
        iter_start_time = time.perf_counter()
        data_wait_time = iter_start_time - prev_iter_end_time
        timed_iteration = profile_timing and itr >= profile_warmup_iters

        if training:
            [s.step() for s in scheduler]
            [wds.step() for wds in wd_scheduler]

        maybe_sync(device, timed_iteration and profile_cuda_sync)
        transfer_start_time = time.perf_counter()
        with torch.amp.autocast(
            device.type,
            dtype=torch.bfloat16 if use_bfloat16 else torch.float16,
            enabled=use_bfloat16,
        ):
            if use_cached_features:
                features = data[0].to(device, non_blocking=True)
                clips = None
                clip_indices = None
            else:
                clips = [
                    [dij.to(device, non_blocking=True) for dij in di]
                    for di in data[0]
                ]
                clip_indices = [d.to(device, non_blocking=True) for d in data[2]]
            labels = data[1].to(device)
            batch_size = len(labels)
        maybe_sync(device, timed_iteration and profile_cuda_sync)
        transfer_time = time.perf_counter() - transfer_start_time

        if use_cached_features:
            outputs = [features[:, view_idx] for view_idx in range(features.shape[1])]
            encoder_time = 0.0
        else:
            maybe_sync(device, timed_iteration and profile_cuda_sync)
            encoder_start_time = time.perf_counter()
            # Partial fine-tune: run the (DDP-wrapped) encoder WITH grad during
            # training; otherwise keep the frozen no-grad fast path. encoder_train
            # is False for eval passes even when fine-tuning (no grad needed).
            _enc = encoder_ddp if (encoder_ddp is not None and training) else encoder
            _enc_grad = encoder_finetune and training
            with torch.amp.autocast(
                device.type,
                dtype=torch.bfloat16 if use_bfloat16 else torch.float16,
                enabled=use_bfloat16,
            ):
                _grad_ctx = contextlib.nullcontext() if _enc_grad else torch.no_grad()
                with _grad_ctx:
                    outputs = _enc(clips, clip_indices)
            maybe_sync(device, timed_iteration and profile_cuda_sync)
            encoder_time = time.perf_counter() - encoder_start_time

        maybe_sync(device, timed_iteration and profile_cuda_sync)
        head_start_time = time.perf_counter()
        with torch.amp.autocast(
            device.type,
            dtype=torch.bfloat16 if use_bfloat16 else torch.float16,
            enabled=use_bfloat16,
        ):
            views = outputs  # list over views of encoder features
            if training and heads_ddp is not None:
                # Route through the single DDP-over-all-heads module so ONE
                # bucketed grad all-reduce covers every head. heads_ddp(view)
                # returns per-head outputs; regroup to the [head][view] nesting
                # the loss/metric code below expects.
                per_view = [heads_ddp(o) for o in views]  # [view][head]
                outputs = [
                    [per_view[vi][hi] for vi in range(len(views))]
                    for hi in range(len(classifiers))
                ]
            else:
                # Eval (no grad sync) and the no-DDP path use the raw heads.
                outputs = [[c(o) for o in views] for c in classifiers]
        maybe_sync(device, timed_iteration and profile_cuda_sync)
        head_time = time.perf_counter() - head_start_time

        # Predict-on-subwindow variant: slice both `outputs` and `labels` to
        # [s, e) along the temporal axis BEFORE loss/smoothing/acc/F1. The
        # head still ran on the full T (so causal SSM context is preserved);
        # only the supervised window changes. Default None = no-op.
        if supervise_token_range is not None and sequence_labels:
            _s, _e = supervise_token_range
            outputs = [[o[:, _s:_e, :] for o in coutputs] for coutputs in outputs]
            labels = labels[:, _s:_e]

        maybe_sync(device, timed_iteration and profile_cuda_sync)
        loss_start_time = time.perf_counter()
        head_raw_outputs = outputs
        # Compute loss. For sequence labels the head returns logits of shape
        # [B, T, C] and `labels` is shaped [B, T]; flatten both before CE.
        if sequence_labels:
            losses = [
                [
                    # Cast logits to fp32 for loss; matches `class_weights`
                    # dtype (always fp32) and is the standard AMP pattern
                    # for numerical stability of softmax/log in CE.
                    criterion(o.reshape(-1, o.shape[-1]).float(), labels.reshape(-1))
                    for o in coutputs
                ]
                for coutputs in outputs
            ]
            if use_smoothing:
                # Truncated-MSE smoothing on adjacent log-probabilities
                # (MS-TCN, "Multi-Stage Temporal Convolutional
                # Network", Farha & Gall 2019, eq. 2). Penalises high-frequency
                # flips between neighbouring tokens; clamping at threshold^2
                # keeps genuine action boundaries from being overpenalised.
                #
                # Build smoothing PER-CLASSIFIER so that each classifier's
                # total loss owns its own smoothing-loss subgraph. Sharing a
                # single smooth_loss across classifiers causes backward() on
                # the first classifier to free the shared smoothing subgraph,
                # crashing the second classifier's backward ("backward through
                # the graph a second time").
                tau2 = loss_smoothing_threshold ** 2
                new_losses = []
                for ci, coutputs in enumerate(outputs):
                    per_clf_smooth_terms = []
                    for o in coutputs:
                        # o: [B, T, C]
                        logp = F.log_softmax(o.float(), dim=-1)
                        delta = (logp[:, 1:, :] - logp[:, :-1, :]) ** 2
                        delta = torch.clamp(delta, max=tau2)
                        per_clf_smooth_terms.append(delta.mean())
                    per_clf_smooth_loss = torch.stack(per_clf_smooth_terms).mean()
                    new_losses.append([
                        l + loss_smoothing_weight * per_clf_smooth_loss
                        for l in losses[ci]
                    ])
                losses = new_losses
        else:
            # Cast logits to fp32 for loss (see comment in sequence_labels branch).
            losses = [[criterion(o.float(), labels) for o in coutputs] for coutputs in outputs]
        with torch.no_grad():
            if sequence_labels:
                # Average softmax across views, then per-token accuracy.
                outputs = [
                    sum([F.softmax(o, dim=-1) for o in coutputs]) / len(coutputs)
                    for coutputs in outputs
                ]
                n_tokens = float(labels.numel())
                top1_accs = [
                    100.0
                    * coutputs.argmax(dim=-1).eq(labels).sum()
                    / max(n_tokens, 1.0)
                    for coutputs in outputs
                ]
            else:
                outputs = [
                    sum([F.softmax(o, dim=1) for o in coutputs]) / len(coutputs)
                    for coutputs in outputs
                ]
                top1_accs = [
                    100.0 * coutputs.max(dim=1).indices.eq(labels).sum() / batch_size
                    for coutputs in outputs
                ]
            # Update the display meters with LOCAL (this-rank) acc/loss every
            # iter. These meters feed only the progress line — the metrics that
            # drive early-stop and best-checkpoint selection (F1/recall) are
            # computed at epoch end from all_gather'd preds/labels below, NOT
            # from these meters. The cross-rank AllReduce that used to run here
            # EVERY iter (~12 blocking 24-rank collectives/iter + float() host
            # syncs, all just to average the displayed number) is deferred to
            # log cadence (itr % 10) — result-neutral, removes the per-iter
            # comm/sync stall. `float()` on a 0-dim tensor is a cheap local sync.
            for t1m, t1a in zip(top1_meters, top1_accs):
                t1m.update(float(t1a))
            loss_vals = [sum(float(lij) for lij in li) / len(li) for li in losses]
            for lm, lv in zip(loss_meters, loss_vals):
                lm.update(lv)
            # Collect predictions + labels per-classifier so we can compute
            # macro/weighted F1 + macro recall at epoch end. `outputs` is already
            # softmax-averaged across views above. REVERTED to the original
            # per-iter .cpu().numpy() form: the "keep on device, cat once at
            # epoch end" optimization CRASHED the live path at the epoch-end
            # gather ("Storage size calculation overflowed") — reproducibly, and
            # NOT fixed by int16->int64 (so int16 was never the cause). The old
            # per-iter D2H copy is a hard sync that keeps the buffer well-formed;
            # and the profiler put this path at <0.1% of iter time, so there was
            # never a real speedup to chase here. Correctness > a non-win.
            for ci, coutputs in enumerate(outputs):
                preds_chunks[ci].append(
                    coutputs.argmax(dim=-1).detach().cpu().reshape(-1).numpy().astype(np.int64)
                )
                if collect_probs and not training:
                    probs_chunks[ci].append(
                        coutputs.detach().float().cpu().reshape(-1, coutputs.shape[-1]).numpy().astype(np.float32)
                    )
            labels_chunks.append(
                labels.detach().cpu().reshape(-1).numpy().astype(np.int64)
            )
            if collect_probs and not training:
                # Hash `sample_paths` (data[3]) to a deterministic 63-bit int64 per clip!
                # Do NOT use `row_indices` (data[2]): export_feature_cache resets
                # `row_counter = 0` on EVERY export rank, so `row_indices` is per-rank
                # local `0..111` (deduplicating on it collapses 48 export ranks to 1!).
                # `sample_paths` is the exact clip path string, globally unique across ranks.
                if use_cached_features and len(data) >= 4 and isinstance(data[3], (list, tuple)):
                    import hashlib as _hl
                    clip_ids = np.array(
                        [int.from_bytes(_hl.blake2b(str(p).encode("utf-8"), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF for p in data[3]],
                        dtype=np.int64,
                    )
                    t_len = int(labels.numel()) // max(len(clip_ids), 1)
                    tok_ids = ((clip_ids[:, None] * 64) + np.arange(max(t_len, 1))[None, :]).reshape(-1)
                    row_id_chunks.append(tok_ids.astype(np.int64))
                else:
                    row_id_chunks.append(np.full(int(labels.numel()), -1, dtype=np.int64))
        maybe_sync(device, timed_iteration and profile_cuda_sync)
        loss_time = time.perf_counter() - loss_start_time

        backward_time = 0.0
        if training:
            maybe_sync(device, timed_iteration and profile_cuda_sync)
            backward_start_time = time.perf_counter()
            # Sum EVERY head's loss into ONE scalar, guarding against hot-edge
            # head overflow (`lr = 0.025` on `tiny`) so a single exploding head
            # in `_MultiHeadModule` cannot poison DDP static_graph or other heads!
            # NOTE: above (`with torch.no_grad():`), `outputs` was overwritten
            # with softmax probs, so we use `head_raw_outputs` saved right after
            # the forward pass when constructing a 0-grad graph touch.
            safe_head_losses = []
            for _hi, _li in enumerate(losses):
                _hsum = sum(_li)
                _is_fin = torch.isfinite(_hsum)
                if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                    _fin_flag = _is_fin.to(dtype=torch.int32)
                    torch.distributed.all_reduce(_fin_flag, op=torch.distributed.ReduceOp.MIN)
                    _all_fin = bool(_fin_flag.item() == 1)
                else:
                    _all_fin = bool(_is_fin.item())
                if _all_fin:
                    safe_head_losses.append(_hsum)
                else:
                    safe_head_losses.append(sum(torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0 for o in head_raw_outputs[_hi]))
            total_loss = sum(safe_head_losses)
            is_boundary = ((itr + 1) % accum_steps == 0) or (itr + 1 == len(data_loader))
            if accum_steps > 1:
                total_loss = total_loss / accum_steps
            _sync_ctx = (
                contextlib.nullcontext()
                if (is_boundary or heads_ddp is None)
                else heads_ddp.no_sync()
            )
            with _sync_ctx:
                if use_bfloat16:
                    scaler[0].scale(total_loss).backward()
                else:
                    total_loss.backward()
            if is_boundary:
                for _ci, (_c, _o) in enumerate(zip(classifiers, optimizer)):
                    _params = list(unwrap_module(_c).parameters())
                    _has_grad = any(p.grad is not None for p in _params)
                    _local_ok = _has_grad and all(
                        torch.isfinite(p.grad).all() for p in _params if p.grad is not None
                    )
                    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                        _gflag = torch.tensor([1 if _local_ok else 0], dtype=torch.int32, device=device)
                        torch.distributed.all_reduce(_gflag, op=torch.distributed.ReduceOp.MIN)
                        _grad_ok = bool(_gflag.item() == 1)
                    else:
                        _grad_ok = bool(_local_ok)
                    if not _grad_ok:
                        _o.zero_grad()
                        continue
                    if use_bfloat16:
                        scaler[_ci].unscale_(_o)
                        if grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(_params, grad_clip)
                        scaler[_ci].step(_o)
                        scaler[_ci].update()
                    else:
                        if grad_clip > 0.0:
                            torch.nn.utils.clip_grad_norm_(_params, grad_clip)
                        _o.step()
                    _o.zero_grad()
                if (
                    head_param_bcast
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                    and torch.distributed.get_world_size() > 1
                ):
                    if hasattr(torch, "xpu") and device.type == "xpu":
                        torch.xpu.synchronize()
                    for _c in classifiers:
                        for _p in unwrap_module(_c).parameters():
                            torch.distributed.broadcast(_p.data.contiguous(), src=0)
            maybe_sync(device, timed_iteration and profile_cuda_sync)
            backward_time = time.perf_counter() - backward_start_time

        iter_total_time = time.perf_counter() - iter_start_time

        if timed_iteration:
            timing_meters["data"].update(data_wait_time)
            timing_meters["transfer"].update(transfer_time)
            timing_meters["encoder"].update(encoder_time)
            timing_meters["head"].update(head_time)
            timing_meters["loss"].update(loss_time)
            timing_meters["backward"].update(backward_time)
            timing_meters["total"].update(iter_total_time)

        _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
        _agg_loss = np.array([lm.avg for lm in loss_meters])
        if itr % 10 == 0:
            # Only NOW pay for cross-rank averaging, so the printed number is a
            # global mean (matches the old per-iter behavior at log points) but
            # we do ~1 reduce per 10 iters instead of ~12 per iter. Display-only.
            _disp_top1 = np.array(
                [float(AllReduce.apply(torch.tensor(v, device=device))) for v in _agg_top1]
            )
            _disp_loss = np.array(
                [float(AllReduce.apply(torch.tensor(v, device=device))) for v in _agg_loss]
            )
            logger.info(
                "[%5d] %.3f%% [%.3f%% %.3f%%] loss: %.3f [mem: %.2e]"
                % (
                    itr,
                    _disp_top1.max(),
                    _disp_top1.mean(),
                    _disp_top1.min(),
                    _disp_loss.max(),
                    max_mem_mb(device),
                )
            )
        if profile_timing and timed_iteration and (itr % profile_log_interval == 0) and is_main_process():
            total_avg = max(timing_meters["total"].avg, 1e-9)
            logger.info(
                (
                    "TIMING[%5d][%s] data=%.3fs (%.1f%%) h2d=%.3fs (%.1f%%) "
                    "encoder=%.3fs (%.1f%%) head=%.3fs (%.1f%%) loss=%.3fs (%.1f%%) "
                    "backward=%.3fs (%.1f%%) total=%.3fs"
                )
                % (
                    itr,
                    "train" if training else "val",
                    timing_meters["data"].avg,
                    100.0 * timing_meters["data"].avg / total_avg,
                    timing_meters["transfer"].avg,
                    100.0 * timing_meters["transfer"].avg / total_avg,
                    timing_meters["encoder"].avg,
                    100.0 * timing_meters["encoder"].avg / total_avg,
                    timing_meters["head"].avg,
                    100.0 * timing_meters["head"].avg / total_avg,
                    timing_meters["loss"].avg,
                    100.0 * timing_meters["loss"].avg / total_avg,
                    timing_meters["backward"].avg,
                    100.0 * timing_meters["backward"].avg / total_avg,
                    timing_meters["total"].avg,
                )
            )

        if (training and sub_epoch_save_fn is not None and save_every_iters
                and (itr + 1) % save_every_iters == 0):
            sub_epoch_save_fn()
            if itr == save_every_iters - 1 or itr % (10 * save_every_iters) == 0:
                logger.info("Sub-epoch checkpoint saved at iter %d", itr + 1)

        prev_iter_end_time = time.perf_counter()

    # Concatenate per-iter chunks. Returns per-classifier preds (list of
    # numpy arrays, one per head) and a single labels array shared by all
    # heads. The caller is responsible for all-gather + metric computation
    # on rank 0.
    # Concatenate the per-iter numpy chunks (chunks are already CPU numpy — see
    # the per-iter collection above; the on-device variant crashed the live
    # gather and was reverted).
    per_head_preds = [
        np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
        for chunks in preds_chunks
    ]
    labels_np = np.concatenate(labels_chunks) if labels_chunks else np.zeros(0, dtype=np.int64)
    # Reduce the display acc/loss ONCE at epoch end (was implicitly global via
    # the per-iter AllReduce). These feed only the cosmetic train_acc/train_loss
    # CSV columns; the F1/recall metrics that drive early-stop come from
    # per_head_preds via the caller's all_gather. One reduce/epoch, not per-iter.
    if _agg_top1.size:
        _agg_top1 = np.array(
            [float(AllReduce.apply(torch.tensor(v, device=device))) for v in _agg_top1]
        )
        _agg_loss = np.array(
            [float(AllReduce.apply(torch.tensor(v, device=device))) for v in _agg_loss]
        )
    _best_top1 = float(np.nanmax(_agg_top1)) if (_agg_top1.size and not np.all(np.isnan(_agg_top1))) else float("nan")
    _best_loss = float(np.nanmin(_agg_loss)) if (_agg_loss.size and not np.all(np.isnan(_agg_loss))) else float("nan")
    if collect_probs and not training:
        per_head_probs = [
            np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)
            for chunks in probs_chunks
        ]
        row_ids_np = np.concatenate(row_id_chunks) if row_id_chunks else np.zeros(0, dtype=np.int64)
        return _best_top1, _best_loss, per_head_preds, labels_np, per_head_probs, row_ids_np
    return _best_top1, _best_loss, per_head_preds, labels_np


def load_checkpoint(device, r_path, classifiers, opt, scaler, val_only=False, encoder=None):
    checkpoint = robust_checkpoint_loader(r_path, map_location=torch.device("cpu"))
    logger.info(f"read-path: {r_path}")

    # -- loading classifier heads
    pretrained_dict = checkpoint["classifiers"]
    msg = [
        c.load_state_dict(adapt_state_dict_for_model(c, pd))
        for c, pd in zip(classifiers, pretrained_dict)
    ]

    # -- loading the fine-tuned encoder (partial-unfreeze runs only).
    # save_checkpoint persists checkpoint["encoder"] iff encoder_finetune. WITHOUT
    # this, a requeued FT run resets the encoder to pretrained weights while keeping
    # the trained head + stale Adam moments -> the resumed segments are NOT continuous
    # fine-tunes. Frozen probes never write this key, so the branch is a no-op there.
    if encoder is not None and "encoder" in checkpoint:
        # `encoder` here is the ClipAggregation WRAPPER, and _build_save_dict
        # saved the wrapper too, so the `model.` prefixes line up and a plain
        # load works. load_encoder_state_dict normalizes prefixes either way
        # and -- the point -- REFUSES a near-zero-overlap load instead of
        # silently resuming a fine-tune from random weights.
        enc_msg = load_encoder_state_dict(
            unwrap_module(encoder), checkpoint["encoder"], source="checkpoint['encoder']@resume"
        )
        logger.info(f"restored fine-tuned encoder from checkpoint with msg: {enc_msg}")
    elif encoder is not None:
        logger.warning(
            "load_checkpoint: encoder passed but checkpoint has no 'encoder' key "
            "(pre-fix checkpoint or frozen run); encoder kept at pretrained weights."
        )

    # Best-tracking tuple: (best_val_acc, best_val_acc_epoch,
    # best_val_f1, best_val_f1_epoch). Older checkpoints (pre-newsplit) won't
    # have these keys; default to -inf so the first new epoch always wins.
    bests = (
        float(checkpoint.get("best_val_acc", float("-inf"))),
        int(checkpoint.get("best_val_acc_epoch", 0)),
        float(checkpoint.get("best_val_f1", float("-inf"))),
        int(checkpoint.get("best_val_f1_epoch", 0)),
    )

    if val_only:
        logger.info(f"loaded pretrained classifier from epoch with msg: {msg}")
        return classifiers, opt, scaler, 0, bests

    epoch = checkpoint["epoch"]
    logger.info(f"loaded pretrained classifier from epoch {epoch} with msg: {msg}")

    # -- loading optimizer
    [o.load_state_dict(pd) for o, pd in zip(opt, checkpoint["opt"])]

    if scaler is not None:
        [s.load_state_dict(pd) for s, pd in zip(scaler, checkpoint["scaler"])]

    logger.info(f"loaded optimizers from epoch {epoch}")

    return classifiers, opt, scaler, epoch, bests


def load_pretrained(encoder, pretrained, checkpoint_key="target_encoder"):
    logger.info(f"Loading pretrained model from {pretrained}")
    checkpoint = robust_checkpoint_loader(pretrained, map_location="cpu")
    try:
        pretrained_dict = checkpoint[checkpoint_key]
    except Exception:
        pretrained_dict = checkpoint["encoder"]

    # The `except` above falls back to checkpoint["encoder"], which for an FT
    # probe checkpoint is the ClipAggregation-wrapped dict (`model.` prefixes).
    # load_encoder_state_dict normalizes that and refuses a near-zero-overlap
    # load rather than silently leaving the encoder at its init weights.
    pretrained_dict = strip_encoder_prefixes(pretrained_dict)
    for k, v in encoder.state_dict().items():
        if k in pretrained_dict and pretrained_dict[k].shape != v.shape:
            logger.info(f"{pretrained_dict[k].shape} | {v.shape}")
            logger.info(f"key '{k}' is of different shape in model and loaded state dict")
            exit(1)
    msg = load_encoder_state_dict(encoder, pretrained_dict, source=f"{checkpoint_key}@load_pretrained")
    print(encoder)
    logger.info(f"loaded pretrained encoder from epoch: {checkpoint['epoch']}\n path: {pretrained}")
    del checkpoint
    return encoder


DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def make_dataloader(
    root_path,
    batch_size,
    world_size,
    rank,
    dataset_type="VideoDataset",
    img_size=224,
    frames_per_clip=16,
    frame_step=4,
    num_segments=8,
    eval_duration=None,
    num_views_per_segment=1,
    allow_segment_overlap=True,
    training=False,
    num_workers=12,
    subset_file=None,
    normalization=None,
    sequence_labels=False,
    train_frac=1.0,
    subset_seed=0,
):
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    # Make Video Transforms
    transform = make_transforms(
        training=training,
        num_views_per_clip=num_views_per_segment,
        random_horizontal_flip=False,
        random_resize_aspect_ratio=(0.75, 4 / 3),
        random_resize_scale=(0.08, 1.0),
        reprob=0.25,
        auto_augment=True,
        motion_shift=False,
        crop_size=img_size,
        normalize=normalization,
    )

    data_loader, data_sampler = init_data(
        data=dataset_type,
        root_path=root_path,
        transform=transform,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        clip_len=frames_per_clip,
        frame_sample_rate=frame_step,
        duration=eval_duration,
        num_clips=num_segments,
        allow_clip_overlap=allow_segment_overlap,
        num_workers=num_workers,
        drop_last=False,
        subset_file=subset_file,
        sequence_labels=sequence_labels,
        train_frac=train_frac,
        subset_seed=subset_seed,
    )
    return data_loader, data_sampler


def export_feature_cache(
    *,
    encoder,
    cache_root,
    dataset_type,
    root_path,
    resolution,
    frames_per_clip,
    frame_step,
    num_segments,
    num_views_per_segment,
    allow_segment_overlap,
    sequence_labels,
    normalization,
    batch_size,
    num_workers,
    world_size,
    rank,
    device,
    use_bfloat16,
    shard_size=64,
    pool_spatial="none",
    tokens_per_clip=None,
    provenance=None,
):
    """Run the frozen encoder once over a dataset and write a backbone-feature
    cache that BackboneFeatureCacheDataset can read.

    The stored per-sample feature is the EXACT live-path output stacked over
    views: features[i] has shape [num_views, *encoder_out], so the reader's
    `features[:, view_idx]` equals the live `encoder(clips, clip_indices)[view_idx]`.
    Deterministic (training=False transform, no shuffle); spatial pooling is NOT
    applied here -- it is a learnable part of the head -- so we cache full tokens.
    """
    from src.datasets.video_dataset import make_videodataset

    device = torch.device(device) if isinstance(device, str) else device
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    out_dir = Path(cache_root) / f"rank_{rank}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic (val-style) transform; no augmentation. return_sample_path so
    # the cache carries clip paths. shuffle off so row_index == enumeration order.
    transform = make_transforms(
        training=False,
        num_views_per_clip=num_views_per_segment,
        crop_size=resolution,
        normalize=normalization,
    )
    _dataset, data_loader, _sampler = make_videodataset(
        data_paths=root_path,
        batch_size=batch_size,
        frames_per_clip=frames_per_clip,
        frame_step=frame_step,
        num_clips=num_segments,
        allow_clip_overlap=allow_segment_overlap,
        transform=transform,
        world_size=world_size,
        rank=rank,
        drop_last=False,
        num_workers=num_workers,
        sequence_labels=sequence_labels,
        return_sample_path=True,
        shuffle=False,
        random_clip_sampling=False,
    )

    encoder.eval()
    shards_meta = []
    buf_feats, buf_labels, buf_rows, buf_paths = [], [], [], []
    feature_shape = None
    row_counter = 0
    shard_idx = 0

    def _flush():
        nonlocal shard_idx
        if not buf_feats:
            return
        feats = torch.stack(buf_feats, dim=0)  # [N, num_views, *enc_out]
        # Labels: stack so scalar->[N], per-clip sequence vectors->[N, T]. The
        # reader returns each row as-is; default collate then matches the live
        # `labels` shape ([B] or [B, T]).
        labels_t = torch.stack([torch.as_tensor(l, dtype=torch.long) for l in buf_labels], dim=0)
        shard_name = f"shard_{shard_idx:05d}.pt"
        torch.save(
            {
                "features": feats,
                "labels": labels_t,
                "row_indices": torch.tensor(buf_rows, dtype=torch.long),
                "sample_paths": list(buf_paths),
            },
            out_dir / shard_name,
        )
        shards_meta.append({"path": shard_name, "num_samples": feats.shape[0]})
        shard_idx += 1
        buf_feats.clear(); buf_labels.clear(); buf_rows.clear(); buf_paths.clear()

    with torch.no_grad():
        for data in data_loader:
            clips = [[dij.to(device, non_blocking=True) for dij in di] for di in data[0]]
            labels = data[1]
            clip_indices = [d.to(device, non_blocking=True) for d in data[2]]
            paths = data[3]
            with torch.amp.autocast(device.type,
                                    dtype=torch.bfloat16 if use_bfloat16 else torch.float16,
                                    enabled=use_bfloat16):
                outputs = encoder(clips, clip_indices)  # list[num_views] of [B, ...]
            # Stack views -> [B, num_views, *enc_out]; store bf16 on CPU.
            feats = torch.stack(outputs, dim=1).to(torch.bfloat16).cpu()
            if pool_spatial == "mean":
                # feats: [B, num_views, num_clips, TS, D] with TS = T_clip * S.
                # Mean over the spatial axis S so the cache stores one token per
                # (clip, temporal) step: [B, num_views, num_clips, T_clip, D].
                # Token order is T-major/S-minor (temporal-major reshape: TS -> [tokens_per_clip, S]).
                if feats.dim() != 5:
                    raise ValueError(
                        "export_pool_spatial='mean' expects preserve_clip_dim "
                        f"features [B,V,NC,TS,D], got shape {tuple(feats.shape)}. "
                        "Pooled cache is only valid for per-frame heads."
                    )
                B_, V_, NC_, TS_, D_ = feats.shape
                if tokens_per_clip is None or TS_ % tokens_per_clip != 0:
                    raise ValueError(
                        f"TS={TS_} not divisible by tokens_per_clip="
                        f"{tokens_per_clip}; cannot infer spatial axis to pool."
                    )
                S_ = TS_ // tokens_per_clip
                feats = feats.reshape(B_, V_, NC_, tokens_per_clip, S_, D_).mean(
                    dim=4
                )  # -> [B, V, NC, tokens_per_clip, D]
            if feature_shape is None:
                feature_shape = list(feats.shape[1:])  # [num_views, *enc_out]
            # sequence_labels -> label is a per-clip tensor; store as-is via list.
            for i in range(feats.shape[0]):
                buf_feats.append(feats[i])
                buf_labels.append(labels[i])  # scalar or [T] tensor; stacked at flush
                buf_rows.append(row_counter); row_counter += 1
                buf_paths.append(paths[i])
            if len(buf_feats) >= shard_size:
                _flush()
    _flush()

    manifest = {
        "status": "completed",
        "world_size": int(world_size),
        "rank": int(rank),
        "feature_shape_per_sample": feature_shape,
        "shards": shards_meta,
        # Fast-probe marker: "mean" means the spatial token axis was pooled at
        # export, so the head MUST skip its (learnable) spatial pool. "none" =
        # full unpooled tokens (accuracy-max, head pools spatially itself).
        "pooled": pool_spatial,
        "tokens_per_clip": int(tokens_per_clip) if tokens_per_clip else None,
        "provenance": provenance or {},
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(
        f"[export rank {rank}] wrote {len(shards_meta)} shards, "
        f"{row_counter} samples -> {out_dir} (feature_shape={feature_shape})"
    )
    return row_counter


def make_probe_dataloader(
    root_path,
    batch_size,
    world_size,
    rank,
    dataset_type="VideoDataset",
    img_size=224,
    frames_per_clip=16,
    frame_step=4,
    num_segments=8,
    eval_duration=None,
    num_views_per_segment=1,
    allow_segment_overlap=True,
    training=False,
    num_workers=12,
    normalization=None,
    cache_root=None,
    cache_num_workers=1,
    cache_require_complete=True,
    sequence_labels=False,
    train_frac=1.0,
    subset_seed=0,
):
    if cache_root is not None:
        _, data_loader, data_sampler = make_backbone_feature_cache(
            cache_root=cache_root,
            batch_size=batch_size,
            training=training,
            rank=rank,
            world_size=world_size,
            num_workers=cache_num_workers,
            pin_mem=True,
            persistent_workers=True,
            require_complete_export=cache_require_complete,
            train_frac=train_frac,
            subset_seed=subset_seed,
        )
        return data_loader, data_sampler, True

    data_loader, data_sampler = make_dataloader(
        root_path=root_path,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        dataset_type=dataset_type,
        img_size=img_size,
        frames_per_clip=frames_per_clip,
        frame_step=frame_step,
        num_segments=num_segments,
        eval_duration=eval_duration,
        num_views_per_segment=num_views_per_segment,
        allow_segment_overlap=allow_segment_overlap,
        training=training,
        num_workers=num_workers,
        normalization=normalization,
        sequence_labels=sequence_labels,
        train_frac=train_frac,
        subset_seed=subset_seed,
    )
    return data_loader, data_sampler, False


def init_opt(
    classifiers,
    iterations_per_epoch,
    opt_kwargs,
    num_epochs,
    use_bfloat16=False,
    encoder_params=None,
    encoder_sched=None,
    exclude_1d_wd=False,
):
    """Build one AdamW per classifier head.

    When ``encoder_params`` is given (partial encoder fine-tune), the encoder's
    trainable params are added as a SECOND param group on the (single) head's
    optimizer, with its own low-LR cosine schedule from ``encoder_sched``. This
    path requires exactly ONE head (multi-head loss-summing would pull a shared
    trainable encoder with 3 different head LRs at once, which is ill-posed) --
    the caller enforces len(classifiers)==1 when fine-tuning.
    """
    optimizers, schedulers, wd_schedulers, scalers = [], [], [], []
    for ci, (c, kwargs) in enumerate(zip(classifiers, opt_kwargs)):
        if exclude_1d_wd:
            decay_params = [p for n, p in c.named_parameters() if p.requires_grad and p.ndim >= 2 and "bias" not in n]
            nodecay_params = [p for n, p in c.named_parameters() if p.requires_grad and (p.ndim < 2 or "bias" in n)]
            param_groups = [
                {
                    "params": decay_params,
                    "mc_warmup_steps": int(kwargs.get("warmup") * iterations_per_epoch),
                    "mc_start_lr": kwargs.get("start_lr"),
                    "mc_ref_lr": kwargs.get("ref_lr"),
                    "mc_final_lr": kwargs.get("final_lr"),
                    "mc_ref_wd": kwargs.get("ref_wd"),
                    "mc_final_wd": kwargs.get("final_wd"),
                },
                {
                    "params": nodecay_params,
                    "mc_warmup_steps": int(kwargs.get("warmup") * iterations_per_epoch),
                    "mc_start_lr": kwargs.get("start_lr"),
                    "mc_ref_lr": kwargs.get("ref_lr"),
                    "mc_final_lr": kwargs.get("final_lr"),
                    "mc_ref_wd": 0.0,
                    "mc_final_wd": 0.0,
                    "weight_decay": 0.0,
                },
            ]
        else:
            param_groups = [
                {
                    "params": (p for n, p in c.named_parameters()),
                    "mc_warmup_steps": int(kwargs.get("warmup") * iterations_per_epoch),
                    "mc_start_lr": kwargs.get("start_lr"),
                    "mc_ref_lr": kwargs.get("ref_lr"),
                    "mc_final_lr": kwargs.get("final_lr"),
                    "mc_ref_wd": kwargs.get("ref_wd"),
                    "mc_final_wd": kwargs.get("final_wd"),
                }
            ]
        if encoder_params is not None and ci == 0:
            if exclude_1d_wd:
                enc_decay = [p for p in encoder_params if p.ndim >= 2]
                enc_nodecay = [p for p in encoder_params if p.ndim < 2]
                if enc_decay:
                    param_groups.append(
                        {
                            "params": enc_decay,
                            "mc_warmup_steps": int(encoder_sched["warmup"] * iterations_per_epoch),
                            "mc_start_lr": encoder_sched["start_lr"],
                            "mc_ref_lr": encoder_sched["ref_lr"],
                            "mc_final_lr": encoder_sched["final_lr"],
                            "mc_ref_wd": encoder_sched["ref_wd"],
                            "mc_final_wd": encoder_sched["final_wd"],
                        }
                    )
                if enc_nodecay:
                    param_groups.append(
                        {
                            "params": enc_nodecay,
                            "mc_warmup_steps": int(encoder_sched["warmup"] * iterations_per_epoch),
                            "mc_start_lr": encoder_sched["start_lr"],
                            "mc_ref_lr": encoder_sched["ref_lr"],
                            "mc_final_lr": encoder_sched["final_lr"],
                            "mc_ref_wd": 0.0,
                            "mc_final_wd": 0.0,
                            "weight_decay": 0.0,
                        }
                    )
            else:
                param_groups.append(
                    {
                        "params": encoder_params,
                        "mc_warmup_steps": int(encoder_sched["warmup"] * iterations_per_epoch),
                        "mc_start_lr": encoder_sched["start_lr"],
                        "mc_ref_lr": encoder_sched["ref_lr"],
                        "mc_final_lr": encoder_sched["final_lr"],
                        "mc_ref_wd": encoder_sched["ref_wd"],
                        "mc_final_wd": encoder_sched["final_wd"],
                    }
                )
            logger.info(
                "init_opt: added encoder param group (fine-tune) ref_lr=%.2e wd=%.2e",
                encoder_sched["ref_lr"], encoder_sched["ref_wd"],
            )
        logger.info("Using AdamW")
        optimizers += [torch.optim.AdamW(param_groups)]
        schedulers += [WarmupCosineLRSchedule(optimizers[-1], T_max=int(num_epochs * iterations_per_epoch))]
        wd_schedulers += [CosineWDSchedule(optimizers[-1], T_max=int(num_epochs * iterations_per_epoch))]
        # The training loop always routes through the scaler when use_bfloat16
        # (s.scale/step/update), so we need a valid object — but bf16 needs no
        # loss scaling. A *disabled* device-generic GradScaler is a pass-through
        # (scale=identity, step=optimizer.step, update=no-op) that does no
        # device-specific work, so it is XPU-safe and numerically matches the
        # CUDA bf16 path within noise.
        scalers += [torch.amp.GradScaler(enabled=False) if use_bfloat16 else None]
    return optimizers, scalers, schedulers, wd_schedulers


class WarmupCosineLRSchedule(object):

    def __init__(self, optimizer, T_max, last_epoch=-1):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        for group in self.optimizer.param_groups:
            ref_lr = group.get("mc_ref_lr")
            final_lr = group.get("mc_final_lr")
            start_lr = group.get("mc_start_lr")
            warmup_steps = group.get("mc_warmup_steps")
            T_max = self.T_max - warmup_steps
            if self._step < warmup_steps:
                progress = float(self._step) / float(max(1, warmup_steps))
                new_lr = start_lr + progress * (ref_lr - start_lr)
            else:
                # -- progress after warmup
                progress = float(self._step - warmup_steps) / float(max(1, T_max))
                new_lr = max(
                    final_lr,
                    final_lr + (ref_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress)),
                )
            group["lr"] = new_lr


class CosineWDSchedule(object):

    def __init__(self, optimizer, T_max):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        progress = self._step / self.T_max

        for group in self.optimizer.param_groups:
            ref_wd = group.get("mc_ref_wd")
            final_wd = group.get("mc_final_wd")
            new_wd = final_wd + (ref_wd - final_wd) * 0.5 * (1.0 + math.cos(math.pi * progress))
            if final_wd <= ref_wd:
                new_wd = max(final_wd, new_wd)
            else:
                new_wd = min(final_wd, new_wd)
            group["weight_decay"] = new_wd
