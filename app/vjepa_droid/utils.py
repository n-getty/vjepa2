# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import hashlib
import logging
import os
import re
import shutil
import sys
import time

import torch

import app.vjepa_2_1.models.vision_transformer as video_vit
import src.models.ac_predictor as vit_ac_pred
import src.models.vision_transformer as video_vit_2_0
from src.utils.checkpoint_loader import robust_checkpoint_loader
from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule, WSDSchedule

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def _normalize_state_dict_keys(state_dict):
    normalized = {}
    for key, val in state_dict.items():
        if key.startswith("module."):
            key = key.removeprefix("module.")
        if key.startswith("backbone."):
            key = key.removeprefix("backbone.")
        normalized[key] = val
    return normalized


def _target_state_dict_prefix(module):
    first_key = next(iter(module.state_dict()), "")
    if first_key.startswith("module.backbone."):
        return "module.backbone."
    if first_key.startswith("backbone."):
        return "backbone."
    if first_key.startswith("module."):
        return "module."
    return ""


def _prepare_state_dict_for_module(module, pretrained_dict):
    prefix = _target_state_dict_prefix(module)
    normalized = _normalize_state_dict_keys(pretrained_dict)
    return {f"{prefix}{k}": v for k, v in normalized.items()}


def _load_pretrained_module(module, pretrained_dict, module_name, epoch, min_match_frac=0.5, strict=False):
    """Load a state dict into `module`, failing loudly on a low match fraction.

    Ported from app/vjepa_2_1/utils.py: a wrong key-prefix guess or unexpected
    checkpoint layout makes (almost) every key "missing", and
    load_state_dict(strict=False) silently trains the module from init while
    the loss curve still looks plausible. min_match_frac defaults higher than
    2.1's 0.5 for the AC encoder specifically (see call site) because 50% is
    too permissive for the failure this exists to catch (CLAUDE.md §0.7).
    """
    prepared_dict = _prepare_state_dict_for_module(module, pretrained_dict)
    model_keys = module.state_dict()
    missing, shape_mismatch, matched = [], [], 0
    for key, value in model_keys.items():
        if key not in prepared_dict:
            missing.append(key)
        elif prepared_dict[key].shape != value.shape:
            shape_mismatch.append(key)
            prepared_dict[key] = value  # keep model's init tensor on mismatch
        else:
            matched += 1

    if strict:
        unexpected = sorted(set(prepared_dict) - set(model_keys))
        if missing or shape_mismatch or unexpected:
            raise RuntimeError(
                f"Strict load failed for '{module_name}' (epoch {epoch}): {len(missing)} missing "
                f"{missing[:5]}, {len(unexpected)} unexpected {unexpected[:5]}, "
                f"{len(shape_mismatch)} shape-mismatched {shape_mismatch[:5]}."
            )

    n_total = max(1, len(model_keys))
    match_frac = matched / n_total
    if match_frac < min_match_frac:
        raise RuntimeError(
            f"load_pretrained: only {matched}/{n_total} keys "
            f"({match_frac:.1%}) of '{module_name}' matched the checkpoint "
            f"(epoch {epoch}); {len(missing)} missing, "
            f"{len(shape_mismatch)} shape-mismatched. This almost always means "
            f"a wrong checkpoint key or prefix, or an encoder-class mismatch "
            f"(see CLAUDE.md §0.7) — the module would train from init. "
            f"First few missing: {missing[:5]}. "
            f"First few checkpoint keys: {list(prepared_dict)[:5]}."
        )

    if missing:
        logger.warning(
            "load_pretrained[%s]: %d/%d keys missing from checkpoint (kept at init). First few: %s",
            module_name, len(missing), n_total, missing[:5],
        )
    if shape_mismatch:
        logger.warning(
            "load_pretrained[%s]: %d keys shape-mismatched (kept at init): %s",
            module_name, len(shape_mismatch), shape_mismatch[:5],
        )
    msg = module.load_state_dict(prepared_dict, strict=False)
    logger.info(
        "loaded pretrained %s from epoch %s: matched %d/%d keys (%.1f%%); load_state_dict msg: %s",
        module_name, epoch, matched, n_total, 100.0 * match_frac, msg,
    )


def load_pretrained(
    r_path,
    encoder=None,
    predictor=None,
    target_encoder=None,
    context_encoder_key="encoder",
    target_encoder_key="target_encoder",
    load_predictor=False,
    load_encoder=True,
    min_match_frac_encoder=0.9,
    strict=False,
):
    logger.info(f"Loading pretrained model from {r_path}")
    # mmap=True: load_pretrained never reads checkpoint["opt"]/["scaler"] (that's
    # load_checkpoint's resume path, below) -- but a pretrained checkpoint's
    # optimizer state is often comparable in size to the model itself (e.g. the
    # ViT-g/1B pilot checkpoint: 8.1GB encoder+target_encoder, 8.5GB unused Adam
    # state). Every one of N ranks on a node calling torch.load() without mmap
    # eagerly materializes ALL of it into host RAM regardless of what's actually
    # read afterward; at ppn=12 this exceeded a node's memory and killed a smoke
    # test (Exit_status=-20, no traceback -- an OOM killer signature, not a
    # Python exception). mmap defers materialization to first access per tensor,
    # so the untouched opt/scaler state never gets paged in.
    checkpoint = robust_checkpoint_loader(r_path, map_location=torch.device("cpu"), mmap=True)

    epoch = checkpoint["epoch"]

    if load_encoder:
        _load_pretrained_module(
            encoder, checkpoint[context_encoder_key], "encoder", epoch,
            min_match_frac=min_match_frac_encoder, strict=strict,
        )

    if load_predictor:
        _load_pretrained_module(
            predictor, checkpoint["predictor"], "predictor", epoch,
            min_match_frac=0.5, strict=strict,
        )

    if load_encoder and target_encoder is not None:
        _load_pretrained_module(
            target_encoder, checkpoint[target_encoder_key], "target_encoder", epoch,
            min_match_frac=min_match_frac_encoder, strict=strict,
        )

    del checkpoint

    return (
        encoder,
        predictor,
        target_encoder,
    )


def resolve_resume_source(folder, resume_checkpoint):
    """Pick the training checkpoint to resume from: (path, source), source in explicit/latest/fresh.

    An explicit `meta.resume_checkpoint` is honoured whether or not `<folder>/latest.pt`
    exists, and a missing explicit path is an error even when latest.pt is valid -- never
    silently start fresh or substitute a different checkpoint.
    """
    latest = os.path.join(folder, "latest.pt")
    if resume_checkpoint:
        path = os.path.join(folder, resume_checkpoint)
        if not os.path.isfile(path):
            hint = (
                f" ({latest} exists but is NOT substituted; set resume_checkpoint: null to auto-resume from it)"
                if os.path.exists(latest)
                else ""
            )
            raise FileNotFoundError(
                f"meta.resume_checkpoint={resume_checkpoint!r} resolves to {path}, which does not exist{hint}"
            )
        if os.path.exists(latest) and not os.path.samefile(path, latest):
            # Fail closed: a chained slice with a staged explicit resume would otherwise replay
            # the same epoch forever, and silently preferring latest would ignore the operator.
            raise RuntimeError(
                f"meta.resume_checkpoint={path} and a different {latest} both exist. Either set "
                f"meta.resume_checkpoint: null to continue the chain from latest.pt, or move latest.pt "
                f"aside to restart from the explicit checkpoint."
            )
        return path, "explicit"
    if os.path.exists(latest):
        return latest, "latest"
    return None, "fresh"


_RESUME_SOURCE_CODES = {"fresh": 0, "latest": 1, "explicit": 2}


def _dist_on():
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def agree_resume_source(source, device):
    """Every rank (unconditionally) votes its resume source; None = could not resolve.
    Raises on EVERY rank if any rank failed or the ranks disagree."""
    code = -1 if source is None else _RESUME_SOURCE_CODES[source]
    t = torch.tensor([code, -code], dtype=torch.int64, device=device)
    if _dist_on():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    hi, lo = int(t[0].item()), -int(t[1].item())
    if lo < 0 or hi != lo:
        raise RuntimeError(f"resume source unresolved or not agreed across ranks (codes {lo}..{hi}, local {code})")


def agree_save_status(err, device):
    """Every rank (unconditionally) votes its local save outcome; True if ANY rank failed."""
    t = torch.tensor([0 if err is None else 1], dtype=torch.int32, device=device)
    if _dist_on():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MAX)
    return bool(int(t.item()))


def new_generation(epoch, device):
    """Rank-shared id tying HSDP optimizer shards to one main checkpoint. Rank 0's random token
    reaches every rank through an int all_reduce(SUM); os.urandom keeps the torch RNG untouched."""
    rank = torch.distributed.get_rank() if _dist_on() else 0
    tok = int.from_bytes(os.urandom(7), "big") if rank == 0 else 0
    t = torch.tensor([tok], dtype=torch.int64, device=device)
    if _dist_on():
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return f"{epoch}:{int(t.item()):014x}"


def generation_dirname(gen):
    return "gen_" + gen.replace(":", "_")


def _shard_path(folder, gen, rank):
    return os.path.join(folder, "optshards", generation_dirname(gen), f"r{rank}.pt")


def save_optim_shard(optimizer, folder, gen, pinned):
    """This rank's optimizer state under optshards/<generation>/r<rank>.pt (read-only once published).
    One write per save: latest.pt and e<N>.pt both reference the generation, not a path.
    `pinned` (a numbered snapshot references it) protects the generation from pruning."""
    rank = torch.distributed.get_rank() if _dist_on() else 0
    world = torch.distributed.get_world_size() if _dist_on() else 1
    path = _shard_path(folder, gen, rank)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    if os.path.lexists(tmp):
        os.unlink(tmp)
    torch.save(
        {"format": "ac-optshard-v2", "generation": gen, "world_size": world, "rank": rank,
         "state": optimizer.state_dict()},
        tmp,
    )
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)
    if pinned and rank == 0:
        open(os.path.join(os.path.dirname(path), ".pinned"), "w").close()
    return path


def load_optim_shard(optimizer, main_path, gen, device):
    """Restore this rank's shard of generation `gen` (from the main checkpoint). Any missing,
    foreign-generation or wrong-topology shard on ANY rank -> every rank raises."""
    rank = torch.distributed.get_rank() if _dist_on() else 0
    world = torch.distributed.get_world_size() if _dist_on() else 1
    path = _shard_path(os.path.dirname(os.path.abspath(main_path)), gen, rank)
    blob, why = None, None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if (blob.get("generation"), blob.get("world_size"), blob.get("rank")) != (gen, world, rank):
            got = (blob.get("generation"), blob.get("world_size"), blob.get("rank"))
            why = f"shard has (generation, world, rank) {got}, expected {(gen, world, rank)}"
    except Exception as e:
        why = repr(e)
    if agree_save_status(why, device):
        raise RuntimeError(
            f"optimizer shard generation {gen} for {main_path} is incomplete or mismatched on >=1 rank "
            f"(local: {why or 'ok'}); refusing a warm-but-wrong or partially cold optimizer"
        )
    optimizer.load_state_dict(blob["state"])


def prune_optim_shard_generations(folder, keep):
    """Rank 0, after the main checkpoint for `keep` is published: drop unpinned older generations."""
    root = os.path.join(folder, "optshards")
    if not os.path.isdir(root):
        return
    for d in os.listdir(root):
        full = os.path.join(root, d)
        if d != generation_dirname(keep) and not os.path.exists(os.path.join(full, ".pinned")):
            shutil.rmtree(full, ignore_errors=True)


def read_training_checkpoint(r_path):
    """The ONE deserialize of a training checkpoint; pass the dict to restore_training_checkpoint."""
    logger.info(f"Loading checkpoint from {r_path}")
    return robust_checkpoint_loader(r_path, map_location=torch.device("cpu"))


def _key_coverage(module, pretrained_dict):
    prepared = _prepare_state_dict_for_module(module, pretrained_dict)
    model_sd = module.state_dict()
    missing = [k for k in model_sd if k not in prepared]
    mismatched = [k for k in model_sd if k in prepared and prepared[k].shape != model_sd[k].shape]
    return missing, mismatched


def checkpoint_restores_all_weights(checkpoint, encoder, predictor, target_encoder):
    """True only if the checkpoint covers EVERY key (right shape) of every module it would restore,
    i.e. pretrained initialization would be fully overwritten and can be skipped."""
    for name, module in (("encoder", encoder), ("predictor", predictor), ("target_encoder", target_encoder)):
        if module is None:
            continue
        if checkpoint.get(name) is None:
            return False, f"{name}: absent from checkpoint"
        missing, mismatched = _key_coverage(module, checkpoint[name])
        if missing or mismatched:
            bad = (missing + mismatched)[:3]
            return False, f"{name}: {len(missing)} missing, {len(mismatched)} shape-mismatched (e.g. {bad})"
    return True, "all encoder/predictor/target_encoder keys covered"


def restore_training_checkpoint(
    checkpoint, encoder, predictor, target_encoder, opt=None, scaler=None, inv_dyn_head=None, r_path=None
):
    """Apply an already-deserialized training checkpoint. Returns the auxiliary resume state."""
    epoch = checkpoint["epoch"]

    _load_pretrained_module(encoder, checkpoint["encoder"], "encoder", epoch, min_match_frac=0.9)
    _load_pretrained_module(predictor, checkpoint["predictor"], "predictor", epoch, min_match_frac=0.9)
    if target_encoder is not None:
        _load_pretrained_module(
            target_encoder, checkpoint["target_encoder"], "target_encoder", epoch, min_match_frac=0.9,
        )
    info = {"epoch": epoch, "opt": None, "scaler": None, "inv_dyn_head": None}

    # HSDP checkpoints write opt=None by design (optimizer state spans two FSDP
    # roots; see app/vjepa_2_1/train.py save_checkpoint). A resume must tolerate
    # a cold optimizer rather than crash on `.load_state_dict(None)`.
    if opt is not None and checkpoint.get("opt") is not None:
        opt.load_state_dict(checkpoint["opt"])
        info["opt"] = "restored"
    elif opt is not None:
        info["opt"] = "cold"
        logger.warning("checkpoint has no optimizer state (opt=None) — resuming with a COLD optimizer.")

    # A checkpoint saved with mixed_precision=False has scaler=None; loading it
    # into a run that DOES have a scaler must not crash on .load_state_dict(None).
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
        info["scaler"] = "restored"
    elif scaler is not None:
        info["scaler"] = "fresh"
        logger.warning("checkpoint has no scaler state (scaler=None) — GradScaler starts fresh.")

    # Aux head (strict: a shape/key mismatch raises) -- resets silently without this.
    if inv_dyn_head is not None and checkpoint.get("inv_dyn_head") is not None:
        inv_dyn_head.load_state_dict(checkpoint["inv_dyn_head"])
        info["inv_dyn_head"] = "restored"
        logger.info("restored inverse-dynamics head from checkpoint")
    elif inv_dyn_head is not None:
        info["inv_dyn_head"] = "scratch"
        logger.warning(
            "inv_dyn_coeff > 0 but the checkpoint has no inverse-dynamics head "
            "-- it starts from scratch while the rest of the model is warm."
        )
    info["ema_step"] = checkpoint.get("ema_step")
    info["optshard_generation"] = checkpoint.get("optshard_generation")
    info["unfreeze_last_n"] = checkpoint.get("unfreeze_last_n")

    logger.info(f"loaded optimizers from epoch {epoch}")
    logger.info(f"read-path: {r_path}")
    return info


def load_checkpoint(
    r_path,
    encoder,
    predictor,
    target_encoder,
    opt=None,
    scaler=None,
):
    """Legacy entry point: one deserialize + restore; returns the historical 6-tuple."""
    checkpoint = read_training_checkpoint(r_path)
    info = restore_training_checkpoint(checkpoint, encoder, predictor, target_encoder, opt, scaler, r_path=r_path)
    del checkpoint
    return (encoder, predictor, target_encoder, opt, scaler, info["epoch"])


# Temp names this module (and the pre-WP5 _atomic_torch_save) leaves behind when killed mid-save.
_CKPT_TMP_RE = re.compile(r"^(latest|e\d+)\.pt\.tmp(\.\d+)?$")


def _sha256(path, bufsize=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def _verified_copy(src, dst):
    """Copy src -> dst via a temp file + atomic replace, verifying the bytes landed."""
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        shutil.copyfile(src, tmp)
        os.chmod(tmp, 0o444)
        if os.path.getsize(tmp) != os.path.getsize(src) or _sha256(tmp) != _sha256(src):
            raise OSError(f"verified copy {src} -> {tmp} does not match the source")
        os.replace(tmp, dst)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def publish_checkpoint(save_dict, latest_path, numbered_path=None, *, save_fn=None, link_fn=None):
    """Serialize `save_dict` ONCE and publish it as `latest_path` (+ `numbered_path`).

    * The bytes go to a same-directory temp file; names only ever appear via atomic
      os.link / os.replace, so a kill at any point leaves each name either absent or a
      complete previous/new checkpoint. Numbered is published BEFORE latest: a kill in
      between leaves latest at the previous good epoch and the run re-trains that epoch.
    * Published files are made read-only (0444) before they get a name, so an in-place writer
      (e.g. `cp backup.pt latest.pt`, which would also rewrite the hard-linked e<N>.pt) fails
      loudly; rename/replace/unlink are directory operations and keep working.
    * No existing inode is ever written: old snapshots (and external hard links to them,
      e.g. frozen2r final_e31.pt -> e31.pt) keep their content. An existing numbered
      snapshot is renamed aside to `<name>.superseded.<ns>` rather than replaced.
    * numbered shares latest's inode via a hard link when the filesystem supports it
      (verified with samefile), else gets a hash-verified copy.
    Raises on any failure; the caller turns that into a rank-agreed status.
    """
    save_fn = torch.save if save_fn is None else save_fn
    link_fn = os.link if link_fn is None else link_fn
    folder = os.path.dirname(os.path.abspath(latest_path))
    for name in os.listdir(folder):  # stale temps from killed writers (only rank 0 of one job writes here)
        if _CKPT_TMP_RE.match(name):
            logger.warning(f"removing stale checkpoint temp file {os.path.join(folder, name)}")
            os.unlink(os.path.join(folder, name))

    info = {"numbered_mode": None, "superseded": None, "bytes": 0, "save_s": 0.0, "publish_s": 0.0}
    tmp = f"{latest_path}.tmp.{os.getpid()}"
    t0 = time.time()
    try:
        save_fn(save_dict, tmp)
        os.chmod(tmp, 0o444)
        info["bytes"] = os.path.getsize(tmp)
        info["save_s"] = time.time() - t0
        if numbered_path is not None:
            if os.path.lexists(numbered_path):
                aside = f"{numbered_path}.superseded.{time.time_ns()}"
                os.rename(numbered_path, aside)
                info["superseded"] = aside
                logger.warning(f"{numbered_path} already existed (re-trained epoch?); kept old content as {aside}")
            try:
                link_fn(tmp, numbered_path)
                if not os.path.samefile(tmp, numbered_path):
                    raise OSError("hard link did not produce the same inode")
                info["numbered_mode"] = "link"
            except OSError as e:
                logger.warning(f"hard link {tmp} -> {numbered_path} unavailable ({e}); using a verified copy")
                if os.path.lexists(numbered_path):
                    os.unlink(numbered_path)
                _verified_copy(tmp, numbered_path)
                info["numbered_mode"] = "copy"
        os.replace(tmp, latest_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    info["publish_s"] = time.time() - t0 - info["save_s"]
    sup = [os.path.join(folder, n) for n in os.listdir(folder) if ".pt.superseded." in n]
    info["superseded_count"] = len(sup)
    info["superseded_bytes"] = sum(os.path.getsize(f) for f in sup)
    if sup:
        logger.warning(
            f"{len(sup)} superseded checkpoint(s) kept in {folder} ({info['superseded_bytes'] / 2**30:.2f} GiB); "
            f"not auto-deleted"
        )
    return info


def init_video_model(
    device,
    patch_size=16,
    max_num_frames=16,
    tubelet_size=2,
    model_name="vit_base",
    crop_size=224,
    pred_depth=6,
    pred_num_heads=None,
    pred_embed_dim=384,
    uniform_power=False,
    use_sdpa=False,
    use_rope=False,
    use_silu=False,
    use_pred_silu=False,
    wide_silu=False,
    pred_is_frame_causal=True,
    use_activation_checkpointing=False,
    return_all_tokens=False,
    action_embed_dim=7,
    use_extrinsics=False,
    n_embodiments=0,
    old_pred=False,
    # -- app/vjepa_2_1 ViT kwargs (CLAUDE.md §0.7): the encoder MUST be built
    # from this class, with these flags matching the pretrained checkpoint's
    # training config, or checkpoint weights for modality_embedding/
    # n_registers/interpolate_rope silently fail to load under strict=False.
    is_causal=False,
    init_type="default",
    img_temporal_dim_size=None,
    n_registers=0,
    has_cls_first=False,
    interpolate_rope=False,
    modality_embedding=False,
    encoder_version=None,
    encoder_family=None,
    n_output_distillation=None,
    residual_prediction=False,
):
    import os
    import time

    _t0 = time.time()
    logger.info(f"[pid {os.getpid()}] init_video_model: constructing {model_name} (num_frames={max_num_frames})...")
    # The AC trainer builds the V-JEPA 2.1 encoder class unless a config asks for 2.0 explicitly.
    _family = str(encoder_family or encoder_version or "").strip().lower()
    _v20 = _family in ("2.0", "v2.0", "vjepa", "vjepa_2")
    _enc_module = video_vit_2_0 if _v20 else video_vit
    _v21_kwargs = {} if _v20 else dict(
        is_causal=is_causal,
        init_type=init_type,
        img_temporal_dim_size=img_temporal_dim_size,
        n_registers=n_registers,
        has_cls_first=has_cls_first,
        interpolate_rope=interpolate_rope,
        modality_embedding=modality_embedding,
        **({} if n_output_distillation is None else {"n_output_distillation": n_output_distillation}),
    )
    encoder = _enc_module.__dict__[model_name](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=max_num_frames,
        tubelet_size=tubelet_size,
        uniform_power=uniform_power,
        use_sdpa=use_sdpa,
        use_silu=use_silu,
        wide_silu=wide_silu,
        use_activation_checkpointing=use_activation_checkpointing,
        use_rope=use_rope,
        **_v21_kwargs,
    )
    logger.info(f"[pid {os.getpid()}] init_video_model: encoder constructed in {time.time()-_t0:.1f}s, building predictor...")

    predictor = vit_ac_pred.__dict__["vit_ac_predictor"](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=max_num_frames,
        # tubelet_size=1 (NOT the encoder's tubelet_size) is deliberate: the AC
        # predictor's causal mask (build_action_block_causal_attention_mask)
        # sizes itself as grid_depth = num_frames // tubelet_size, and that
        # must match the actual per-"T"-step token grouping the predictor
        # receives at forward time. train.py's forward_target reshapes the
        # target encoder's output as `h.view(batch_size, max_num_frames, -1,
        # D)` -- i.e. ONE token-group per RAW frame, not per tubelet -- and
        # the dataloader (droid.py/openh_ac.py init_data) hardcodes
        # tubelet_size=1 for exactly this reason (frameskip=1). Passing the
        # encoder's tubelet_size=2 here under-counts the mask's T by 2x
        # (T=8 instead of the true T=15 for max_num_frames=16), producing
        # `RuntimeError: expanded size (8670) must match existing size
        # (4624)` at the first predictor forward call -- caught on job
        # 8807565's XPU smoke test. The encoder's own tubelet_size (Conv3d
        # patch embed) is unrelated and unaffected by this parameter.
        tubelet_size=1,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_embed_dim,
        action_embed_dim=action_embed_dim,
        depth=pred_depth,
        is_frame_causal=pred_is_frame_causal,
        num_heads=encoder.num_heads if pred_num_heads is None else pred_num_heads,
        uniform_power=uniform_power,
        use_rope=use_rope,
        use_sdpa=use_sdpa,
        use_silu=use_pred_silu,
        wide_silu=wide_silu,
        use_extrinsics=use_extrinsics,
        n_embodiments=n_embodiments,
        use_activation_checkpointing=use_activation_checkpointing,
        residual_prediction=residual_prediction,
    )

    logger.info(f"[pid {os.getpid()}] init_video_model: predictor constructed at {time.time()-_t0:.1f}s, moving to {device}...")
    encoder.to(device)
    predictor.to(device)
    logger.info(f"[pid {os.getpid()}] init_video_model: .to({device}) done at {time.time()-_t0:.1f}s")

    # NOTE: full logger.info(encoder)/logger.info(predictor) (module __repr__,
    # thousands of lines for a 40-layer ViT-g) intentionally DROPPED here.
    # 12 ranks each writing that to the same rank-shared stdout stream,
    # backed by a single PBS output file on Lustre, is exactly the class of
    # concurrent-shared-file-write stall this repo has hit before (see
    # CSVLogger's docstring: one rank's write took 9253ms while peers blocked
    # on the next barrier). At model-construction time there is no barrier
    # yet to desync ranks, but the write contention itself was the prime
    # remaining suspect after ruling out OOM and CPU oversubscription for the
    # ~7-minute unexplained hang preceding this point.
    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    if os.environ.get("VJEPA_LOG_MODEL_REPR") == "1":
        logger.info(encoder)
        logger.info(predictor)
    logger.info(f"Encoder number of parameters: {count_parameters(encoder)}")
    logger.info(f"Predictor number of parameters: {count_parameters(predictor)}")

    return encoder, predictor


def init_opt(
    encoder,
    predictor,
    iterations_per_epoch,
    start_lr,
    ref_lr,
    warmup,
    anneal,
    num_epochs,
    wd=1e-6,
    final_wd=1e-6,
    final_lr=0.0,
    mixed_precision=False,
    dtype=None,
    device=None,
    betas=(0.9, 0.999),
    eps=1e-8,
    zero_init_bias_wd=True,
    enc_lr_scale=1.0,
    freeze_encoder=False,
    lr_schedule="wsd",
    extra_modules=None,
):
    param_groups = [
        {
            "params": (p for n, p in encoder.named_parameters() if ("bias" not in n) and (len(p.shape) != 1)),
            "lr_scale": enc_lr_scale,
        },
        {
            "params": (p for n, p in predictor.named_parameters() if ("bias" not in n) and (len(p.shape) != 1)),
        },
        {
            "params": (p for n, p in encoder.named_parameters() if ("bias" in n) or (len(p.shape) == 1)),
            "WD_exclude": zero_init_bias_wd,
            "weight_decay": 0,
            "lr_scale": enc_lr_scale,
        },
        {
            "params": (p for n, p in predictor.named_parameters() if ("bias" in n) or (len(p.shape) == 1)),
            "WD_exclude": zero_init_bias_wd,
            "weight_decay": 0,
        },
    ]

    if freeze_encoder:
        # Groups 0 and 2 are the encoder's. Dropped only on an explicit request so that
        # existing checkpoints keep their optimizer group layout.
        param_groups = [param_groups[1], param_groups[3]]

    for mod in extra_modules or ():
        if mod is None:
            continue
        named = list(mod.named_parameters())
        param_groups.append({"params": [p for n, p in named if ("bias" not in n) and (len(p.shape) != 1)]})
        param_groups.append({
            "params": [p for n, p in named if ("bias" in n) or (len(p.shape) == 1)],
            "WD_exclude": zero_init_bias_wd,
            "weight_decay": 0,
        })

    optimizer = torch.optim.AdamW(param_groups, betas=betas, eps=eps)
    if str(lr_schedule).lower() == "cosine":
        if not freeze_encoder and enc_lr_scale != 1.0:
            # WarmupCosineSchedule does not apply the per-group lr_scale.
            raise ValueError("lr_schedule: cosine needs a frozen encoder or enc_lr_scale: 1.0")
        scheduler = WarmupCosineSchedule(
            optimizer,
            warmup_steps=int(warmup * iterations_per_epoch),
            start_lr=start_lr,
            ref_lr=ref_lr,
            final_lr=final_lr,
            T_max=int(num_epochs * iterations_per_epoch),
        )
    elif str(lr_schedule).lower() == "wsd":
        scheduler = WSDSchedule(
            optimizer,
            warmup_steps=int(warmup * iterations_per_epoch),
            anneal_steps=int(anneal * iterations_per_epoch),
            start_lr=start_lr,
            ref_lr=ref_lr,
            final_lr=final_lr,
            T_max=int(num_epochs * iterations_per_epoch),
        )
    else:
        raise ValueError(f"Unknown optimization.lr_schedule {lr_schedule!r}; expected wsd or cosine")
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=int(num_epochs * iterations_per_epoch),
    )

    # Loss scaling is only meaningful for fp16; bf16 has fp32-range exponent and
    # needs none. torch.cuda.amp.GradScaler() is silently DISABLED on a
    # CUDA-less box (XPU): scale/unscale/step/update all become no-ops with
    # only a warning — fine for bf16 but a silent footgun for fp16, where
    # gradients would underflow with no scaling and no error. Make the scaler
    # device-aware and only enable it for fp16, then assert it is actually
    # enabled so an fp16 run can't silently train unscaled.
    scaler = None
    if mixed_precision and dtype == torch.float16:
        _dev = device.type if device is not None else (
            "cuda" if torch.cuda.is_available()
            else ("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
        )
        scaler = torch.amp.GradScaler(device=_dev)
        if not scaler.is_enabled():
            raise RuntimeError(
                f"float16 training requires an enabled GradScaler, but it is "
                f"disabled on device '{_dev}'. Loss scaling would be a no-op "
                f"and fp16 gradients would underflow. Use bfloat16 or a device "
                f"with GradScaler support."
            )
    return optimizer, scaler, scheduler, wd_scheduler
