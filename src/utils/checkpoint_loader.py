# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import random
import time
from typing import Any, Dict

import torch
from torch.serialization import MAP_LOCATION

from src.utils.logging import get_logger

logger = get_logger(os.path.basename(__file__))

# Wrapper prefixes that may sit between the saved state dict and the raw
# encoder. `module.` is DDP; `backbone.` is an older eval wrapper; `model.` is
# ClipAggregation (evals/.../vit_encoder_multiclip.py:111 does `self.model =
# model`), which is what `eval.py`'s partial-FT save path serializes -- see
# strip_encoder_prefixes' docstring.
_ENCODER_WRAPPER_PREFIXES = ("module.", "backbone.", "model.")


def strip_encoder_prefixes(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip wrapper prefixes so a saved encoder loads into a raw ViT.

    WHY `model.` MATTERS. A partial-unfreeze (FT) probe run saves its encoder
    via `evals/video_classification_frozen/eval.py:_build_save_dict`, which
    calls `.state_dict()` on the **ClipAggregation wrapper**, not the inner
    ViT -- so every one of the 590 keys comes back as `model.<...>`. The
    modelcustom loaders then build a bare `VisionTransformer` and load into
    it. Stripping only `module.`/`backbone.` leaves the `model.` prefix in
    place, NOTHING matches, and `strict=False` turns that into a silent
    pass: the "fine-tuned" encoder is actually randomly initialized. That
    failure produced a plausible-looking but meaningless feature cache in
    job 8928509 (killed 2026-10-13).

    Applied leading-prefix-only and repeatedly, so `module.model.blocks.0...`
    (DDP around the wrapper) reduces correctly. Deliberately NOT
    `str.replace`, which the old code used: that rewrites the substring
    anywhere in the key, so a legitimate inner name containing "model." would
    be corrupted.
    """
    out = {}
    for k, v in state_dict.items():
        changed = True
        while changed:
            changed = False
            for p in _ENCODER_WRAPPER_PREFIXES:
                if k.startswith(p):
                    k = k[len(p) :]
                    changed = True
        out[k] = v
    return out


def load_encoder_state_dict(model, state_dict, *, source: str = "", strict_fraction: float = 0.5):
    """Load an encoder state dict, FAILING LOUDLY if it mostly did not apply.

    `load_state_dict(..., strict=False)` is used throughout the eval harness
    on purpose (checkpoints legitimately carry extra heads/buffers), but it
    is also the mechanism by which a total key mismatch becomes a clean run
    with wrong numbers. This wrapper keeps strict=False for the benign cases
    and raises when the overlap is so low that the encoder cannot plausibly
    have loaded.

    `strict_fraction` is the minimum fraction of the MODEL's parameters that
    must be present in the checkpoint. 0.5 is intentionally loose -- the
    failure this guards against is ~0.0 overlap, not a few missing buffers.

    AS-IS vs STRIPPED is chosen by measured overlap, not assumed. Both
    directions occur in this repo: the modelcustom loaders build a bare
    `VisionTransformer` and need `model.` stripped, while `eval.py`'s FT
    resume loads into the ClipAggregation wrapper itself, where the saved
    `model.` prefixes already match and stripping would break it.
    """
    model_keys = set(model.state_dict().keys())
    stripped = strip_encoder_prefixes(state_dict)
    n_asis = len(model_keys & set(state_dict.keys()))
    n_strip = len(model_keys & set(stripped.keys()))
    if n_strip > n_asis:
        state_dict = stripped
    model_sd = model.state_dict()
    bad_shape = [k for k, v in state_dict.items() if k in model_sd and v.shape != model_sd[k].shape]
    if bad_shape:
        logger.warning("%d keys have mismatched shapes and keep their init values, e.g. %s", len(bad_shape), bad_shape[:5])
        state_dict = {k: v for k, v in state_dict.items() if k not in set(bad_shape)}
    matched = model_keys & set(state_dict.keys())
    frac = len(matched) / max(len(model_keys), 1)
    if frac < strict_fraction:
        sample_ckpt = sorted(state_dict.keys())[:5]
        sample_model = sorted(model_keys)[:5]
        raise RuntimeError(
            f"Encoder checkpoint does not match the model it is being loaded into: "
            f"only {len(matched)}/{len(model_keys)} ({frac:.1%}) of model keys are present "
            f"(threshold {strict_fraction:.0%}). source={source!r}. "
            f"This is the silent-random-encoder failure mode -- refusing to continue with "
            f"strict=False. checkpoint keys e.g. {sample_ckpt}; model keys e.g. {sample_model}"
        )
    msg = model.load_state_dict(state_dict, strict=False)
    logger.info(
        "loaded encoder state dict (%d/%d model keys matched, %.1f%%) source=%s msg=%s",
        len(matched),
        len(model_keys),
        100 * frac,
        source,
        msg,
    )
    return msg


def robust_checkpoint_loader(
    r_path: str, map_location: MAP_LOCATION = "cpu", max_retries: int = 3, mmap: bool = False
) -> Any:
    """
    Loads a checkpoint from a path, retrying up to max_retries times if the checkpoint is not found.

    mmap=True defers tensor materialization to first access instead of eagerly
    loading the whole checkpoint into host RAM -- see app/vjepa_droid/utils.py's
    load_pretrained() call site for why this matters there (every one of N
    ranks on a node loading unused optimizer state at ppn=12 can OOM the node).
    """
    retries = 0

    while retries < max_retries:
        try:
            return torch.load(r_path, map_location=map_location, mmap=mmap or None)
        except Exception as e:
            logger.warning(f"Encountered exception when loading checkpoint {e}")
            retries += 1
            if retries < max_retries:
                sleep_time_s = (2**retries) * random.uniform(1.0, 1.1)
                logger.warning(f"Sleeping {sleep_time_s}s and trying again, count {retries}/{max_retries}")
                time.sleep(sleep_time_s)
                continue
            else:
                raise e
