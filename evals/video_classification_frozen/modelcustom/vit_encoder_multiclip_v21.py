"""V-JEPA 2.1 dual-modal encoder for vjepa2_polaris video_classification_frozen.

Same protocol as :mod:`vit_encoder_multiclip` (single encoder, ClipAggregation
wrapper with the `preserve_clip_dim` flag), but builds the encoder
from ``app.vjepa_2_1.models.vision_transformer`` so V-JEPA 2.1
checkpoints (with patch_embed_img / norms_block / *_mod_embed) load with zero
missing or unexpected keys.

Drop-in: set
``model_kwargs.module_name`` in the eval yaml to
``evals.video_classification_frozen.modelcustom.vit_encoder_multiclip_v21``.
"""

import logging

import torch

import app.vjepa_2_1.models.vision_transformer as vit

from evals.video_classification_frozen.modelcustom.vit_encoder_multiclip import (
    ClipAggregation,
)
from src.utils.checkpoint_loader import load_encoder_state_dict, strip_encoder_prefixes

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def init_module(
    resolution: int,
    frames_per_clip: int,
    checkpoint: str,
    # --
    model_kwargs: dict,
    wrapper_kwargs: dict,
):
    logger.info(f"Loading pretrained V-JEPA 2.1 model from {checkpoint}")
    checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=False)

    enc_kwargs = dict(model_kwargs["encoder"])
    enc_ckp_key = enc_kwargs.get("checkpoint_key")
    enc_model_name = enc_kwargs.get("model_name")

    # V-JEPA 2.1 ckpts need the dual-modal patch/embeddings.
    enc_kwargs.setdefault("img_temporal_dim_size", 1)
    enc_kwargs.setdefault("uniform_power", True)

    model = vit.__dict__[enc_model_name](
        img_size=resolution, num_frames=frames_per_clip, **enc_kwargs
    )

    # strip_encoder_prefixes also removes `model.` (ClipAggregation), which an
    # FT probe checkpoint's `encoder` key carries -- without it nothing matches
    # and strict=False silently yields a RANDOM encoder. load_encoder_state_dict
    # raises instead of letting that through.
    pretrained_dict = strip_encoder_prefixes(checkpoint[enc_ckp_key])
    load_encoder_state_dict(model, pretrained_dict, source=f"{enc_ckp_key}@init_module")

    # HIERARCHICAL multi-level features (flag-gated, default OFF -> bit-identical).
    # When wrapper_kwargs.return_hierarchical is set, the V-JEPA-2.1 ViT returns the
    # concat of its 4 distillation layers ([11,23,37,47] for gigantic) along the
    # FEATURE axis, each passed through its own ALREADY-TRAINED norms_block ->
    # [B, N, 4*embed_dim]. This is the paper's native hierarchical head input (used
    # during distillation), reused here as a frozen-probe lever: richer multi-scale
    # tokens for the same frozen encoder. We pop the key so it isn't forwarded to
    # ClipAggregation, set the flag on the inner ViT, and widen the wrapper's
    # advertised embed_dim to 4x so the downstream head builds at the right width.
    # MID-LAYER frozen readout.
    readout_layer = wrapper_kwargs.pop("readout_layer", None)
    if readout_layer is not None:
        if readout_layer not in model.hierarchical_layers:
            raise ValueError(
                f"readout_layer={readout_layer} must be one of model.hierarchical_layers="
                f"{model.hierarchical_layers}"
            )
        model.readout_layer = readout_layer
        logger.info(
            "MID-LAYER READOUT ON: early-exit after block %d (of %d), reusing norms_block[%d]",
            readout_layer, len(model.blocks), model.hierarchical_layers.index(readout_layer),
        )

    return_hier = bool(wrapper_kwargs.pop("return_hierarchical", False))
    if return_hier:
        model.return_hierarchical = True
        n_levels = len(model.hierarchical_layers)
        logger.info(
            "HIERARCHICAL features ON: concat of %d distillation layers %s -> "
            "embed_dim %d x%d = %d",
            n_levels, model.hierarchical_layers, model.embed_dim, n_levels,
            model.embed_dim * n_levels,
        )

    model = ClipAggregation(
        model,
        tubelet_size=model.tubelet_size,
        **wrapper_kwargs,
    )
    if return_hier:
        # forward now emits 4*D features; advertise that to the head builder.
        model.embed_dim = model.model.embed_dim * len(model.model.hierarchical_layers)
    del checkpoint
    return model
