# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import logging

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def _unwrap_backbone(model):
    """Descend nested `.model` wrappers to the module that owns the blocks.

    V-JEPA: ClipAggregation.model -> VisionTransformer (one hop).
    Image adapters: ClipAggregation.model -> <Model>ImageToVideo
    -> .model = the real backbone (two hops). Stop as soon as a known block
    container appears so we never descend past the owner.
    """
    seen = []
    cur = model
    for _ in range(4):
        seen.append(type(cur).__name__)
        if any(getattr(cur, a, None) is not None for a in ("blocks", "stages")) or (
            getattr(cur, "features", None) is not None
        ):
            return cur, seen
        nxt = getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur, seen


def encoder_block_list(model):
    """Ordered, flat list of the encoder's residual blocks, architecture-agnostic.

    Returns (blocks, owner). Supports:
      * V-JEPA VisionTransformer -- `.blocks` (nn.ModuleList, uniform width)
      * CAFormer / MetaFormer    -- `.stages` (ModuleList of Sequential)
      * torchvision ConvNeXt     -- `.features` (Sequential; the block stages
                                    are the Sequential children, interleaved
                                    with downsample layers we must skip)

    NOTE the returned list is NOT uniform width for the staged architectures:
    ConvNeXt-L is [3,3,27,3] over dims [192,384,768,1536], CAFormer-S18 is
    [3,3,9,3] over [64,128,320,512]. "Last N blocks" therefore unlocks a very
    different fraction of the encoder per architecture (measured: 8.3% for
    ViT-G, 31.4% for ConvNeXt-L, 45.9% for CAFormer-S18 at N=4). That is a
    disclosure item for any cross-architecture comparison, not a bug here.
    """
    import torch.nn as nn

    owner, chain = _unwrap_backbone(model)

    blocks = getattr(owner, "blocks", None)
    if blocks is not None:
        return list(blocks), owner

    stages = getattr(owner, "stages", None)
    if stages is not None:
        out = []
        for st in stages:
            out.extend(list(st) if isinstance(st, (nn.Sequential, nn.ModuleList)) else [st])
        return out, owner

    features = getattr(owner, "features", None)
    if features is not None:
        # torchvision ConvNeXt: children alternate [stem, stage, down, stage, ...].
        # Only the nn.Sequential children whose members are blocks are stages;
        # Conv2dNormActivation stems and 2-layer downsamples are skipped by
        # requiring >1 child AND that the child is not a plain conv/norm pair.
        out = []
        for child in features:
            if isinstance(child, nn.Sequential) and len(child) > 0:
                inner = list(child)
                if all(type(m).__name__.endswith("Block") or hasattr(m, "block") for m in inner):
                    out.extend(inner)
        if out:
            return out, owner

    raise ValueError(
        "unfreeze_last_n set but no block container found on the encoder. "
        f"Unwrap chain was {chain}; final module {type(owner).__name__} has no "
        "`.blocks`, `.stages`, or block-bearing `.features`. Add an accessor "
        "rather than unfreezing nothing."
    )


def _disable_stochastic_depth(module):
    """Zero any StochasticDepth/DropPath probability inside `module`.

    ★ Critical for cross-architecture FAIRNESS, not just correctness.
    A partial-unfreeze trainer keeps the trunk in eval() and calls .train() on
    ONLY the unfrozen blocks. For a V-JEPA ViT that is a no-op w.r.t.
    regularization (drop_path_rate=0.0 -> every drop_path is nn.Identity).
    torchvision's convnext_large is different: its final-stage blocks carry
    StochasticDepth(p=0.471/0.486/0.500, mode="row"), which ACTIVATES on
    .train(). Measured on Aurora 2026-08-17 with a [6,1536,12,12] input:
    eval() dropped 0/6 samples, train() dropped 5/6.

    Leaving it on would hand the competitor backbone a ~50%-per-block dropout
    that the V-JEPA arms never saw, on a small training set -- silently
    biasing the comparison in our own favour. It does not crash; it just
    produces a worse number for them. So: zero it, and log that we did.
    """
    n = 0
    for m in module.modules():
        if type(m).__name__ in ("StochasticDepth", "DropPath"):
            for attr in ("p", "drop_prob"):
                if getattr(m, attr, 0.0):
                    setattr(m, attr, 0.0)
                    n += 1
    if n:
        logger.info("UNFREEZE: zeroed %d stochastic-depth prob(s) on an unfrozen block", n)
    return n


def init_module(
    module_name,
    device,
    frames_per_clip,
    resolution,
    checkpoint,
    model_kwargs,
    wrapper_kwargs,
    unfreeze_last_n=0,
):
    """
    Build model and initialize from pretrained checkpoint.

    By default the encoder is fully FROZEN (eval mode, no grad) -- the standard
    linear/attentive probe setup. When ``unfreeze_last_n > 0`` the last
    N transformer blocks are made trainable (requires_grad=True + train mode) for
    end-to-end partial fine-tuning; everything else (patch_embed, earlier blocks,
    norms) stays frozen. This is an opt-in lever for end-to-end partial fine-tuning
    of the frozen-probe encoder; it is additive and OFF by default, so the frozen
    probe path is bit-identical when unfreeze_last_n == 0.

    API requirements for Encoder module:
      1) Needs to be a pytorch module with 'forward()' function protocol:
        :param x: (Tensor) Video clip (shape=[batch_size x num_channels x num_frames x height x width])
        :returns: (Tensor) Representations of video clip (shape=[batch_size x num_encoder_tokens x feature_dim])
    """
    model = (
        importlib.import_module(f"{module_name}")
        .init_module(
            frames_per_clip=frames_per_clip,
            resolution=resolution,
            checkpoint=checkpoint,
            model_kwargs=model_kwargs,
            wrapper_kwargs=wrapper_kwargs,
        )
        .to(device)
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    if unfreeze_last_n and unfreeze_last_n > 0:
        blocks, owner = encoder_block_list(model)
        n = min(int(unfreeze_last_n), len(blocks))
        trainable = 0
        for blk in blocks[-n:]:
            blk.train()
            _disable_stochastic_depth(blk)
            for p in blk.parameters():
                p.requires_grad = True
                trainable += p.numel()
        # Unfreeze final output norm (V-JEPA 2.1 norms_block[-1] or standard norm / post_layernorm / layernorm)
        unfrozen_norms = []
        norms_block = getattr(owner, "norms_block", None)
        if norms_block is not None and len(norms_block) > 0:
            last_norm = norms_block[-1]
            last_norm.train()
            for p in last_norm.parameters():
                p.requires_grad = True
                trainable += p.numel()
            unfrozen_norms.append("norms_block[-1]")
        else:
            for norm_attr in ("norm", "fc_norm", "layernorm", "post_layernorm"):
                norm_mod = getattr(owner, norm_attr, None)
                if norm_mod is not None and isinstance(norm_mod, torch.nn.Module):
                    norm_mod.train()
                    for p in norm_mod.parameters():
                        p.requires_grad = True
                        trainable += p.numel()
                    unfrozen_norms.append(norm_attr)
                    break
        logger.info(
            "PARTIAL UNFREEZE: last %d/%d encoder blocks + norms=%s trainable "
            "(%d params) on %s; earlier blocks/patch-embed stay frozen.",
            n, len(blocks), unfrozen_norms, trainable, type(owner).__name__,
        )
    print(model)
    return model

