"""µP (Yang 2022, TP-V, arXiv:2203.03466) + CompleteP (Dey 2025, arXiv:2505.01618) for the V-JEPA 2.1
encoder/predictor, as pure param-group construction plus an init rescale.

Everything is expressed RELATIVE to a reference (base_width, base_depth), at which every multiplier is
exactly 1.0, so the groups, LRs and optimizer trajectory are bitwise identical to the SP groups built by
`app/vjepa_2_1/utils.py:init_opt`. Models are not modified: the µP "output multiplier" is absorbed into
init scale + Adam LR (exactly equivalent under Adam, since W' = aW has init a*sigma, step a*eta).

Tensor classes (m = width / base_width of the stream the tensor's fan_in lives in):

    class     members                                   init std    Adam LR    ε (opt-in)
    embed     patch_embed*.weight (finite fan_in)       1           1          1/m
    hidden    block linears; predictor_embed linears    m^-1/2      1/m        1/m
    readout   predictor_proj[_context].weight           1/m         1/m        1/m
    vector    biases, LN gains/biases, *mod_embed,      (untouched) 1          1/m
              mask_tokens

CompleteP, alpha in [0.5, 1], residual branch output scaled by (L_base/L)^alpha. Absorbed into the last
linear of each branch (attn.proj, mlp.fc2 / SwiGLU mlp.fc3, weight AND bias): init x c, LR x c, with
c = (L_base/L)^alpha. Every in-block parameter additionally gets LR x (L/L_base)^(alpha-1) (== 1 at alpha=1).
Independent WD: wd_mult = 1/lr_mult for every tensor (eta*lambda invariant).

Encoder and predictor are separate streams: predictor reference is (base_width//2, base_depth//2) unless
overridden. `predictor_embed` has fan_in on the ENCODER stream (4 hierarchical outputs), so it uses m_enc.

Attention scale stays 1/sqrt(head_dim): head_dim is fixed across the ladder (64 enc, 32 pred), so µP's
1/d_head attention-scale correction is a constant and is not applied.
"""

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch

CLASSES = ("embed", "hidden", "readout", "vector")

_ROOTS = (
    "patch_embed_img",
    "patch_embed",
    "blocks",
    "norms_block",
    "img_mod_embed",
    "video_mod_embed",
    "predictor_embed",
    "mask_tokens",
    "predictor_blocks",
    "predictor_norm",
    "predictor_proj_context",
    "predictor_proj",
    "predictor_pos_embed",
)
_BLOCK_RE = re.compile(r"^(blocks|predictor_blocks)\.(\d+)\.(.*)$")


@dataclass(frozen=True)
class MupConfig:
    enabled: bool = False
    base_width: int = 768
    base_depth: int = 12
    pred_base_width: Optional[int] = None  # default base_width // 2
    pred_base_depth: Optional[int] = None  # default base_depth // 2
    alpha: float = 1.0  # CompleteP residual exponent
    depth_scaling: bool = True  # False -> width-only µP (contrast / ablation)
    scale_eps: bool = False  # CompleteP Table 1 scales AdamW eps; the v3 plan holds eps fixed

    @classmethod
    def from_cfg(cls, d):
        """Build from the `optimization.mup` YAML dict (None / missing -> disabled)."""
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        if d:
            raise ValueError(f"unknown optimization.mup keys: {sorted(d)}")
        return cls(**known)

    @property
    def pred_bw(self):
        return self.pred_base_width or self.base_width // 2

    @property
    def pred_bd(self):
        return self.pred_base_depth or self.base_depth // 2


@dataclass(frozen=True)
class ParamPlan:
    cls: str
    sp_group: int  # 0 enc matrix, 1 pred matrix, 2 enc vector, 3 pred vector (init_opt order)
    lr_mult: float
    wd_mult: float
    init_mult: float
    eps_mult: float


def canonical(name):
    """Strip wrapper prefixes (`module.`, `backbone.`, ...) so names start at a known root."""
    toks = name.split(".")
    for i, t in enumerate(toks):
        if t in _ROOTS:
            return ".".join(toks[i:])
    raise ValueError(f"mup: cannot classify parameter {name!r}")


def infer_arch(encoder, predictor=None):
    """(width, depth) of each stream from tensor shapes / block indices."""

    def one(model, root):
        width, depth = None, 0
        for n, p in model.named_parameters():
            try:
                c = canonical(n)
            except ValueError:
                continue
            m = _BLOCK_RE.match(c)
            if m and m.group(1) == root:
                depth = max(depth, int(m.group(2)) + 1)
                if m.group(3) == "attn.qkv.weight" and width is None:
                    width = p.shape[1]
        if width is None:
            raise ValueError(f"mup: no {root}.*.attn.qkv.weight found")
        return width, depth

    arch = {"enc": one(encoder, "blocks")}
    if predictor is not None:
        arch["pred"] = one(predictor, "predictor_blocks")
    return arch


def _plan_one(name, p, stream, cfg, m, mp, L, Lp, swiglu_blocks):
    """Plan for one parameter. m/mp: enc/pred width multipliers; L/Lp: enc/pred depth."""
    c = canonical(name)
    is_pred = stream == "pred"
    ms = mp if is_pred else m  # multiplier of this stream
    Ls, Lb = (Lp, cfg.pred_bd) if is_pred else (L, cfg.base_depth)
    matrix_sp = ("bias" not in name) and p.ndim != 1
    sp_group = (0 if matrix_sp else 2) + (1 if is_pred else 0)

    in_block, branch_out = False, False
    bm = _BLOCK_RE.match(c)
    if bm:
        in_block = True
        rest = bm.group(3)
        out_mlp = "mlp.fc3" if (bm.group(1), bm.group(2)) in swiglu_blocks else "mlp.fc2"
        branch_out = rest.startswith(("attn.proj.", out_mlp + "."))

    is_bias = c.endswith(".bias")
    if bm:
        cls = "hidden" if (p.ndim >= 2 and not is_bias) else "vector"
        mw = ms
    elif c.startswith("patch_embed"):
        cls = "embed" if (p.ndim >= 2 and not is_bias) else "vector"
        mw = ms
    elif c.startswith("predictor_embed"):
        cls = "hidden" if (p.ndim >= 2 and not is_bias) else "vector"
        mw = m  # fan_in is on the encoder stream
    elif c.startswith("predictor_proj"):
        cls = "readout" if (p.ndim >= 2 and not is_bias) else "vector"
        mw = mp
    elif c.startswith(("norms_block", "predictor_norm", "mask_tokens", "img_mod_embed", "video_mod_embed", "predictor_pos_embed")):
        cls = "vector"
        mw = ms
    else:
        raise ValueError(f"mup: cannot classify parameter {name!r}")

    # Width part (relative to reference).
    lr, init = 1.0, 1.0
    if cls == "hidden":
        lr, init = 1.0 / mw, mw**-0.5
    elif cls == "readout":
        lr, init = 1.0 / mw, 1.0 / mw
    # Depth part (CompleteP).
    c_res, depth_lr = 1.0, 1.0
    if cfg.depth_scaling and in_block:
        c_res = (Lb / Ls) ** cfg.alpha
        depth_lr = (Ls / Lb) ** (cfg.alpha - 1.0)
    lr *= depth_lr
    eps = (1.0 / mw) if cfg.scale_eps else 1.0
    if in_block and branch_out:
        lr *= c_res
        if cls == "hidden":
            init *= c_res
        # eps: absorbing the multiplier into W cancels its eps factor (grad_W' = grad_W / c).
    elif in_block and cfg.scale_eps:
        eps *= c_res
    wd = 1.0 / lr
    return ParamPlan(cls, sp_group, lr, wd, init, eps)


def plan_params(encoder, predictor, cfg):
    """OrderedDict[(stream, name)] -> ParamPlan, in init_opt iteration order (encoder then predictor)."""
    arch = infer_arch(encoder, predictor)
    (we, L), (wp, Lp) = arch["enc"], arch.get("pred", (cfg.pred_bw, cfg.pred_bd))
    if cfg.enabled:
        m, mp = we / cfg.base_width, wp / cfg.pred_bw
    else:
        m = mp = 1.0
        cfg = MupConfig(enabled=False, base_width=we, base_depth=L, pred_base_width=wp, pred_base_depth=Lp)
        L, Lp = cfg.base_depth, cfg.pred_bd
    out = OrderedDict()
    for stream, model in (("enc", encoder), ("pred", predictor)):
        if model is None:
            continue
        names = [n for n, _ in model.named_parameters()]
        swiglu = {
            (_BLOCK_RE.match(canonical(n)).group(1), _BLOCK_RE.match(canonical(n)).group(2))
            for n in names
            if _BLOCK_RE.match(canonical(n)) and _BLOCK_RE.match(canonical(n)).group(3) == "mlp.fc3.weight"
        }
        for n, p in model.named_parameters():
            out[(stream, n)] = _plan_one(n, p, stream, cfg, m, mp, L, Lp, swiglu)
    return out


_SP_NAMES = ("enc_matrix", "pred_matrix", "enc_vector", "pred_vector")


def build_mup_param_groups(encoder, predictor, cfg, *, zero_init_bias_wd=True, eps=None, lr_scale_alias=True):
    """Drop-in replacement for the 4 SP groups in `init_opt` (same order, same membership at reference).

    Each group carries `name`, `class`, `lr_mult`, `wd_mult` (and `lr_scale` == lr_mult, which
    `WSDSchedule` already honours, when `lr_scale_alias`). Groups split by distinct
    (lr_mult, wd_mult, eps_mult) only when those differ, so at reference there are exactly the 4 SP groups.
    If `cfg.scale_eps` and base `eps` is given, groups with eps_mult != 1 get an absolute `eps` key.
    `cfg.enabled == False` returns the SP groups (all multipliers 1.0) with the same metadata.
    """
    plans = plan_params(encoder, predictor, cfg)
    pd = {"enc": dict(encoder.named_parameters()), "pred": dict(predictor.named_parameters()) if predictor is not None else {}}
    buckets = OrderedDict()  # (sp_group, lr, wd, eps) -> (params, classes)
    for (stream, n), pl in plans.items():
        p = pd[stream][n]
        key = (pl.sp_group, pl.lr_mult, pl.wd_mult, pl.eps_mult)
        ps, cs = buckets.setdefault(key, ([], []))
        ps.append(p)
        if pl.cls not in cs:
            cs.append(pl.cls)
    first_seen = {k: i for i, k in enumerate(buckets)}
    groups = []
    for key in sorted(buckets, key=lambda k: (k[0], first_seen[k])):
        spg, lr, wd, em = key
        ps, cs = buckets[key]
        n_in_sp = sum(1 for k in buckets if k[0] == spg)
        g = {"params": ps, "name": _SP_NAMES[spg], "class": "+".join(sorted(cs)), "lr_mult": lr, "wd_mult": wd}
        if n_in_sp > 1:
            g["name"] += f"[lr{lr:.4g}]"
        if lr_scale_alias:
            g["lr_scale"] = lr
        if spg >= 2:
            g["WD_exclude"] = zero_init_bias_wd
            g["weight_decay"] = 0
        if eps is not None and em != 1.0:
            g["eps"] = eps * em
        groups.append(g)
    return groups


@torch.no_grad()
def mup_init_(encoder, predictor, cfg):
    """Rescale freshly SP-initialised weights in place to the µP init. Returns {class: n_tensors_scaled}.

    Call ONCE, right after model construction and before any checkpoint load (a load overwrites the
    weights, so order is safe; calling it on loaded weights would rescale them). It is a no-op (and
    consumes no RNG) at reference. A deepcopy'd target encoder must be made after, or be passed through
    this function too.
    """
    if not cfg.enabled:
        return {}
    plans = plan_params(encoder, predictor, cfg)
    pd = {"enc": dict(encoder.named_parameters()), "pred": dict(predictor.named_parameters()) if predictor is not None else {}}
    done = {}
    for (stream, n), pl in plans.items():
        if pl.init_mult != 1.0 and pl.cls in ("hidden", "readout", "embed"):
            pd[stream][n].mul_(pl.init_mult)
            done[pl.cls] = done.get(pl.cls, 0) + 1
    return done
