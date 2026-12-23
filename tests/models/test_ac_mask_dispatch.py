"""WP4 Part 2: explicit canonical frame-causal mask DESCRIPTOR for the AC predictor.

Before: the predictor kept a dense [N, N] bool block-causal mask on the host, sliced it and copied
it to the device on EVERY forward (~75 MB per full-length call at the production shape, 15 x 578
tokens), and ACRoPEAttention's chunked-flash branch then IGNORED the mask's contents -- any
non-None tensor was assumed to be the canonical block-causal mask.

After: the predictor passes a `FrameCausalMask(n_frames, tokens_per_frame)` descriptor. Only that
explicit descriptor (with matching T / tokens-per-frame / N) may take the maskless chunked path;
a dense tensor -- even a canonical one -- always goes through masked SDPA with its contents; the
dense mask is materialized lazily (on device, once per forward) only for the fallback.
"""

import contextlib

import pytest
import torch

import src.models.utils.modules as M
from src.models.ac_predictor import vit_ac_predictor
from src.models.utils.modules import ACRoPEAttention, FrameCausalMask, build_action_block_causal_attention_mask

TC = dict(rtol=1e-5, atol=1e-6)


@pytest.fixture
def force_chunk(monkeypatch):
    """Make the chunked path eligible on CPU (default SDPA stands in for the XPU flash kernel)."""
    monkeypatch.setattr(M, "_AC_USE_XPU_FLASH", True)
    monkeypatch.setattr(M, "_ac_xpu_flash_eligible", lambda q, dropout_p: True)
    monkeypatch.setattr(M, "sdpa_kernel", lambda backends: contextlib.nullcontext())


@pytest.fixture
def chunk_spy(monkeypatch):
    calls = []
    real = M._ac_chunked_block_causal_sdpa

    def spy(q, k, v, T, N_T, dropout_p=0.0):
        calls.append((T, N_T))
        return real(q, k, v, T=T, N_T=N_T, dropout_p=dropout_p)

    monkeypatch.setattr(M, "_ac_chunked_block_causal_sdpa", spy)
    return calls


def _attn(dim=48, heads=2, grid=2, seed=7):
    torch.manual_seed(seed)
    return ACRoPEAttention(dim=dim, num_heads=heads, qkv_bias=True, grid_size=grid, is_causal=False)


def _x(B, T, H, W, k, dim, seed=11):
    torch.manual_seed(seed)
    return torch.randn(B, T * (k + H * W), dim, requires_grad=True)


@pytest.mark.parametrize("T,H,W,k", [(1, 2, 2, 2), (3, 2, 2, 2), (4, 3, 3, 3), (5, 2, 3, 2)])
def test_descriptor_dense_equals_reference_builder(T, H, W, k):
    ref = build_action_block_causal_attention_mask(T, H, W, add_tokens=k)
    d = FrameCausalMask(T, k + H * W).dense(torch.device("cpu"))
    assert d.dtype == torch.bool and torch.equal(d, ref)
    # A prefix of the reference (the old predictor's [:N, :N] slice) is the shorter descriptor.
    big = build_action_block_causal_attention_mask(T + 2, H, W, add_tokens=k)
    assert torch.equal(big[: ref.size(0), : ref.size(0)], d)


def test_descriptor_dense_is_materialized_once_per_device():
    d = FrameCausalMask(3, 6)
    a = d.dense(torch.device("cpu"))
    assert d.dense(torch.device("cpu")) is a


def _grads(attn, x, out, seed=3):
    g = torch.Generator().manual_seed(seed)
    out.backward(torch.randn(out.shape, generator=g))
    return [x.grad.clone()] + [p.grad.clone() for p in attn.parameters()]


@pytest.mark.parametrize("T,H,W,k", [(1, 2, 2, 2), (3, 2, 2, 2), (4, 3, 3, 3)])
def test_descriptor_chunked_matches_dense_reference_outputs_and_grads(T, H, W, k, force_chunk, chunk_spy):
    ref_attn, new_attn = _attn(grid=H), _attn(grid=H)
    x_ref, x_new = _x(2, T, H, W, k, 48), _x(2, T, H, W, k, 48)
    dense = build_action_block_causal_attention_mask(T, H, W, add_tokens=k)
    out_ref = ref_attn(x_ref, attn_mask=dense, T=T, H=H, W=W, action_tokens=k)
    assert chunk_spy == []  # a dense tensor never takes the chunked path
    out_new = new_attn(x_new, attn_mask=FrameCausalMask(T, k + H * W), T=T, H=H, W=W, action_tokens=k)
    assert chunk_spy == [(T, k + H * W)]
    torch.testing.assert_close(out_new, out_ref, **TC)
    for a, b in zip(_grads(new_attn, x_new, out_new), _grads(ref_attn, x_ref, out_ref)):
        torch.testing.assert_close(a, b, **TC)


def test_noncanonical_dense_mask_is_honoured_not_bypassed(force_chunk, chunk_spy):
    """Same shape as the canonical mask but with one key token excluded: must NOT be chunked."""
    T, H, W, k = 3, 2, 2, 2
    canon = build_action_block_causal_attention_mask(T, H, W, add_tokens=k)
    odd = canon.clone()
    odd[:, 1] = False  # nobody may attend to token 1 (frame 0's state token)
    attn = _attn(grid=H)
    x = _x(2, T, H, W, k, 48)
    out_odd = attn(x, attn_mask=odd, T=T, H=H, W=W, action_tokens=k)
    out_canon = attn(x, attn_mask=FrameCausalMask(T, k + H * W), T=T, H=H, W=W, action_tokens=k)
    assert chunk_spy == [(T, k + H * W)]  # only the descriptor call was chunked
    assert not torch.allclose(out_odd, out_canon, atol=1e-4)
    # Reference for the noncanonical mask: the plain masked SDPA path with the flag off.
    M._AC_USE_XPU_FLASH = False
    try:
        ref = attn(x, attn_mask=odd, T=T, H=H, W=W, action_tokens=k)
    finally:
        M._AC_USE_XPU_FLASH = True
    torch.testing.assert_close(out_odd, ref, **TC)


@pytest.mark.parametrize("desc", [FrameCausalMask(2, 6), FrameCausalMask(3, 5)])
def test_descriptor_not_covering_the_sequence_is_rejected(desc, force_chunk, chunk_spy):
    T, H, W, k = 3, 2, 2, 2
    attn = _attn(grid=H)
    with pytest.raises(ValueError, match="FrameCausalMask"):
        attn(_x(2, T, H, W, k, 48), attn_mask=desc, T=T, H=H, W=W, action_tokens=k)
    assert chunk_spy == []


def test_descriptor_with_other_frame_size_is_honoured_densely(force_chunk, chunk_spy):
    """Covers N but describes a different (finer) frame grouping than this call's: not canonical for it,
    so it must be applied as its dense mask, never chunked by this call's T."""
    T, H, W, k = 3, 2, 2, 2
    desc = FrameCausalMask(6, 3)  # 18 tokens, 3-token "frames"
    attn = _attn(grid=H)
    x = _x(2, T, H, W, k, 48)
    out = attn(x, attn_mask=desc, T=T, H=H, W=W, action_tokens=k)
    ref = attn(x, attn_mask=desc.dense(x.device), T=T, H=H, W=W, action_tokens=k)
    assert chunk_spy == []
    torch.testing.assert_close(out, ref, **TC)
    assert not torch.allclose(out, attn(x, attn_mask=FrameCausalMask(T, k + H * W), T=T, H=H, W=W,
                                        action_tokens=k), atol=1e-4)


def test_cpu_default_descriptor_takes_masked_fallback_bit_identical(chunk_spy, monkeypatch):
    """Real eligibility (CPU tensor -> ineligible): the descriptor materializes the dense mask and the
    result is bit-identical to passing the dense tensor, as upstream."""
    T, H, W, k = 3, 2, 2, 2
    attn = _attn(grid=H)
    x = _x(2, T, H, W, k, 48)
    seen = []
    real_sdpa = M.F.scaled_dot_product_attention

    def spy(q, kk, v, attn_mask=None, **kw):
        seen.append(attn_mask)
        return real_sdpa(q, kk, v, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(M.F, "scaled_dot_product_attention", spy)
    out_d = attn(x, attn_mask=FrameCausalMask(T, k + H * W), T=T, H=H, W=W, action_tokens=k)
    out_t = attn(x, attn_mask=build_action_block_causal_attention_mask(T, H, W, add_tokens=k), T=T, H=H, W=W,
                 action_tokens=k)
    assert chunk_spy == []
    assert torch.equal(out_d, out_t)
    assert isinstance(seen[0], torch.Tensor) and torch.equal(seen[0], seen[1])


def test_eligibility_sees_dtype_and_dropout(monkeypatch, chunk_spy):
    """The descriptor path still asks the eligibility gate (dtype/head_dim/dropout) with this call's q
    and dropout; an ineligible answer means the dense fallback."""
    asked = []
    monkeypatch.setattr(M, "_AC_USE_XPU_FLASH", True)
    monkeypatch.setattr(M, "_ac_xpu_flash_eligible", lambda q, p: asked.append((q.dtype, p)) or False)
    T, H, W, k = 2, 2, 2, 2
    attn = _attn(grid=H)
    attn.proj_drop_prob = 0.25
    attn.eval()
    attn(_x(2, T, H, W, k, 48), attn_mask=FrameCausalMask(T, k + H * W), T=T, H=H, W=W, action_tokens=k)
    assert asked and asked[0] == (torch.float32, 0.25)
    assert chunk_spy == []
    # And the real gate rejects unsupported dtype / nonzero dropout even if it were on XPU.
    assert not M._ac_xpu_flash_eligible(torch.zeros(1, 1, 1, 64), 0.0)  # CPU fp32


# ---------------------------------------------------------------------------
# Predictor level: full sequence, short rollout, extrinsics, activation checkpointing.
# ---------------------------------------------------------------------------

CROP, PATCH, NF, A = 32, 16, 4, 7
TPF = (CROP // PATCH) ** 2


def _pred(ext, ckpt):
    torch.manual_seed(0)
    return vit_ac_predictor(
        img_size=CROP, patch_size=PATCH, num_frames=NF, tubelet_size=1, embed_dim=48, predictor_embed_dim=48,
        depth=2, num_heads=4, action_embed_dim=A, use_extrinsics=ext, is_frame_causal=True,
        use_activation_checkpointing=ckpt,
    )


def _pred_io(n_ctx_frames, seed=5):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(2, n_ctx_frames * TPF, 48, generator=g, requires_grad=True)
    a = torch.randn(2, n_ctx_frames, A, generator=g)
    s = torch.randn(2, n_ctx_frames, A, generator=g)
    e = torch.randn(2, n_ctx_frames, A - 1, generator=g)
    return z, a, s, e


def _run_pred(pred, n_ctx):
    z, a, s, e = _pred_io(n_ctx)
    out = pred(z, a, s, e)
    out.backward(torch.ones_like(out) / out.numel() + out.detach() * 1e-3)
    return out.detach(), [z.grad.clone()] + [p.grad.clone() for p in pred.parameters() if p.grad is not None]


@pytest.mark.parametrize("ext", [False, True])
@pytest.mark.parametrize("ckpt", [False, True])
@pytest.mark.parametrize("n_ctx", [NF - 1, 1, 2], ids=["full", "rollout1", "rollout2"])
def test_predictor_descriptor_path_matches_dense_reference(ext, ckpt, n_ctx, monkeypatch, chunk_spy):
    ref_out, ref_g = _run_pred(_pred(ext, ckpt), n_ctx)  # CPU default: dense masked SDPA (old behaviour)
    assert chunk_spy == []
    monkeypatch.setattr(M, "_AC_USE_XPU_FLASH", True)
    monkeypatch.setattr(M, "_ac_xpu_flash_eligible", lambda q, dropout_p: True)
    monkeypatch.setattr(M, "sdpa_kernel", lambda backends: contextlib.nullcontext())
    materialized = []
    real_dense = FrameCausalMask.dense
    monkeypatch.setattr(FrameCausalMask, "dense", lambda self, dev: materialized.append(1) or real_dense(self, dev))
    new_out, new_g = _run_pred(_pred(ext, ckpt), n_ctx)
    k = 3 if ext else 2
    n_layers_fwd = 2 * (2 if ckpt else 1)  # depth 2, recomputed once in backward under checkpointing
    assert chunk_spy == [(n_ctx, k + TPF)] * n_layers_fwd
    assert materialized == []  # eligible path never builds the dense mask
    torch.testing.assert_close(new_out, ref_out, **TC)
    assert len(new_g) == len(ref_g)
    for a, b in zip(new_g, ref_g):
        torch.testing.assert_close(a, b, **TC)


def test_predictor_holds_no_dense_mask_and_no_mask_buffer():
    """No N x N mask on the module (nothing to copy per forward, nothing for DDP to broadcast)."""
    pred = _pred(False, False)
    assert not any(isinstance(v, torch.Tensor) and v.dim() == 2 and v.dtype == torch.bool
                   for v in vars(pred).values())
    assert all(b.dtype != torch.bool for b in pred.buffers())
    assert "attn_mask" not in dict(pred.named_buffers())


def test_non_frame_causal_predictor_passes_no_mask(monkeypatch):
    torch.manual_seed(0)
    pred = vit_ac_predictor(img_size=CROP, patch_size=PATCH, num_frames=NF, tubelet_size=1, embed_dim=48,
                            predictor_embed_dim=48, depth=1, num_heads=4, action_embed_dim=A, is_frame_causal=False)
    seen = []
    real = M.ACRoPEAttention.forward

    def spy(self, x, mask=None, attn_mask=None, **kw):
        seen.append(attn_mask)
        return real(self, x, mask=mask, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(M.ACRoPEAttention, "forward", spy)
    z, a, s, e = _pred_io(2)
    pred(z, a, s, e)
    assert seen == [None]


def test_non_rope_predictor_gets_dense_mask_materialized_once(monkeypatch):
    """ACBlock's plain Attention branch (use_rope=False) has no descriptor support: it must receive the
    dense canonical mask, materialized once per forward (shared across blocks)."""
    seen = []
    real = M.Attention.forward

    def spy(self, x, mask=None, attn_mask=None, **kw):
        seen.append(attn_mask)
        return real(self, x, mask=mask, attn_mask=attn_mask, **kw)

    monkeypatch.setattr(M.Attention, "forward", spy)
    torch.manual_seed(0)
    pred = vit_ac_predictor(img_size=CROP, patch_size=PATCH, num_frames=NF, tubelet_size=1, embed_dim=48,
                            predictor_embed_dim=48, depth=2, num_heads=4, action_embed_dim=A, use_rope=False)
    z, a, s, e = _pred_io(3)
    pred(z, a, s, e)
    assert len(seen) == 2 and all(isinstance(m, torch.Tensor) for m in seen) and seen[0] is seen[1]
    assert torch.equal(seen[0], build_action_block_causal_attention_mask(3, 2, 2, add_tokens=2))
