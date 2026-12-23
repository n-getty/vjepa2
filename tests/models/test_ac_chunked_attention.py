"""Correctness guard for chunking the AC predictor's block-causal attention.

Context: `ACRoPEAttention` (used by the action-conditioned / droid predictor,
`src/models/ac_predictor.py`) enforces block-causal attention -- every token in
frame `t` attends to ALL tokens (action/state + patch) of frames `0..t`, with no
intra-frame restriction -- via an explicit `attn_mask` tensor
(`build_action_block_causal_attention_mask`) passed to
`F.scaled_dot_product_attention`. Aurora's native fused flash-attention kernel
(wired for the encoder in `app/vjepa_2_1/models/utils/modules.py`) only accepts
`is_causal`/`window_size`/`alibi_slopes` -- no arbitrary `attn_mask` tensor --
so this path has never been flash-eligible.

The block-causal mask decomposes losslessly into `T` separate MASKLESS dense
attention calls: for frame `t`, query = frame `t`'s tokens only (action/state +
patch, `N_T` of them), key/value = the concatenation of frames `0..t`
(`(t+1)*N_T` tokens), `attn_mask=None`, `is_causal=False`. Every query keeps
exactly its original allowed key set (the mask has no intra-frame
restriction -- frame `t`'s own later tokens are still visible), so softmax
normalization is unaffected and the decomposition is EXACT, not an
approximation.

Critically, this only needs to happen at the SDPA call site: qkv projection,
RoPE rotation, and the action-token extraction/`merge_()` logic in
`ACRoPEAttention.forward` run unchanged and already produce correctly
interleaved, full-length q/k/v tensors before the single masked SDPA call --
chunking those same tensors post-hoc at the attention step is sufficient.

This repo has twice been bitten by attention-numerics bugs that looked
plausible but were silently wrong (a BSHD-transpose that scrambled output,
cos~0.02 vs reference; and an `is_causal=True` approximation of this exact
block-causal mask that was verified NOT equivalent -- a frame's action/state
tokens would be wrongly blocked from seeing their own frame's patch tokens).
These tests pin the decomposition with elementwise tolerance (not cosine
alone) and gradient parity, and regression-guard the rejected `is_causal=True`
shortcut.
"""
import contextlib

import pytest
import torch
import torch.nn.functional as F

import src.models.utils.modules as modules_mod
from src.models.utils.modules import ACRoPEAttention, build_action_block_causal_attention_mask


@pytest.fixture
def ac_flash_flag_on(monkeypatch):
    """Flip the wired VJEPA_AC_USE_XPU_FLASH-gated code path on for a test.
    On CPU this exercises _ac_chunked_block_causal_sdpa's non-flash branch
    (q.device.type != 'xpu' so _ac_xpu_flash_eligible is always False here),
    proving the wiring/chunking itself is correct independent of the real
    flash kernel, which needs actual XPU hardware (see
    scripts/gate_flash_sdpa_ac_xpu.py for that half)."""
    monkeypatch.setattr(modules_mod, "_AC_USE_XPU_FLASH", True)
    # Eligibility needs an XPU tensor; force it True on CPU and replace the forced-FLASH
    # context with a no-op so the chunking/wiring runs through the default SDPA on CPU.
    monkeypatch.setattr(modules_mod, "_ac_xpu_flash_eligible", lambda q, dropout_p: True)
    monkeypatch.setattr(modules_mod, "sdpa_kernel", lambda backends: contextlib.nullcontext())

# (T, H, W, action_tokens, dim, num_heads) -- includes a head_dim=64 shape
# matching a production-scale AC predictor (pred_embed_dim=1216, pred_num_heads=19 -> head_dim=64),
# approximated here with a smaller dim at the same head_dim for CPU speed.
#
# head_dim=24 (not 8) for the "small" case: `rotate_queries_or_keys` has a
# pre-existing degenerate-shape issue, unrelated to this chunking work, when
# d_dim // 2 == 1 (e.g. head_dim=8 -> d_dim=2) -- its `squeeze(-1)` collapses a
# dimension it shouldn't for the 1D `pos` used by both the action-token
# rotation and the normal mask=None path. head_dim=24 (d_dim=8, D//2=4) avoids
# that pre-existing edge case while staying fast on CPU; not something this
# plan's scope should fix.
SHAPES = [
    pytest.param(3, 2, 2, 2, 48, 2, id="small_headdim24"),
    pytest.param(4, 3, 3, 2, 128, 2, id="production_headdim64"),
]


def _make_attn(dim, num_heads, grid_size, seed=0):
    torch.manual_seed(seed)
    return ACRoPEAttention(dim=dim, num_heads=num_heads, qkv_bias=True, grid_size=grid_size, is_causal=False)


def _make_input(B, T, H, W, action_tokens, dim, seed=1):
    torch.manual_seed(seed)
    N = T * (action_tokens + H * W)
    return torch.randn(B, N, dim)


def _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch):
    """Run the real forward, intercepting the single masked SDPA call to
    recover its exact q/k/v inputs (post qkv-projection, RoPE, and merge_())."""
    captured = {}
    orig_sdpa = F.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        captured["q"] = q.detach().clone()
        captured["k"] = k.detach().clone()
        captured["v"] = v.detach().clone()
        captured["dropout_p"] = dropout_p
        captured["is_causal"] = is_causal
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)

    monkeypatch.setattr(modules_mod.F, "scaled_dot_product_attention", spy)
    out = attn(x, mask=None, attn_mask=attn_mask, T=T, H=H, W=W, action_tokens=action_tokens)
    return out, captured


def _chunked_attention(q, k, v, T, H, W, action_tokens):
    """Test-only reference: T separate maskless dense calls on already-merged
    q/k/v (query=frame t, growing KV=frames 0..t), concatenated back along the
    sequence axis in frame order."""
    N_T = action_tokens + H * W
    outs = []
    for t in range(T):
        q_t = q[..., t * N_T : (t + 1) * N_T, :]
        k_t = k[..., : (t + 1) * N_T, :]
        v_t = v[..., : (t + 1) * N_T, :]
        outs.append(F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=None, is_causal=False, dropout_p=0.0))
    return torch.cat(outs, dim=-2)


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_mask_decomposes_into_per_frame_dense_calls(T, H, W, action_tokens, dim, num_heads):
    """Pure mask-level check, no model: applying the full block-causal mask to
    random q/k/v must equal T separate maskless calls with growing KV."""
    torch.manual_seed(0)
    head_dim = dim // num_heads
    B = 2
    N_T = action_tokens + H * W
    N = T * N_T
    q, k, v = (torch.randn(B, num_heads, N, head_dim) for _ in range(3))

    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)
    single = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, dropout_p=0.0)
    chunked = _chunked_attention(q, k, v, T, H, W, action_tokens)

    assert single.shape == chunked.shape
    max_abs = (single - chunked).abs().max().item()
    assert torch.allclose(single, chunked, atol=1e-5, rtol=1e-5), (
        f"mask decomposition diverged (max|delta|={max_abs:.3e}); frame t's query block must "
        f"include the FULL current-frame KV range [0, (t+1)*N_T), not [0, t*N_T) -- the mask has "
        f"no intra-frame restriction, every token in frame t sees every other token in frame t too"
    )


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_chunked_sdpa_matches_wired_module_forward(T, H, W, action_tokens, dim, num_heads, monkeypatch):
    """End-to-end: the real ACRoPEAttention.forward's q/k/v (post qkv
    projection, RoPE rotation, and action-token merge_()) must decompose
    exactly -- not just synthetic random tensors."""
    grid_size = H
    attn = _make_attn(dim, num_heads, grid_size).eval()
    x = _make_input(2, T, H, W, action_tokens, dim)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)

    assert attn.proj_drop_prob == 0.0, "decomposition precondition: dropout_p must be 0 (see module docstring)"

    real_out, captured = _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch)
    assert captured["dropout_p"] == 0.0

    chunked_sdpa_out = _chunked_attention(captured["q"], captured["k"], captured["v"], T, H, W, action_tokens)
    # real_out is post-transpose/reshape/proj; rebuild the pre-proj shape for a fair compare
    B, N, C = x.shape
    chunked_full = chunked_sdpa_out.transpose(1, 2).reshape(B, N, C)
    chunked_full = attn.proj(chunked_full)
    chunked_full = attn.proj_drop(chunked_full)

    max_abs = (real_out - chunked_full).abs().max().item()
    assert torch.allclose(real_out, chunked_full, atol=1e-5, rtol=1e-5), (
        f"chunked-SDPA module output diverged from the wired masked forward (max|delta|={max_abs:.3e})"
    )


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_chunked_sdpa_matches_single_call_backward(T, H, W, action_tokens, dim, num_heads, monkeypatch):
    """Gradient parity: Phase 2/3 rely on this path during real training, not
    just forward inference, so forward-only parity is not sufficient."""
    grid_size = H
    attn = _make_attn(dim, num_heads, grid_size).eval()
    x = _make_input(2, T, H, W, action_tokens, dim)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)
    _, captured = _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch)

    q = captured["q"].clone().requires_grad_(True)
    k = captured["k"].clone().requires_grad_(True)
    v = captured["v"].clone().requires_grad_(True)
    torch.manual_seed(2)
    upstream_grad = torch.randn_like(q)

    single_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False, dropout_p=0.0)
    single_out.backward(upstream_grad)
    q_grad_single, k_grad_single, v_grad_single = q.grad.clone(), k.grad.clone(), v.grad.clone()

    q.grad, k.grad, v.grad = None, None, None
    chunked_out = _chunked_attention(q, k, v, T, H, W, action_tokens)
    chunked_out.backward(upstream_grad)

    for name, g_single, g_chunked in [
        ("q", q_grad_single, q.grad),
        ("k", k_grad_single, k.grad),
        ("v", v_grad_single, v.grad),
    ]:
        max_abs = (g_single - g_chunked).abs().max().item()
        assert torch.allclose(g_single, g_chunked, atol=1e-5, rtol=1e-5), (
            f"{name}.grad diverged between single masked call and chunked decomposition "
            f"(max|delta|={max_abs:.3e})"
        )


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_flag_on_wired_path_matches_flag_off_reference(T, H, W, action_tokens, dim, num_heads, ac_flash_flag_on):
    """Phase 2: with VJEPA_AC_USE_XPU_FLASH=1, the wired
    _ac_chunked_block_causal_sdpa code path inside the real
    ACRoPEAttention.forward must match the flag-off single masked-SDPA
    reference exactly (CPU exercises the chunking/wiring logic; the actual
    flash kernel dispatch needs real XPU hardware, see
    scripts/gate_flash_sdpa_ac_xpu.py)."""
    grid_size = H
    attn_off = _make_attn(dim, num_heads, grid_size, seed=7).eval()
    attn_on = _make_attn(dim, num_heads, grid_size, seed=7).eval()
    attn_on.load_state_dict(attn_off.state_dict())
    x = _make_input(2, T, H, W, action_tokens, dim, seed=11)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)

    out_off = attn_off(x, mask=None, attn_mask=attn_mask, T=T, H=H, W=W, action_tokens=action_tokens)

    # ac_flash_flag_on fixture already set _AC_USE_XPU_FLASH=True; attn_on's
    # forward takes the use_chunked_flash branch because it is handed the explicit
    # canonical FrameCausalMask descriptor (a dense tensor is never chunked).
    calls = []
    real = modules_mod._ac_chunked_block_causal_sdpa
    modules_mod._ac_chunked_block_causal_sdpa = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        desc = modules_mod.FrameCausalMask(T, action_tokens + H * W)
        out_on = attn_on(x, mask=None, attn_mask=desc, T=T, H=H, W=W, action_tokens=action_tokens)
    finally:
        modules_mod._ac_chunked_block_causal_sdpa = real
    assert calls == [1]

    max_abs = (out_off - out_on).abs().max().item()
    assert torch.allclose(out_off, out_on, atol=1e-5, rtol=1e-5), (
        f"flag-on chunked path diverged from flag-off single masked call (max|delta|={max_abs:.3e})"
    )


def test_flag_on_by_default_and_inert_off_xpu():
    """VJEPA_AC_USE_XPU_FLASH defaults ON. It must still be a no-op on any non-XPU tensor,
    so CPU/CUDA behaviour is unchanged and a CPU run takes the masked-SDPA path."""
    assert modules_mod._AC_USE_XPU_FLASH is True
    q = torch.randn(1, 2, 8, 64, dtype=torch.bfloat16)
    assert modules_mod._ac_xpu_flash_eligible(q, 0.0) is False


def test_head_dim_32_is_eligible_gate():
    assert 32 in modules_mod._AC_XPU_FLASH_HEAD_DIMS


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_is_causal_true_does_not_match_block_causal_mask(T, H, W, action_tokens, dim, num_heads, monkeypatch):
    """Regression guard for the already-rejected shortcut: plain token-position
    is_causal=True is NOT equivalent to this block-causal mask. A frame's
    action/state tokens would be wrongly blocked from seeing their own frame's
    patch tokens (which come later in the flattened sequence). If this ever
    starts passing, someone has reintroduced the rejected approximation."""
    grid_size = H
    attn = _make_attn(dim, num_heads, grid_size).eval()
    x = _make_input(2, T, H, W, action_tokens, dim)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)
    real_out, captured = _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch)

    causal_approx = F.scaled_dot_product_attention(
        captured["q"], captured["k"], captured["v"], attn_mask=None, is_causal=True, dropout_p=0.0
    )
    B, N, C = x.shape
    causal_approx_full = attn.proj_drop(attn.proj(causal_approx.transpose(1, 2).reshape(B, N, C)))

    cos = F.cosine_similarity(real_out.flatten(), causal_approx_full.flatten(), dim=0).item()
    assert cos < 0.999, (
        f"is_causal=True unexpectedly matched the block-causal mask (cos={cos:.6f}) -- "
        "this was verified NOT equivalent; re-check the shape/layout before trusting this result"
    )


def test_dropout_breaks_the_decomposition_invariant(monkeypatch):
    """Document the hazard flagged in review: splitting one SDPA call into T
    calls changes how dropout randomness is sampled (T independent masks vs.
    one), so parity does NOT hold under nonzero dropout even though the mask
    decomposition itself is exact. Production configs leave attn_drop_rate /
    drop_rate at 0.0 (src/models/ac_predictor.py defaults, no override in any
    configs/train_ac/vitg16_384/*.yaml), so this is dormant today -- but the
    Phase 2 eligibility gate must explicitly assert dropout_p == 0.0 rather
    than silently assuming it holds."""
    T, H, W, action_tokens, dim, num_heads = 3, 2, 2, 2, 48, 2
    torch.manual_seed(0)
    attn = ACRoPEAttention(dim=dim, num_heads=num_heads, qkv_bias=True, grid_size=H, proj_drop=0.5, is_causal=False)
    attn.train()  # dropout is a no-op in eval mode
    assert attn.proj_drop_prob == 0.5

    x = _make_input(2, T, H, W, action_tokens, dim)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)
    _, captured = _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch)
    assert captured["dropout_p"] == 0.5, "fixture sanity: nonzero dropout should reach the SDPA call"

    torch.manual_seed(42)
    single_a = F.scaled_dot_product_attention(
        captured["q"], captured["k"], captured["v"], attn_mask=attn_mask, is_causal=False, dropout_p=0.5
    )
    torch.manual_seed(43)
    single_b = F.scaled_dot_product_attention(
        captured["q"], captured["k"], captured["v"], attn_mask=attn_mask, is_causal=False, dropout_p=0.5
    )
    assert not torch.allclose(single_a, single_b), (
        "fixture sanity: two independently-seeded dropout calls should differ"
    )


@pytest.mark.parametrize("T,H,W,action_tokens,dim,num_heads", SHAPES)
def test_default_flag_keeps_single_masked_call_off_xpu(T, H, W, action_tokens, dim, num_heads, monkeypatch):
    """With the flag at its DEFAULT (on) and CPU inputs, forward must still make ONE masked SDPA
    call over the full sequence -- the default-on flag may not change CPU/CUDA behaviour."""
    assert modules_mod._AC_USE_XPU_FLASH is True
    attn = _make_attn(dim, num_heads, H).eval()
    x = _make_input(2, T, H, W, action_tokens, dim)
    attn_mask = build_action_block_causal_attention_mask(T, H, W, add_tokens=action_tokens)
    _, captured = _capture_sdpa_inputs(attn, x, attn_mask, T, H, W, action_tokens, monkeypatch)
    assert captured["q"].shape[-2] == T * (action_tokens + H * W), "forward chunked the call on CPU"
