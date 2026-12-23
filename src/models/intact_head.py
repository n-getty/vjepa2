"""Causal shared history projection and INTACT q8_rev inverse-dynamics head for Multi-Domain AC.

Implements §4.2 (Causal history) and §4.4 (Architecture sequence) of `docs/MULTI_DOMAIN_AC_PLAN.md`:
  * `CausalHistoryAdapter`: lightweight trainable projection over frozen ViT-G/16 tokens
    `h: [B, T * H*W, D]` with residual zero-init so initial features match the frozen backbone.
    Strictly frame-local / causal (no future frame mixing), guaranteeing prefix invariance.
  * `SpatialAttentiveCompressor` & `INTACTInverseHead`: adapted from audited `vjepa2:ac-intact-actor`
    `q8_rev` (`SpatialAttentiveCompressor` with 8 learned spatial queries + `IntentActionActor`
    local & multi-step goal inverse dynamics). Operates on any action dimension `action_dim` (7 or 16)
    and any spatial grid (`24x24` pooled 2x2 to `12x12 = 144` tokens).
  * `average_head_grads`: single flattened `all_reduce(SUM) / world_size` for non-DDP auxiliary heads.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class CausalHistoryAdapter(nn.Module):
    """Frame-causal trainable history projection over frozen encoder tokens.

    For each frame `t`, applies a lightweight residual token projection (LayerNorm -> Linear ->
    GELU -> zero-init Linear) so that:
      1. At initialization, `adapter(h) == h` identically (zero-init output projection).
      2. Frame `t` depends ONLY on frame `<= t` (here frame-local + optional causal EMA/conv1d
         over time), guaranteeing strict prefix invariance under `assert_forward_causality`.
      3. Both the forward AC predictor and the INTACT inverse-dynamics head can share this
         trainable representation (or INTACT can receive `.detach()` for the detached-inverse control).
    """

    def __init__(self, embed_dim: int, hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        hdim = int(hidden_dim) if hidden_dim is not None else max(embed_dim // 4, 256)
        self.norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.fc1 = nn.Linear(self.embed_dim, hdim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hdim, self.embed_dim)
        # Zero-init final projection -> exact identity at step 0
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B, N, D] -> [B, N, D], strictly token-local (frame-causal)."""
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))
        return h + delta


def _pool_spatial_2x2(h: torch.Tensor, tokens_per_frame: int) -> torch.Tensor:
    """Pool `[B, T * H * W, D]` -> `[B, T, (H/2)*(W/2), D]` if H,W are even, else `[B, T, H*W, D]`."""
    B, N, D = h.shape
    T = N // tokens_per_frame
    side = int(round(math.sqrt(tokens_per_frame)))
    x = h.view(B, T, tokens_per_frame, D)
    if side * side == tokens_per_frame and side % 2 == 0 and side >= 4:
        x = x.view(B * T, side, side, D).permute(0, 3, 1, 2)  # [B*T, D, H, W]
        x = F.avg_pool2d(x, kernel_size=2, stride=2)  # [B*T, D, H/2, W/2]
        x = x.flatten(2).transpose(1, 2).view(B, T, -1, D)
    return x


class SpatialAttentiveCompressor(nn.Module):
    """Learned Q-query spatial cross-attention compressor (INTACT `q8_rev` pattern)."""

    def __init__(
        self,
        in_dim: int,
        d_z: int = 512,
        n_queries: int = 8,
        n_heads: int = 8,
        max_spatial_tokens: int = 144,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_z = int(d_z)
        self.n_queries = int(n_queries)
        self.norm = nn.LayerNorm(self.in_dim, eps=1e-6)
        self.kv_proj = nn.Linear(self.in_dim, self.d_z)
        self.pos_embed = nn.Parameter(torch.randn(1, max_spatial_tokens, self.d_z) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, self.n_queries, self.d_z) * 0.02)
        self.attn = nn.MultiheadAttention(self.d_z, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.Linear(self.n_queries * self.d_z, self.d_z),
            nn.LayerNorm(self.d_z, eps=1e-6),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, S, in_dim] -> [B, T, d_z]."""
        B, T, S, D = x.shape
        kv = self.kv_proj(self.norm(x.reshape(B * T, S, D)))
        if S <= self.pos_embed.size(1):
            kv = kv + self.pos_embed[:, :S, :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2), size=S, mode="linear", align_corners=False
            ).transpose(1, 2)
            kv = kv + pos
        q = self.queries.expand(B * T, -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)  # [B*T, Q, d_z]
        return self.out_proj(out.reshape(B * T, self.n_queries * self.d_z)).view(B, T, self.d_z)


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class INTACTInverseHead(nn.Module):
    """INTACT `q8_rev` inverse-dynamics head for joint or detached AC training.

    Takes shared causal history tokens `h_hist` (through t) and separately encoded observed
    future endpoint tokens `h_end` (detached from causal history unless shared mode is chosen)
    and predicts:
      1. 1-step local inverse actions `a_t` from `(z_t, z_{t+1} - z_t, z_t * (z_{t+1} - z_t))`
      2. Multi-step goal-conditioned action `a_0` from `(z_0, z_{T-1} - z_0, horizon_emb)`
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        d_z: int = 512,
        d_h: int = 64,
        hidden_dim: int = 1024,
        n_queries: int = 8,
        n_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.action_dim = int(action_dim)
        self.d_z = int(d_z)
        self.compressor = SpatialAttentiveCompressor(
            in_dim=embed_dim, d_z=d_z, n_queries=n_queries, n_heads=n_heads, dropout=dropout
        )
        self.horizon_mlp = nn.Sequential(
            nn.Linear(2, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
            nn.LayerNorm(d_h, eps=1e-6),
        )
        in_mlp = 3 * d_z + d_h
        self.in_proj = nn.Linear(in_mlp, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(2)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_head = nn.Linear(hidden_dim, action_dim)

    def _horizon_embed(self, k: int, max_k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        feat = torch.tensor(
            [math.log(max(k, 1)) / math.log(max(max_k + 1, 2)), float(k) / float(max(max_k, 1))],
            device=device,
            dtype=dtype,
        )
        return self.horizon_mlp(feat)  # [d_h]

    def _predict_pair(self, z_start: torch.Tensor, z_end: torch.Tensor, k: int, max_k: int) -> torch.Tensor:
        """z_start, z_end: [..., d_z] -> [..., action_dim]."""
        m = z_end - z_start
        e_k = self._horizon_embed(k, max_k, z_start.device, z_start.dtype)
        e_k = e_k.expand(*z_start.shape[:-1], -1)
        u = torch.cat([z_start, m, z_start * m, e_k], dim=-1)
        x = self.in_proj(u)
        for blk in self.blocks:
            x = blk(x)
        return self.out_head(self.out_norm(x))

    def compute_loss(
        self,
        h_hist: torch.Tensor,
        h_end: torch.Tensor,
        actions: torch.Tensor,
        tokens_per_frame: int,
        goal_weight: float = 0.6,
        beta: float = 0.1,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute local (k=1) + multi-step goal inverse-dynamics Smooth-L1 loss.

        Args:
            h_hist: `[B, T * tpf, D]` shared (or detached) causal history tokens.
            h_end: `[B, T * tpf, D]` observed endpoint tokens (separately encoded / detached).
            actions: `[B, T - 1, A]` ground-truth actions.
            tokens_per_frame: spatial tokens per frame (`H * W`).
        """
        x_hist = _pool_spatial_2x2(h_hist, tokens_per_frame)
        x_end = _pool_spatial_2x2(h_end, tokens_per_frame)
        z_hist = self.compressor(x_hist)  # [B, T, d_z]
        z_end = self.compressor(x_end)  # [B, T, d_z]

        T = z_hist.size(1)
        t_steps = min(T - 1, actions.size(1))
        if t_steps <= 0:
            zero = z_hist.sum() * 0.0
            return zero, {"intact_loc": 0.0, "intact_goal": 0.0}

        # 1. Local k=1 inverse dynamics across all consecutive pairs
        pred_loc = self._predict_pair(z_hist[:, :t_steps], z_end[:, 1 : t_steps + 1], k=1, max_k=max(t_steps, 1))
        target_loc = actions[:, :t_steps].to(pred_loc.dtype)
        loss_loc = F.smooth_l1_loss(pred_loc, target_loc, beta=beta)

        # 2. Multi-step goal inverse dynamics: predict a_0 from (z_0, z_{t_steps})
        if t_steps >= 2 and goal_weight > 0.0:
            pred_goal = self._predict_pair(z_hist[:, 0], z_end[:, t_steps], k=t_steps, max_k=t_steps)
            loss_goal = F.smooth_l1_loss(pred_goal, target_loc[:, 0], beta=beta)
        else:
            loss_goal = loss_loc.new_zeros(())

        total = loss_loc + float(goal_weight) * loss_goal
        return total, {"intact_loc": float(loss_loc.detach().item()), "intact_goal": float(loss_goal.detach().item())}


def average_head_grads(module: nn.Module, world_size: int) -> None:
    """All-reduce gradients of a non-DDP auxiliary module across all ranks (single flattened tensor)."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(float(world_size))
    offset = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[offset : offset + n].view_as(g))
        offset += n
