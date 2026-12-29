"""Modular AdaLN-conditioned Transformer block for Stage 1 (Euclidean & Hypersphere)."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.geometry import (
    hamilton_product,
    l2_norm,
    lerp_retract,
    normalize_quaternions,
    proj_tangent,
)
from src.quant_hurwitz import HurwitzLinear

Manifold = Literal["euclidean", "hypersphere", "hamilton", "hurwitz"]


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_fp32 * rms * self.weight.float()
        return out.to(orig_dtype)


class TimestepEmbedder(nn.Module):
    """Sinusoidal embedding of log(sigma) followed by a 2-layer SiLU MLP."""

    def __init__(self, dim: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        # Compute sinusoidal embedding in FP32 for numerical stability.
        log_sigma = torch.log(sigma.float().clamp_min(1e-8)).reshape(-1)
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=sigma.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = log_sigma[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (optionally quantized via Hurwitz 2T shells)."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        use_hurwitz: bool = False,
        shells: int = 2,
    ) -> None:
        super().__init__()
        if use_hurwitz:
            self.w_gate: nn.Module = HurwitzLinear(dim, hidden_dim, bias=False, shells=shells)
            self.w_up: nn.Module = HurwitzLinear(dim, hidden_dim, bias=False, shells=shells)
            self.w_down: nn.Module = HurwitzLinear(hidden_dim, dim, bias=False, shells=shells)
        else:
            self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
            self.w_up = nn.Linear(dim, hidden_dim, bias=False)
            self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        h = self.dropout(h)
        return self.w_down(h)


class HamiltonGatedFFN(nn.Module):
    """Pure-sphere (S^3)^C Hamilton-product gated FFN (no GELU/SiLU activations).

    Iso-parameter with SwiGLU: ``w_in`` projects ``dim -> 2 * hidden`` and
    ``w_out`` projects ``hidden -> dim`` (total ``3 * dim * hidden`` weights).
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim % 4 != 0:
            raise ValueError(
                f"HamiltonGatedFFN requires hidden_dim divisible by 4, got {hidden_dim}"
            )
        self.eps = eps
        self.w_in = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w_in(x).chunk(2, dim=-1)
        u_q = normalize_quaternions(u, eps=self.eps)
        v_q = normalize_quaternions(v, eps=self.eps)
        out = hamilton_product(u_q, v_q).flatten(-2)
        out = self.dropout(out)
        return l2_norm(self.w_out(out), dim=-1, eps=self.eps)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional hyperspherical QK normalization and Hurwitz 2T QAT."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        manifold: Manifold = "euclidean",
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.manifold = manifold
        self.dropout = dropout
        self.eps = eps

        if manifold == "hurwitz":
            self.qkv: nn.Module = HurwitzLinear(dim, 3 * dim, bias=False, shells=2, eps=eps)
            self.proj: nn.Module = HurwitzLinear(dim, dim, bias=False, shells=2, eps=eps)
        else:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.manifold in ("hypersphere", "hamilton", "hurwitz"):
            q = l2_norm(q, dim=-1, eps=self.eps)
            k = l2_norm(k, dim=-1, eps=self.eps)
            scale = math.sqrt(self.head_dim)
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                scale=scale,
            )
        else:
            attn = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
            )

        out = attn.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class GyroBlock(nn.Module):
    """Modular Transformer block conditioned on noise level via AdaLN.

    Supports:
    - ``manifold="euclidean"``: RMSNorm + AdaLN-Zero residual + SwiGLU.
    - ``manifold="hypersphere"``: FP32 L2 norm + tangent proj + LERP retraction + SwiGLU.
    - ``manifold="hamilton"``: FP32 L2 norm + tangent proj + LERP retraction + (S^3)^C Hamilton FFN.
    - ``manifold="hurwitz"``: hyperspherical geometry + Hurwitz 2T 2.29-bit linear weights (QAT + STE).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        manifold: Manifold = "euclidean",
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if manifold not in ("euclidean", "hypersphere", "hamilton", "hurwitz"):
            raise ValueError(
                "manifold must be 'euclidean', 'hypersphere', 'hamilton', or 'hurwitz', "
                f"got {manifold!r}"
            )
        self.dim = dim
        self.manifold = manifold
        self.eps = eps
        self._is_spherical = manifold in ("hypersphere", "hamilton", "hurwitz")

        hidden_dim = int(dim * mlp_ratio)
        # Multiple of 8 guarantees divisibility by 4 for Hamilton/Hurwitz quaternions and tensor cores.
        hidden_dim = max(8, ((hidden_dim + 7) // 8) * 8)

        if manifold == "euclidean":
            self.norm1 = RMSNorm(dim, eps=eps)
            self.norm2 = RMSNorm(dim, eps=eps)
        else:
            self.norm1 = None
            self.norm2 = None
        self.attn = MultiHeadSelfAttention(
            dim=dim,
            num_heads=num_heads,
            manifold=manifold,
            dropout=dropout,
            eps=eps,
        )
        if manifold == "hamilton":
            self.mlp: nn.Module = HamiltonGatedFFN(
                dim=dim, hidden_dim=hidden_dim, dropout=dropout, eps=eps
            )
        else:
            self.mlp = SwiGLU(
                dim=dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                use_hurwitz=(manifold == "hurwitz"),
                shells=2,
            )

        # AdaLN modulation: 6 vectors (shift, scale, gate) for attn & mlp.
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

        if self._is_spherical:
            # Learnable base retraction step logits (sigmoid(-1.5) ~= 0.18).
            self.alpha_attn_logit = nn.Parameter(torch.full((dim,), -1.5))
            self.alpha_mlp_logit = nn.Parameter(torch.full((dim,), -1.5))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_ln(cond).chunk(6, dim=-1)
        )

        if self._is_spherical:
            h = l2_norm(x, dim=-1, eps=self.eps)

            # Attention branch with tangent projection + LERP retraction.
            attn_in = l2_norm(
                _modulate(h, shift_msa, scale_msa), dim=-1, eps=self.eps
            )
            attn_out = self.attn(attn_in)
            attn_tan = proj_tangent(h, attn_out, dim=-1, eps=self.eps)
            attn_target = l2_norm(h + attn_tan, dim=-1, eps=self.eps)
            alpha_msa = torch.sigmoid(
                self.alpha_attn_logit.view(1, 1, -1) + gate_msa.unsqueeze(1)
            )
            h = lerp_retract(h, attn_target, alpha_msa, dim=-1, eps=self.eps)

            # MLP branch with tangent projection + LERP retraction.
            mlp_in = l2_norm(
                _modulate(h, shift_mlp, scale_mlp), dim=-1, eps=self.eps
            )
            mlp_out = self.mlp(mlp_in)
            mlp_tan = proj_tangent(h, mlp_out, dim=-1, eps=self.eps)
            mlp_target = l2_norm(h + mlp_tan, dim=-1, eps=self.eps)
            alpha_mlp = torch.sigmoid(
                self.alpha_mlp_logit.view(1, 1, -1) + gate_mlp.unsqueeze(1)
            )
            h = lerp_retract(h, mlp_target, alpha_mlp, dim=-1, eps=self.eps)
            return h

        # Euclidean pre-norm AdaLN-Zero residual.
        h = x + gate_msa.unsqueeze(1) * self.attn(
            _modulate(self.norm1(x), shift_msa, scale_msa)
        )
        h = h + gate_mlp.unsqueeze(1) * self.mlp(
            _modulate(self.norm2(h), shift_mlp, scale_mlp)
        )
        return h


class GyroDiffusionModel(nn.Module):
    """Lightweight stack of :class:`GyroBlock` layers conditioned on noise level sigma."""

    def __init__(
        self,
        in_dim: int,
        dim: int,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        manifold: Manifold = "euclidean",
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.manifold = manifold
        self.eps = eps
        self._is_spherical = manifold in ("hypersphere", "hamilton", "hurwitz")

        self.in_proj = nn.Linear(in_dim, dim)
        self.sigma_embed = TimestepEmbedder(dim)
        self.blocks = nn.ModuleList(
            [
                GyroBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    manifold=manifold,
                    dropout=dropout,
                    eps=eps,
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = RMSNorm(dim, eps=eps) if manifold == "euclidean" else None
        self.out_proj = nn.Linear(dim, in_dim)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        if self._is_spherical:
            h = l2_norm(h, dim=-1, eps=self.eps)
        cond = self.sigma_embed(sigma)
        for block in self.blocks:
            h = block(h, cond)
        if self._is_spherical:
            h = l2_norm(h, dim=-1, eps=self.eps)
        else:
            h = self.out_norm(h)
        return self.out_proj(h)


class SudokuGyroModel(nn.Module):
    """81-cell Sudoku discrete masked-diffusion block with persistent relay state.

    Inputs:
        tokens: ``(B, 81)`` integer board with ``0 = [MASK]`` and ``1..9 = digits``.
        mask_rate: ``(B,)`` fraction of masked blank cells in ``[0, 1]``.
        clue_mask: ``(B, 81)`` boolean mask marking immutable given clues.
        h_prev: optional ``(B, 81, d_model)`` persistent trunk relay state.
        prev_probs: optional ``(B, 81, 9)`` soft digit probabilities from previous step.

    Returns ``(logits, h_out)`` of shapes ``(B, 81, 9)`` and ``(B, 81, d_model)``.
    """

    def __init__(
        self,
        d_model: int = 256,
        layers_per_block: int = 4,
        heads: int = 8,
        mlp_ratio: float = 4.0,
        manifold: Manifold = "hypersphere",
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if manifold not in ("euclidean", "hypersphere", "hamilton", "hurwitz"):
            raise ValueError(
                "manifold must be 'euclidean', 'hypersphere', 'hamilton', or 'hurwitz', "
                f"got {manifold!r}"
            )
        self.d_model = d_model
        self.layers_per_block = layers_per_block
        self.heads = heads
        self.manifold = manifold
        self.eps = eps
        self._is_spherical = manifold in ("hypersphere", "hamilton", "hurwitz")

        # Discrete board token embedding (0 = [MASK], 1..9 = digits).
        self.digit_emb = nn.Embedding(10, d_model)
        # Soft previous-step probability projection and persistent relay projection.
        self.soft_proj = nn.Linear(9, d_model)
        self.relay_proj = nn.Linear(d_model, d_model)

        # Learned 2D Sudoku structural embeddings summed with cell position embedding.
        self.pos_emb = nn.Parameter(torch.randn(1, 81, d_model) * 0.02)
        self.row_emb = nn.Embedding(9, d_model)
        self.col_emb = nn.Embedding(9, d_model)
        self.box_emb = nn.Embedding(9, d_model)
        row_ids = torch.arange(81, dtype=torch.long) // 9
        col_ids = torch.arange(81, dtype=torch.long) % 9
        box_ids = (row_ids // 3) * 3 + (col_ids // 3)
        self.register_buffer("row_ids", row_ids, persistent=False)
        self.register_buffer("col_ids", col_ids, persistent=False)
        self.register_buffer("box_ids", box_ids, persistent=False)

        self.clue_type_emb = nn.Embedding(2, d_model)
        self.sigma_embed = TimestepEmbedder(d_model)
        self.blocks = nn.ModuleList(
            [
                GyroBlock(
                    dim=d_model,
                    num_heads=heads,
                    mlp_ratio=mlp_ratio,
                    manifold=manifold,
                    dropout=dropout,
                    eps=eps,
                )
                for _ in range(layers_per_block)
            ]
        )
        self.out_norm = RMSNorm(d_model, eps=eps) if manifold == "euclidean" else None
        self.digit_head = nn.Linear(d_model, 9)

    def forward(
        self,
        tokens: torch.Tensor,
        mask_rate: torch.Tensor,
        clue_mask: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        prev_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        struct_emb = (
            self.pos_emb
            + self.row_emb(self.row_ids).unsqueeze(0)
            + self.col_emb(self.col_ids).unsqueeze(0)
            + self.box_emb(self.box_ids).unsqueeze(0)
        )
        h = self.digit_emb(tokens) + struct_emb + self.clue_type_emb(clue_mask.long())
        if prev_probs is not None:
            h = h + self.soft_proj(prev_probs.to(h.dtype))
        if h_prev is not None:
            h = h + self.relay_proj(h_prev.to(h.dtype))
        if self._is_spherical:
            h = l2_norm(h, dim=-1, eps=self.eps)

        cond = self.sigma_embed(mask_rate)
        for block in self.blocks:
            h = block(h, cond)

        if self._is_spherical:
            h_out = l2_norm(h, dim=-1, eps=self.eps)
        else:
            h_out = self.out_norm(h)
        logits = self.digit_head(h_out)
        return logits, h_out

