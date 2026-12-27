"""Modular AdaLN-conditioned Transformer block for Stage 1 (Euclidean & Hypersphere)."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.geometry import l2_norm, lerp_retract, proj_tangent

Manifold = Literal["euclidean", "hypersphere"]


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
    """SwiGLU feed-forward network (kept for Stage 1)."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        h = self.dropout(h)
        return self.w_down(h)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional hyperspherical QK normalization."""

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

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.manifold == "hypersphere":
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
    """Modular Transformer block conditioned on noise level sigma via AdaLN.

    Supports ``manifold="euclidean"`` (standard RMSNorm + AdaLN-Zero residual)
    and ``manifold="hypersphere"`` (FP32 L2 normalization, tangent projection,
    and LERP-retraction updates onto the unit sphere S^{d-1}).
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
        if manifold not in ("euclidean", "hypersphere"):
            raise ValueError(
                f"manifold must be 'euclidean' or 'hypersphere', got {manifold!r}"
            )
        self.dim = dim
        self.manifold = manifold
        self.eps = eps

        hidden_dim = int(dim * mlp_ratio)
        # Keep hidden_dim multiple of 8 for clean tensor-core alignment.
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
        self.mlp = SwiGLU(dim=dim, hidden_dim=hidden_dim, dropout=dropout)

        # AdaLN modulation: 6 vectors (shift, scale, gate) for attn & mlp.
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

        if manifold == "hypersphere":
            # Learnable base retraction step logits (sigmoid(-1.5) ~= 0.18).
            self.alpha_attn_logit = nn.Parameter(torch.full((dim,), -1.5))
            self.alpha_mlp_logit = nn.Parameter(torch.full((dim,), -1.5))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.ada_ln(cond).chunk(6, dim=-1)
        )

        if self.manifold == "hypersphere":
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
        if self.manifold == "hypersphere":
            h = l2_norm(h, dim=-1, eps=self.eps)
        cond = self.sigma_embed(sigma)
        for block in self.blocks:
            h = block(h, cond)
        if self.manifold == "hypersphere":
            h = l2_norm(h, dim=-1, eps=self.eps)
        else:
            h = self.out_norm(h)
        return self.out_proj(h)


class SudokuGyroModel(nn.Module):
    """81-cell Sudoku diffusion block conditioned on noise level sigma.

    Returns ``(pred_emb, digit_logits)`` where ``pred_emb`` predicts the clean
    target digit embedding ``e0`` and ``digit_logits`` has shape ``(B, 81, 9)``
    corresponding to digits ``1..9``.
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
        if manifold not in ("euclidean", "hypersphere"):
            raise ValueError(
                f"manifold must be 'euclidean' or 'hypersphere', got {manifold!r}"
            )
        if d_model < 10:
            raise ValueError(
                f"d_model must be >= 10 for orthonormal 10-digit codebook, got {d_model}"
            )
        self.d_model = d_model
        self.layers_per_block = layers_per_block
        self.heads = heads
        self.manifold = manifold
        self.eps = eps

        # Deterministic frozen orthonormal codebook shared across all blocks & manifolds.
        gen = torch.Generator(device="cpu").manual_seed(0)
        raw = torch.randn(d_model, 10, generator=gen, dtype=torch.float32)
        q, _ = torch.linalg.qr(raw, mode="reduced")
        codebook = q.T.contiguous()  # (10, d_model), rows mutually orthogonal unit vectors
        self.register_buffer("digit_codebook", codebook)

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
        self.in_proj = nn.Linear(d_model, d_model)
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
        self.denoise_head = nn.Linear(d_model, d_model)
        self.digit_head = nn.Linear(d_model, 9)

    def embed_digits(self, digits: torch.Tensor) -> torch.Tensor:
        """Look up unit-norm vectors from the frozen orthonormal codebook."""
        return F.embedding(digits, self.digit_codebook)

    def forward(
        self,
        z_t: torch.Tensor,
        sigma: torch.Tensor,
        clue_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        struct_emb = (
            self.pos_emb
            + self.row_emb(self.row_ids).unsqueeze(0)
            + self.col_emb(self.col_ids).unsqueeze(0)
            + self.box_emb(self.box_ids).unsqueeze(0)
        )
        h = self.in_proj(z_t) + struct_emb + self.clue_type_emb(clue_mask.long())
        if self.manifold == "hypersphere":
            h = l2_norm(h, dim=-1, eps=self.eps)
        cond = self.sigma_embed(sigma)
        for block in self.blocks:
            h = block(h, cond)
        if self.manifold == "hypersphere":
            h = l2_norm(h, dim=-1, eps=self.eps)
        else:
            h = self.out_norm(h)
        pred_emb = self.denoise_head(h)
        if self.manifold == "hypersphere":
            pred_emb = l2_norm(pred_emb, dim=-1, eps=self.eps)
        logits = self.digit_head(h)
        return pred_emb, logits

