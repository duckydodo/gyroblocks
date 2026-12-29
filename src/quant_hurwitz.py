"""Hurwitz 2T (24-cell) quaternion weight quantization with Straight-Through Estimator."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BPW_PER_SHELL = math.log2(24.0) / 4.0  # ~1.1462 bpw per shell (2 shells ~= 2.2925 bpw)


def project_2t(w4: torch.Tensor) -> torch.Tensor:
    """Branchless FP32 nearest-neighbor projection of ``(..., 4)`` onto the 24 unit Hurwitz quaternions 2T.

    The 2T group consists of the 8 signed axis unit vectors ``(±1, 0, 0, 0)``
    (and permutations) and the 16 half-integer vectors ``(±0.5, ±0.5, ±0.5, ±0.5)``.
    For each 4-vector: if ``max_i |w_i| >= 0.5 * sum_i |w_i|``, project to the
    dominant signed axis unit; otherwise project to ``0.5 * sign(w)`` (mapping 0 to +1).
    """
    if w4.shape[-1] != 4:
        raise ValueError(f"project_2t requires last dimension == 4, got {w4.shape[-1]}")

    orig_dtype = w4.dtype
    x = w4.float()
    abs_x = x.abs()
    signs = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))

    max_val, max_idx = abs_x.max(dim=-1, keepdim=True)
    l1_val = abs_x.sum(dim=-1, keepdim=True)
    use_axis = max_val >= (0.5 * l1_val)

    axis_oh = F.one_hot(max_idx.squeeze(-1), num_classes=4).to(x.dtype) * signs
    diag = 0.5 * signs
    return torch.where(use_axis, axis_oh, diag).to(orig_dtype)


def quantize_hurwitz_2t(
    w: torch.Tensor,
    shells: int = 2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Quantize a 2D weight matrix ``(out, in)`` onto 2T Hurwitz shells with STE.

    Args:
        w: Weight tensor of shape ``(out_features, in_features)`` with ``in_features % 4 == 0``.
        shells: Number of residual 2T shells (``1`` -> ~1.15 bpw, ``2`` -> ~2.29 bpw).
        eps: Numerical floor for the per-row L2 block scale.
    """
    if w.ndim != 2:
        raise ValueError(f"quantize_hurwitz_2t expects a 2D weight tensor, got shape {tuple(w.shape)}")
    if w.shape[1] % 4 != 0:
        raise ValueError(
            f"quantize_hurwitz_2t requires in_features divisible by 4, got {w.shape[1]}"
        )
    if shells not in (1, 2):
        raise ValueError(f"shells must be 1 or 2, got {shells}")

    orig_dtype = w.dtype
    w_fp32 = w.float()
    w4 = w_fp32.reshape(w.shape[0], w.shape[1] // 4, 4)

    # Per-output-row RMS/L2 block scale over 4-element quaternion chunks.
    scale = w4.norm(dim=-1).mean(dim=-1, keepdim=True).clamp_min(eps)  # (out, 1)
    u = w4 / scale.unsqueeze(-1)

    q1 = project_2t(u)
    if shells == 1:
        q = q1
    else:
        q2 = project_2t(2.0 * (u - q1))
        q = q1 + 0.5 * q2

    w_q = (q * scale.unsqueeze(-1)).reshape_as(w_fp32).to(orig_dtype)
    # Straight-Through Estimator: quantized values forward, identity gradient backward.
    return w + (w_q - w).detach()


class HurwitzLinear(nn.Linear):
    """Drop-in ``nn.Linear`` applying 2T Hurwitz quaternion QAT (STE) in ``forward()``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        shells: int = 2,
        eps: float = 1e-6,
        device=None,
        dtype=None,
    ) -> None:
        if in_features % 4 != 0:
            raise ValueError(
                f"HurwitzLinear requires in_features divisible by 4, got {in_features}"
            )
        if shells not in (1, 2):
            raise ValueError(f"HurwitzLinear requires shells in (1, 2), got {shells}")
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.shells = shells
        self.eps = eps

    def effective_bpw(self) -> float:
        """Return effective bits per weight: ``shells * log2(24) / 4``."""
        return float(self.shells) * BPW_PER_SHELL

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = quantize_hurwitz_2t(self.weight, shells=self.shells, eps=self.eps)
        return F.linear(x, w_q, self.bias)
