"""Hyperspherical geometry primitives with FP32 accumulation."""

from __future__ import annotations

import torch


def l2_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """Normalize ``x`` to unit L2 norm along ``dim`` using FP32 accumulation.

    For vectors with norm ``>= eps`` this introduces zero bias; smaller/zero
    vectors are clamped to ``eps`` to avoid NaN/Inf gradients.
    """
    orig_dtype = x.dtype
    x_fp32 = x.float()
    denom = torch.sqrt(
        torch.clamp((x_fp32 * x_fp32).sum(dim=dim, keepdim=True), min=eps * eps)
    )
    return (x_fp32 / denom).to(orig_dtype)


def s3_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last dimension of ``x`` in groups of 4 onto the 3-sphere S^3.

    Accumulates norms in FP32 and restores ``x.dtype``.
    """
    if x.shape[-1] % 4 != 0:
        raise ValueError(
            f"s3_norm requires last dimension divisible by 4, got {x.shape[-1]}"
        )
    orig_shape = x.shape
    grouped = x.reshape(*orig_shape[:-1], orig_shape[-1] // 4, 4)
    normed = l2_norm(grouped, dim=-1, eps=eps)
    return normed.reshape(orig_shape)


def proj_tangent(
    x: torch.Tensor, v: torch.Tensor, dim: int = -1, eps: float = 1e-6
) -> torch.Tensor:
    """Project ambient vector ``v`` onto the tangent space T_x S^{d-1}.

    Computed in FP32: ``v_tan = v - <x_hat, v> * x_hat``.
    """
    orig_dtype = v.dtype
    x_hat = l2_norm(x, dim=dim, eps=eps).float()
    v_fp32 = v.float()
    dot = (x_hat * v_fp32).sum(dim=dim, keepdim=True)
    return (v_fp32 - dot * x_hat).to(orig_dtype)


def lerp_retract(
    x: torch.Tensor,
    target: torch.Tensor,
    alpha: float | torch.Tensor,
    dim: int = -1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """LERP-retraction update on the unit hypersphere.

    Computes ``l2_norm((1 - alpha) * x + alpha * target)`` in FP32 and casts
    back to ``x.dtype``.
    """
    orig_dtype = x.dtype
    x_fp32 = x.float()
    t_fp32 = target.float()
    if isinstance(alpha, torch.Tensor):
        a = alpha.float()
    else:
        a = float(alpha)
    blended = (1.0 - a) * x_fp32 + a * t_fp32
    return l2_norm(blended, dim=dim, eps=eps).to(orig_dtype)


def corrupt_state(
    e0: torch.Tensor,
    eps: torch.Tensor,
    t: float | torch.Tensor,
    manifold: str = "hypersphere",
    dim: int = -1,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """Interpolate clean embedding ``e0`` toward unit-norm noise ``eps`` at time ``t in [0, 1]``.

    - ``t = 0`` recovers ``e0`` (clean)
    - ``t = 1`` recovers ``l2_norm(eps)`` (pure unit-norm noise)
    - On ``hypersphere``, uses FP32 LERP-retraction; on ``euclidean``, uses linear interpolation.
    """
    orig_dtype = e0.dtype
    e0_fp32 = e0.float()
    eps_unit = l2_norm(eps.float(), dim=dim, eps=norm_eps)
    if isinstance(t, torch.Tensor):
        t_fp32 = t.float()
        while t_fp32.ndim < e0_fp32.ndim:
            t_fp32 = t_fp32.unsqueeze(-1)
    else:
        t_fp32 = float(t)

    if manifold == "hypersphere":
        return lerp_retract(e0_fp32, eps_unit, t_fp32, dim=dim, eps=norm_eps).to(
            orig_dtype
        )
    return ((1.0 - t_fp32) * e0_fp32 + t_fp32 * eps_unit).to(orig_dtype)

