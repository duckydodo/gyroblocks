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


def normalize_quaternions(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reshape last dim ``D = 4C`` to ``(..., C, 4)`` and normalize each onto S^3 in FP32."""
    if x.shape[-1] % 4 != 0:
        raise ValueError(
            f"normalize_quaternions requires last dim divisible by 4, got {x.shape[-1]}"
        )
    q = x.reshape(*x.shape[:-1], x.shape[-1] // 4, 4)
    return l2_norm(q, dim=-1, eps=eps)


def hamilton_product(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Compute exact quaternion Hamilton product ``p ⊗ q`` in FP32.

    Expects ``p`` and ``q`` with last dimension 4 representing ``(w, x, y, z)``.
    Preserves unit norm: ``||p ⊗ q||_2 = 1`` when ``||p||_2 = ||q||_2 = 1``.
    """
    if p.shape[-1] != 4 or q.shape[-1] != 4:
        raise ValueError(
            f"hamilton_product requires last dim == 4, got {p.shape[-1]} and {q.shape[-1]}"
        )
    out_dtype = torch.promote_types(p.dtype, q.dtype)
    p_fp32 = p.float()
    q_fp32 = q.float()
    p0, p1, p2, p3 = p_fp32.unbind(dim=-1)
    q0, q1, q2, q3 = q_fp32.unbind(dim=-1)
    r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
    r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
    r2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1
    r3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0
    return torch.stack((r0, r1, r2, r3), dim=-1).to(out_dtype)


