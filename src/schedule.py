"""Equi-probability noise-band schedule for block-wise diffusion training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NoiseBand:
    """Deterministic noise-level sampling range for a single diffusion block."""

    block_id: int
    num_blocks: int
    q_low: float
    q_high: float
    sigma_low: float
    sigma_high: float
    overlap: float


class NoiseBandSchedule:
    """Splits a log-uniform noise schedule into B equi-probability bands.

    Each block ``b in [0, B-1]`` owns the quantile interval
    ``[b/B, (b+1)/B]`` expanded symmetrically by ``overlap / B`` and clamped to
    ``[0, 1]``.
    """

    def __init__(
        self,
        num_blocks: int = 2,
        overlap: float = 0.1,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
    ) -> None:
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if not (0.0 <= overlap < 0.5):
            raise ValueError(f"overlap must be in [0.0, 0.5), got {overlap}")
        if not (0.0 < sigma_min < sigma_max):
            raise ValueError(
                f"Require 0 < sigma_min < sigma_max, got ({sigma_min}, {sigma_max})"
            )

        self.num_blocks = int(num_blocks)
        self.overlap = float(overlap)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self._log_min = math.log(self.sigma_min)
        self._log_max = math.log(self.sigma_max)

    def _quantile_to_sigma(self, q: float) -> float:
        return math.exp(self._log_min + q * (self._log_max - self._log_min))

    def get_band(self, block_id: int) -> NoiseBand:
        """Return the deterministic :class:`NoiseBand` for ``block_id``."""
        if not (0 <= block_id < self.num_blocks):
            raise ValueError(
                f"block_id must be in [0, {self.num_blocks - 1}], got {block_id}"
            )
        width = 1.0 / self.num_blocks
        base_low = block_id * width
        base_high = (block_id + 1) * width
        pad = self.overlap * width
        q_low = max(0.0, base_low - pad)
        q_high = min(1.0, base_high + pad)
        return NoiseBand(
            block_id=block_id,
            num_blocks=self.num_blocks,
            q_low=q_low,
            q_high=q_high,
            sigma_low=self._quantile_to_sigma(q_low),
            sigma_high=self._quantile_to_sigma(q_high),
            overlap=self.overlap,
        )

    def sample_sigma(
        self,
        block_id: int,
        shape: tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample noise levels log-uniformly from the band assigned to ``block_id``."""
        band = self.get_band(block_id)
        log_low = math.log(band.sigma_low)
        log_high = math.log(band.sigma_high)
        u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
        log_sigma = log_low + u * (log_high - log_low)
        return torch.exp(log_sigma).to(dtype=dtype)


def get_noise_band(
    block_id: int,
    num_blocks: int = 2,
    overlap: float = 0.1,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
) -> NoiseBand:
    """Convenience helper to map ``block_id`` to its ``[sigma_low, sigma_high]`` band."""
    return NoiseBandSchedule(
        num_blocks=num_blocks,
        overlap=overlap,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
    ).get_band(block_id)
