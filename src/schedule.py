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
    """Splits a noise schedule into B equal-probability bands.

    Supports:
    - ``schedule_type="log_uniform"`` (default, Stage 1 backward-compatible):
      splits ``[sigma_min, sigma_max]`` in log space with overlap ``overlap / B``.
    - ``schedule_type="linear"`` (flow matching ``t in [0, 1]``):
      splits ``[0, 1]`` into ``B`` intervals expanded by ``overlap`` directly
      (e.g., ``B=2, overlap=0.1`` -> Block 0: ``[0.0, 0.6]``, Block 1: ``[0.4, 1.0]``).
    """

    def __init__(
        self,
        num_blocks: int = 2,
        overlap: float = 0.1,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        schedule_type: str = "log_uniform",
    ) -> None:
        if schedule_type not in ("log_uniform", "linear"):
            raise ValueError(
                f"schedule_type must be 'log_uniform' or 'linear', got {schedule_type!r}"
            )
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
        if not (0.0 <= overlap < 0.5):
            raise ValueError(f"overlap must be in [0.0, 0.5), got {overlap}")
        if schedule_type == "log_uniform":
            if not (0.0 < sigma_min < sigma_max):
                raise ValueError(
                    f"Require 0 < sigma_min < sigma_max, got ({sigma_min}, {sigma_max})"
                )
        else:
            if not (0.0 <= sigma_min < sigma_max):
                raise ValueError(
                    f"Require 0 <= sigma_min < sigma_max, got ({sigma_min}, {sigma_max})"
                )

        self.schedule_type = schedule_type
        self.num_blocks = int(num_blocks)
        self.overlap = float(overlap)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        if schedule_type == "log_uniform":
            self._log_min = math.log(self.sigma_min)
            self._log_max = math.log(self.sigma_max)
        else:
            self._log_min = 0.0
            self._log_max = 0.0

    def _quantile_to_sigma(self, q: float) -> float:
        if self.schedule_type == "linear":
            return self.sigma_min + q * (self.sigma_max - self.sigma_min)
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
        pad = self.overlap if self.schedule_type == "linear" else self.overlap * width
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
        """Sample noise levels from the band assigned to ``block_id``."""
        band = self.get_band(block_id)
        u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
        if self.schedule_type == "linear":
            vals = band.sigma_low + u * (band.sigma_high - band.sigma_low)
            return vals.to(dtype=dtype)
        log_low = math.log(band.sigma_low)
        log_high = math.log(band.sigma_high)
        log_sigma = log_low + u * (log_high - log_low)
        return torch.exp(log_sigma).to(dtype=dtype)


def get_noise_band(
    block_id: int,
    num_blocks: int = 2,
    overlap: float = 0.1,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    schedule_type: str = "log_uniform",
) -> NoiseBand:
    """Convenience helper to map ``block_id`` to its ``[sigma_low, sigma_high]`` band."""
    return NoiseBandSchedule(
        num_blocks=num_blocks,
        overlap=overlap,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        schedule_type=schedule_type,
    ).get_band(block_id)
