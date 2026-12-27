"""Stage 1 CPU unit tests for geometry, noise-band schedule, blocks, and trainer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import GyroBlock, GyroDiffusionModel  # noqa: E402
from src.geometry import l2_norm, lerp_retract, proj_tangent, s3_norm  # noqa: E402
from src.schedule import NoiseBandSchedule, get_noise_band  # noqa: E402


def test_l2_norm_unit_and_zero_safe() -> None:
    x = torch.randn(4, 8, 32)
    y = l2_norm(x)
    norms = y.norm(dim=-1)
    assert torch.all((norms - 1.0).abs() < 1e-5)

    zeros = torch.zeros(2, 16)
    z_out = l2_norm(zeros)
    assert torch.isfinite(z_out).all()


def test_s3_norm_unit_and_validation() -> None:
    x = torch.randn(3, 5, 16)
    y = s3_norm(x)
    grouped_norms = y.view(3, 5, 4, 4).norm(dim=-1)
    assert torch.all((grouped_norms - 1.0).abs() < 1e-5)

    with pytest.raises(ValueError):
        s3_norm(torch.randn(2, 6))


def test_proj_tangent_orthogonal() -> None:
    x = l2_norm(torch.randn(4, 16))
    v = torch.randn(4, 16)
    v_tan = proj_tangent(x, v)
    dots = (x * v_tan).sum(dim=-1)
    assert torch.all(dots.abs() < 1e-5)


def test_lerp_retract_unit_and_endpoints() -> None:
    x = l2_norm(torch.randn(4, 32))
    y = l2_norm(torch.randn(4, 32))
    out = lerp_retract(x, y, alpha=0.35)
    assert torch.all((out.norm(dim=-1) - 1.0).abs() < 1e-5)
    assert torch.allclose(lerp_retract(x, y, alpha=0.0), x, atol=1e-5)
    assert torch.allclose(lerp_retract(x, y, alpha=1.0), y, atol=1e-5)


def test_schedule_disjoint_and_overlapping_boundaries() -> None:
    disjoint = NoiseBandSchedule(num_blocks=4, overlap=0.0, sigma_min=0.01, sigma_max=100.0)
    bands = [disjoint.get_band(i) for i in range(4)]
    assert bands[0].sigma_low == pytest.approx(0.01, rel=1e-6)
    assert bands[-1].sigma_high == pytest.approx(100.0, rel=1e-6)
    for a, b in zip(bands, bands[1:]):
        assert a.sigma_high == pytest.approx(b.sigma_low, rel=1e-6)

    overlapping = NoiseBandSchedule(num_blocks=2, overlap=0.1, sigma_min=0.002, sigma_max=80.0)
    b0 = overlapping.get_band(0)
    b1 = overlapping.get_band(1)
    assert b0.sigma_low == pytest.approx(0.002, rel=1e-6)
    assert b1.sigma_high == pytest.approx(80.0, rel=1e-6)
    assert b0.sigma_high > b1.sigma_low
    assert get_noise_band(0, num_blocks=2, overlap=0.1) == b0

    gen = torch.Generator().manual_seed(0)
    samples = overlapping.sample_sigma(1, (128,), generator=gen)
    assert torch.all(samples >= b1.sigma_low)
    assert torch.all(samples <= b1.sigma_high)

    with pytest.raises(ValueError):
        overlapping.get_band(2)
    with pytest.raises(ValueError):
        NoiseBandSchedule(num_blocks=0)
    with pytest.raises(ValueError):
        NoiseBandSchedule(num_blocks=2, overlap=0.5)


@pytest.mark.parametrize("manifold", ["euclidean", "hypersphere"])
def test_gyro_block_and_model_finite_grads(manifold: str) -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 6, 32)
    if manifold == "hypersphere":
        x = l2_norm(x)
    cond = torch.randn(2, 32)

    block = GyroBlock(dim=32, num_heads=4, manifold=manifold)
    out = block(x, cond)
    assert torch.isfinite(out).all()
    if manifold == "hypersphere":
        assert torch.all((out.norm(dim=-1) - 1.0).abs() < 1e-5)

    model = GyroDiffusionModel(in_dim=16, dim=32, depth=2, num_heads=4, manifold=manifold)
    inp = torch.randn(2, 6, 16)
    sigma = torch.tensor([0.1, 10.0])
    pred = model(inp, sigma)
    loss = pred.pow(2).mean()
    loss.backward()

    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


@pytest.mark.parametrize("manifold", ["euclidean", "hypersphere"])
def test_train_block_smoke_test_cpu(tmp_path: Path, manifold: str) -> None:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_block.py"),
        "--block_id",
        "0",
        "--num_blocks",
        "2",
        "--manifold",
        manifold,
        "--seed",
        "42",
        "--smoke_test",
        "--output_dir",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    ckpt = tmp_path / f"block_0_{manifold}_s42.pt"
    assert ckpt.exists()
    assert not ckpt.with_suffix(".pt.tmp").exists()
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert payload["manifold"] == manifold
    assert len(payload["losses"]) == 2
