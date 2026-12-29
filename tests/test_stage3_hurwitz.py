"""Stage 3 CPU unit tests for Hurwitz 2T 2.29-bit weight quantization (QAT + STE)."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import SudokuGyroModel  # noqa: E402
from src.quant_hurwitz import HurwitzLinear, project_2t, quantize_hurwitz_2t  # noqa: E402


def _all_2t_quaternions() -> torch.Tensor:
    pts: list[list[float]] = []
    # 8 signed axis units.
    for idx in range(4):
        for sgn in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[idx] = sgn
            pts.append(v)
    # 16 half-integer units.
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        pts.append(list(signs))
    out = torch.tensor(pts, dtype=torch.float32)
    assert out.shape == (24, 4)
    return out


def test_project_2t_membership_and_unit_norm() -> None:
    torch.manual_seed(0)
    w4 = torch.randn(512, 4)
    # Include exact zeros and ties.
    w4[0] = torch.zeros(4)
    w4[1] = torch.tensor([0.5, -0.5, 0.5, -0.5])
    w4[2] = torch.tensor([2.0, 0.0, 0.0, 0.0])

    q = project_2t(w4)
    assert q.shape == w4.shape
    # Exact unit norm on every projected quaternion.
    norms = q.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)

    # Every vector strictly belongs to the 24-element 2T set.
    book = _all_2t_quaternions()  # (24, 4)
    dists = torch.cdist(q, book)  # (512, 24)
    min_dists = dists.min(dim=-1).values
    assert torch.all(min_dists < 1e-6)


def test_two_shell_reduces_error_and_ste_gradients() -> None:
    torch.manual_seed(42)
    w = torch.randn(64, 128)
    w1 = quantize_hurwitz_2t(w, shells=1)
    w2 = quantize_hurwitz_2t(w, shells=2)

    err1 = (w - w1).pow(2).mean().item()
    err2 = (w - w2).pow(2).mean().item()
    assert err2 < err1, f"Expected 2-shell error ({err2}) < 1-shell error ({err1})"

    # STE gradient check on HurwitzLinear.
    layer = HurwitzLinear(in_features=64, out_features=32, bias=False, shells=2)
    assert layer.effective_bpw() == pytest.approx(2.0 * math.log2(24.0) / 4.0, rel=1e-6)
    x = torch.randn(4, 16, 64)
    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.abs().sum().item() > 0.0


def test_hurwitz_model_param_count_and_quantized_layers() -> None:
    model = SudokuGyroModel(d_model=256, layers_per_block=4, heads=8, manifold="hurwitz")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params == 5_975_561

    hurwitz_layers = [m for m in model.modules() if isinstance(m, HurwitzLinear)]
    # 4 blocks * (qkv, proj, w_gate, w_up, w_down) = 20 HurwitzLinear layers.
    assert len(hurwitz_layers) == 20
    # Embeddings, ada_ln, soft_proj, relay_proj, and digit_head stay standard nn.Linear.
    assert not isinstance(model.soft_proj, HurwitzLinear)
    assert not isinstance(model.relay_proj, HurwitzLinear)
    assert not isinstance(model.digit_head, HurwitzLinear)


def test_hurwitz_end_to_end_train_and_eval_cpu(tmp_path: Path) -> None:
    for block_id in (0, 1):
        train_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_block.py"),
            "--task",
            "sudoku",
            "--synthetic",
            "--block_id",
            str(block_id),
            "--num_blocks",
            "2",
            "--manifold",
            "hurwitz",
            "--steps",
            "2",
            "--batch_size",
            "2",
            "--d_model",
            "32",
            "--layers_per_block",
            "1",
            "--heads",
            "4",
            "--self_cond_prob",
            "1.0",
            "--seed",
            "42",
            "--output_dir",
            str(tmp_path),
        ]
        res = subprocess.run(
            train_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert "quant_params=" in res.stdout
        assert "2.29 bpw" in res.stdout
        ckpt = tmp_path / f"sudoku_block_{block_id}_hurwitz_s42.pt"
        assert ckpt.exists()

    json_out = tmp_path / "eval_hurwitz.json"
    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_loop.py"),
        "--checkpoint_dir",
        str(tmp_path),
        "--num_blocks",
        "2",
        "--manifold",
        "hurwitz",
        "--seed",
        "42",
        "--num_steps",
        "4",
        "--num_samples",
        "2",
        "--eval_slice",
        "4",
        "--batch_size",
        "2",
        "--synthetic",
        "--json_out",
        str(json_out),
    ]
    res = subprocess.run(
        eval_cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    metrics = json.loads(json_out.read_text())
    assert metrics["manifold"] == "hurwitz"
    assert metrics["boards"] == 4
