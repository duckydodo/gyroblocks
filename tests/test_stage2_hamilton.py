"""Stage 2 CPU unit tests for pure-sphere (S^3)^C Hamilton-product gating."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import HamiltonGatedFFN, SudokuGyroModel  # noqa: E402
from src.geometry import hamilton_product, normalize_quaternions  # noqa: E402


def test_normalize_quaternions_unit_s3_and_validation() -> None:
    x = torch.randn(3, 5, 16)
    q = normalize_quaternions(x)
    assert q.shape == (3, 5, 4, 4)
    assert torch.all((q.norm(dim=-1) - 1.0).abs() < 1e-5)

    with pytest.raises(ValueError):
        normalize_quaternions(torch.randn(2, 6))


def test_hamilton_product_algebra_and_unit_norm() -> None:
    torch.manual_seed(42)
    p = normalize_quaternions(torch.randn(8, 16))
    q = normalize_quaternions(torch.randn(8, 16))

    pq = hamilton_product(p, q)
    qp = hamilton_product(q, p)
    # Unit-norm preservation on S^3.
    assert torch.all((pq.norm(dim=-1) - 1.0).abs() < 1e-5)
    assert torch.all((qp.norm(dim=-1) - 1.0).abs() < 1e-5)
    # Non-commutativity.
    assert not torch.allclose(pq, qp, atol=1e-3)

    # Basis rules: i^2 = j^2 = k^2 = ijk = -1, ij = k, jk = i, ki = j.
    one = torch.tensor([1.0, 0.0, 0.0, 0.0])
    i = torch.tensor([0.0, 1.0, 0.0, 0.0])
    j = torch.tensor([0.0, 0.0, 1.0, 0.0])
    k = torch.tensor([0.0, 0.0, 0.0, 1.0])

    assert torch.allclose(hamilton_product(i, i), -one)
    assert torch.allclose(hamilton_product(j, j), -one)
    assert torch.allclose(hamilton_product(k, k), -one)
    assert torch.allclose(hamilton_product(i, j), k)
    assert torch.allclose(hamilton_product(j, k), i)
    assert torch.allclose(hamilton_product(k, i), j)
    assert torch.allclose(hamilton_product(hamilton_product(i, j), k), -one)


def test_hamilton_ffn_unit_output_and_iso_param() -> None:
    ffn = HamiltonGatedFFN(dim=64, hidden_dim=256)
    x = torch.randn(2, 10, 64)
    y = ffn(x)
    assert y.shape == (2, 10, 64)
    assert torch.all((y.norm(dim=-1) - 1.0).abs() < 1e-5)

    m_hyp = SudokuGyroModel(d_model=256, layers_per_block=4, heads=8, manifold="hypersphere")
    m_ham = SudokuGyroModel(d_model=256, layers_per_block=4, heads=8, manifold="hamilton")
    p_hyp = sum(p.numel() for p in m_hyp.parameters() if p.requires_grad)
    p_ham = sum(p.numel() for p in m_ham.parameters() if p.requires_grad)
    rel_diff = abs(p_ham - p_hyp) / p_hyp
    assert rel_diff <= 0.10, f"Parameter mismatch: hyp={p_hyp}, ham={p_ham} ({rel_diff:.2%})"


def test_hamilton_sudoku_model_finite_grads() -> None:
    torch.manual_seed(13)
    model = SudokuGyroModel(d_model=32, layers_per_block=2, heads=4, manifold="hamilton")
    tokens = torch.randint(0, 10, (2, 81))
    mask_rate = torch.tensor([0.3, 0.8])
    clue_mask = tokens > 5

    logits_0, h_0 = model(tokens, mask_rate, clue_mask)
    assert torch.all((h_0.norm(dim=-1) - 1.0).abs() < 1e-5)
    prev_probs = F.softmax(logits_0.detach(), dim=-1)
    logits_1, h_1 = model(
        tokens, mask_rate, clue_mask, h_prev=h_0.detach(), prev_probs=prev_probs
    )
    assert torch.all((h_1.norm(dim=-1) - 1.0).abs() < 1e-5)

    targets = torch.randint(0, 9, (2, 81))
    loss = F.cross_entropy(logits_1.view(-1, 9), targets.view(-1))
    loss.backward()

    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"


def test_hamilton_end_to_end_train_and_eval_cpu(tmp_path: Path) -> None:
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
            "hamilton",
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
        assert "params=" in res.stdout
        ckpt = tmp_path / f"sudoku_block_{block_id}_hamilton_s42.pt"
        assert ckpt.exists()

    json_out = tmp_path / "eval_hamilton.json"
    eval_cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "eval_loop.py"),
        "--checkpoint_dir",
        str(tmp_path),
        "--num_blocks",
        "2",
        "--manifold",
        "hamilton",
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
    assert metrics["manifold"] == "hamilton"
    assert metrics["boards"] == 4
