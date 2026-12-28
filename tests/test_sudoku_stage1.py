"""Milestone 2.7 CPU unit tests for discrete masked diffusion & persistent relay state."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_block import compute_lr, corrupt_input_digits  # noqa: E402
from src.blocks import SudokuGyroModel  # noqa: E402
from src.data_sudoku import (  # noqa: E402
    augment_sudoku,
    build_sudoku_dataset,
    count_violations,
    generate_synthetic_sudoku_pairs,
    is_valid_sudoku_solution,
)
from src.schedule import NoiseBandSchedule  # noqa: E402


@pytest.mark.parametrize("manifold", ["euclidean", "hypersphere"])
def test_sudoku_model_relay_and_self_conditioning(manifold: str) -> None:
    torch.manual_seed(7)
    model = SudokuGyroModel(d_model=32, layers_per_block=2, heads=4, manifold=manifold)
    tokens = torch.randint(0, 10, (2, 81))
    mask_rate = torch.tensor([0.25, 0.75])
    clue_mask = tokens > 5

    # Pass 0: no relay state or previous probs.
    logits_0, h_0 = model(tokens, mask_rate, clue_mask, h_prev=None, prev_probs=None)
    assert logits_0.shape == (2, 81, 9)
    assert h_0.shape == (2, 81, 32)
    assert torch.isfinite(logits_0).all()
    assert torch.isfinite(h_0).all()
    if manifold == "hypersphere":
        assert torch.all((h_0.norm(dim=-1) - 1.0).abs() < 1e-5)

    # Pass 1: self-conditioned with detached h_0 and softmax(logits_0).
    prev_probs = F.softmax(logits_0.detach(), dim=-1)
    logits_1, h_1 = model(
        tokens, mask_rate, clue_mask, h_prev=h_0.detach(), prev_probs=prev_probs
    )
    assert logits_1.shape == (2, 81, 9)
    assert h_1.shape == (2, 81, 32)
    assert torch.isfinite(logits_1).all()
    assert torch.isfinite(h_1).all()
    assert not torch.allclose(logits_0, logits_1)
    if manifold == "hypersphere":
        assert torch.all((h_1.norm(dim=-1) - 1.0).abs() < 1e-5)


def test_masked_diffusion_schedule_and_corruption() -> None:
    sched = NoiseBandSchedule(
        num_blocks=2, overlap=0.05, sigma_min=0.05, sigma_max=1.00, schedule_type="linear"
    )
    b0 = sched.get_band(0)
    b1 = sched.get_band(1)
    assert b0.sigma_low == pytest.approx(0.05, abs=1e-6)
    assert b0.sigma_high == pytest.approx(0.5725, abs=1e-3)
    assert b1.sigma_low == pytest.approx(0.4775, abs=1e-3)
    assert b1.sigma_high == pytest.approx(1.00, abs=1e-6)

    ds = build_sudoku_dataset(split="train", synthetic=True, augment=False, max_samples=4, seed=5)
    y = torch.stack([ds[i]["y"] for i in range(4)])
    clue_mask = torch.stack([ds[i]["clue_mask"] for i in range(4)])
    y_orig = y.clone()

    gen = torch.Generator().manual_seed(123)
    y_in = corrupt_input_digits(y, clue_mask, corrupt_prob=0.5, generator=gen)

    assert torch.equal(y, y_orig)
    assert torch.equal(y_in[clue_mask], y[clue_mask])
    changed = (~clue_mask) & (y_in != y)
    assert changed.any()
    assert torch.all((y_in[changed] >= 1) & (y_in[changed] <= 9))

    assert compute_lr(0, 100, 1e-3) == pytest.approx(2e-4, rel=1e-6)
    assert compute_lr(4, 100, 1e-3) == pytest.approx(1e-3, rel=1e-6)
    assert compute_lr(100, 100, 1e-3) == pytest.approx(5e-5, rel=1e-6)


def test_symmetry_augmentation_preserves_validity_and_clues() -> None:
    pairs = generate_synthetic_sudoku_pairs(10, seed=123)
    rng = random.Random(999)

    for clues, target in pairs:
        assert is_valid_sudoku_solution(target)
        assert count_violations(target) == 0
        for c_val, t_val in zip(clues, target):
            if c_val != 0:
                assert c_val == t_val

        for _ in range(20):
            aug_c, aug_t = augment_sudoku(clues, target, rng)
            assert is_valid_sudoku_solution(aug_t)
            assert count_violations(aug_t) == 0
            assert sum(1 for v in aug_c if v > 0) == sum(1 for v in clues if v > 0)
            for c_val, t_val in zip(aug_c, aug_t):
                if c_val != 0:
                    assert c_val == t_val


def test_count_violations_detects_duplicates() -> None:
    pairs = generate_synthetic_sudoku_pairs(1, seed=7)
    valid = list(pairs[0][1])
    assert count_violations(valid) == 0

    broken = list(valid)
    broken[1] = broken[0]
    assert count_violations(broken) > 0
    assert not is_valid_sudoku_solution(broken)


def test_sudoku_dataset_encoding() -> None:
    ds = build_sudoku_dataset(split="train", synthetic=True, augment=True, max_samples=8, seed=1)
    assert len(ds) == 8
    item = ds[0]
    x, y, mask = item["x"], item["y"], item["clue_mask"]
    assert x.shape == (81,) and y.shape == (81,) and mask.shape == (81,)
    assert x.dtype == torch.long and y.dtype == torch.long and mask.dtype == torch.bool
    assert torch.all((x >= 0) & (x <= 9))
    assert torch.all((y >= 1) & (y <= 9))
    assert torch.equal(mask, x > 0)
    assert torch.equal(x[mask], y[mask])


@pytest.mark.parametrize("manifold", ["euclidean", "hypersphere"])
def test_end_to_end_sudoku_train_and_eval_cpu(tmp_path: Path, manifold: str) -> None:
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
            manifold,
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
        ckpt = tmp_path / f"sudoku_block_{block_id}_{manifold}_s42.pt"
        assert ckpt.exists()

    for num_samples in (1, 2):
        json_out = tmp_path / f"eval_{manifold}_s{num_samples}.json"
        eval_cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_loop.py"),
            "--checkpoint_dir",
            str(tmp_path),
            "--num_blocks",
            "2",
            "--manifold",
            manifold,
            "--seed",
            "42",
            "--num_steps",
            "4",
            "--num_samples",
            str(num_samples),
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
        assert metrics["manifold"] == manifold
        assert metrics["num_samples"] == num_samples
        assert metrics["boards"] == 4
        assert 0.0 <= metrics["cell_acc"] <= 1.0
        assert 0.0 <= metrics["blank_acc"] <= 1.0
        assert 0.0 <= metrics["board_acc"] <= 1.0
        assert 0.0 <= metrics["violation_rate"] <= 1.0
        assert metrics["mean_violations"] >= 0.0
