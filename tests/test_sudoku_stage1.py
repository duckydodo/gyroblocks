"""Milestone 2 CPU unit tests for Sudoku data, augmentation, training, and looped eval."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_sudoku import (  # noqa: E402
    augment_sudoku,
    build_sudoku_dataset,
    count_violations,
    generate_synthetic_sudoku_pairs,
    is_valid_sudoku_solution,
)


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
            # Clue count and clue-to-target consistency are strictly preserved.
            assert sum(1 for v in aug_c if v > 0) == sum(1 for v in clues if v > 0)
            for c_val, t_val in zip(aug_c, aug_t):
                if c_val != 0:
                    assert c_val == t_val


def test_count_violations_detects_duplicates() -> None:
    pairs = generate_synthetic_sudoku_pairs(1, seed=7)
    valid = list(pairs[0][1])
    assert count_violations(valid) == 0

    broken = list(valid)
    broken[1] = broken[0]  # creates duplicate in row 0, box 0, and column 1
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

    json_out = tmp_path / f"eval_{manifold}.json"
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
    assert metrics["manifold"] == manifold
    assert metrics["boards"] == 4
    assert 0.0 <= metrics["cell_acc"] <= 1.0
    assert 0.0 <= metrics["blank_acc"] <= 1.0
    assert 0.0 <= metrics["board_acc"] <= 1.0
    assert 0.0 <= metrics["violation_rate"] <= 1.0
    assert metrics["mean_violations"] >= 0.0
