"""Sudoku-Extreme dataset loader, symmetry-preserving augmentation, and validators."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

# Canonical valid 9x9 Sudoku solution grid with digits 1..9.
_BASE_GRID: list[list[int]] = [
    [((r * 3 + r // 3 + c) % 9) + 1 for c in range(9)] for r in range(9)
]


def default_sudoku_cache_dir() -> Path:
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists() and os.access(kaggle_working, os.W_OK):
        return kaggle_working / "data" / "sudoku_extreme"
    return Path("./data/sudoku_extreme")


def parse_sudoku_string(s: str, *, allow_blanks: bool = True) -> list[int]:
    """Parse an 81-char Sudoku string ('.' or '0' for blank) into a list of 81 ints."""
    cleaned = [ch for ch in s.strip() if ch in ".0123456789"]
    if len(cleaned) != 81:
        raise ValueError(f"Expected 81 Sudoku cells, got {len(cleaned)} from {s!r}")
    out: list[int] = []
    for ch in cleaned:
        if ch == "." or ch == "0":
            if not allow_blanks:
                raise ValueError(f"Blank cell found in complete solution: {s!r}")
            out.append(0)
        else:
            out.append(int(ch))
    return out


def count_violations(board: torch.Tensor | list[int] | list[list[int]]) -> int:
    """Count row, column, and 3x3 box duplicate violations in a 9x9 board.

    Zeros (if present) are ignored as unfilled cells; each duplicate occurrence
    beyond the first in a row, column, or 3x3 box contributes +1.
    """
    if isinstance(board, torch.Tensor):
        grid = board.detach().cpu().view(9, 9).tolist()
    elif len(board) == 81 and isinstance(board[0], int):
        grid = [board[r * 9 : (r + 1) * 9] for r in range(9)]
    else:
        grid = board  # type: ignore[assignment]

    violations = 0
    for r in range(9):
        seen: set[int] = set()
        for c in range(9):
            val = int(grid[r][c])
            if val == 0:
                continue
            if val in seen:
                violations += 1
            seen.add(val)

    for c in range(9):
        seen = set()
        for r in range(9):
            val = int(grid[r][c])
            if val == 0:
                continue
            if val in seen:
                violations += 1
            seen.add(val)

    for br in range(3):
        for bc in range(3):
            seen = set()
            for dr in range(3):
                for dc in range(3):
                    val = int(grid[br * 3 + dr][bc * 3 + dc])
                    if val == 0:
                        continue
                    if val in seen:
                        violations += 1
                    seen.add(val)
    return violations


def is_valid_sudoku_solution(board: torch.Tensor | list[int] | list[list[int]]) -> bool:
    """Return True iff ``board`` has digits 1..9 with zero row/col/box violations."""
    if isinstance(board, torch.Tensor):
        flat = board.detach().cpu().view(81).tolist()
    elif len(board) == 9 and isinstance(board[0], list):
        flat = [int(v) for row in board for v in row]
    else:
        flat = [int(v) for v in board]  # type: ignore[arg-type]
    if len(flat) != 81 or any(v < 1 or v > 9 for v in flat):
        return False
    return count_violations(flat) == 0


def augment_sudoku(
    clues: list[int],
    target: list[int],
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Apply symmetry-preserving Sudoku augmentation to ``(clues, target)``.

    Transformations (all strictly preserving validity & clue consistency):
    - Random permutation of digits 1..9 (0 stays 0)
    - Random permutation of the 3 horizontal bands
    - Random permutation of rows within each band
    - Random permutation of the 3 vertical stacks
    - Random permutation of columns within each stack
    - Random transpose (p = 0.5)
    """
    # 1. Digit relabeling (1..9).
    digit_perm = list(range(1, 10))
    rng.shuffle(digit_perm)
    lut = [0] + digit_perm

    c_grid = [[lut[clues[r * 9 + c]] for c in range(9)] for r in range(9)]
    t_grid = [[lut[target[r * 9 + c]] for c in range(9)] for r in range(9)]

    # 2. Band and within-band row permutations.
    bands = [0, 1, 2]
    rng.shuffle(bands)
    row_order: list[int] = []
    for b in bands:
        inner = [b * 3, b * 3 + 1, b * 3 + 2]
        rng.shuffle(inner)
        row_order.extend(inner)

    # 3. Stack and within-stack column permutations.
    stacks = [0, 1, 2]
    rng.shuffle(stacks)
    col_order: list[int] = []
    for s in stacks:
        inner = [s * 3, s * 3 + 1, s * 3 + 2]
        rng.shuffle(inner)
        col_order.extend(inner)

    c_perm = [[c_grid[r][c] for c in col_order] for r in row_order]
    t_perm = [[t_grid[r][c] for c in col_order] for r in row_order]

    # 4. Random transpose.
    if rng.random() < 0.5:
        c_perm = [[c_perm[c][r] for c in range(9)] for r in range(9)]
        t_perm = [[t_perm[c][r] for c in range(9)] for r in range(9)]

    c_flat = [v for row in c_perm for v in row]
    t_flat = [v for row in t_perm for v in row]
    return c_flat, t_flat


def generate_synthetic_sudoku_pairs(
    num_samples: int,
    *,
    seed: int = 42,
    min_clues: int = 28,
    max_clues: int = 40,
) -> list[tuple[list[int], list[int]]]:
    """Generate deterministic valid synthetic ``(clues, target)`` Sudoku pairs."""
    rng = random.Random(seed)
    base_flat = [v for row in _BASE_GRID for v in row]
    pairs: list[tuple[list[int], list[int]]] = []
    for _ in range(num_samples):
        _, sol = augment_sudoku(base_flat, base_flat, rng)
        n_clues = rng.randint(min_clues, max_clues)
        clue_indices = set(rng.sample(range(81), n_clues))
        clues = [sol[i] if i in clue_indices else 0 for i in range(81)]
        pairs.append((clues, sol))
    return pairs


def _extract_pair_from_row(row: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Extract ``(clues, target)`` from a Hugging Face dataset row dict."""
    q_keys = ("question", "puzzle", "input", "clues")
    a_keys = ("answer", "solution", "target", "label")
    q_val = next((row[k] for k in q_keys if k in row and row[k] is not None), None)
    a_val = next((row[k] for k in a_keys if k in row and row[k] is not None), None)
    if q_val is None or a_val is None:
        raise KeyError(
            f"Could not find puzzle/solution columns in row keys: {list(row.keys())}"
        )
    clues = parse_sudoku_string(str(q_val), allow_blanks=True)
    target = parse_sudoku_string(str(a_val), allow_blanks=False)
    return clues, target


def load_sudoku_extreme_pairs(
    split: str = "train",
    *,
    cache_dir: Path | None = None,
    max_samples: int | None = None,
    dataset_name: str = "sapientinc/sudoku-extreme-1k",
) -> list[tuple[list[int], list[int]]]:
    """Load ``sapientinc/sudoku-extreme-1k`` with local/Kaggle caching.

    Falls back from ``test_hard`` to ``test`` if the dataset exposes ``test``
    instead of ``test_hard``.
    """
    cache_root = cache_dir if cache_dir is not None else default_sudoku_cache_dir()
    cache_root.mkdir(parents=True, exist_ok=True)
    local_cache = cache_root / f"{split}.pt"

    if local_cache.exists():
        pairs = torch.load(local_cache, map_location="cpu", weights_only=True)
        return pairs[:max_samples] if max_samples is not None else pairs

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading sapientinc/sudoku-extreme-1k requires the `datasets` package. "
            "Use --synthetic for offline CPU unit tests."
        ) from exc

    try:
        ds = load_dataset(dataset_name, split=split, cache_dir=str(cache_root / "hf"))
    except ValueError:
        if split == "test_hard":
            ds = load_dataset(
                dataset_name, split="test", cache_dir=str(cache_root / "hf")
            )
        else:
            raise

    pairs = [_extract_pair_from_row(row) for row in ds]
    torch.save(pairs, local_cache)
    return pairs[:max_samples] if max_samples is not None else pairs


class SudokuDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch Dataset returning ``x`` (0..9), ``y`` (1..9), and ``clue_mask``."""

    def __init__(
        self,
        pairs: list[tuple[list[int], list[int]]],
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.pairs = pairs
        self.augment = augment
        self.seed = seed

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        clues, target = self.pairs[idx]
        if self.augment:
            rng = random.Random()
            clues, target = augment_sudoku(clues, target, rng)
        x = torch.tensor(clues, dtype=torch.long)
        y = torch.tensor(target, dtype=torch.long)
        clue_mask = x > 0
        return {"x": x, "y": y, "clue_mask": clue_mask}


def build_sudoku_dataset(
    split: str = "train",
    *,
    synthetic: bool = False,
    augment: bool | None = None,
    max_samples: int | None = None,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> SudokuDataset:
    """Convenience builder for train/eval Sudoku datasets."""
    if augment is None:
        augment = split == "train"
    if synthetic:
        n = max_samples if max_samples is not None else (64 if split == "train" else 16)
        split_seed = seed if split == "train" else seed + 10_000
        pairs = generate_synthetic_sudoku_pairs(n, seed=split_seed)
    else:
        pairs = load_sudoku_extreme_pairs(
            split=split,
            cache_dir=cache_dir,
            max_samples=max_samples,
        )
    return SudokuDataset(pairs, augment=augment, seed=seed)
