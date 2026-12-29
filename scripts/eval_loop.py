"""Iterative masked-diffusion evaluator with persistent spherical relay state (M2.7)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import SudokuGyroModel  # noqa: E402
from src.data_sudoku import build_sudoku_dataset, count_violations  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Sudoku GyroBlocks checkpoints (Milestone 2.7)."
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("./outputs"),
        help="Directory containing sudoku_block_{id}_{manifold}_s{seed}.pt checkpoints.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit checkpoint paths ordered Block 0..B-1.",
    )
    parser.add_argument("--num_blocks", type=int, default=2)
    parser.add_argument(
        "--manifold",
        choices=["euclidean", "hypersphere", "hamilton", "hurwitz"],
        default="hypersphere",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_steps", type=int, default=32, help="Unmasking steps K.")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of samples per puzzle for multi-sample confidence voting.",
    )
    parser.add_argument(
        "--gumbel_temp",
        type=float,
        default=0.5,
        help="Gumbel noise temperature used when num_samples > 1.",
    )
    parser.add_argument("--eval_slice", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic offline Sudoku eval slice.",
    )
    parser.add_argument(
        "--json_out",
        type=Path,
        default=None,
        help="Optional path to write evaluation metrics as JSON.",
    )
    return parser.parse_args(argv)


def _load_blocks(
    ckpt_paths: list[Path], device: torch.device
) -> tuple[list[SudokuGyroModel], str]:
    models: list[SudokuGyroModel] = []
    manifold = "hypersphere"
    for path in ckpt_paths:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location=device, weights_only=True)
        manifold = str(payload["manifold"])
        model = SudokuGyroModel(
            d_model=int(payload["d_model"]),
            layers_per_block=int(payload["layers_per_block"]),
            heads=int(payload["heads"]),
            manifold=manifold,  # type: ignore[arg-type]
        ).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        models.append(model)
    return models, manifold


@torch.no_grad()
def _unmask_once(
    models: list[SudokuGyroModel],
    x: torch.Tensor,
    clue_mask: torch.Tensor,
    num_steps: int,
    generator: torch.Generator,
    gumbel_temp: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Iteratively unmask blank cells with persistent relay state ``h`` and ``prev_probs``."""
    device = x.device
    bsz = x.size(0)
    k_steps = max(num_steps, 1)
    num_blocks = len(models)

    tokens = x.clone()  # clues are 1..9, blanks are 0 ([MASK])
    h_state: torch.Tensor | None = None
    prev_probs: torch.Tensor | None = None
    prev_block_id: int | None = None
    clue_oh = F.one_hot((x.clamp_min(1) - 1).long(), num_classes=9).float()
    total_blanks = (~clue_mask).sum(dim=-1)  # (B,)
    last_log_probs: torch.Tensor | None = None

    for step_idx in range(k_steps):
        masked_now = (tokens == 0) & (~clue_mask)
        frac_masked = masked_now.sum(dim=-1).float() / total_blanks.clamp_min(1).float()

        # Route to Block 1 while fraction masked > 0.50, else Block 0.
        if num_blocks >= 2:
            block_id = 1 if float(frac_masked.mean().item()) > 0.50 else 0
        else:
            block_id = 0
        block_model = models[block_id]

        # Reset relay state h on block handoff; keep tokens and prev_probs intact.
        if block_id != prev_block_id:
            h_state = None
            prev_block_id = block_id

        logits, h_out = block_model(
            tokens,
            frac_masked,
            clue_mask,
            h_prev=h_state,
            prev_probs=prev_probs,
        )
        h_state = h_out
        probs = F.softmax(logits.float(), dim=-1)
        prev_probs = torch.where(clue_mask.unsqueeze(-1), clue_oh, probs)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        last_log_probs = log_probs

        if gumbel_temp > 0.0:
            u = torch.rand(
                log_probs.shape, generator=generator, device="cpu", dtype=torch.float32
            ).to(device)
            gumbel = -torch.log(-torch.log(u.clamp(1e-7, 1.0 - 1e-7)))
            scores = log_probs + gumbel_temp * gumbel
        else:
            scores = log_probs

        conf, argmax_idx = scores.max(dim=-1)
        pred_digits = argmax_idx + 1  # 1..9

        is_final = step_idx == k_steps - 1
        frac_target = 0.0 if is_final else (1.0 - float(step_idx + 1) / float(k_steps))

        for i in range(bsz):
            m_idx = torch.nonzero(masked_now[i], as_tuple=False).squeeze(-1)
            if m_idx.numel() == 0:
                continue
            if is_final:
                tokens[i, m_idx] = pred_digits[i, m_idx]
            else:
                target_rem = int(round(float(total_blanks[i].item()) * frac_target))
                n_unmask = int(m_idx.numel()) - target_rem
                if n_unmask <= 0:
                    continue
                n_unmask = min(n_unmask, int(m_idx.numel()))
                top_local = torch.topk(conf[i, m_idx], k=n_unmask).indices
                chosen = m_idx[top_local]
                tokens[i, chosen] = pred_digits[i, chosen]

        # Strictly clamp clue cells after every step.
        tokens = torch.where(clue_mask, x, tokens)

    # Safety fallback if any cell remained 0 (e.g. edge cases).
    assert last_log_probs is not None
    fallback_digits = last_log_probs.argmax(dim=-1) + 1
    tokens = torch.where(tokens == 0, fallback_digits, tokens)
    tokens = torch.where(clue_mask, x, tokens)

    chosen_lp = last_log_probs.gather(
        dim=-1, index=(tokens - 1).clamp(0, 8).unsqueeze(-1)
    ).squeeze(-1)
    non_clue = (~clue_mask).float()
    confidence = (chosen_lp * non_clue).sum(dim=-1) / non_clue.sum(dim=-1).clamp_min(1.0)
    return tokens, confidence


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    if args.checkpoints:
        ckpt_paths = list(args.checkpoints)
    else:
        ckpt_paths = [
            args.checkpoint_dir / f"sudoku_block_{b}_{args.manifold}_s{args.seed}.pt"
            for b in range(args.num_blocks)
        ]

    models, manifold = _load_blocks(ckpt_paths, device)
    eval_ds = build_sudoku_dataset(
        split="test_hard",
        synthetic=args.synthetic,
        augment=False,
        max_samples=args.eval_slice,
        seed=args.seed,
    )
    loader = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False)
    gen = torch.Generator(device="cpu").manual_seed(args.seed + 1234)

    total_cells = 0
    correct_cells = 0
    total_blanks = 0
    correct_blanks = 0
    total_boards = 0
    exact_boards = 0
    violated_boards = 0
    total_violations = 0

    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        clue_mask = batch["clue_mask"].to(device)
        bsz = x.size(0)

        best_pred: torch.Tensor | None = None
        best_score: list[tuple[int, float]] = [(-1, -1e30)] * bsz

        for s_idx in range(max(1, args.num_samples)):
            temp = args.gumbel_temp if (args.num_samples > 1 and s_idx > 0) else 0.0
            pred_s, conf_s = _unmask_once(
                models, x, clue_mask, args.num_steps, gen, gumbel_temp=temp
            )
            if best_pred is None:
                best_pred = pred_s.clone()
                for i in range(bsz):
                    is_valid = 1 if count_violations(pred_s[i]) == 0 else 0
                    best_score[i] = (is_valid, float(conf_s[i].item()))
            else:
                for i in range(bsz):
                    is_valid = 1 if count_violations(pred_s[i]) == 0 else 0
                    cand = (is_valid, float(conf_s[i].item()))
                    if cand > best_score[i]:
                        best_score[i] = cand
                        best_pred[i] = pred_s[i]

        assert best_pred is not None
        matches = best_pred == y
        non_clue = ~clue_mask

        correct_cells += int(matches.sum().item())
        total_cells += int(matches.numel())
        correct_blanks += int((matches & non_clue).sum().item())
        total_blanks += int(non_clue.sum().item())
        exact_boards += int(matches.all(dim=-1).sum().item())
        total_boards += bsz

        for i in range(bsz):
            v = count_violations(best_pred[i])
            total_violations += v
            if v > 0:
                violated_boards += 1

    metrics = {
        "manifold": manifold,
        "num_blocks": len(models),
        "num_steps": args.num_steps,
        "num_samples": args.num_samples,
        "boards": total_boards,
        "cell_acc": correct_cells / max(total_cells, 1),
        "blank_acc": correct_blanks / max(total_blanks, 1),
        "board_acc": exact_boards / max(total_boards, 1),
        "violation_rate": violated_boards / max(total_boards, 1),
        "mean_violations": total_violations / max(total_boards, 1),
    }

    print(
        f"[eval | {manifold} | blocks={len(models)} | K={args.num_steps} | "
        f"S={args.num_samples} | N={total_boards}] "
        f"cell_acc={metrics['cell_acc']:.4f} | "
        f"blank_acc={metrics['blank_acc']:.4f} | "
        f"board_acc={metrics['board_acc']:.4f} | "
        f"violation_rate={metrics['violation_rate']:.4f} | "
        f"mean_violations={metrics['mean_violations']:.2f}"
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(metrics, indent=2) + "\n")

    del models
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
