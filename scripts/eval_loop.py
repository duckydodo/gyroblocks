"""Looped K-step Euler/geodesic evaluator for block-wise Sudoku diffusion models."""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from src.geometry import l2_norm, lerp_retract  # noqa: E402
from src.schedule import NoiseBandSchedule  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Sudoku GyroBlocks checkpoints.")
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
        choices=["euclidean", "hypersphere"],
        default="hypersphere",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_steps", type=int, default=32, help="Denoising steps K.")
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1,
        help="Number of samples per puzzle for confidence voting (e.g. 1, 8, 16).",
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


def _select_block_id(val: float, schedule: NoiseBandSchedule) -> int:
    """Select the block whose base interval owns ``val``."""
    if schedule.schedule_type == "linear":
        span = max(schedule.sigma_max - schedule.sigma_min, 1e-12)
        q = min(max((val - schedule.sigma_min) / span, 0.0), 1.0 - 1e-12)
        return min(schedule.num_blocks - 1, int(q * schedule.num_blocks))
    log_min = math.log(schedule.sigma_min)
    log_max = math.log(schedule.sigma_max)
    q = (math.log(max(val, schedule.sigma_min)) - log_min) / (log_max - log_min)
    q = min(max(q, 0.0), 1.0 - 1e-12)
    return min(schedule.num_blocks - 1, int(q * schedule.num_blocks))


def _load_blocks(
    ckpt_paths: list[Path], device: torch.device
) -> tuple[list[SudokuGyroModel], NoiseBandSchedule, str]:
    models: list[SudokuGyroModel] = []
    meta_ref: dict | None = None
    for path in ckpt_paths:
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location=device, weights_only=True)
        model = SudokuGyroModel(
            d_model=int(payload["d_model"]),
            layers_per_block=int(payload["layers_per_block"]),
            heads=int(payload["heads"]),
            manifold=str(payload["manifold"]),  # type: ignore[arg-type]
        ).to(device)
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        models.append(model)
        if meta_ref is None:
            meta_ref = payload

    assert meta_ref is not None
    schedule_type = str(meta_ref.get("schedule_type", "linear"))
    default_min = 0.20 if schedule_type == "linear" else 0.002
    default_max = 1.00 if schedule_type == "linear" else 80.0
    schedule = NoiseBandSchedule(
        num_blocks=len(models),
        overlap=float(meta_ref.get("overlap", 0.1)),
        sigma_min=float(meta_ref.get("sigma_min", default_min)),
        sigma_max=float(meta_ref.get("sigma_max", default_max)),
        schedule_type=schedule_type,
    )
    return models, schedule, str(meta_ref["manifold"])


@torch.no_grad()
def _denoise_once(
    models: list[SudokuGyroModel],
    schedule: NoiseBandSchedule,
    manifold: str,
    x: torch.Tensor,
    clue_mask: torch.Tensor,
    num_steps: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run K-step flow/geodesic denoising in 9D latent space from t=t_max to t=t_min."""
    device = x.device
    bsz = x.size(0)
    d_latent = models[0].d_latent
    k_steps = max(num_steps, 1)

    init_noise = torch.randn(
        (bsz, 81, d_latent), generator=generator, device="cpu", dtype=torch.float32
    ).to(device)
    init_noise = l2_norm(init_noise, dim=-1)

    z_t = init_noise
    last_logits: torch.Tensor | None = None

    if schedule.schedule_type == "linear":
        ts = torch.linspace(
            schedule.sigma_max,
            schedule.sigma_min,
            steps=k_steps + 1,
            device=device,
            dtype=torch.float32,
        )
        for step_idx in range(k_steps):
            t_k = float(ts[step_idx].item())
            t_next = float(ts[step_idx + 1].item())
            block_id = _select_block_id(t_k, schedule)
            block_model = models[block_id]
            t_tensor = torch.full((bsz,), t_k, device=device, dtype=torch.float32)

            e_clue = block_model.embed_digits(x)
            z_t = torch.where(clue_mask.unsqueeze(-1), e_clue, z_t)

            pred_e0, logits = block_model(z_t, t_tensor, clue_mask)
            last_logits = logits

            # z_{t_{k+1}} = interp(e0_hat, z_{t_k}, t_{k+1} / t_k)
            ratio = (t_next / t_k) if t_k > 0.0 else 0.0
            if manifold == "hypersphere":
                z_next = lerp_retract(pred_e0, z_t, ratio, dim=-1)
            else:
                z_next = (1.0 - ratio) * pred_e0 + ratio * z_t

            z_t = torch.where(clue_mask.unsqueeze(-1), e_clue, z_next)
    else:
        sigmas = torch.exp(
            torch.linspace(
                math.log(schedule.sigma_max),
                math.log(schedule.sigma_min),
                steps=k_steps,
                device=device,
                dtype=torch.float32,
            )
        )
        for step_idx in range(len(sigmas)):
            sigma_val = float(sigmas[step_idx].item())
            block_id = _select_block_id(sigma_val, schedule)
            block_model = models[block_id]
            sigma_t = torch.full((bsz,), sigma_val, device=device, dtype=torch.float32)

            e_clue = block_model.embed_digits(x)
            z_t = torch.where(clue_mask.unsqueeze(-1), e_clue, z_t)

            pred_emb, logits = block_model(z_t, sigma_t, clue_mask)
            last_logits = logits

            if step_idx == len(sigmas) - 1:
                step_frac = 1.0
            else:
                sigma_next = float(sigmas[step_idx + 1].item())
                step_frac = max(0.05, min(1.0, 1.0 - sigma_next / max(sigma_val, 1e-8)))

            if manifold == "hypersphere":
                z_next = lerp_retract(z_t, pred_emb, step_frac, dim=-1)
            else:
                z_next = (1.0 - step_frac) * z_t + step_frac * pred_emb

            z_t = torch.where(clue_mask.unsqueeze(-1), e_clue, z_next)

    assert last_logits is not None
    log_probs = F.log_softmax(last_logits.float(), dim=-1)
    max_lp, argmax_idx = log_probs.max(dim=-1)
    pred_digits = argmax_idx + 1  # 1..9
    pred_digits = torch.where(clue_mask, x, pred_digits)

    non_clue = (~clue_mask).float()
    denom = non_clue.sum(dim=-1).clamp_min(1.0)
    confidence = (max_lp * non_clue).sum(dim=-1) / denom
    return pred_digits, confidence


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

    models, schedule, manifold = _load_blocks(ckpt_paths, device)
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

        # Multi-sample confidence voting: pick highest mean log-prob on blanks,
        # preferring zero-violation solutions whenever found.
        best_pred: torch.Tensor | None = None
        best_score: list[tuple[int, float]] = [(-1, -1e30)] * bsz

        for _ in range(max(1, args.num_samples)):
            pred_s, conf_s = _denoise_once(
                models, schedule, manifold, x, clue_mask, args.num_steps, gen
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
