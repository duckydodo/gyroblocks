"""Single-GPU / CPU trainer for GyroBlocks diffusion blocks (Stage 1 & Sudoku M2.7)."""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Ensure repo root is importable when invoked as `python scripts/train_block.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import GyroDiffusionModel, SudokuGyroModel  # noqa: E402
from src.data_sudoku import build_sudoku_dataset  # noqa: E402
from src.quant_hurwitz import HurwitzLinear  # noqa: E402
from src.schedule import NoiseBandSchedule  # noqa: E402


def default_output_dir() -> Path:
    kaggle_dir = Path("/kaggle/working/checkpoints")
    if Path("/kaggle/working").exists() and os.access("/kaggle/working", os.W_OK):
        return kaggle_dir
    return Path("./outputs")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def select_amp_config(use_cuda: bool) -> tuple[torch.dtype, bool]:
    """Return ``(autocast_dtype, use_grad_scaler)`` preferring native BF16 over emulated BF16."""
    if not use_cuda:
        return torch.float32, False
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native_bf16 = torch.cuda.is_bf16_supported()
    if native_bf16:
        return torch.bfloat16, False
    return torch.float16, True


def compute_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup (5% of steps) followed by cosine decay to ``min_lr_ratio * base_lr``."""
    if total_steps <= 1:
        return base_lr
    warmup_steps = max(1, int(warmup_ratio * total_steps))
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = min_lr_ratio * base_lr
    return min_lr + (base_lr - min_lr) * cosine


def corrupt_input_digits(
    y: torch.Tensor,
    clue_mask: torch.Tensor,
    corrupt_prob: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace ``corrupt_prob`` of eligible blank cells with a random *wrong* digit in ``1..9``.

    Cells where ``clue_mask`` is True (clues or masked cells) and the clean target ``y``
    are never modified.
    """
    if corrupt_prob <= 0.0:
        return y
    eligible = ~clue_mask
    u = torch.rand(y.shape, generator=generator, device="cpu").to(y.device)
    corrupt_mask = eligible & (u < corrupt_prob)
    if not corrupt_mask.any():
        return y
    offset = torch.randint(1, 9, y.shape, generator=generator, device="cpu").to(y.device)
    wrong = ((y - 1 + offset) % 9) + 1
    return torch.where(corrupt_mask, wrong, y)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single GyroBlock.")
    parser.add_argument("--task", choices=["synthetic", "sudoku"], default="synthetic")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use offline synthetic Sudoku puzzles when --task sudoku.",
    )
    parser.add_argument("--block_id", type=int, default=0, help="Noise-band block ID.")
    parser.add_argument("--num_blocks", type=int, default=2, help="Total number of blocks B.")
    parser.add_argument(
        "--overlap",
        type=float,
        default=None,
        help="Band overlap gamma (defaults to 0.05 for sudoku, 0.10 for synthetic).",
    )
    parser.add_argument(
        "--manifold",
        choices=["euclidean", "hypersphere", "hamilton", "hurwitz"],
        default="hypersphere",
        help="Block manifold geometry.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run a tiny 2-step smoke test verifying loss, cleanup, and checkpointing.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Checkpoint directory (defaults to /kaggle/working/checkpoints or ./outputs).",
    )
    parser.add_argument("--steps", type=int, default=10, help="Training steps.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate.")
    parser.add_argument("--d_model", type=int, default=256, help="Model hidden dim.")
    parser.add_argument(
        "--layers_per_block", type=int, default=4, help="GyroBlocks per noise-band model."
    )
    parser.add_argument("--heads", type=int, default=8, help="Attention heads.")
    parser.add_argument("--eval_slice", type=int, default=200, help="Eval slice size.")
    parser.add_argument(
        "--t_min", type=float, default=0.05, help="Min mask rate for Sudoku schedule."
    )
    parser.add_argument(
        "--t_max", type=float, default=1.00, help="Max mask rate for Sudoku schedule."
    )
    parser.add_argument(
        "--corrupt_prob",
        type=float,
        default=0.10,
        help="Prob. of corrupting an unmasked blank cell in Block 0 to a wrong digit.",
    )
    parser.add_argument(
        "--self_cond_prob",
        type=float,
        default=0.50,
        help="Probability of 2-step detached self-conditioning per batch.",
    )
    parser.add_argument("--seq_len", type=int, default=16, help="Seq len (synthetic task).")
    parser.add_argument("--in_dim", type=int, default=32, help="Input dim (synthetic task).")
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    return parser.parse_args(argv)


def _peak_vram_mb(use_cuda: bool) -> float:
    if not use_cuda:
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def _infinite_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype, use_scaler = select_amp_config(use_cuda)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    overlap = args.overlap if args.overlap is not None else (0.05 if args.task == "sudoku" else 0.1)
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir()
    if args.task == "sudoku":
        schedule = NoiseBandSchedule(
            num_blocks=args.num_blocks,
            overlap=overlap,
            sigma_min=args.t_min,
            sigma_max=args.t_max,
            schedule_type="linear",
        )
    else:
        schedule = NoiseBandSchedule(
            num_blocks=args.num_blocks,
            overlap=overlap,
            sigma_min=args.sigma_min,
            sigma_max=args.sigma_max,
            schedule_type="log_uniform",
        )
    band = schedule.get_band(args.block_id)

    if args.smoke_test:
        steps = 2
        batch_size = min(args.batch_size, 2)
        d_model = min(args.d_model, 32)
        layers_per_block = 1
        heads = min(args.heads, 4)
        if d_model % heads != 0:
            heads = 2
        seq_len = min(args.seq_len, 8)
        in_dim = min(args.in_dim, 16)
    else:
        steps = args.steps
        batch_size = args.batch_size
        d_model = args.d_model
        layers_per_block = args.layers_per_block
        heads = args.heads
        seq_len = args.seq_len
        in_dim = args.in_dim

    model: torch.nn.Module
    if args.task == "sudoku":
        model = SudokuGyroModel(
            d_model=d_model,
            layers_per_block=layers_per_block,
            heads=heads,
            manifold=args.manifold,
        ).to(device)
        train_ds = build_sudoku_dataset(
            split="train",
            synthetic=args.synthetic,
            augment=True,
            max_samples=16 if args.smoke_test and args.synthetic else None,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, drop_last=False
        )
        batch_iter = _infinite_loader(train_loader)
    else:
        model = GyroDiffusionModel(
            in_dim=in_dim,
            dim=d_model,
            depth=layers_per_block,
            num_heads=heads,
            manifold=args.manifold,
        ).to(device)
        batch_iter = None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    losses: list[float] = []
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hurwitz_layers = [m for m in model.modules() if isinstance(m, HurwitzLinear)]
    quant_params = sum(m.weight.numel() for m in hurwitz_layers)
    quant_info = (
        f" quant_params={quant_params:,} ({hurwitz_layers[0].effective_bpw():.2f} bpw)"
        if hurwitz_layers
        else ""
    )

    print(
        f"Starting task={args.task} block={args.block_id}/{args.num_blocks} "
        f"manifold={args.manifold} params={num_params:,}{quant_info} device={device} "
        f"amp={amp_dtype} scaler={use_scaler} steps={steps} d_model={d_model} "
        f"layers={layers_per_block} heads={heads} overlap={overlap} "
        f"corrupt_prob={args.corrupt_prob} "
        f"band=[{band.sigma_low:.4f}, {band.sigma_high:.4f}]"
    )

    model.train()
    for step in range(steps):
        t0 = time.perf_counter()
        cur_lr = compute_lr(step, steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)

        if args.task == "sudoku":
            batch = next(batch_iter)
            x = batch["x"].to(device)  # (B, 81) in 0..9
            y = batch["y"].to(device)  # (B, 81) in 1..9
            clue_mask = batch["clue_mask"].to(device)  # (B, 81) bool
            bsz = x.size(0)
            mask_rate = schedule.sample_sigma(args.block_id, (bsz,), generator=gen).to(
                device
            )

            # Mask each blank cell independently with probability mask_rate (0 = [MASK]).
            u_mask = torch.rand(y.shape, generator=gen, device="cpu").to(device)
            is_masked = (~clue_mask) & (u_mask < mask_rate.view(bsz, 1))
            tokens = torch.where(is_masked, torch.zeros_like(y), y)

            # For Block 0, randomly corrupt unmasked blank cells to wrong digits 1..9.
            if args.block_id == 0 and args.corrupt_prob > 0.0:
                tokens = corrupt_input_digits(
                    tokens,
                    clue_mask | is_masked,
                    corrupt_prob=args.corrupt_prob,
                    generator=gen,
                )
            # Ensure clue cells are strictly untouched.
            tokens = torch.where(clue_mask, x, tokens)

            # 2-step detached self-conditioning with 50% probability.
            use_self_cond = (
                torch.rand(1, generator=gen).item() < args.self_cond_prob
            )
            h_prev = None
            prev_probs = None
            if use_self_cond:
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        logits_0, h_0 = model(
                            tokens, mask_rate, clue_mask, h_prev=None, prev_probs=None
                        )
                prev_probs = F.softmax(logits_0.detach().float(), dim=-1)
                clue_oh = F.one_hot((x.clamp_min(1) - 1).long(), num_classes=9).float()
                prev_probs = torch.where(clue_mask.unsqueeze(-1), clue_oh, prev_probs)
                h_prev = h_0.detach()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                logits, _ = model(
                    tokens,
                    mask_rate,
                    clue_mask,
                    h_prev=h_prev,
                    prev_probs=prev_probs,
                )

            non_clue = ~clue_mask
            if non_clue.any():
                loss = F.cross_entropy(
                    logits[non_clue].float(),
                    (y[non_clue] - 1).long(),
                )
            else:
                loss = logits.float().sum() * 0.0

            extra_log = f" | sc={int(use_self_cond)}"
        else:
            x0 = torch.randn(batch_size, seq_len, in_dim, generator=gen).to(device)
            noise = torch.randn(batch_size, seq_len, in_dim, generator=gen).to(device)
            sigma = schedule.sample_sigma(args.block_id, (batch_size,), generator=gen).to(
                device
            )
            noisy = x0 + sigma.view(batch_size, 1, 1) * noise

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                pred = model(noisy, sigma)
                loss = F.mse_loss(pred, noise)
            extra_log = ""

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected at step {step}: {loss.item()}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        vram_mb = _peak_vram_mb(use_cuda)
        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)
        print(
            f"[block {args.block_id}/{args.num_blocks} | {args.manifold}] "
            f"step {step + 1}/{steps} | lr={cur_lr:.2e} | loss={loss_val:.6f}{extra_log} | "
            f"time={dt_ms:.1f}ms | peak_vram={vram_mb:.1f}MB"
        )

    prefix = "sudoku_" if args.task == "sudoku" else ""
    ckpt_path = output_dir / f"{prefix}block_{args.block_id}_{args.manifold}_s{args.seed}.pt"
    atomic_save(
        {
            "task": args.task,
            "mode": "masked_discrete_relay" if args.task == "sudoku" else "synthetic",
            "schedule_type": schedule.schedule_type,
            "corrupt_prob": args.corrupt_prob if args.task == "sudoku" else 0.0,
            "block_id": args.block_id,
            "num_blocks": args.num_blocks,
            "overlap": overlap,
            "manifold": args.manifold,
            "seed": args.seed,
            "sigma_min": schedule.sigma_min,
            "sigma_max": schedule.sigma_max,
            "sigma_band": (band.sigma_low, band.sigma_high),
            "d_model": d_model,
            "layers_per_block": layers_per_block,
            "heads": heads,
            "losses": losses,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        ckpt_path,
    )
    print(f"Saved checkpoint atomically to {ckpt_path}")

    # Explicit memory & VRAM cleanup.
    del model, optimizer, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
