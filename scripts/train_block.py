"""Single-GPU / CPU trainer for Stage 1 GyroBlocks diffusion blocks."""

from __future__ import annotations

import argparse
import gc
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Ensure repo root is importable when invoked as `python scripts/train_block.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.blocks import GyroDiffusionModel  # noqa: E402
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single Stage 1 GyroBlock.")
    parser.add_argument("--block_id", type=int, default=0, help="Noise-band block ID.")
    parser.add_argument("--num_blocks", type=int, default=2, help="Total number of blocks B.")
    parser.add_argument("--overlap", type=float, default=0.1, help="Band overlap gamma.")
    parser.add_argument(
        "--manifold",
        choices=["euclidean", "hypersphere"],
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
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size.")
    parser.add_argument("--seq_len", type=int, default=16, help="Sequence length.")
    parser.add_argument("--in_dim", type=int, default=32, help="Input/output feature dim.")
    parser.add_argument("--dim", type=int, default=64, help="Model hidden dim.")
    parser.add_argument("--depth", type=int, default=2, help="Number of GyroBlocks.")
    parser.add_argument("--num_heads", type=int, default=4, help="Attention heads.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)

    if args.smoke_test:
        steps = 2
        batch_size = min(args.batch_size, 2)
        seq_len = min(args.seq_len, 8)
        in_dim = min(args.in_dim, 16)
        dim = min(args.dim, 32)
        depth = 1
        num_heads = min(args.num_heads, 4)
        if dim % num_heads != 0:
            num_heads = 2
    else:
        steps = args.steps
        batch_size = args.batch_size
        seq_len = args.seq_len
        in_dim = args.in_dim
        dim = args.dim
        depth = args.depth
        num_heads = args.num_heads

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir()

    schedule = NoiseBandSchedule(
        num_blocks=args.num_blocks,
        overlap=args.overlap,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
    )
    band = schedule.get_band(args.block_id)

    model = GyroDiffusionModel(
        in_dim=in_dim,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        manifold=args.manifold,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    losses: list[float] = []

    model.train()
    for step in range(steps):
        x0 = torch.randn(batch_size, seq_len, in_dim, generator=gen).to(device)
        noise = torch.randn(batch_size, seq_len, in_dim, generator=gen).to(device)
        sigma = schedule.sample_sigma(args.block_id, (batch_size,), generator=gen).to(
            device
        )
        noisy = x0 + sigma.view(batch_size, 1, 1) * noise

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
            pred = model(noisy, sigma)
            # Scale MSE target by sigma so loss magnitude stays well-conditioned.
            loss = F.mse_loss(pred, noise)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected at step {step}: {loss.item()}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)
        print(
            f"[block {args.block_id}/{args.num_blocks} | {args.manifold}] "
            f"step {step + 1}/{steps} | loss={loss_val:.6f} | "
            f"sigma_band=[{band.sigma_low:.4f}, {band.sigma_high:.4f}]"
        )

    ckpt_path = output_dir / f"block_{args.block_id}_{args.manifold}_s{args.seed}.pt"
    atomic_save(
        {
            "block_id": args.block_id,
            "num_blocks": args.num_blocks,
            "overlap": args.overlap,
            "manifold": args.manifold,
            "seed": args.seed,
            "sigma_band": (band.sigma_low, band.sigma_high),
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
