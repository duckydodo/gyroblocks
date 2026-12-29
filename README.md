# GyroBlocks

Zero-communication, block-wise discrete masked diffusion on Sudoku-Extreme (`sapientinc/sudoku-extreme-1k`), comparing **Euclidean**, **Hypersphere** ($S^{d-1}$), **Pure-Sphere Hamilton** ($(S^3)^C$ quaternion gating), and **Hurwitz $2T$ 2.29-bit QAT** architectures under strict iso-parameter parity (**5,975,561** trainable parameters per block).

## Overview & Architecture

- **Zero-communication $B=2$ parallel training** on Kaggle 2× Tesla T4 (`cuda:0` + `cuda:1`):
  - **Block 1 (coarse planner):** mask rate $t \in [0.4775, 1.0000]$
  - **Block 0 (low-noise refiner):** mask rate $t \in [0.0500, 0.5725]$ with `corrupt_prob=0.10` (randomly replaces 10% of *unmasked* blank cells with a wrong digit `1..9` to force constraint-based conflict correction)
- **Discrete masked diffusion + persistent relay state (`h`)**:
  - 81-cell board with `digit_emb(10, 256)` (`0 = [MASK]`, `1..9 = digits`), learned 2D structural embeddings (`pos_emb + row_emb + col_emb + box_emb + clue_type_emb`), `soft_proj(9 -> 256)` for previous-step probabilities, and `relay_proj(256 -> 256)` for the persistent trunk state `h`.
  - **2-step detached self-conditioning** (`self_cond_prob=0.50`): a `torch.no_grad()` pass feeds detached `h_0` and `softmax(logits_0)` (one-hot on clue cells) into the trainable pass, optimizing pure FP32 cross-entropy on non-clue cells with native T4 `float16` autocast + `GradScaler` and FP32 geometry ops.
  - **Block handoff reset** (`a35fc06`): during inference, `h` is reset to `None` whenever routing switches between Block 1 and Block 0 while keeping `tokens` and `prev_probs` intact.
- **Confidence-ordered unmasking**: `K=32` iterative steps routing to Block 1 while `frac_masked > 0.50`, else Block 0, clamping clues at every step. Multi-sample voting (`S=8`) adds Gumbel diversity (`gumbel_temp=0.5`) and selects zero-violation boards first, then highest mean log-probability on blanks.

## Evolution (What Failed & Why)

Early Milestone 2.6 runs used a **9D $S^8$ continuous latent diffusion** formulation (one-hot unit vectors interpolated toward Gaussian noise on $S^8$ with MSE/cosine + auxiliary CE loss). That formulation topped out at **3.0% exact `81/81` solves (`S=8`)** because continuous noise interpolation in low-dimensional simplex space leaked soft identity shortcuts at low $t$ and gave the planner weak discrete constraint signals. Switching to **discrete masked diffusion + 2-step detached self-conditioning + persistent 256D relay state `h`** (Milestone 2.7) jumped exact `81/81` solves to **25.5% (`S=8`) — an 8.5× improvement**.

## 4-Row Iso-Parameter Ablation (Sudoku-Extreme `test_hard`, $N=200$)

All runs: `seed=42`, `steps=12,000`, `batch_size=128`, `lr=5e-4` (5% warmup + cosine decay to `0.05 * lr`), `d_model=256`, `layers_per_block=4`, `heads=8`, `K=32`, `overlap=0.05`, `corrupt_prob=0.10`, native T4 FP16 autocast (`5,975,561` params/block, logged directly on `hamilton` and `hurwitz`; `euclidean`/`hypersphere` match structurally). `B0 Loss` / `B1 Loss` are single-batch training losses at step 12,000 (not smoothed validation losses). Measured directly from `gyroblocks.log`, `gyroblocks(1).log`, and `gyroblocks(2).log`.

| Manifold | $S$ | Cell Acc | Blank Acc | Exact `81/81` | Viol Rate | Mean Viol | B0 Loss | B1 Loss | Avg Step Time (B0 / B1) | Peak VRAM | Wall-Clock (Train+Eval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Euclidean** | 1 | 0.6599 | 0.5065 | **19.0%** (0.1900) | 0.8100 | 2.81 | 0.0040 | 0.2358 | 69.6 / 67.7 ms | 952.9 MB | 15.0 min (`899.9s`) |
| **Euclidean** | 8 | **0.6777** | **0.5323** | **25.5%** (0.2550) | **0.7450** | 2.08 | 0.0040 | 0.2358 | 69.6 / 67.7 ms | 952.9 MB | 15.0 min (`899.9s`) |
| **Hypersphere** ($S^{d-1}$) | 1 | **0.6624** | **0.5102** | 14.0% (0.1400) | 0.8600 | 2.40 | 0.0144 | 0.2475 | 145.7 / 142.7 ms | 1407.2 MB | 30.4 min (`1821.4s`) |
| **Hypersphere** ($S^{d-1}$) | 8 | 0.6643 | 0.5130 | 19.5% (0.1950) | 0.8050 | **1.71** | 0.0144 | 0.2475 | 145.7 / 142.7 ms | 1407.2 MB | 30.4 min (`1821.4s`) |
| **Hamilton** ($(S^3)^C$) | 1 | 0.6540 | 0.4980 | 10.0% (0.1000) | 0.9000 | 2.73 | 0.0156 | 0.2932 | 341.1 / 339.7 ms | 2061.9 MB | 69.7 min (`4184.0s`) |
| **Hamilton** ($(S^3)^C$) | 8 | 0.6490 | 0.4907 | 13.5% (0.1350) | 0.8650 | 2.22 | 0.0156 | 0.2932 | 341.1 / 339.7 ms | 2061.9 MB | 69.7 min (`4184.0s`) |
| **Hurwitz $2T$** (2.29 bpw) | 1 | 0.6436 | 0.4830 | 10.5% (0.1050) | 0.8950 | 2.59 | 0.0043 | 0.2961 | 152.6 / 154.3 ms | 1407.2 MB | 33.0 min (`1977.7s`) |
| **Hurwitz $2T$** (2.29 bpw) | 8 | 0.6430 | 0.4820 | 15.0% (0.1500) | 0.8500 | 1.91 | 0.0043 | 0.2961 | 152.6 / 154.3 ms | 1407.2 MB | 33.0 min (`1977.7s`) |

## Key Findings

1. **Hypersphere cuts constraint violations below Euclidean:** At `S=8`, `hypersphere` reduces `mean_violations` from **2.08 → 1.71** (and at `S=1` from **2.81 → 2.40**), indicating tighter constraint consistency even when exact board solves trail Euclidean (`19.5%` vs. `25.5%`).
2. **Pure-sphere $(S^3)^C$ Hamilton gating works without pointwise FFN activations:** Replacing `SwiGLU` with zero-GELU/SiLU quaternion Hamilton-product gating (`HamiltonGatedFFN`) reaches **13.5%** exact `81/81` solves (`S=8`) under strict iso-parameter parity.
3. **Hurwitz $2T$ 2.29 bpw retains most of FP16 Hypersphere:** Quantizing `4,194,304 / 5,975,561` linear weights (**70.2%**, 20 `HurwitzLinear` layers at 2 shells ≈ `2.29 bpw`) retains **76.9%** of FP16 Hypersphere exact solves (**15.0%** vs. **19.5%**) and essentially matches Euclidean's B0 refiner loss (**0.0043** vs. **0.0040**), taking its capacity hit on the high-noise B1 planner (**0.2961** vs. **0.2475**).
4. **Compute & theoretical footprint:** Unfused Hurwitz QAT adds **+6.4%** mean step-time overhead (`153.4 ms` vs. `144.2 ms`; **+8.6%** wall-clock vs. Hypersphere, with `B1` at `+8.1%`) at identical **1407.2 MB** peak VRAM. Theoretically, packing the 2-shell $2T$ weights shrinks model storage from **11.95 MB → ~4.79 MB** FP16-equivalent (**~7×** reduction on quantized linear layers: `8.39 MB → 1.20 MB` plus row scales).

## Limitations & Next Steps

- **Single seed (`42`)** and small eval slice (**`N=200`** `test_hard`).
- **Short compute budget (`12k` steps)** — roughly 1/5th of typical TRM-scale Sudoku budgets.
- **Unfused FP32 manifold/quaternion ops:** PyTorch eager `l2_norm`, `proj_tangent`, `lerp_retract`, and `hamilton_product` explain the 2×–5× slowdown vs. Euclidean; Triton kernel fusion would close most of the speed gap.
- **QAT-only (no packed $2T$ inference kernel yet):** `HurwitzLinear` simulates 2.29-bit weights via STE over FP16/FP32 master weights during training; realizing the ~4.79 MB / ~7× layer savings requires a packed $2T$ dequant/GEMV kernel.

## Reproducibility

### Local CPU Verification
Run in a standard Python + PyTorch environment (`pip install --index-url https://download.pytorch.org/whl/cpu torch pytest`):
```bash
pytest -q
```

### Kaggle 2× T4 Parallel Run (GitHub-First)
Open [`notebooks/kaggle_2xt4.ipynb`](notebooks/kaggle_2xt4.ipynb) on Kaggle (2× T4 accelerator) and click **Save & Run All**. Cell 1 clones/pulls `https://github.com/duckydodo/gyroblocks.git` automatically; Cell 2 runs a 20-step sanity check; Cell 3 launches Block 0 (`cuda:0`) and Block 1 (`cuda:1`) in parallel and runs `S=1` & `S=8` evaluations. The notebook currently defaults to `MANIFOLDS = ["hurwitz"]` — edit `MANIFOLDS` in Cell 3 to re-run `euclidean`, `hypersphere`, or `hamilton`.

### Direct CLI Invocations
```bash
# Train Block 0 and Block 1 (substitute --manifold {euclidean,hypersphere,hamilton,hurwitz})
CUDA_VISIBLE_DEVICES=0 python scripts/train_block.py \
  --task sudoku --block_id 0 --num_blocks 2 --manifold hurwitz \
  --steps 12000 --batch_size 128 --lr 5e-4 \
  --d_model 256 --layers_per_block 4 --heads 8 \
  --t_min 0.05 --t_max 1.00 --overlap 0.05 --corrupt_prob 0.10 --seed 42 \
  --output_dir ./outputs

CUDA_VISIBLE_DEVICES=1 python scripts/train_block.py \
  --task sudoku --block_id 1 --num_blocks 2 --manifold hurwitz \
  --steps 12000 --batch_size 128 --lr 5e-4 \
  --d_model 256 --layers_per_block 4 --heads 8 \
  --t_min 0.05 --t_max 1.00 --overlap 0.05 --corrupt_prob 0.10 --seed 42 \
  --output_dir ./outputs

# Evaluate with K=32 steps and S=1 / S=8 confidence voting
python scripts/eval_loop.py \
  --checkpoint_dir ./outputs --num_blocks 2 --manifold hurwitz \
  --seed 42 --num_steps 32 --num_samples 8 --eval_slice 200
```
