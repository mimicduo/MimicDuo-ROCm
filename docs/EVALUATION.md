# Evaluation Guide

`MimicDuo-ROCm` evaluates deployed EMA policy checkpoints deterministically across all **129,514** BONES-SEED motions using the native MotrixGrad-HIP evaluator under the common evaluation reward (without training-specific capsule or boundary shaping terms, zero observation noise, zero domain randomization, and ground friction `1.0`). Every motion starts from raw frame 0 with no initial-pose correction.

---

## 1. Included Evaluation Workflows

| Workflow | Script | Scope | Default Parallelism | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **MotrixGrad-HIP 129k** | `scripts/eval_bones_motrixgrad.py` (via `configs/eval.sh`) | All 129,514 BONES-SEED motions | `16,384` *(lower on 24 GB GPUs if needed)* | Native ROCm/HIP full-library deterministic tracking evaluation with longest-first clip recycling and passive GPU capsule self-contact probing. |
| **Cross-Simulator Agreement Audit** | `scripts/eval_sim2sim_gap.py` | Paired per-clip JSONs (up to 129,514 motions) | Offline CPU | Clip-by-clip agreement check comparing a MotrixGrad-HIP per-clip JSON against an external MuJoCo-Warp per-clip JSON. |

---

## 2. Metrics and Failure Criteria

- **Normalized return**: Per-step tracking reward summed over surviving steps and divided by `r_max * (L_i - 1)` (`r_max = 0.1`), averaged across all 129,514 motions. Early falls reduce the numerator while keeping the denominator fixed.
- **Local and global MPJPE**: Mean Euclidean distance across the 14 tracked body origins. Local MPJPE aligns horizontal root position and yaw to measure pose accuracy; global MPJPE applies no alignment and captures accumulated root translation and yaw drift.
- **Self-contact rate**: Fraction of executed steps with at least one pair of bodies in self-contact, measured via the passive GPU capsule self-contact probe without injecting contact forces.
- **Standard vs. strict failure criteria**:
  - **Standard criterion**: A clip fails if pelvis height deviation exceeds `0.25 m` or vertical gravity-direction deviation exceeds `0.8` at any step.
  - **Strict criterion (strict SR)**: Additionally requires that full 3D root-orientation error exceed `57°` for at most `10` steps in total, catching orientation deviations in full-rotation motions that survive height and upright checks.

---

## 3. Running Native MotrixGrad-HIP Evaluation

### Launcher (`configs/eval.sh`)

`configs/eval.sh` accepts either the compact `.pt` archive (`BONES_PT`) or the zero-copy memory-mapped cache (`MMAP_DIR`), and defaults `HIP_VISIBLE_DEVICES=0`, `ROCR_VISIBLE_DEVICES=0`, and `ROCBLAS_TENSILE_LAZY_LOAD=1`:

```bash
# Using the zero-copy memory-mapped cache
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
MMAP_DIR=/dev/shm/mimicduo_bones_cache \
CKPT=runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh

# Or directly from the compact .pt archive
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
BONES_PT=/path/to/bones_seed_129514_compact.pt \
CKPT=runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh
```

Passing `SAVE_PER_CLIP=1` writes per-clip outcomes into `bones_seed_motrixgrad.json`, which is required for clip-by-clip cross-simulator pairing.

### Direct Script Invocation

```bash
# With --bones-mmap-dir
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
uv run scripts/eval_bones_motrixgrad.py \
  --method mimicduo \
  --ckpt runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
  --dataset bones_seed \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache \
  --policy-mode ema \
  --num-envs 16384 \
  --save-per-clip \
  --out eval_out/s0_4k/bones_seed_motrixgrad.json

# Or with --motion-pt
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
uv run scripts/eval_bones_motrixgrad.py \
  --method mimicduo \
  --ckpt runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
  --dataset bones_seed \
  --motion-pt /path/to/bones_seed_129514_compact.pt \
  --policy-mode ema \
  --num-envs 16384 \
  --save-per-clip \
  --out eval_out/s0_4k/bones_seed_motrixgrad.json
```

---

## 4. Cross-Simulator Agreement Audit

Checkpoints saved by `MimicDuo-ROCm` use the exact same format as the CUDA [MimicDuo](https://github.com/mimicduo/MimicDuo) repository and can be evaluated externally in MuJoCo-Warp on an NVIDIA GPU. To compute clip-by-clip agreement between a MotrixGrad-HIP per-clip JSON and an external MuJoCo-Warp per-clip JSON (for example `scON` or `scOFF`), run:

```bash
uv run scripts/eval_sim2sim_gap.py \
  --motrixgrad-json eval_out/s0_4k/bones_seed_motrixgrad.json \
  --mjwarp-json eval_out/s0_4k/bones_seed_mjwarp_scON.json \
  --out eval_out/s0_4k/sim2sim_gap.json
```

For full reference benchmark tables and curves, see the [project page](https://mimicduo.github.io).
