# MimicDuo-ROCm

**Native AMD ROCm/HIP Implementation of MimicDuo: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes**

English | [中文](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![ROCm 6.4+](https://img.shields.io/badge/ROCm-6.4%2B-D97706.svg)](docs/INSTALL_AND_DATA.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[Paper (arXiv)](https://arxiv.org/abs/2612.45358) · [Project Page & Interactive Results](https://mimicduo.github.io) · [Install & Data](docs/INSTALL_AND_DATA.md) · [Training](docs/TRAINING.md) · [Evaluation](docs/EVALUATION.md) · [Architecture](docs/ARCHITECTURE.md)

**Platforms:** [NVIDIA CUDA (`MimicDuo`)](https://github.com/mimicduo/MimicDuo) · **AMD ROCm (this repo)** · [Apple Silicon Metal (`MimicDuo-Metal`)](https://github.com/mimicduo/MimicDuo-Metal)

![MimicDuo minute-level convergence, overall profile, and training compute](docs/assets/fig1_teaser_en.png)

---

## Overview

**MimicDuo-ROCm** is the native AMD ROCm/HIP port of [MimicDuo](https://github.com/mimicduo/MimicDuo), executing both the **MotrixGrad** fixed-topology differentiable rigid-body solver and the full two-horizon policy learning pipeline directly on AMD Radeon GPUs (verified on a single AMD Radeon PRO W7900, RDNA3 `gfx1100`).

Training a single whole-body humanoid tracking policy on 129,514 motions faces a mismatch between short-horizon pose correction and long-horizon yaw or gait-phase drift. MimicDuo resolves this mismatch without a world model by letting reached states—rather than gradients—cross the long horizon, combining full-library forward screening with short-window maximum-entropy analytic physics gradients.

![Two-horizon training loop on MotrixGrad](docs/assets/fig2_loop_en.png)

- **Native Wave32 HIP MotrixGrad solver.** Compiles discrete impulse-balance Newton–Cholesky forward rollouts, implicit adjoint backpropagation, task observations/rewards, and capsule self-collision clearance natively with `hipcc` in Wave32 mode (`-mno-wavefrontsize64`), achieving zero register spills (`0 B` scratch across all 41 engine kernels) via RDNA3 zero-LDS hardware shuffle primitives, and reaching **6.91M env steps/s** forward / **4.83M env steps/s** full VJP (`W=16,384`, `4 × 5 ms`, `0.293 GiB` GPU VRAM).
- **ROCm-native neural and graph stack.** Pairs symmetry-decomposed policy and 32-bin histogram-loss Gaussian (HL-Gauss) value networks with custom Wave32 HIP kernels (HL-Gauss loss/gradients, sparse goal packing, symmetric LayerNorm backward, fused NorMuon updates), offline-tuned hipBLAS GEMM selection, Triton blocked Cholesky whitening, and 3-stream HIP-graph execution aligned with ROCm's hardware queue budget.
- **Exact full-library quality parity on AMD Radeon PRO W7900.** Trained across all **129,514** BONES-SEED motions for 4,000 updates (matching the 85 s RTX 5090 paper checkpoint in updates and training recipe), three independent seeds on a single Radeon PRO W7900 (241 W board power limit, 18.4 GB peak VRAM) reproduce the paper's full-library tracking metrics in both native MotrixGrad-HIP and independent MuJoCo-Warp evaluation.

Full benchmark tables, interactive convergence curves, ablation analyses, and real-robot Unitree G1 footage are available on the [project page](https://mimicduo.github.io).

---

## Verified AMD Radeon PRO W7900 Results

### Standalone MotrixGrad-HIP Engine Microbenchmark (Aligned with Paper Table 1)

Measured with [scripts/bench_engine.py](scripts/bench_engine.py) under the exact paper Table 1 / Fig. 3 protocol: **`bones_seed_dyn`** active dynamic states (stratified across high linear speed, angular speed, crouches/jumps, and joint velocities, `seed=0`), `50 Hz` control (`4 × 5 ms` and `2 × 10 ms` substeps; `max_iterations=12`, `floor_friction=1.0`, `use_implicit_stiffness=True`, `warm_start=True`), **3 isolated processes × (10 warm-up + 40 timed HIP-graph steps)**, reporting median of medians (neural networks excluded; one 20 ms control period counts as one env step; backward is not counted again):

#### 16,384 Parallel Environments (`4 × 5 ms` & `2 × 10 ms`, Side-by-Side with Paper Table 1)

| Engine | Hardware | Fwd Rate ↑ (`M/s`) | VJP Rate ↑ (`M/s`) | Fwd ms ↓ | Bwd ms ↓ | Total VJP ms ↓ | Fwd Mem ↓ (`GiB`) | VJP Mem ↓ (`GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MotrixGrad-HIP** (`4 × 5 ms`) | **AMD W7900** | **`6.91`** | **`4.83`** | **`2.371`** | **`1.330`** | **`3.391`** | **`0.236`** (`0.017` alloc) | **`0.293`** (`0.063` alloc) |
| **MotrixGrad-HIP** (`2 × 10 ms`) | **AMD W7900** | **`13.29`** | **`8.91`** | **`1.232`** | **`0.705`** | **`1.839`** | **`0.236`** (`0.017` alloc) | **`0.275`** (`0.045` alloc) |
| *MotrixGrad* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *6.67* | *4.42* | *2.458* | *1.227* | *3.706* | *0.656* | *0.742* |
| *MotrixGrad* (`2 × 10 ms`, Paper §5.2) | *RTX 5090* | *12.98* | *8.67* | *1.262* | *0.623* | *1.889* | *0.656* | *0.711* |
| *NablaEngine* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *4.14* | *2.86* | *3.954* | *1.833* | *5.737* | *1.615* | *2.615* |
| *MuJoCo-Warp 4.0.1* (`4 × 5 ms`, Paper Table 1) | *RTX 5090* | *1.28* | *—* | *12.813* | *—* | *—* | *2.203* | *—* |

*Memory accounting note:* For AMD W7900, `Fwd Mem` / `VJP Mem` report full isolated-process GPU VRAM usage (including ROCm/HIP and PyTorch runtime context), directly comparable to the paper's process peak VRAM; `alloc` in parentheses reports pure PyTorch tensor + `576 B`/substep tape peak allocation (`0.035 GiB` tape at `W=16,384`, `4 × 5 ms`).

#### Batch-Size Scaling on AMD Radeon PRO W7900 (`4 × 5 ms`, `bones_seed_dyn`, `0` Non-Convergences / Failures)

| Parallel Envs (`W`) | Fwd ms ↓ | Bwd ms ↓ | Total VJP ms ↓ | Fwd Rate ↑ (`M/s`) | VJP Rate ↑ (`M/s`) | Fwd VRAM ↓ (`GiB`) | VJP VRAM ↓ (`GiB`) | Mean Newton Iters |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `0.395` | `0.139` | `0.504` | `1.30` | `1.02` | `0.217` (`0.001` alloc) | `0.238` (`0.002` alloc) | `2.62` |
| `1,024` | `0.392` | `0.151` | `0.548` | `2.61` | `1.87` | `0.217` (`0.001` alloc) | `0.238` (`0.004` alloc) | `2.67` |
| `2,048` *(train batch)* | `0.458` | `0.263` | `0.724` | `4.47` | `2.83` | `0.219` (`0.002` alloc) | `0.240` (`0.008` alloc) | `2.67` |
| `4,096` | `0.853` | `0.403` | `1.231` | `4.80` | `3.33` | `0.221` (`0.004` alloc) | `0.244` (`0.016` alloc) | `2.65` |
| `8,192` | `1.276` | `0.719` | `1.880` | `6.42` | `4.36` | `0.236` (`0.008` alloc) | `0.258` (`0.031` alloc) | `2.66` |
| **`16,384`** | **`2.371`** | **`1.330`** | **`3.391`** | **`6.91`** | **`4.83`** | **`0.236`** (`0.017` alloc) | **`0.293`** (`0.063` alloc) | `2.65` |

On `4 × 5 ms`, **MotrixGrad-HIP** on AMD Radeon PRO W7900 reaches **5.40×** the forward throughput of RTX 5090 MuJoCo-Warp (`6.91` vs. `1.28 M env steps/s`) and exceeds the paper's RTX 5090 MotrixGrad baseline on both forward (`6.91` vs. `6.67 M/s`) and full VJP (`4.83` vs. `4.42 M/s`), with **`0.56×` backward/forward ratio** (`1.330 ms` vs. `2.371 ms`) and **`0` non-convergences, `0` failures, and `0` contact overflows** across all batch sizes.

### Training Throughput and Hardware Profile (`gfx1100`, 241 W PPT0)

Measured on a single AMD Radeon PRO W7900 (48 GB GDDR6, ROCm 6.4.4, PyTorch 2.9.1+rocm6.4, 2,048 parallel environments, 129,514 BONES-SEED clips):

| Stage / Component | Steady Latency | Notes |
| :--- | :---: | :--- |
| **Pure MotrixGrad-HIP (`W=16,384`, `4 × 5 ms`, `bones_seed_dyn`)** | `2.37 ms` fwd / `3.39 ms` VJP | `6.91M` fwd / `4.83M` VJP env steps/s (`0.293 GiB` VJP VRAM) |
| **Phase 1 (`H=12`, 2 value updates)** | `56.0 ms/it` bench / `59.5 ms/it` live | 3-stream HIP graph, 240 W / 241 W power cap |
| **Phase 2 (`H=24`, 3 value updates + EMA stream)** | `97.5 ms/it` bench / `94.8 ms/it` live | Shared-pool HIP graph, 18.4 GB peak VRAM |
| **Full-library screening (129,514 clips, `W=16,384`)** | `4.15 s` | Deterministic MotrixGrad-HIP forward sweep |
| **4,000-update end-to-end training (`n=3` seeds)** | `320.7 ± 0.8 s` (`5m 21s`) | Includes startup, recapture, and Exam #1/#2 (`0` falls at Exam #2 on 3/3 seeds) |

### Full-Library 129,514-Clip Acceptance (`it=4,000`, `n=3` Seeds)

Checkpoints trained natively on AMD Radeon PRO W7900 (canonical `configs/train.sh`, `--iters 4000`, seeds `0, 1, 2`) compared directly against the paper's `MimicDuo (85 s, it=4,000)` three-seed benchmark:

| Evaluator & Configuration | Platform (`n=3`) | Return ↑ | Fails ↓ | Strict SR ↑ | Local MPJPE ↓ | Global MPJPE ↓ | SC Rate ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuJoCo-Warp `scON`** (Paper Table 2) | RTX 5090 (`it=4,000`) | `0.9663` | `0.7` (`1/0/1`) | `99.997%` | `17.99 mm` | `67.63 mm` | `0.32%` |
| **MuJoCo-Warp `scON`** (This Repo) | **AMD W7900** (`it=4,000`) | **`0.9662`** | **`0.7`** (`1/0/1`) | **`99.997%`** | **`18.02 mm`** | **`67.94 mm`** | **`0.33%`** |
| **MuJoCo-Warp `scOFF`** (Paper Table 3) | RTX 5090 (`it=4,000`) | `0.9664` | `0.0` (`0/0/0`) | `99.998%` | `17.97 mm` | `67.53 mm` | `0.41%` |
| **MuJoCo-Warp `scOFF`** (This Repo) | **AMD W7900** (`it=4,000`) | **`0.9664`** | **`0.3`** (`0/0/1`) | **`99.996%`** | **`18.00 mm`** | **`67.78 mm`** | **`0.41%`** |
| **MotrixGrad-HIP** (Native W7900) | **AMD W7900** (`it=4,000`) | **`0.9591`** | **`0.7`** (`0/2/0`) | **`99.997%`** | **`18.08 mm`** | **`67.63 mm`** | `2.34%` |

Across all 129,514 clips, per-clip agreement between native MotrixGrad-HIP (W7900) and independent MuJoCo-Warp `scON` yields Pearson correlation `r = 0.9779` with mean local MPJPE difference `-0.083 mm` (`0` solver non-convergences across all three seeds).

---

## Quick Start

All dependency management and script execution use [`uv`](https://docs.astral.sh/uv/). On workstations that include an integrated AMD GPU alongside a discrete Radeon card, export `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0` (already defaulted by `Makefile`, `configs/train.sh`, and `configs/eval.sh`).

### 1. Install and Build Native HIP Extensions

```bash
git clone https://github.com/mimicduo/MimicDuo-ROCm.git
cd MimicDuo-ROCm

# Install ROCm 6.4 PyTorch, Triton-ROCm, prebuilt motrixgrad + motrixgrad-g1-rocm wheels, and dependencies
uv sync

# Build the Wave32 HIP neural-network kernels (mimicduo/nn/rocm_nn_ops.cu)
make build
# Equivalent explicit build:
# uv run mimicduo-build-nn --force

# Run unit test suite (40 tests)
make test
```

If ROCm is installed in a non-standard prefix, pass `HIPCC=/path/to/hipcc` or `ROCM_PATH=/path/to/rocm`.

### 2. Prepare Data, Offline Prior Tables, and Optional Fast Cache

Build the canonical 129,514-clip BONES-SEED catalog from HuggingFace (`bones-studio/seed`) and build (or download from the `v0.1.0` Release) the validated offline prior sampling tables (full walkthrough in [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md)):

```bash
# 1. Download & pack BONES-SEED 129,514 (requires uv sync --extra data and HF_TOKEN)
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt

# 2. Build offline prior tables directly from the compact .pt (or download from v0.1.0 Release)
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

Optionally export a zero-copy memory-mapped cache and pre-warm the Triton compilation cache:

```bash
uv run scripts/prepare_fast_cache.py \
  --bones-pt /path/to/bones_seed_129514_compact.pt \
  --prior-tables /path/to/bones_seed_129514_prior_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_cache \
  --seeds 0,1,2

uv run scripts/warmup_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache \
  --triton-cache /tmp/mimicduo_triton_cache
```

### 3. Train

Both the memory-mapped cache entry point and the direct compact `.pt` entry point run the identical training configuration:

```bash
# Option A: memory-mapped cache (prior tables auto-discovered inside MMAP_DIR)
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_rocm_s0 SEED=0 \
  bash configs/train.sh

# Option B: direct compact .pt + offline prior sampling tables
BONES_PT=/path/to/bones_seed_129514_compact.pt \
PRIOR_TABLES=/path/to/bones_seed_129514_prior_tables.pt \
OUT_DIR=runs/mimicduo_rocm_s0 SEED=0 \
  bash configs/train.sh

# Run up to the 4,000-update checkpoint milestone
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_rocm_4k_s0 SEED=0 \
  bash configs/train.sh --iters 4000
```

To inspect all training options directly:

```bash
uv run mimicduo-train --help
```

### 4. Evaluate and Profile

Run deterministic full-library 129,514-clip evaluation natively in MotrixGrad-HIP:

```bash
MMAP_DIR=/dev/shm/mimicduo_bones_cache \
CKPT=runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh
```

Run the standalone paper-aligned MotrixGrad-HIP engine microbenchmark or profile full-pipeline ROCm training:

```bash
# Standalone engine microbenchmark (4x5ms & 2x10ms, W=512..16384)
uv run scripts/bench_engine.py \
  --mmap-dir /dev/shm/mimicduo_bones_cache \
  --worlds 512,1024,2048,4096,8192,16384 \
  --configs 4x5ms,2x10ms --runs 3

# Training kernel breakdown and amd-smi telemetry
uv run scripts/bench_training.py \
  --mode rocm_profile --canonical --stage stage2_full \
  --bones-pt /path/to/bones_seed_129514_compact.pt
```

See [docs/EVALUATION.md](docs/EVALUATION.md) for cross-simulator pairing via `scripts/eval_sim2sim_gap.py`.

---

## Repository Layout

```text
MimicDuo-ROCm/
├── mimicduo/
│   ├── engine/         # Thin adapters forwarding to prebuilt motrixgrad / motrixgrad-g1-rocm wheels
│   ├── data/           # Compact .pt and memory-mapped motion loaders, canonical fingerprint, push table
│   ├── nn/             # Symmetry policy/critic, Wave32 HIP NN kernels (rocm_nn_ops.cu), TunableOp CSV, NorMuon
│   ├── curriculum/     # Failure curriculum, incremental screening, continuing state streams, priors
│   └── train/          # Configuration, two-horizon HIP-graph training loop, CLI (mimicduo-train)
├── assets/             # Unitree G1 MJCF model for cross-simulator evaluation and unit tests
├── wheels/             # Bundled prebuilt motrixgrad + motrixgrad-g1-rocm binary wheels and SHA256SUMS.txt
├── configs/            # Canonical ROCm launchers: train.sh and eval.sh
├── scripts/            # Data prep, cache warmup, MotrixGrad-HIP evaluator, cross-sim audit, engine & training benchmarks
├── results/            # Canonical 129,514-clip BONES-SEED catalog fingerprint
├── tests/              # Engine correctness, adjoint gradients, symmetry equivalence, and curriculum tests
└── docs/               # ROCm developer guides and paper figures
```

## Documentation

| Guide | Scope |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | ROCm 6.4+ setup with `uv`, native HIP build, BONES-SEED `.pt` schema, catalog fingerprints, prior tables, fast cache, and warmup. |
| [docs/TRAINING.md](docs/TRAINING.md) | Canonical single-run training specification: MotrixGrad-HIP dynamics, observations, two-phase window schedule, optimization, and ROCm tuning knobs. |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Native MotrixGrad-HIP 129,514-clip evaluation protocol, metric definitions, and offline cross-simulator agreement audit. |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Codebase map, Wave32 RDNA3 MotrixGrad and native HIP NN design, 3-stream HIP-graph scheduling, symmetry blocks, and ROCm profiling. |

---

## Citation

If you find MimicDuo or MimicDuo-ROCm useful in your research, please cite:

```bibtex
@misc{jia2026mimicduo,
  title         = {{MimicDuo}: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes},
  author        = {Yufei Jia and Zhanxiang Cao and Simiao Wang and Zifan Wang and Meng Li and Heng Zhang and Hanqing Cui and Yue Gao and Mingrui Yu},
  year          = {2026},
  eprint        = {2612.45358},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45358}
}
```

## License

This repository is released under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE) for full terms.
