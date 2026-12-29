# Installation and Data Preparation

`MimicDuo-ROCm` is the AMD ROCm/HIP port of [MimicDuo](https://github.com/mimicduo/MimicDuo). This guide covers system prerequisites, dependency setup with `uv` using the bundled prebuilt `motrixgrad` + `motrixgrad-g1-rocm` wheels in `wheels/`, compiling the native Wave32 HIP neural-network extension (`rocm_nn_ops.cu`), constructing the canonical 129,514-clip BONES-SEED catalog from HuggingFace, building or downloading offline prior sampling tables (`PRIOR_TABLES`), creating the optional memory-mapped cache, and pre-warming the compilation cache.

> **Robot Topology Scope:** The bundled `MotrixGrad` engine (`motrixgrad-g1-rocm`) is specialized for the Unitree G1 humanoid; a general-topology version is not publicly available at this time. To migrate to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine).

---

## 1. Prerequisites

| Component | Requirement | Notes |
| :--- | :--- | :--- |
| **Operating System** | Linux x86\_64 | POSIX shared memory (`/dev/shm`) is recommended for the optional memory-mapped cache. |
| **GPU & ROCm** | AMD Radeon or Instinct GPU with 24+ GB VRAM and ROCm 6.4+ (`hipcc`) matching PyTorch | RDNA3 (`gfx1100`) Wave32 verified on AMD Radeon PRO W7900 48 GB. Peak full-library training VRAM is 18.4 GB. |
| **Disk Space** | ~40 GB free space | `g1.tar.gz` (23.5 GB) + `bones_seed_129514_compact.pt` (6.3 GB) + optional mmap cache (6.3 GB). |
| **Package Manager** | [`uv`](https://docs.astral.sh/uv/) | Manages Python 3.10+ and locked ROCm wheels cleanly without global environments. |

### GPU Visibility and Custom ROCm Toolchains

- **Discrete GPU isolation**: On workstations that also expose an integrated AMD GPU, pin the discrete Radeon GPU with `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0`. `Makefile`, `configs/train.sh`, and `configs/eval.sh` all default these two variables to `0` when unset.
- **Custom ROCm prefixes**: If ROCm is installed outside `/opt/rocm`, export `ROCM_PATH` (or `HIPCC=/path/to/hipcc`) before compiling. To target a specific AMDGPU architecture instead of auto-detecting the active device, set `G1HIP_ARCH` (for example `gfx1100`).

---

## 2. Environment Setup and Native NN Extension Build

Install ROCm dependencies (including the bundled `motrixgrad` and `motrixgrad-g1-rocm` binary wheels from `wheels/` via `[tool.uv] find-links = ["wheels"]`) with `uv`, and compile the native Wave32 HIP neural-network library (`build/libg1hip_nn_<arch>.so`):

```bash
git clone https://github.com/mimicduo/MimicDuo-ROCm.git
cd MimicDuo-ROCm

# Install ROCm PyTorch, Triton-ROCm, bundled motrixgrad wheels, and project dependencies via uv
uv sync

# Optional: add BONES-SEED dataset download/parquet dependencies (huggingface-hub, pyarrow)
uv sync --extra data

# Verify bundled MotrixGrad wheels and build native Wave32 HIP NN kernels
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 make build
```

`motrixgrad-g1-rocm` ships precompiled physics, task, and capsule-clearance shared libraries inside the wheel (verified by `(cd wheels && sha256sum -c SHA256SUMS.txt)`), while `make build` compiles the repository-local neural-network extension:

- `build/libg1hip_nn_<arch>.so` — native Wave32 HIP neural-network and optimizer kernels (`mimicduo/nn/rocm_nn_ops.cu`), also buildable directly via `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 uv run mimicduo-build-nn --force`.

Verify the compiled HIP extensions and test suite (40 tests total):

```bash
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 make test
# Or directly:
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 uv run pytest -v tests/
```

Expected result: `40 passed`.

---

## 3. Building the Canonical BONES-SEED 129,514 Dataset

MimicDuo-ROCm trains and evaluates on the **129,514** Unitree G1 BONES-SEED motions matching the public MimicNow index (`47,334,592` frames, `262.97` hours at 50 Hz, including `_M` sagittal mirrors).

### Step 3.1: Request Access to BONES-SEED on HuggingFace

1. Visit [`bones-studio/seed`](https://huggingface.co/datasets/bones-studio/seed) on HuggingFace and accept the dataset license (*Motion Data by Bones Studio*).
2. Export your HuggingFace read token:

```bash
export HF_TOKEN=hf_your_token_here
```

### Step 3.2: Download Raw Archive, Metadata, and Canonical 129,514 Index

```bash
uv run scripts/prepare_bones_seed.py download \
  --data-dir data/raw/bones_seed
```

### Step 3.3: Resample (120 Hz -> 50 Hz), Pack `.pt`, and Verify Fingerprints

```bash
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt \
  --workers 16
```

*(Or convert an existing MimicNow `g1_50hz` store in ~20 seconds: `uv run scripts/prepare_bones_seed.py from-mimicnow --mimicnow-store /path/to/g1_50hz --out data/library/bones_seed_129514_compact.pt`.)*

### Compact `.pt` Schema and Reference Fingerprints

| Key | Shape / Type | Description |
| :--- | :--- | :--- |
| `ref` | `float16` `[47_334_592, 71]` | Contiguous 50 Hz reference frames: root position (3), root quaternion `wxyz` (4), actuated joint positions (29), root linear velocity (3), root angular velocity (3), and joint velocities (29). |
| `starts` | `int64` `[129_514]` | Starting frame offset of each clip in `ref`. |
| `lengths` | `int32` `[129_514]` | Frame length of each clip. |
| `names` | `list[str]` (length `129_514`) | Canonical motion names (mirrored twins carry the `_M` suffix). |

Reference metadata in [results/bones_seed_129514_fingerprint.json](../results/bones_seed_129514_fingerprint.json):

- **Dataset catalog digest (`catalog_sha256`)**: `a507daa44611020df8e4e6e13ffdf4c93ca6ee41ecc714a48d471cda450c4ef1`
- **Runtime name-order digest (`motion_names_sha256`, `compact_json_v1`)**: `331eed692d9ff317f0e063a549717f01af8eabbc92613ed389b9774b595c7321`
- **Sorted `name\tlength` TSV digest (`sha256_sorted_name_length_tsv`)**: `6128daf19d403b954d85fada1fb519d52650524d553443a728a61b7e5d102c30`

At cache export and trainer startup, MimicDuo-ROCm validates both clip count and `motion_names_sha256` across the motion catalog, offline prior sampling tables, and precomputed curriculum caches, failing immediately on any mismatch.

---

## 4. Offline Prior Sampling Tables (`PRIOR_TABLES`)

Before the first full-library screening pass, training draws from offline prior sampling tables derived from 7 kinematic risky-moment classes and rare pelvis gravity/height postures. Obtain `bones_seed_129514_prior_tables.pt` via either option:

### Option A: Build Directly from `bones_seed_129514_compact.pt` (Self-Contained, ~3 s on CPU)

```bash
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

This works directly on `bones_seed_129514_compact.pt` (or any custom G1 compact `.pt` library) with zero external motion-store dependencies.

### Option B: Download Canonical Release Asset (~1 MB, Exact Paper Table)

For exact bit-for-bit reproduction of the canonical BONES-SEED 129,514 prior table, download `bones_seed_129514_prior_tables.pt` directly from the [`v0.1.0` Release](https://github.com/mimicduo/MimicDuo-ROCm/releases/tag/v0.1.0) and verify its checksum against `SHA256SUMS.txt`.

---

## 5. Optional Memory-Mapped Cache

Training directly from `BONES_PT` and `PRIOR_TABLES` is mathematically identical to using `MMAP_DIR`, while a memory-mapped cache avoids repeated `.pt` deserialization and curriculum clustering at process startup:

```bash
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
uv run scripts/prepare_fast_cache.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --prior-tables data/library/bones_seed_129514_prior_tables.pt \
  --out-dir /dev/shm/mimicduo_bones_cache \
  --seeds 0,1,2
```

This writes the raw binary reference array, clip metadata with `motion_names_sha256`, a validated copy of the offline prior sampling tables (auto-discovered by `configs/train.sh`), and per-seed precomputed curriculum cluster caches, followed by a bit-exact verification pass against the source `.pt` archive.

---

## 6. Pre-Warming the Compilation Cache

Running with a cold Triton and TorchInductor cache incurs a one-time just-in-time compilation cost during startup and the first screening pass. Pre-warm the cache once per GPU architecture:

```bash
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
ROCBLAS_TENSILE_LAZY_LOAD=1 \
uv run scripts/warmup_cache.py \
  --bones-mmap-dir /dev/shm/mimicduo_bones_cache \
  --triton-cache /tmp/mimicduo_triton_cache
```

Reuse the same `TRITON_CACHE_DIR` when invoking `configs/train.sh`. Setting `ROCBLAS_TENSILE_LAZY_LOAD=1` (enabled by default in `configs/train.sh` and `configs/eval.sh`) avoids eager initialization of unused rocBLAS Tensile kernel libraries at startup.

---

## 7. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `HF_TOKEN` / HTTP 401 or 403 during `prepare_bones_seed.py download` | `bones-studio/seed` is a gated HuggingFace dataset. | Request and accept the license at `https://huggingface.co/datasets/bones-studio/seed` and export `HF_TOKEN`. |
| `hipcc not found` during `make build` | ROCm is installed in a non-default directory or not on `PATH`. | Export `ROCM_PATH=/path/to/rocm` (or `HIPCC=/path/to/hipcc`) and re-run `make build`. |
| PyTorch selects an integrated AMD GPU instead of the discrete Radeon GPU | Multiple AMD devices are visible to ROCR/HIP. | Export `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0` (adjust index if needed). |
| Missing prior tables error at launch | `configs/train.sh` and `scripts/prepare_fast_cache.py` require validated offline prior sampling tables by default. | Run `uv run scripts/build_prior_tables.py --bones-pt ... --out ...` (or download from `v0.1.0` Release) and pass `PRIOR_TABLES` / `--prior-tables`. |
| `motion_names_sha256` mismatch error | Prior tables or curriculum caches were built from a differently ordered motion catalog. | Rebuild prior tables and the memory-mapped cache from the same canonical `bones_seed_129514_compact.pt`. |
| Slow first-run startup or first screening pass | Unwarmed Triton/Inductor cache or eager rocBLAS Tensile loading. | Run `uv run scripts/warmup_cache.py` once, reuse `TRITON_CACHE_DIR`, and keep `ROCBLAS_TENSILE_LAZY_LOAD=1`. |
