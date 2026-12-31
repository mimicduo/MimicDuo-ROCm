# Training Configuration

`MimicDuo-ROCm` executes the exact canonical MimicDuo training algorithm and hyperparameters on AMD ROCm/HIP hardware, matching Appendix A and Table A1 of the paper. Policy weights can be saved and evaluated at any checkpoint along a single trajectory without retuning schedules for a fixed wall-clock budget.

On a single AMD Radeon PRO W7900 (48 GB, 241 W PPT0 board power limit), the canonical `4,000`-iteration milestone completes in about **5.3 minutes** (`320.7 s` mean end-to-end wall-clock across 3 seeds, including startup and two screening passes), achieving `59.5 ms/it` live throughput in the 12-step window, `94.8 ms/it` live throughput in the 24-step window, `18.4 GB` peak VRAM, and `0` real falls at the second screening pass on 3/3 seeds.

---

## 1. Launching Training

Both data entry points run the identical training configuration:

```bash
# Option A: memory-mapped cache (prior tables auto-discovered inside MMAP_DIR)
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
MMAP_DIR=/dev/shm/mimicduo_bones_cache \
OUT_DIR=runs/mimicduo_rocm_s0 \
SEED=0 \
  bash configs/train.sh

# Option B: direct compact .pt + offline prior sampling tables
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
BONES_PT=/path/to/bones_seed_129514_compact.pt \
PRIOR_TABLES=/path/to/bones_seed_129514_prior_tables.pt \
OUT_DIR=runs/mimicduo_rocm_s0 \
SEED=0 \
  bash configs/train.sh
```

`configs/train.sh` defaults `HIP_VISIBLE_DEVICES=0`, `ROCR_VISIBLE_DEVICES=0`, and `ROCBLAS_TENSILE_LAZY_LOAD=1` automatically if unset. Any trailing arguments appended to `configs/train.sh` are forwarded directly to the trainer CLI (`uv run mimicduo-train`). Inspect all CLI options with:

```bash
uv run mimicduo-train --help
```

Common environment overrides supported by `configs/train.sh` and the ROCm runtime:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `OUT_DIR` | *(required)* | Output directory for checkpoints, configuration, and timing logs. |
| `MMAP_DIR` / `BONES_PT` | *(one required)* | Memory-mapped cache directory or compact `.pt` catalog path. |
| `PRIOR_TABLES` | Auto-discovered in `MMAP_DIR` | Validated offline prior sampling tables (`motion_names_sha256` checked). |
| `SEED` | `0` | Random seed. |
| `DEVICE` | `cuda:0` | Target ROCm/HIP device identifier exposed through PyTorch. |
| `HIP_VISIBLE_DEVICES` | `0` | Visible HIP device index (isolates discrete Radeon GPU over an iGPU). |
| `ROCR_VISIBLE_DEVICES` | `0` | Visible ROCR runtime device index (matches `HIP_VISIBLE_DEVICES`). |
| `ROCBLAS_TENSILE_LAZY_LOAD` | `1` | Defers rocBLAS Tensile code-object loading for faster startup. |
| `TRITON_CACHE_DIR` | `/tmp/mimicduo_triton_cache` | Pre-warmed Triton compilation cache directory. |
| `MIMICDUO_ROCM_NATIVE_NN` | `1` | Enables native Wave32 HIP neural-network kernels (`build/libg1hip_nn_<arch>.so`). |
| `MIMICDUO_ROCM_TUNABLEOP` | `1` | Loads shipped offline-tuned GEMM selections from `mimicduo/nn/tunableop_gfx1100.csv` in read-only mode with online tuning disabled for HIP-graph safety. |

---

## 2. Physics Simulation and Observation Interfaces

### Dynamics

- **Solver**: MotrixGrad fixed-topology Unitree G1 differentiable rigid-body solver compiled natively to AMD HIP Wave32 (distributed via prebuilt `motrixgrad-g1-rocm` wheels in `wheels/`).
  > **Note on Other Robots:** The bundled MotrixGrad engine is specialized exclusively for the Unitree G1 topology, and a general-topology version is not publicly available at this time. Users looking to migrate this framework to other robots can contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine).
- **Time step**: 50 Hz control (20 ms), composed of four 5 ms physics substeps with up to 12 sparse Newton–Cholesky iterations per substep and 2,048 parallel training environments.
- **Action space**: 29-dimensional joint position residual added to the next-frame reference joint positions to form the proportional–derivative (PD) target.

### Deployable Policy Observation (1,704 Dimensions)

The policy receives only onboard-deployable quantities and no privileged simulator state:

| Component | Dim | Description |
| :--- | :---: | :--- |
| Proprioceptive history | `930` | 10 frames × 93 dims (29 joint positions relative to default pose, 29 joint velocities, 3 base angular velocity, 3 projected gravity, 29 previous action). |
| Pelvis orientation error | `6` | 6D orientation error of the pelvis relative to the reference. |
| Local rigid-body kinematics | `224` | Positions and 6D rotations of 14 tracked bodies in the pelvis frame via forward kinematics (FK), plus their deviations from the reference. |
| Future reference look-ahead | `544` | 8 future reference frames at control-step offsets `0, 1, 2, 3, 8, 16, 28, 44` (up to 0.88 s ahead, 68 dims per frame). |

A two-layer encoder (widths 512, 256) compresses the 8 future frames into a 64-dimensional feature, while the 3 nearest reference frames (204 dimensions) are also fed directly into the policy input layer to preserve high-frequency turn information. The policy trunk is a 4-layer left–right equivariant multilayer perceptron (widths 2,048, 1,024, 512, 256) with RMSNorm and a linear action head.

### Asymmetric Privileged Value Observation (922 Dimensions)

Used exclusively during training, the value network receives proprioception, a 9-dimensional anchor-relative state, a 4-dimensional root error, 239-dimensional multi-body tracking errors, the 544-dimensional future reference, and 33 dynamics-randomization parameters. Two twin value networks each use 2 residual blocks of width 384 and predict a 32-bin HL-Gauss distribution over `[-5, 5]` (Gaussian soft-label standard deviation 0.75 bin widths) with zero-initialized output heads. Both policy and value observations use running normalization.

---

## 3. Short-Horizon Optimization and Schedules

- **Objective**: Maximum-entropy analytic policy gradients over closed-loop physics rollouts, with discount factor `0.98` and TD(0.95) value targets computed purely from the tracking reward (target bootstrap takes the minimum of the two target networks clipped to `[-5, 5]`; terminal policy value takes their mean; target soft-update coefficient `0.05`; value updates draw minibatches of `4,096` from the 2 most recent iterations).
- **Two-phase short window**: Training starts with a 12-step window (0.24 s, 2 value updates per iteration) and switches at iteration 2,300 to a 24-step window (0.48 s, 3 value updates per iteration), matching the mechanical response of a foot exchange and landing unload.
- **Optimizer and precision**: Policy and value networks use NorMuon (3 Newton–Schulz orthogonalization steps) with a block-wise input-layer whitening preconditioner refreshed every 10 steps on the policy input. Neural-network forward and backward matrix multiplications execute in bfloat16 mixed precision with float32 master weights, optimizer accumulators, and rigid-body physics math.
- **Weight averaging**: Evaluation and deployment use an exponential moving average (EMA) of the policy weights with a decreasing averaging coefficient so early checkpoints track fast progress while late checkpoints remain smooth.

| Parameter | Schedule (Canonical Single Run) |
| :--- | :--- |
| Short-horizon window switch | `12 → 24` steps at iteration `2,300` |
| Policy learning rate (Init / Mid / End) | `1.25e-3 → 2.1e-4` (iter `3,800`) `→ 2.0e-5` (iter `35,000`) |
| Value learning rate (Init / Mid / End)* | `1.30e-3 → 3.8e-4` (update `11,400`) `→ 3.0e-5` (update `105,000`) |
| EMA coefficient (Init / Mid / End) | `0.18 → 0.007` (iter `3,200`) `→ 0.004` (iter `13,000`) |
| Incremental screening (Start / Stage 1 / Stage 2) | Start iter `2,000` (25% first shard) / every `1,800` iters / every `1,500` iters after iter `3,000` |
| Offline priors (Risky moments / Rare poses) | `30% → 20%` / `15% → 10%` |

*\*Value learning rate milestones are counted in cumulative value updates (2 updates per iteration for the first 2,300 iterations and 3 thereafter, placing the midpoint near iteration 4,570).*

---

## 4. Long-Horizon Screening, Contact Costs, and Randomization

- **Incremental full-library screening**: Starting at iteration 2,000, deterministic full-clip forward rollouts sweep 25% of the library per pass (covering all 129,514 motions across four passes) while rechecking known failing clips and near-boundary clips on every pass. Pre-failure states and proprioceptive histories enter the branch-state pool; when fewer than 200 clips fail, sampling widens across the 2,048 hardest clips to preserve tail coverage.
- **Continuing state streams and reset perturbations**: From iteration 1,800, 2,048 continuing streams advance 2 control steps per iteration under the EMA policy after a 150-step burn-in, supplying 25% of reset start states. Reset push perturbations begin at iteration 2,000 and ramp linearly from 0.25× to 1.0× over 2,500 iterations (omitted at frame 0).
- **Capsule-clearance cost, joint-tracking barrier, and smooth survival boundary**: Differentiable capsule clearances apply a 24 mm leg margin (weight 0.78), a reference-matched margin clipped to 1.5–8 mm for remaining body pairs (weight 0.102), and kinematic-tree socket-pair capsule offsets calibrated against mesh clearances. A conflict-gated deadzone-Huber joint-angle tracking barrier (weight 0.20, deadzone 0.18 rad, slope cap 0.35 rad) suppresses off-manifold limb drift while yielding whenever an opposing self-collision gradient is active. A smooth survival cost (weight 0.75, enabled at iteration 2,000) shapes gradients near the pelvis-height (0.25 m, smoothing 0.015 m) and vertical-orientation (0.8, smoothing 0.03) termination boundaries. All three costs enter the policy objective only, leaving the value scale invariant.
- **Domain randomization and regularization**: Ground friction `U[0.3, 1.2]`, joint zero offsets `±0.01 rad`, center-of-mass offset `±[0.025, 0.05, 0.05] m`, proprioceptive noise (`0.01 rad` joint angle, `0.5 rad/s` joint velocity, `0.2 rad/s` base angular velocity, `0.05` gravity), soft joint limits at 0.90 of hard limits, and action-rate penalty `-0.10`.
