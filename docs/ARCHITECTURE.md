# Architecture and Systems Design

`MimicDuo-ROCm` co-designs its AMD ROCm/HIP differentiable physics engine (`MotrixGrad`), native Wave32 neural-network kernels, and two-horizon HIP-graph training loop so that full-library forward screening and short-window backpropagation share a single AMD Radeon GPU within a fixed board power limit.

![Two-horizon training loop on MotrixGrad](assets/fig2_loop_en.png)

---

## 1. Codebase Map

| Path | Responsibility |
| :--- | :--- |
| `wheels/` | Bundled precompiled `motrixgrad` facade and `motrixgrad-g1-rocm` AMD ROCm/HIP Wave32 binary wheels (verified by `wheels/SHA256SUMS.txt`). |
| `mimicduo/engine/` | Thin Python adapters forwarding to `motrixgrad.g1` for batched GPU simulation, fused task ops, and analytical capsule-clearance operators. |
| `mimicduo/data/` | Compact `.pt` and memory-mapped motion loaders with asynchronous pinned-memory host-to-device transfer, canonical catalog fingerprint checks, frame samplers, and deterministic push tables. |
| `mimicduo/nn/` | Symmetry-structured policy and 32-bin HL-Gauss value networks, native Wave32 HIP NN/optimizer kernels (`rocm_nn_ops.cu`, `rocm_nn_build.py`), offline-tuned `tunableop_gfx1100.csv`, block-diagonal symmetric linear operators, NorMuon with blocked-Cholesky input whitening, and decreasing-coefficient EMA. |
| `mimicduo/curriculum/` | Offline prior sampling tables, incremental shard-based full-library screening, branch-state pool with Thompson sampling, continuing EMA state streams, and reset perturbation alignment. |
| `mimicduo/train/` | Typed training configuration, two-horizon 3-stream HIP-graph training loop with window-switch recapture, durable checkpoint timing logs, and CLI (`mimicduo-train`). |
| `configs/` | Canonical ROCm launchers: `train.sh` and `eval.sh`. |
| `scripts/` | Prior table builder, fast mmap cache exporter, Triton warmup, native MotrixGrad-HIP 129k evaluator (`eval_bones_motrixgrad.py`), cross-simulator JSON audit (`eval_sim2sim_gap.py`), wall-clock timer, and ROCm microbenchmark/profiler (`bench_training.py`). |
| `tests/` | 40 unit and integration tests covering MotrixGrad forward/adjoint gradients, capsule-clearance derivatives, symmetry-block numerical equivalence, cache fingerprints, and training/screening behavior. |

---

## 2. MotrixGrad on AMD RDNA3 (Wave32 HIP Architecture)

> **Robot Topology Scope (Unitree G1 Only):** The bundled `MotrixGrad` engine (`motrixgrad-g1-rocm`) is specialized for the fixed 29-DoF Unitree G1 rigid-body topology; a general-topology version is not publicly available at this time. If you wish to migrate this framework to other robots, please contact us at https://www.motphys.com/en/contact/ or use the open-source [NablaEngine](https://github.com/sailab-ai/NablaEngine) differentiable physics engine.

Two-horizon training places two distinct workloads on the simulator: repeated forward-only sweeps across 129,514 motions, and memory-bounded forward-plus-backward unrolls over short windows. Because every parallel environment simulates the same Unitree G1 rigid-body topology, MotrixGrad exploits the fixed joint tree and constant matrix sparsity pattern across AMD ROCm/HIP hardware:

- **Discrete impulse balance & implicit adjoint**: Each 5 ms substep solves joint PD actuation (with torque saturation), joint limits, and ground-contact friction-pyramid impulses simultaneously via sparse Cholesky Newton iterations with an exact piecewise-quadratic line search. The backward pass differentiates implicitly through the converged equilibrium with a single sparse adjoint solve, keeping backward memory independent of Newton iteration count.
- **Native Wave32 1-to-1 warp mapping**: All precompiled `motrixgrad-g1-rocm` physics/task/capsule kernels are built with `-mno-wavefrontsize64` and `-fgpu-flush-denormals-to-zero` on RDNA3 (`gfx1100`), mapping one simulation environment directly to one 32-lane wavefront with no Wave64 emulation overhead.
- **Zero-LDS RDNA3 hardware shuffles**: Warp-level broadcasts, reductions, and butterfly exchanges execute on native RDNA3 register-level instructions (`v_readlane_b32`, DPP, `ds_swizzle`, and `v_permlanex16_b32`) without touching LDS shared memory.
- **Zero register spills across all kernels**: Compiling with `-mllvm -disable-machine-licm` alongside register-pressure-aware launch bounds yields `0 B` VGPR/SGPR scratch spills across all 41 physics, task, and capsule kernels as well as all native HIP neural-network kernels.
- **Workload-specific wavefront scheduling**: Forward dynamics launches at 1 warp per block for maximum register availability across long multi-substep trajectories, while implicit adjoint kernels launch at 4 warps per block to maximize occupancy during short-horizon backpropagation.

---

## 3. Native Wave32 HIP Neural-Network and Optimizer Stack

To keep neural-network forward, backward, and optimizer steps tightly fused under HIP-graph replay on RDNA3:

- **Native Wave32 HIP kernels (`mimicduo/nn/rocm_nn_ops.cu`)**: Implements fused HL-Gauss distributional loss and logit gradients, sparse future-goal embedding fill, symmetric unit-LayerNorm forward and backward passes, and fused NorMuon parameter/momentum updates directly in Wave32 HIP (`build/libg1hip_nn_<arch>.so`, built via `mimicduo-build-nn`).
- **Offline-tuned hipBLASLt / rocBLAS GEMMs (`mimicduo/nn/tunableop_gfx1100.csv`)**: Ships pre-tuned GEMM kernel selections for all canonical policy and value matrix shapes on `gfx1100`, loaded at startup in read-only mode (online autotuning disabled) so HIP-graph capture and replay remain deterministic with zero runtime tuning overhead.
- **Zero-copy Split-K deferred weight-gradient GEMMs**: Accumulates symmetric even/odd weight gradients across short-horizon steps using zero-copy Split-K reductions, avoiding extra intermediate gradient buffers and redundant memory sweeps.
- **HIP-graph-safe input-layer whitening**: Uses a Triton blocked Cholesky factorization for the periodic policy input-layer whitening preconditioner so the full step stays safely inside captured HIP graphs without host-synchronizing dense linear-algebra fallbacks.

---

## 4. Three-Stream HIP-Graph Execution and Power-Cap Co-Design

Under a fixed single-GPU power envelope (an AMD Radeon PRO W7900 operates at `240 W / 241 W` PPT0 board power during steady training), minimizing redundant arithmetic, kernel launches, and hardware queue contention determines wall-clock speed:

1. **Three-stream HIP-graph scheduling**: ROCm exposes a default ceiling of four hardware queues (`GPU_MAX_HW_QUEUES=4`). The training runner consolidates execution onto three non-default HIP streams—the main rollout/adjoint stream, the value-update stream, and an auxiliary stream shared by curriculum/capsule work and the continuing EMA stream—avoiding hardware queue aliasing during back-to-back HIP-graph launches.
2. **Shared-pool EMA graph capture**: Both standard and periodic pool-refresh EMA iterations execute from unified HIP graphs sharing one memory pool, eliminating external graph switches and host stalls.
3. **Fast startup with lazy Tensile loading**: Asynchronous pinned-memory DMA transfers the memory-mapped motion archive while model initialization and precomputed curriculum caches load, and `ROCBLAS_TENSILE_LAZY_LOAD=1` skips eager loading of unused Tensile kernel tables.
4. **Two-horizon cadence on Radeon PRO W7900**:
   - **Phase 1 (12-step window, 2 value updates/iter)**: `56.0 ms/it` in isolated steady-state microbenchmarks (`59.5 ms/it` live end-to-end training).
   - **Phase 2 (24-step window, 3 value updates/iter after iter 2,300)**: `97.5 ms/it` in isolated steady-state microbenchmarks (`94.8 ms/it` live end-to-end training).
   - **Full-library screening**: `4.15 s` for a full 129,514-clip sweep (amortized via incremental 25% shards during training).
5. **Symmetry throughout the compute path**: Left–right reflection equivariance decomposes each hidden linear layer orthogonally into uncoupled even and odd half-width blocks, roughly halving multiply-adds and memory traffic, while the reflection-invariant value head evaluates the even subspace alone and NorMuon orthogonalizes block-wise within each subspace.

---

## 5. Profiling and Hardware Telemetry

`scripts/bench_training.py` integrates native `amd-smi` telemetry (board power draw and power cap, GFX and memory clocks, edge/hotspot/memory temperatures, GPU utilization, and VRAM usage) with two ROCm profiling modes:

```bash
# Component-level latency breakdown and HIP-graph ablations
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
uv run scripts/bench_training.py \
  --mode breakdown --canonical --stage both \
  --bones-pt /dev/shm/mimicduo_bones_cache \
  --prior-tables /dev/shm/mimicduo_bones_cache/tier1_tables.pt \
  --out results/rocm_breakdown.json

# Per-kernel GPU time profile (top-30 HIP kernels + category breakdown)
HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 \
uv run scripts/bench_training.py \
  --mode rocm_profile --canonical --stage stage2 --horizon 24 --v-updates 3 \
  --bones-pt /dev/shm/mimicduo_bones_cache \
  --prior-tables /dev/shm/mimicduo_bones_cache/tier1_tables.pt \
  --out results/rocm_profile_h24.json
```

Full reference methodology and paper benchmarks are available on the [project page](https://mimicduo.github.io).
