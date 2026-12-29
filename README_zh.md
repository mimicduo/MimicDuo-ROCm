# MimicDuo-ROCm

**MimicDuo 的原生 AMD ROCm/HIP 实现：面向分钟级通用人形运动跟踪的可微物理与策略学习协同设计**

[English](README.md) | 中文

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![ROCm 6.4+](https://img.shields.io/badge/ROCm-6.4%2B-D97706.svg)](docs/INSTALL_AND_DATA.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[论文 (arXiv)](https://arxiv.org/abs/2612.45358) · [项目主页与交互式结果](https://mimicduo.github.io) · [安装与数据](docs/INSTALL_AND_DATA.md) · [训练指南](docs/TRAINING.md) · [评测指南](docs/EVALUATION.md) · [系统架构](docs/ARCHITECTURE.md)

**多平台实现：** [NVIDIA CUDA（`MimicDuo`）](https://github.com/mimicduo/MimicDuo) · **AMD ROCm（本仓库）** · [Apple Silicon Metal（`MimicDuo-Metal`）](https://github.com/mimicduo/MimicDuo-Metal)

![MimicDuo 分钟级收敛、综合指标画像与训练算力](docs/assets/fig1_teaser_zh.png)

---

## 概述

**MimicDuo-ROCm** 是 [MimicDuo](https://github.com/mimicduo/MimicDuo) 的原生 AMD ROCm/HIP 实现，将固定拓扑可微刚体求解器 **MotrixGrad** 与完整的双视界策略学习训练流水线直接运行于 AMD Radeon GPU（已在单卡 AMD Radeon PRO W7900，RDNA3 `gfx1100` 上完成验证）。

在 129,514 条动作上训练单一全身人形跟踪策略时，短视界姿态修正与长视界偏航或步态相位漂移之间存在时间尺度错配。MimicDuo 无需世界模型，而是让仿真到达的状态——而非梯度——跨越长视界，将全库前向筛查与短窗口最大熵解析物理梯度结合在一起。

![基于 MotrixGrad 的双视界训练闭环](docs/assets/fig2_loop_zh.png)

- **原生 Wave32 HIP MotrixGrad 求解器。** 使用 `hipcc` 以 Wave32 模式（`-mno-wavefrontsize64`）原生编译离散冲量平衡牛顿–乔列斯基前向仿真、隐式伴随反向传播、任务观测与奖励以及胶囊自碰撞清除算子，借助 RDNA3 零 LDS 硬件洗牌原语在全部 41 个引擎核函数中实现零寄存器溢出（`0 B` 局部暂存），在 `W=16,384`、`4 × 5 ms` 下达到 **6.91M env steps/s** 前向 / **4.83M env steps/s** 完整 VJP 吞吐（进程显存 `0.293 GiB`）。
- **ROCm 原生神经网络与图执行栈。** 将对称分解策略网络与 32 区间直方图高斯（HL-Gauss）分布价值网络，与定制 Wave32 HIP 核函数（HL-Gauss 损失与梯度、稀疏目标打包、对称 LayerNorm 反向传播、融合 NorMuon 更新）、离线调优 hipBLAS 矩阵乘配置、Triton 分块乔列斯基白化以及贴合 ROCm 硬件队列上限的三流 HIP 图执行相结合。
- **AMD Radeon PRO W7900 全库精度严格对齐。** 在全部 **129,514** 条 BONES-SEED 动作上训练 4,000 次更新（与论文 85 秒 RTX 5090 检查点采用相同更新次数与训练配方），单卡 Radeon PRO W7900（241 W 功耗上限，18.4 GB 峰值显存）上三个独立随机种子在原生 MotrixGrad-HIP 与独立 MuJoCo-Warp 评测中均复现了论文全库跟踪指标。

完整基准表格、交互式收敛曲线、消融分析与 Unitree G1 实机连续后空翻演示请访问[项目主页](https://mimicduo.github.io)。

---

## AMD Radeon PRO W7900 验证结果

### 独立 MotrixGrad-HIP 引擎微基准（与论文表 1 对齐）

使用 [scripts/bench_engine.py](scripts/bench_engine.py) 严格遵循论文表 1 / 图 3 协议实测：**`bones_seed_dyn`** 活跃动态状态语料（按高线速度、角速度、下蹲/跳跃与关节速度分层抽样，`seed=0`），`50 Hz` 控制步（`4 × 5 ms` 与 `2 × 10 ms` 子步；`max_iterations=12`，`floor_friction=1.0`，`use_implicit_stiffness=True`，`warm_start=True`），**3 个独立子进程 ×（10 次热身 + 40 次 HIP 图计时步）**，报告中位数之中位数（不含神经网络；一个 20 ms 控制周期计为 1 个 env step，反向不重复计数）：

#### 16,384 并行环境（`4 × 5 ms` 与 `2 × 10 ms`，与论文表 1 并排对比）

| 引擎 | 硬件 | 前向吞吐 ↑ (`M/s`) | VJP 吞吐 ↑ (`M/s`) | 前向 ms ↓ | 反向 ms ↓ | 总 VJP ms ↓ | 前向显存 ↓ (`GiB`) | VJP 显存 ↓ (`GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MotrixGrad-HIP** (`4 × 5 ms`) | **AMD W7900** | **`6.91`** | **`4.83`** | **`2.371`** | **`1.330`** | **`3.391`** | **`0.236`** (`0.017` 分配) | **`0.293`** (`0.063` 分配) |
| **MotrixGrad-HIP** (`2 × 10 ms`) | **AMD W7900** | **`13.29`** | **`8.91`** | **`1.232`** | **`0.705`** | **`1.839`** | **`0.236`** (`0.017` 分配) | **`0.275`** (`0.045` 分配) |
| *MotrixGrad*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *6.67* | *4.42* | *2.458* | *1.227* | *3.706* | *0.656* | *0.742* |
| *MotrixGrad*（`2 × 10 ms`，论文 §5.2） | *RTX 5090* | *12.98* | *8.67* | *1.262* | *0.623* | *1.889* | *0.656* | *0.711* |
| *NablaEngine*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *4.14* | *2.86* | *3.954* | *1.833* | *5.737* | *1.615* | *2.615* |
| *MuJoCo-Warp 4.0.1*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *1.28* | *—* | *12.813* | *—* | *—* | *2.203* | *—* |

*显存统计说明：* AMD W7900 的 `前向显存` / `VJP 显存` 为独立进程级 GPU 显存占用（包含 ROCm/HIP 与 PyTorch 运行时上下文），与论文表 1 的进程峰值显存口径直接对齐；括号内 `分配` 为纯 PyTorch 张量与 `576 B`/子步磁带峰值分配（`W=16,384`、`4 × 5 ms` 下磁带占 `0.035 GiB`）。

#### AMD Radeon PRO W7900 批量扩展性（`4 × 5 ms`，`bones_seed_dyn`，`0` 不收敛 / 失败）

| 并行环境数 (`W`) | 前向 ms ↓ | 反向 ms ↓ | 总 VJP ms ↓ | 前向吞吐 ↑ (`M/s`) | VJP 吞吐 ↑ (`M/s`) | 前向显存 ↓ (`GiB`) | VJP 显存 ↓ (`GiB`) | 平均牛顿迭代 |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `0.395` | `0.139` | `0.504` | `1.30` | `1.02` | `0.217` (`0.001` 分配) | `0.238` (`0.002` 分配) | `2.62` |
| `1,024` | `0.392` | `0.151` | `0.548` | `2.61` | `1.87` | `0.217` (`0.001` 分配) | `0.238` (`0.004` 分配) | `2.67` |
| `2,048` *(训练批量)* | `0.458` | `0.263` | `0.724` | `4.47` | `2.83` | `0.219` (`0.002` 分配) | `0.240` (`0.008` 分配) | `2.67` |
| `4,096` | `0.853` | `0.403` | `1.231` | `4.80` | `3.33` | `0.221` (`0.004` 分配) | `0.244` (`0.016` 分配) | `2.65` |
| `8,192` | `1.276` | `0.719` | `1.880` | `6.42` | `4.36` | `0.236` (`0.008` 分配) | `0.258` (`0.031` 分配) | `2.66` |
| **`16,384`** | **`2.371`** | **`1.330`** | **`3.391`** | **`6.91`** | **`4.83`** | **`0.236`** (`0.017` 分配) | **`0.293`** (`0.063` 分配) | `2.65` |

在 `4 × 5 ms` 下，AMD Radeon PRO W7900 上的 **MotrixGrad-HIP** 前向吞吐达到 RTX 5090 MuJoCo-Warp 的 **5.40×**（`6.91` vs. `1.28 M env steps/s`），在前向（`6.91` vs. `6.67 M/s`）与完整 VJP（`4.83` vs. `4.42 M/s`）上均超过论文表 1 中的 RTX 5090 MotrixGrad 基线，反向/前向耗时比为 **`0.56×`**（`1.330 ms` vs. `2.371 ms`），且全批量范围内实现 **`0` 不收敛、`0` 失败、`0` 接触溢出**。

### 训练吞吐与硬件画像（`gfx1100`，241 W PPT0）

实测环境：单卡 AMD Radeon PRO W7900（48 GB GDDR6，ROCm 6.4.4，PyTorch 2.9.1+rocm6.4，2,048 并行环境，129,514 条 BONES-SEED 动作）：

| 阶段 / 模块 | 稳态延迟 | 说明 |
| :--- | :---: | :--- |
| **纯 MotrixGrad-HIP（`W=16,384`，`4 × 5 ms`，`bones_seed_dyn`）** | 前向 `2.37 ms` / VJP `3.39 ms` | `6.91M` 前向 / `4.83M` VJP env steps/s（VJP 显存 `0.293 GiB`） |
| **第一阶段（`H=12`，2 次价值更新）** | 基准 `56.0 ms/it` / 实训 `59.5 ms/it` | 三流 HIP 图执行，240 W / 241 W 功耗墙满载 |
| **第二阶段（`H=24`，3 次价值更新 + EMA 流）** | 基准 `97.5 ms/it` / 实训 `94.8 ms/it` | 共享显存池 HIP 图执行，峰值显存 18.4 GB |
| **全库筛查（129,514 条动作，`W=16,384`）** | `4.15 s` | 确定性 MotrixGrad-HIP 前向全库扫描 |
| **4,000 次更新端到端训练（`n=3` 种子）** | `320.7 ± 0.8 s`（`5 分 21 秒`） | 含启动、重捕获及第 1/2 轮筛查（3/3 种子第 2 轮筛查均为 `0` 摔倒） |

### 全库 129,514 条动作验收对比（`it=4,000`，`n=3` 种子）

在 AMD Radeon PRO W7900 上原生训练的检查点（标准 `configs/train.sh` 配方，`--iters 4000`，种子 `0, 1, 2`）与论文 `MimicDuo (85 s, it=4,000)` 三种子基准直接对比：

| 评测引擎与配置 | 训练平台（`n=3`） | 归一化回报 ↑ | 失败数 ↓ | 严格成功率 ↑ | 局部 MPJPE ↓ | 全局 MPJPE ↓ | 自接触率 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuJoCo-Warp `scON`**（论文表 2） | RTX 5090（`it=4,000`） | `0.9663` | `0.7`（`1/0/1`） | `99.997%` | `17.99 mm` | `67.63 mm` | `0.32%` |
| **MuJoCo-Warp `scON`**（本仓库） | **AMD W7900**（`it=4,000`） | **`0.9662`** | **`0.7`**（`1/0/1`） | **`99.997%`** | **`18.02 mm`** | **`67.94 mm`** | **`0.33%`** |
| **MuJoCo-Warp `scOFF`**（论文表 3） | RTX 5090（`it=4,000`） | `0.9664` | `0.0`（`0/0/0`） | `99.998%` | `17.97 mm` | `67.53 mm` | `0.41%` |
| **MuJoCo-Warp `scOFF`**（本仓库） | **AMD W7900**（`it=4,000`） | **`0.9664`** | **`0.3`**（`0/0/1`） | **`99.996%`** | **`18.00 mm`** | **`67.78 mm`** | **`0.41%`** |
| **MotrixGrad-HIP**（W7900 原生） | **AMD W7900**（`it=4,000`） | **`0.9591`** | **`0.7`**（`0/2/0`） | **`99.997%`** | **`18.08 mm`** | **`67.63 mm`** | `2.34%` |

在全部 129,514 条动作上，原生 MotrixGrad-HIP（W7900）与独立 MuJoCo-Warp `scON` 的逐动作相关性达到皮尔逊系数 `r = 0.9779`，平均局部 MPJPE 差值仅 `-0.083 mm`（三个种子全部实现 `0` 次求解器不收敛）。

---

## 快速开始

所有依赖管理与脚本执行均使用 [`uv`](https://docs.astral.sh/uv/)。若工作站同时配备 AMD 集成显卡与独立 Radeon 显卡，请设置 `HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0`（`Makefile`、`configs/train.sh` 与 `configs/eval.sh` 已默认配置）。

### 1. 安装依赖并编译原生 HIP 扩展

```bash
git clone https://github.com/mimicduo/MimicDuo-ROCm.git
cd MimicDuo-ROCm

# 安装 ROCm 6.4 版 PyTorch、Triton-ROCm、预编译 motrixgrad + motrixgrad-g1-rocm 二进制包与依赖
uv sync

# 编译 Wave32 HIP 神经网络算子动态库（mimicduo/nn/rocm_nn_ops.cu）
make build
# 等价显式编译命令：
# uv run mimicduo-build-nn --force

# 运行单元测试套件（40 项测试）
make test
```

若 ROCm 安装于非默认路径，可通过 `HIPCC=/path/to/hipcc` 或 `ROCM_PATH=/path/to/rocm` 指定编译器路径。

### 2. 准备数据、离线先验表与可选高速缓存

从 HuggingFace（`bones-studio/seed`）构建 129,514 条 BONES-SEED 标准目录，并直接构造（或从 `v0.1.0` Release 下载）经过指纹校验的离线先验采样表（完整说明见 [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md)）：

```bash
# 1. 下载并打包 129,514 条 BONES-SEED（需先执行 uv sync --extra data 并配置 HF_TOKEN）
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack \
  --data-dir data/raw/bones_seed \
  --out data/library/bones_seed_129514_compact.pt

# 2. 直接基于紧凑 .pt 构建离线先验表（或从 v0.1.0 Release 直接下载）
uv run scripts/build_prior_tables.py \
  --bones-pt data/library/bones_seed_129514_compact.pt \
  --out data/library/bones_seed_129514_prior_tables.pt
```

可选导出零拷贝内存映射缓存并预热 Triton 编译缓存：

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

### 3. 启动训练

内存映射缓存入口与紧凑 `.pt` 直接入口运行完全一致的训练配置：

```bash
# 方式 A：内存映射缓存（自动发现 MMAP_DIR 内的先验采样表）
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_rocm_s0 SEED=0 \
  bash configs/train.sh

# 方式 B：紧凑 .pt 文件 + 离线先验采样表
BONES_PT=/path/to/bones_seed_129514_compact.pt \
PRIOR_TABLES=/path/to/bones_seed_129514_prior_tables.pt \
OUT_DIR=runs/mimicduo_rocm_s0 SEED=0 \
  bash configs/train.sh

# 运行至 4,000 次更新验收里程碑
MMAP_DIR=/dev/shm/mimicduo_bones_cache OUT_DIR=runs/mimicduo_rocm_4k_s0 SEED=0 \
  bash configs/train.sh --iters 4000
```

查看全部训练参数：

```bash
uv run mimicduo-train --help
```

### 4. 评测与性能剖析

使用原生 MotrixGrad-HIP 在全部 129,514 条动作上运行确定性全库评测：

```bash
MMAP_DIR=/dev/shm/mimicduo_bones_cache \
CKPT=runs/mimicduo_rocm_s0/ckpt/ckpt_004000.pt \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh
```

运行与论文表 1 对齐的独立 MotrixGrad-HIP 引擎微基准或全流程 ROCm 训练性能剖析：

```bash
# 独立引擎微基准（4x5ms 与 2x10ms，W=512..16384）
uv run scripts/bench_engine.py \
  --mmap-dir /dev/shm/mimicduo_bones_cache \
  --worlds 512,1024,2048,4096,8192,16384 \
  --configs 4x5ms,2x10ms --runs 3

# 训练核函数剖析与 amd-smi 遥测
uv run scripts/bench_training.py \
  --mode rocm_profile --canonical --stage stage2_full \
  --bones-pt /path/to/bones_seed_129514_compact.pt
```

使用 `scripts/eval_sim2sim_gap.py` 进行跨仿真器逐动作一致性核验详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 仓库结构

```text
MimicDuo-ROCm/
├── mimicduo/
│   ├── engine/         # 转发至预编译 motrixgrad / motrixgrad-g1-rocm 二进制包的薄适配层
│   ├── data/           # 紧凑 .pt 与内存映射动作加载器、目录指纹与推力表
│   ├── nn/             # 对称策略/价值网络、Wave32 HIP 神经网络算子（rocm_nn_ops.cu）、TunableOp 配置与 NorMuon
│   ├── curriculum/     # 失败课程、增量全库筛查、连续状态流与离线先验
│   └── train/          # 训练配置、双视界 HIP 图训练闭环与命令行入口（mimicduo-train）
├── assets/             # 供跨仿真器评测与单元测试使用的 Unitree G1 MJCF 模型
├── wheels/             # 内置预编译 motrixgrad 与 motrixgrad-g1-rocm 二进制 wheel 及 SHA256SUMS.txt
├── configs/            # 标准 ROCm 启动脚本：train.sh 与 eval.sh
├── scripts/            # 数据准备、缓存预热、MotrixGrad-HIP 评测器、跨仿真核验、引擎与训练微基准工具
├── results/            # 129,514 条 BONES-SEED 标准目录指纹
├── tests/              # 引擎正确性、伴随梯度、对称等价性与课程逻辑单元测试
└── docs/               # ROCm 开发文档与论文配图
```

## 文档索引

| 文档 | 内容范围 |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | 基于 `uv` 的 ROCm 6.4+ 环境配置、原生 HIP 编译、BONES-SEED `.pt` 格式、目录指纹、离线先验表、高速缓存与预热。 |
| [docs/TRAINING.md](docs/TRAINING.md) | 标准单次运行训练规范：MotrixGrad-HIP 动力学、观测定义、双阶段窗口调度、优化器与 ROCm 调优开关。 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | 原生 MotrixGrad-HIP 129,514 条动作全库评测协议、指标定义与离线跨仿真器一致性核验。 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 代码结构映射、RDNA3 Wave32 MotrixGrad 与原生 HIP 神经网络设计、三流 HIP 图调度、对称分块与 ROCm 性能剖析。 |

---

## 引用

如果 MimicDuo 或 MimicDuo-ROCm 对你的研究有帮助，请引用：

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

## 许可证

本仓库基于 **MIT + NO CLAUDE License (MITNC-1.0)** 发布，完整条款见 [LICENSE](LICENSE)。
