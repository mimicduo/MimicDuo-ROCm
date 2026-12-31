#!/usr/bin/env python3
"""MimicDuo Training Microbenchmark & Profiling Suite (CUDA sm_89/sm_120 & AMD ROCm gfx1100).

Measures steady-state CUDA-Graph training iteration latency, sub-phase GPU event breakdown,
concurrent NVML clock/power/thermal telemetry, and optional Nsight Systems / Nsight Compute
capture ranges without modifying the MimicDuo training semantics (`mimicduo/train/runner.py`).

CLI examples:
  # Full Stage-1 & Stage-2 breakdown + MotrixGrad library screening timing -> JSON
  uv run scripts/bench_training.py --mode breakdown --stage both --iters 50 \
      --out results/training_breakdown.json

  # nsys timeline capture (graph_overlap OR per-kernel uncaptured OR exam)
  nsys profile --capture-range=cudaProfilerApi --trace=cuda,nvtx,osrt -o prof_graph \
      uv run scripts/bench_training.py --mode nsys --nsys-variant graph_overlap --iters 8
  nsys profile --capture-range=cudaProfilerApi --trace=cuda,nvtx,osrt -o prof_kern \
      uv run scripts/bench_training.py --mode nsys --nsys-variant kernels --iters 3

  # Targeted ncu capture (NVIDIA CUDA)
  ncu --profile-from-start off --clock-control none -k regex:g1_step -c 1 \
      uv run scripts/bench_training.py --mode ncu --ncu-target full_iter

  # AMD ROCm kernel profiler (top-30 HIP kernels + category breakdown + amd-smi telemetry)
  HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 uv run scripts/bench_training.py \
      --mode rocm_profile --stage stage2_full --iters 3 --bones-pt /path/to/bones.pt \
      --out results/rocm_profile.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mimicduo.engine.capsule_sc import DEFAULT_CAPSULE_BIN
from mimicduo.engine.sim import G1_NQ, G1_NU, G1_NV, _ptr
from mimicduo.engine.task_ops import BM_MBERR_DIM, DEFAULT_NABLA_BAKED, _BwdCtrlRmsArgs, _StepPackMuxArgs
from mimicduo.nn.fast_kernels import (
    _temp_adam_step_kernel,
    compute_actor_fail_penalty_grad,
    fill_sparse_goal_inplace,
)
from mimicduo.train.config import build_argparser as build_mimicduo_parser
from mimicduo.train.runner import MimicDuoTrainer


# ============================================================================
# Frozen Champion MimicDuo CLI Recipe (DO NOT alter semantics!)
# ============================================================================

def build_frozen_mimicduo_argv(
    *,
    bones_pt: str,
    out_dir: str,
    device: str = "cuda:0",
    seed: int = 0,
    mode: str = "graph_overlap",
    g1_model: str | None = None,
    sc_bin: str | None = None,
) -> list[str]:
    model_path = g1_model or str(DEFAULT_NABLA_BAKED)
    sc_path = sc_bin or str(DEFAULT_CAPSULE_BIN)
    return [
        "--out", str(out_dir),
        "--device", str(device),
        "--seed", str(seed),
        "--bones-pt", str(bones_pt),
        "--clips", "all",
        
        
        "--muon-steps", "3",
        
        "--obs-hist", "10",
        
        
        
        
        "--goal-enc-dim", "64",
        "--goal-enc-hidden", "512,256",
        "--actor-hidden-dims", "2048,1024,512,256",
        "--goal-offsets", "0,1,2,3,8,16,28,44",
        "--num-envs", "2048",
        "--horizon", "24",
        "--lr-actor", "5e-4",
        "--lr-critic", "5e-4",
        "--lr-actor-end", "3e-5",
        "--lr-critic-end", "3e-5",
        "--lr-decay-iters", "28000",
        "--g1-model", model_path,
        "--g1-dt", "0.005",
        "--g1-substeps", "4",
        "--g1-max-iters", "12",
        "--train-floor-friction", "0.3",
        
        
        
        
        "--sc-bin", sc_path,
        "--sc-body-floor", "0.0015",
        "--sc-body-margin", "0.008",
        "--sc-body-weight", "0.102",
        "--sc-leg-margin", "0.024",
        "--sc-leg-weight", "0.78",
        "--sc-project-soft-limits",
        "--sc-soft-limit-ratio", "0.9",
        "--w-q-track", "0.20",
        "--q-track-deadzone", "0.18",
        "--oracle-branch-frac", "0.35",
        "--oracle-hard-frac", "0.5",
        "--oracle-hard-frac-end", "0.85",
        "--reset-sampling", "failure_curriculum",
        "--fail-reset", "0.25",
        "--def-share", "0.75",
        "--review-share", "0.15",
        "--review-share-end", "0.45",
        "--reverse-share", "0.05",
        "--reverse-share-end", "0.2",
        "--stage2-real-falls-only",
        "--stage2-start-frac", "0.55",
        "--stage2-ramp-frac", "0.2",
        "--exam-start-s", "150",
        "--exam-every-s", "180",
        "--exam-every-s-stage2", "60",
        "--exam-width", "16384",
        "--exam-incremental",
        "--exam-near-thresh", "0.35",
        "--exam-rot-period", "8",
        "--frontier-share", "0.25",
        "--frontier-share-end", "0.50",
        "--frontier-win-frames", "50",
        "--hard-floor-q", "0.001",
        "--ema-stream-frac", "0.25",
        "--ema-stream-width", "2048",
        "--ema-stream-steps", "2",
        "--ema-stream-start-frac", "0.35",
        "--ema-stream-burn-in", "150",
        "--w-action-rate", "-0.10",
        
        "--fresh-mode", "at_start_unaliased",
        "--frame0-align-frac", "0.35",
        "--mid-pa-jitter", "0.35",
        "--mid-hist-from-ref",
        "--action-head-beta", "1.0",
        
        "--zero-init-critic-head",
        "--save-critic-in-wall-ckpt",
        
        "--critic-hidden", "384",
        "--v-updates", "4",
        "--v-batch-size", "4096",
        "--v-buf-iters", "2",
        "--tau", "0.05",
        "--actor-fail-penalty", "0.75",
        "--actor-fail-start-frac", "0.50",
        "--actor-fail-tau-z", "0.015",
        "--actor-fail-tau-g", "0.03",
    ]


# ============================================================================
# Statistics & GPU Clock / Power Telemetry
# ============================================================================

def summarize_samples(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    q10, q25, q50, q75, q90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "n": int(arr.size),
        "median_ms": round(float(q50), 4),
        "iqr_ms": round(float(q75 - q25), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std()), 4),
        "min_ms": round(float(arr.min()), 4),
        "p10_ms": round(float(q10), 4),
        "p90_ms": round(float(q90), 4),
        "max_ms": round(float(arr.max()), 4),
    }


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _parse_amdsmi_json(raw: str) -> Any:
    """Parse JSON from `amd-smi --json` stdout, ignoring any non-JSON preamble (e.g. /dev/kfd notices)."""
    idx_obj = raw.find("{")
    idx_arr = raw.find("[")
    candidates = [i for i in (idx_obj, idx_arr) if i >= 0]
    if not candidates:
        raise ValueError("No JSON object found in amd-smi output")
    start = min(candidates)
    return json.loads(raw[start:])


def _amdsmi_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        return _amdsmi_num(val.get("value"))
    if isinstance(val, str):
        s = val.strip()
        if not s or s.upper() == "N/A":
            return None
        try:
            return float(s.split()[0])
        except ValueError:
            return None
    return None


def _query_amdsmi_static(gpu_id: str) -> dict[str, Any]:
    out = subprocess.check_output(
        ["amd-smi", "static", "-g", str(gpu_id), "--json"],
        text=True,
        stderr=subprocess.DEVNULL,
        timeout=3.0,
    )
    data = _parse_amdsmi_json(out)
    items = data.get("gpu_data") if isinstance(data, dict) else data
    if not items or not isinstance(items, list):
        return {}
    g = items[0]
    asic = g.get("asic") or {}
    limit = g.get("limit") or {}
    ppt0 = limit.get("ppt0") or {}
    drv = g.get("driver") or {}
    board = g.get("board") or {}
    res: dict[str, Any] = {}
    if asic.get("market_name"):
        res["market_name"] = str(asic["market_name"])
    if asic.get("target_graphics_version"):
        res["target_graphics_version"] = str(asic["target_graphics_version"])
    if asic.get("num_compute_units") is not None:
        res["num_compute_units"] = int(asic["num_compute_units"])
    if board.get("product_name"):
        res["product_name"] = str(board["product_name"])
    if drv.get("version"):
        res["driver_version"] = str(drv["version"])
    plim = _amdsmi_num(ppt0.get("socket_power_limit")) or _amdsmi_num(ppt0.get("max_power_limit"))
    if plim is not None:
        res["power_limit_w"] = plim
    return res


def resolve_physical_gpu_id(torch_device: torch.device) -> str:
    idx = int(torch_device.index if torch_device.index is not None else 0)
    env_keys = (
        ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        if _is_rocm()
        else ("CUDA_VISIBLE_DEVICES",)
    )
    for key in env_keys:
        cvd = os.environ.get(key, "").strip()
        if cvd:
            parts = [p.strip() for p in cvd.split(",") if p.strip()]
            if idx < len(parts):
                return parts[idx]
    return str(idx)


class GpuTelemetrySampler:
    """Auto-detects AMD ROCm (`amd-smi metric/monitor`) vs NVIDIA CUDA (`nvidia-smi`) GPU telemetry."""

    def __init__(self, gpu_id: str, interval_s: float = 0.12, *, force_backend: str | None = None) -> None:
        self.gpu_id = str(gpu_id)
        self.interval_s = float(interval_s)
        self.backend = force_backend or ("rocm" if _is_rocm() else "cuda")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._rocm_power_limit_w: float | None = None
        if self.backend == "rocm":
            try:
                st = _query_amdsmi_static(self.gpu_id)
                self._rocm_power_limit_w = st.get("power_limit_w")
            except Exception:
                self._rocm_power_limit_w = None

    def _poll_once_cuda(self) -> dict[str, Any] | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_id}",
                    "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_event_reasons.active",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) < 7:
                return None
            return {
                "sm_mhz": float(parts[0]),
                "mem_mhz": float(parts[1]),
                "power_w": float(parts[2]),
                "power_limit_w": float(parts[3]),
                "temp_c": float(parts[4]),
                "gpu_util_pct": float(parts[5]),
                "throttle_mask": parts[6],
            }
        except Exception:
            return None

    def _poll_once_rocm(self) -> dict[str, Any] | None:
        # Primary: `amd-smi metric -g <id> -p -t -u -c -m --json`
        try:
            out = subprocess.check_output(
                ["amd-smi", "metric", "-g", self.gpu_id, "-p", "-t", "-u", "-c", "-m", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            data = _parse_amdsmi_json(out)
            items = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(items, list) and items:
                g = items[0]
                usage = g.get("usage") or {}
                pwr = g.get("power") or {}
                clk = g.get("clock") or {}
                temp = g.get("temperature") or {}
                mem_u = g.get("mem_usage") or {}

                gfx_clk = _amdsmi_num((clk.get("gfx_0") or {}).get("clk"))
                mem_clk = _amdsmi_num((clk.get("mem_0") or {}).get("clk"))
                socket_pwr = _amdsmi_num(pwr.get("socket_power"))
                temp_edge = _amdsmi_num(temp.get("edge"))
                temp_hot = _amdsmi_num(temp.get("hotspot"))
                temp_mem = _amdsmi_num(temp.get("mem"))
                gfx_util = _amdsmi_num(usage.get("gfx_activity"))
                vram_used = _amdsmi_num(mem_u.get("used_vram"))
                vram_total = _amdsmi_num(mem_u.get("total_vram"))
                throttle = str(pwr.get("throttle_status", "N/A"))

                if gfx_clk is not None or socket_pwr is not None:
                    return {
                        "sm_mhz": float(gfx_clk or 0.0),
                        "gfx_mhz": float(gfx_clk or 0.0),
                        "mem_mhz": float(mem_clk or 0.0),
                        "power_w": float(socket_pwr or 0.0),
                        "power_limit_w": float(self._rocm_power_limit_w or 0.0),
                        "temp_c": float(temp_hot if temp_hot is not None else (temp_edge or 0.0)),
                        "temp_edge_c": float(temp_edge or 0.0),
                        "temp_hotspot_c": float(temp_hot or 0.0),
                        "temp_mem_c": float(temp_mem or 0.0),
                        "gpu_util_pct": float(gfx_util or 0.0),
                        "vram_used_mb": float(vram_used or 0.0),
                        "vram_total_mb": float(vram_total or 0.0),
                        "throttle_mask": throttle,
                    }
        except Exception:
            pass

        # Fallback: `amd-smi monitor -p -t -u -m -v -g <id> -w 1 -i 1 --json`
        try:
            out = subprocess.check_output(
                ["amd-smi", "monitor", "-p", "-t", "-u", "-m", "-v", "-g", self.gpu_id, "-w", "1", "-i", "1", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            data = _parse_amdsmi_json(out)
            items = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(items, list) and items:
                g = items[0]
                gfx_clk = _amdsmi_num(g.get("gfx_clk")) or 0.0
                mem_clk = _amdsmi_num(g.get("mem_clk")) or 0.0
                pwr_w = _amdsmi_num(g.get("power_usage")) or 0.0
                pwr_cap = _amdsmi_num(g.get("power_cap")) or float(self._rocm_power_limit_w or 0.0)
                t_hot = _amdsmi_num(g.get("hotspot_temp"))
                t_edge = _amdsmi_num(g.get("edge_temp")) or 0.0
                t_mem = _amdsmi_num(g.get("mem_temp")) or 0.0
                util = _amdsmi_num(g.get("gfx")) or 0.0
                vram_used = _amdsmi_num(g.get("vram_used")) or 0.0
                vram_total = _amdsmi_num(g.get("vram_total")) or 0.0
                return {
                    "sm_mhz": float(gfx_clk),
                    "gfx_mhz": float(gfx_clk),
                    "mem_mhz": float(mem_clk),
                    "power_w": float(pwr_w),
                    "power_limit_w": float(pwr_cap),
                    "temp_c": float(t_hot if t_hot is not None else t_edge),
                    "temp_edge_c": float(t_edge),
                    "temp_hotspot_c": float(t_hot if t_hot is not None else t_edge),
                    "temp_mem_c": float(t_mem),
                    "gpu_util_pct": float(util),
                    "vram_used_mb": float(vram_used),
                    "vram_total_mb": float(vram_total),
                    "throttle_mask": "N/A",
                }
        except Exception:
            pass
        return None

    def _poll_once(self) -> dict[str, Any] | None:
        return self._poll_once_rocm() if self.backend == "rocm" else self._poll_once_cuda()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = self._poll_once()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            s = self._poll_once()
            if s is not None:
                self.samples.append(s)
        if not self.samples:
            return {}
        sm = [s["sm_mhz"] for s in self.samples]
        mem = [s["mem_mhz"] for s in self.samples]
        pw = [s["power_w"] for s in self.samples]
        tc = [s["temp_c"] for s in self.samples]
        ut = [s["gpu_util_pct"] for s in self.samples]
        masks = sorted({s["throttle_mask"] for s in self.samples})
        summary: dict[str, Any] = {
            "backend": self.backend,
            "n_samples": len(self.samples),
            "sm_clock_mhz": {
                "median": round(float(statistics.median(sm)), 1),
                "min": round(float(min(sm)), 1),
                "max": round(float(max(sm)), 1),
            },
            "mem_clock_mhz": {
                "median": round(float(statistics.median(mem)), 1),
                "min": round(float(min(mem)), 1),
                "max": round(float(max(mem)), 1),
            },
            "power_w": {
                "median": round(float(statistics.median(pw)), 1),
                "min": round(float(min(pw)), 1),
                "max": round(float(max(pw)), 1),
                "limit": round(float(self.samples[0]["power_limit_w"]), 1),
            },
            "temp_c_max": round(float(max(tc)), 1),
            "gpu_util_pct_median": round(float(statistics.median(ut)), 1),
            "throttle_masks": masks,
        }
        if self.backend == "rocm":
            summary["gfx_clock_mhz"] = summary["sm_clock_mhz"]
            summary["temp_edge_c_max"] = round(float(max(s["temp_edge_c"] for s in self.samples)), 1)
            summary["temp_hotspot_c_max"] = round(float(max(s["temp_hotspot_c"] for s in self.samples)), 1)
            summary["temp_mem_c_max"] = round(float(max(s["temp_mem_c"] for s in self.samples)), 1)
            summary["vram_used_mb_max"] = round(float(max(s["vram_used_mb"] for s in self.samples)), 1)
            summary["vram_total_mb"] = round(float(self.samples[0]["vram_total_mb"]), 1)
        return summary


def collect_system_info(dev: torch.device) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(dev)
    phys_id = resolve_physical_gpu_id(dev)
    rocm = _is_rocm()
    gcn_arch = str(getattr(props, "gcnArchName", "") or "").split(":")[0]
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "backend": "rocm" if rocm else "cuda",
        "gpu_name": props.name,
        "physical_gpu_id": phys_id,
        "compute_capability": f"{props.major}.{props.minor}",
        "arch": (gcn_arch or f"gfx{props.major}{props.minor}") if rocm else f"sm_{props.major}{props.minor}",
        "sm_count": int(props.multi_processor_count),
        "cu_count": int(props.multi_processor_count),
        "total_vram_gb": round(props.total_memory / 1e9, 2),
        "l2_cache_mb": round(props.L2_cache_size / (1024 * 1024), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hip_version": getattr(torch.version, "hip", None),
        "python_version": platform.python_version(),
    }
    try:
        import triton
        info["triton_version"] = triton.__version__
    except Exception:
        info["triton_version"] = None
    try:
        import warp
        info["warp_version"] = warp.__version__
    except Exception:
        info["warp_version"] = None

    if rocm:
        try:
            st = _query_amdsmi_static(phys_id)
            if st.get("market_name"):
                info["gpu_name"] = st["market_name"]
            if st.get("target_graphics_version"):
                info["arch"] = st["target_graphics_version"]
            if st.get("driver_version"):
                info["driver_version"] = st["driver_version"]
            if st.get("num_compute_units") is not None:
                info["wgp_count"] = int(props.multi_processor_count)
                info["cu_count"] = int(st["num_compute_units"])
            if st.get("power_limit_w") is not None:
                info["power_limit_w"] = float(st["power_limit_w"])
            # Query max GFX/MEM clocks from amd-smi metric
            out = subprocess.check_output(
                ["amd-smi", "metric", "-g", phys_id, "-c", "--json"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            data = _parse_amdsmi_json(out)
            items = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(items, list) and items:
                clk = (items[0].get("clock") or {})
                max_gfx = _amdsmi_num((clk.get("gfx_0") or {}).get("max_clk"))
                max_mem = _amdsmi_num((clk.get("mem_0") or {}).get("max_clk"))
                if max_gfx is not None:
                    info["max_sm_clock_mhz"] = max_gfx
                    info["max_gfx_clock_mhz"] = max_gfx
                if max_mem is not None:
                    info["max_mem_clock_mhz"] = max_mem
        except Exception:
            pass
    else:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={phys_id}",
                    "--query-gpu=driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            info["driver_version"] = parts[0]
            info["max_sm_clock_mhz"] = float(parts[1])
            info["max_mem_clock_mhz"] = float(parts[2])
            info["power_limit_w"] = float(parts[3])
        except Exception:
            pass
    return info


# ============================================================================
# Trainer Construction & Stage Activation (Stage 1 vs Stage 2 Full)
# ============================================================================

def create_frozen_trainer(
    *,
    bones_pt: str,
    device: str = "cuda:0",
    seed: int = 0,
    mode: str = "graph_overlap",
    ckpt_path: str | None = None,
    horizon: int | None = None,
    v_updates: int | None = None,
    prior_tables: str | None = None,
    canonical: bool = False,
) -> tuple[MimicDuoTrainer, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tmp_out = tempfile.mkdtemp(prefix="bench_mimicduo_")
    argv = build_frozen_mimicduo_argv(bones_pt=bones_pt, out_dir=tmp_out, device=device, seed=seed, mode=mode)
    if Path(bones_pt).is_dir():
        idx = argv.index("--bones-pt")
        argv[idx] = "--bones-mmap-dir"
    if canonical:
        argv += [
            "--num-atoms", "32",
            "--actor-pi-body",
            "--pi-skip", "3",
            "--pi-muon-in",
            "--pi-white", "0.2",
            "--pi-white-every", "10",
            "--pi-white-in-only",
            "--stage2-horizon", "0",
        ]
    if prior_tables:
        argv += [
            "--tier1-tables", str(prior_tables),
            "--tier1-moments-share", "0.30",
            "--tier1-postures-share", "0.15",
        ]
    if horizon is not None and int(horizon) > 0:
        argv += ["--horizon", str(int(horizon)), "--stage2-horizon", "0"]
    if v_updates is not None and int(v_updates) > 0:
        argv += ["--v-updates", str(int(v_updates)), "--early-v-updates", str(int(v_updates))]
    args = build_mimicduo_parser().parse_args(argv)
    t0 = time.perf_counter()
    tr = MimicDuoTrainer(args)
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location=tr.device, weights_only=False)
        if "actor" in ck:
            tr.actor_mod.load_state_dict(ck["actor"], strict=False)
            if tr.eval_actor_mod is not None and ck.get("eval_actor") is not None:
                tr.eval_actor_mod.load_state_dict(ck["eval_actor"], strict=False)
            tr.fast_actor.pack.sync_bf16_shadows()
        if "actor_obs_norm" in ck and ck["actor_obs_norm"] is not None and tr.actor_obs_norm is not None:
            tr.actor_obs_norm.load_state_dict(ck["actor_obs_norm"])
        if "critic" in ck and ck["critic"] is not None:
            tr.v_mod.load_state_dict(ck["critic"], strict=False)
            tr.target_v_mod.load_state_dict(ck["critic"], strict=False)
            if tr.fast_v is not None:
                tr.fast_v.pack.sync_bf16_shadows()
        if "critic_obs_norm" in ck and ck["critic_obs_norm"] is not None and tr.critic_obs_norm is not None:
            tr.critic_obs_norm.load_state_dict(ck["critic_obs_norm"])
    cap_s = tr.warmup_and_capture()
    init_plus_cap_s = time.perf_counter() - t0
    return tr, cap_s


def activate_stage1(tr: MimicDuoTrainer) -> dict[str, Any]:
    if tr.ema_stream is not None:
        tr.ema_stream.active = False
    tr._actor_fail_P_t.zero_()
    if tr.failure_curr is not None:
        tr.failure_curr.update_schedule(wall_s=10.0, current_iter=50, total_iters=16000)
        tr.failure_curr.refresh_caches(50)
    if tr.oracle_mgr is not None:
        tr.oracle_mgr.update_schedule(wall_s=10.0, stage2_start_frac=0.55, total_wall_s=2400.0)
    torch.cuda.synchronize(tr.device)
    return {
        "stage": "stage1",
        "ema_stream_active": bool(tr.ema_stream.active) if tr.ema_stream is not None else False,
        "risk_fail_P": float(tr._actor_fail_P_t.item()),
    }


def activate_stage2_full(
    tr: MimicDuoTrainer,
    *,
    run_exam: bool = True,
    warm_iters_before_exam: int = 10,
) -> dict[str, Any]:
    """Activate ALL Stage-2 components: EMAStream, risk_gated_fail_pen, Frontier, Oracle, Exam."""
    info: dict[str, Any] = {"stage": "stage2_full"}

    # Warm a few iters so oracle_pool & curriculum stats are non-empty
    for it in range(1, warm_iters_before_exam + 1):
        tr.step_iter(it)
    torch.cuda.synchronize(tr.device)

    # 1. Activate RealPhysicsEMAStream (burn_in=150)
    if tr.ema_stream is not None:
        burn_s = tr.ema_stream.burn_in(
            tr.fast_actor,
            tr.actor_obs_norm,
            steps=int(tr.args.ema_stream_burn_in),
            use_ema=True,
        )
        info["ema_stream_burn_in_s"] = round(float(burn_s), 4)
        info["ema_stream_vram_mb"] = round(tr.ema_stream.memory_bytes() / 1e6, 2)
        info["ema_stream_active"] = bool(tr.ema_stream.active)

    # 2. Activate risk_gated_fail_pen (P = 0.75)
    tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
    info["risk_fail_P"] = float(tr._actor_fail_P_t.item())

    # 3. Advance curriculum & oracle schedules into full Stage 2 (progress = 0.75 -> fully ramped!)
    if tr.failure_curr is not None:
        tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000, total_iters=16000)
        tr.failure_curr.refresh_caches(12000)
    if tr.oracle_mgr is not None:
        tr.oracle_mgr.update_schedule(wall_s=2000.0, stage2_start_frac=0.55, total_wall_s=2400.0)

    # 4. Run real G1CUDA Exam sweeps (Round 0 full 129k + Round 1 incremental margin-filtered!)
    if run_exam and tr.exam_runner is not None:
        tr.exam_runner.reset_exam_state()
        torch.cuda.synchronize(tr.device)
        t0 = time.perf_counter()
        ex0 = tr.exam_runner.run_exam(
            tr.actor_mod,
            tr.actor_obs_norm,
            carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
            oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
        )
        torch.cuda.synchronize(tr.device)
        t_ex0 = time.perf_counter() - t0
        ex0_st = (
            tr.failure_curr.observe_exam(
                ex0["bin_peak"],
                ex0["clip_risk"],
                ex0["clip_body_peak"],
                ex0["peak_frame"],
                fail_frame=ex0["fail_frame"],
                risk_thresh=float(tr.args.exam_risk_thresh),
                fall_boost=float(tr.args.exam_fall_boost),
            )
            if tr.failure_curr is not None
            else {}
        )
        if tr.failure_curr is not None:
            tr.failure_curr.refresh_caches(12000)

        # Round 1 incremental sweep
        torch.cuda.synchronize(tr.device)
        t1 = time.perf_counter()
        ex1 = tr.exam_runner.run_exam(
            tr.actor_mod,
            tr.actor_obs_norm,
            carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
            oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
        )
        torch.cuda.synchronize(tr.device)
        t_ex1 = time.perf_counter() - t1

        # Also benchmark a realistic Stage-2 incremental sweep (~20% clips swept: 12.5% rot + ~7.5% hard)
        # by recording exact clip count & time of both round0 and round1!
        info["exam_round0_full"] = {
            "wall_s": round(float(t_ex0), 4),
            "reported_exam_s": round(float(ex0["exam_s"]), 4),
            "n_swept_clips": int(ex0["n_swept_clips"]),
            "total_clips": int(tr.task.n_clips),
            "n_real_falls": int(ex0_st.get("n_real_falls", 0)),
            "n_frontier_clips": int(ex0_st.get("n_frontier_clips", 0)),
            "oracle_hard_pushed": int(ex0.get("oracle_hard_pushed", 0)),
            "oracle_carry_pushed": int(ex0.get("oracle_carry_pushed", 0)),
        }
        info["exam_round1_incremental"] = {
            "wall_s": round(float(t_ex1), 4),
            "reported_exam_s": round(float(ex1["exam_s"]), 4),
            "n_swept_clips": int(ex1["n_swept_clips"]),
            "total_clips": int(tr.task.n_clips),
            "incremental": bool(ex1.get("incremental", False)),
            "oracle_hard_pushed": int(ex1.get("oracle_hard_pushed", 0)),
            "oracle_carry_pushed": int(ex1.get("oracle_carry_pushed", 0)),
        }
    torch.cuda.synchronize(tr.device)
    return info


# ============================================================================
# Steady-State End-to-End Timing & Graph-Level A/B Ablations
# ============================================================================

def time_steady_state(
    tr: MimicDuoTrainer,
    *,
    warmup: int = 15,
    iters: int = 50,
    with_periodic_refresh: bool = False,
) -> dict[str, Any]:
    """Time steady-state iterations back-to-back with zero internal sync + NVML telemetry."""
    dev = tr.device
    phys_id = resolve_physical_gpu_id(dev)

    for i in range(warmup):
        tr.step_iter(1000 + i)
    torch.cuda.synchronize(dev)

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    tel = GpuTelemetrySampler(phys_id, interval_s=0.12)
    tel.start()
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for i in range(iters):
        ev_s[i].record()
        tr.step_iter(2000 + i)
        ev_e[i].record()
        if with_periodic_refresh and ((i + 1) % 10 == 0):
            torch.cuda.synchronize(dev)
            if tr.failure_curr is not None:
                tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000 + i, total_iters=16000)
                tr.failure_curr.refresh_caches(12000 + i)
            if tr.oracle_mgr is not None:
                tr.oracle_mgr.update_schedule(wall_s=2000.0, stage2_start_frac=0.55, total_wall_s=2400.0)
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    telemetry = tel.stop()

    ev_ms = [float(ev_s[i].elapsed_time(ev_e[i])) for i in range(iters)]
    wall_ms = 1000.0 * (t1 - t0) / max(iters, 1)
    return {
        "wall_ms_per_iter": round(wall_ms, 4),
        "total_wall_s": round(t1 - t0, 4),
        "iters": int(iters),
        "cuda_event_stats": summarize_samples(ev_ms),
        "telemetry": telemetry,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
    }


def _capture_and_time_graph(
    dev: torch.device,
    fn: Any,
    *,
    warmup_capture: int = 2,
    warmup_replay: int = 8,
    iters: int = 30,
) -> dict[str, Any]:
    """Capture `fn()` into a clean CUDA graph and time back-to-back replays."""
    torch.cuda.synchronize(dev)
    s_wu = torch.cuda.Stream(device=dev)
    s_wu.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_wu):
        for _ in range(warmup_capture):
            fn()
    torch.cuda.current_stream(dev).wait_stream(s_wu)
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(dev)

    for _ in range(warmup_replay):
        g.replay()
    torch.cuda.synchronize(dev)

    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for i in range(iters):
        ev_s[i].record()
        g.replay()
        ev_e[i].record()
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    ev_ms = [float(ev_s[i].elapsed_time(ev_e[i])) for i in range(iters)]
    del g
    return {
        "wall_ms_per_iter": round(1000.0 * (t1 - t0) / max(iters, 1), 4),
        "cuda_event_stats": summarize_samples(ev_ms),
    }


def measure_graph_ablations(tr: MimicDuoTrainer, *, iters: int = 30) -> dict[str, Any]:
    """Exact uninstrumented graph-level component deltas."""
    dev = tr.device
    out: dict[str, Any] = {}

    # 1. Production graph_overlap replay ONLY (no EMAStream outside graph)
    assert tr._graph is not None
    for _ in range(8):
        tr._graph.replay()
    torch.cuda.synchronize(dev)
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for i in range(iters):
        ev_s[i].record()
        tr._graph.replay()
        ev_e[i].record()
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    out["graph_overlap_only"] = {
        "wall_ms_per_iter": round(1000.0 * (t1 - t0) / iters, 4),
        "cuda_event_stats": summarize_samples([ev_s[i].elapsed_time(ev_e[i]) for i in range(iters)]),
    }

    # 2. Sequential graph (overlap_critic=False)
    out["graph_seq"] = _capture_and_time_graph(
        dev,
        lambda: tr.rollout_and_bwd(overlap_critic=False, apply_actor_step=True, apply_critic_step=True),
        iters=iters,
    )

    # 3. No-critic graph (rollout fwd + bwd + actor opt only)
    out["graph_no_critic"] = _capture_and_time_graph(
        dev,
        lambda: tr.rollout_and_bwd(overlap_critic=False, apply_actor_step=True, apply_critic_step=False),
        iters=iters,
    )

    # 4. No-critic, no-actor-step graph (rollout fwd + bwd only)
    out["graph_no_actor_opt_no_critic"] = _capture_and_time_graph(
        dev,
        lambda: tr.rollout_and_bwd(overlap_critic=False, apply_actor_step=False, apply_critic_step=False),
        iters=iters,
    )

    # 5. Critic-only graph (exactly what runs on stream_crit: 4x4096 SimBa + NorMuon + Polyak)
    if tr.fast_v is not None and tr.v_ring_cobs is not None:
        out["graph_critic_updates_only"] = _capture_and_time_graph(
            dev,
            lambda: tr._run_v_updates_from_ring(),
            iters=iters,
        )

    # 6. Eager (uncaptured) rollout_and_bwd(overlap_critic=False) for exact launch overhead comparison
    for _ in range(3):
        tr.rollout_and_bwd(overlap_critic=False)
    torch.cuda.synchronize(dev)
    n_eag = min(iters, 15)
    t0 = time.perf_counter()
    for _ in range(n_eag):
        tr.rollout_and_bwd(overlap_critic=False)
    torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    out["eager_seq_wall_ms"] = round(1000.0 * (t1 - t0) / n_eag, 4)

    # 7. RealPhysicsEMAStream.step() isolated (Eager as shipped vs CUDA-Graphed!)
    if tr.ema_stream is not None and tr.ema_stream.active:
        for _ in range(5):
            tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
        torch.cuda.synchronize(dev)
        ev_s2 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ev_e2 = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        t0 = time.perf_counter()
        for i in range(iters):
            ev_s2[i].record()
            tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
            ev_e2[i].record()
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        out["ema_stream_eager"] = {
            "wall_ms_per_iter": round(1000.0 * (t1 - t0) / iters, 4),
            "cuda_event_stats": summarize_samples([ev_s2[i].elapsed_time(ev_e2[i]) for i in range(iters)]),
        }
        # Capture EMAStream.step() into a CUDA graph to quantify eager launch overhead!
        out["ema_stream_graphed"] = _capture_and_time_graph(
            dev,
            lambda: tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True),
            iters=iters,
        )

    # 8. Periodic 10-iter curriculum/oracle refresh isolated
    if tr.failure_curr is not None:
        for _ in range(3):
            tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000, total_iters=16000)
            tr.failure_curr.refresh_caches(12000)
            if tr.oracle_mgr is not None:
                tr.oracle_mgr.update_schedule(wall_s=2000.0, stage2_start_frac=0.55, total_wall_s=2400.0)
        torch.cuda.synchronize(dev)
        n_ref = 20
        ref_ms: list[float] = []
        for i in range(n_ref):
            torch.cuda.synchronize(dev)
            ts = time.perf_counter()
            tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000 + i, total_iters=16000)
            tr.failure_curr.refresh_caches(12000 + i)
            if tr.oracle_mgr is not None:
                tr.oracle_mgr.update_schedule(wall_s=2000.0, stage2_start_frac=0.55, total_wall_s=2400.0)
            torch.cuda.synchronize(dev)
            ref_ms.append(1000.0 * (time.perf_counter() - ts))
        st_ref = summarize_samples(ref_ms)
        st_ref["amortized_10it_ms"] = round(st_ref["median_ms"] / 10.0, 4)
        out["periodic_refresh_10it"] = st_ref

    # Derived exact graph-level attribution
    g_ov = out["graph_overlap_only"]["cuda_event_stats"]["median_ms"]
    g_seq = out["graph_seq"]["cuda_event_stats"]["median_ms"]
    g_nc = out["graph_no_critic"]["cuda_event_stats"]["median_ms"]
    g_na = out["graph_no_actor_opt_no_critic"]["cuda_event_stats"]["median_ms"]
    g_cu = out.get("graph_critic_updates_only", {}).get("cuda_event_stats", {}).get("median_ms", 0.0)
    out["derived_deltas_ms"] = {
        "graph_overlap_ms": round(g_ov, 4),
        "graph_seq_ms": round(g_seq, 4),
        "critic_overlap_savings_ms": round(g_seq - g_ov, 4),
        "critic_total_in_seq_ms": round(g_seq - g_nc, 4),
        "critic_4x4096_isolated_ms": round(g_cu, 4),
        "critic_td_and_ring_ms": round((g_seq - g_nc) - g_cu, 4),
        "critic_unhidden_plus_contention_ms": round(g_ov - g_nc, 4),
        "actor_opt_normuon_ema_ms": round(g_nc - g_na, 4),
        "rollout_fwd_plus_bwd_ms": round(g_na, 4),
        "eager_vs_graph_seq_launch_gap_ms": round(out["eager_seq_wall_ms"] - g_seq, 4),
    }
    return out


# ============================================================================
# Fine-Grained Sub-Phase Breakdown (Event-Bracketed & NVTX-Annotated Mirror)
# ============================================================================

def _nvtx_supported() -> bool:
    return (not _is_rocm()) and hasattr(torch.cuda, "nvtx")


@contextmanager
def _nvtx_range(name: str, enabled: bool):
    active = bool(enabled and _nvtx_supported())
    if active:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if active:
            torch.cuda.nvtx.range_pop()


@torch.no_grad()
def run_instrumented_rollout_and_bwd(
    tr: MimicDuoTrainer,
    *,
    record_events: bool = True,
    use_nvtx: bool = False,
) -> dict[str, float]:
    """Exact semantic mirror of frozen MimicDuo `MimicDuoTrainer.rollout_and_bwd(overlap_critic=False)`.

    Queues all GPU kernels back-to-back with ZERO intermediate host syncs; records pre-allocated
    CUDA event pairs around every sub-phase (and/or NVTX ranges for `nsys`) and synchronizes
    ONCE at the very end to read exact GPU durations.
    """
    dev = tr.device
    w, h = tr.w, tr.h
    sim = tr.sim
    main_stream = torch.cuda.current_stream(dev)
    st = ctypes.c_void_p(main_stream.cuda_stream)
    scfg = sim._make_sim_cfg(w, record_tape=True)
    acfg = sim._make_adj_cfg(w)
    tcfg = sim._make_task_cfg()
    with_tp = 0
    gam = tr.gamma
    lam = tr.td_lambda

    pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    use_nvtx_eff = bool(use_nvtx and _nvtx_supported())

    @contextmanager
    def span(name: str):
        if use_nvtx_eff:
            torch.cuda.nvtx.range_push(name)
        if record_events:
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(main_stream)
            try:
                yield
            finally:
                e1.record(main_stream)
                pairs.append((name, e0, e1))
                if use_nvtx_eff:
                    torch.cuda.nvtx.range_pop()
        else:
            try:
                yield
            finally:
                if use_nvtx_eff:
                    torch.cuda.nvtx.range_pop()

    # 0a. Advance live state [H] -> [0]
    with span("pre_0a_advance_buffers"):
        tr.q_buf[0].copy_(tr.q_buf[h])
        tr.v_buf[0].copy_(tr.v_buf[h])
        tr.ws_buf[0].copy_(tr.ws_buf[h])
        tr.pa_buf[0].copy_(tr.pa_buf[h])
        tr.frame_buf[0].copy_(tr.frame_buf[h])
        tr.ep_buf[0].copy_(tr.ep_buf[h])
        tr.fresh_buf[0].copy_(tr.fresh_buf[h])
        tr.fric_buf[0].copy_(tr.fric_buf[h])
        tr.enc_buf[0].copy_(tr.enc_buf[h])
        tr.com_buf[0].copy_(tr.com_buf[h])
        tr.hist_buf[0].copy_(tr.hist_buf[h])
        tr.aobs_all[0].copy_(tr.aobs_all[h])
        tr.cobs_all[0].copy_(tr.cobs_all[h])

    # 0a.5 Oracle-WM Branch Injection
    if tr.oracle_mgr is not None:
        with span("pre_0a5_oracle_inject_and_obs"):
            br_valid = tr.oracle_mgr.inject_branch_starts_inplace(
                tr.q_buf[0], tr.v_buf[0], tr.ws_buf[0], tr.pa_buf[0], tr.frame_buf[0],
                ep_0=tr.ep_buf[0], fresh_0=tr.fresh_buf[0], hist_0=tr.hist_buf[0],
                fric_0=tr.fric_buf[0], enc_0=tr.enc_buf[0], com_0=tr.com_buf[0],
            )
            sl = tr.oracle_mgr.branch_slice
            bv2 = br_valid.unsqueeze(-1)
            bv3 = bv2.unsqueeze(-1)
            if tr.failure_curr is not None:
                n_br = tr.oracle_mgr.w_branch
                tr.failure_curr.env_from_start[sl].masked_fill_(br_valid, False)
                tr.failure_curr.env_rv_target[sl].masked_fill_(br_valid, -1)
                tr.failure_curr.env_rev_target[sl].masked_fill_(br_valid, -1)
            tr._obs_from_reset(
                tr.q_buf[0], tr.v_buf[0], tr.pa_buf[0], tr.frame_buf[0],
                tr.fric_buf[0], tr.enc_buf[0], tr.com_buf[0],
                tr.rst_prop_noisy, tr.rst_anc_a_noisy, tr.rst_hist_prop,
                tr.rst_aobs, tr.rst_cobs,
            )
            torch.where(bv3, tr.rst_hist_prop[sl], tr.hist_buf[0][sl], out=tr.hist_buf[0][sl])
            torch.where(bv2, tr.rst_aobs[sl], tr.aobs_all[0][sl], out=tr.aobs_all[0][sl])
            torch.where(bv2, tr.rst_cobs[sl], tr.cobs_all[0][sl], out=tr.cobs_all[0][sl])
            tr.oracle_mgr.restore_branch_obs_hist_inplace(tr.hist_buf[0], tr.aobs_all[0])

    # 0a.6 EMAStream BPTT Start Mixing
    if tr.ema_stream is not None:
        with span("pre_0a6_ema_overwrite_and_obs"):
            ema_over = tr.ema_stream.overwrite_bptt_starts(
                tr.ema_stream_frac, tr.q_buf[0], tr.v_buf[0], tr.frame_buf[0],
                tr.pa_buf[0], tr.hist_buf[0], tr.fresh_buf[0], horizon=h,
                rst_ws=tr.ws_buf[0], rst_ep=tr.ep_buf[0], rst_fric=tr.fric_buf[0],
                rst_enc=tr.enc_buf[0], rst_com=tr.com_buf[0], rst_aobs=tr.aobs_all[0],
                require_active=True,
            )
            if tr.failure_curr is not None:
                tr.failure_curr.env_from_start.masked_fill_(ema_over, True)
                tr.failure_curr.env_rv_target.masked_fill_(ema_over, -1)
                tr.failure_curr.env_rev_target.masked_fill_(ema_over, -1)
            tr._obs_from_reset(
                tr.q_buf[0], tr.v_buf[0], tr.pa_buf[0], tr.frame_buf[0],
                tr.fric_buf[0], tr.enc_buf[0], tr.com_buf[0],
                tr.rst_prop_noisy, tr.rst_anc_a_noisy, tr.rst_hist_prop,
                tr.rst_aobs, tr.rst_cobs,
            )
            torch.where(ema_over.unsqueeze(-1), tr.rst_cobs, tr.cobs_all[0], out=tr.cobs_all[0])

    # 0b. Reset Pool Sampling + Reset Obs & Mid-Hist-From-Ref
    with span("pre_0b_sample_reset_pool"):
        rst = tr._sample_reset_pool()
    with span("pre_0b_reset_obs_and_mid_hist"):
        tr._obs_from_reset(
            rst["q"], rst["v"], rst["prev_a"], tr.rst_frames,
            rst["friction"], rst["enc_bias"], rst["com"],
            tr.rst_prop_noisy, tr.rst_anc_a_noisy, tr.rst_hist_prop,
            tr.rst_aobs, tr.rst_cobs,
            mid_hist_mask=tr._mid_hist_mask if tr.mid_hist_from_ref else None,
        )
        rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
        rst_ep_i32 = rst["ep"].to(torch.int32)
        rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
        rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]

    # 1. Forward Differentiable Rollout (k = 0 .. H-1)
    tr._v5_rng_counter.add_(1)
    mb_ptr = _ptr(tr.mberr_post) if tr.mberr_post is not None else ctypes.c_void_p(0)
    for k in range(h):
        with span("fwd_obs_norm_and_noise"):
            tr.frame_pre_all[k].copy_(tr.frame_buf[k])
            if (k % tr.norm_stride) == 0:
                if tr.actor_obs_norm is not None:
                    tr.actor_obs_norm.update(tr.aobs_all[k])
                if tr.critic_obs_norm is not None:
                    tr.critic_obs_norm.update(tr.cobs_all[k])
            tr.eps_buf[k].normal_()

        with span("fwd_actor_mlp"):
            act_k, logp_k = tr.fast_actor.sample_fwd(
                tr.aobs_all[k], tr.eps_buf[k], tr.actor_ws[k],
                deterministic=False, use_snapshot=False,
            )
            tr.logp_all[k].copy_(logp_k)

        tape_k = sim._get_tape_buf(w, k, dev)
        with span("fwd_physics_v5"):
            rc = sim._lib.g1_launch_bones_step_kin_bm_v5_fwd(
                ctypes.byref(scfg), ctypes.byref(tcfg), with_tp,
                int(sim.residual_action), float(tr.action_range),
                int(tr.bones_lib.is_fp16),
                _ptr(act_k), _ptr(tr.q_buf[k]), _ptr(tr.v_buf[k]), _ptr(tr.ws_buf[k]),
                _ptr(tr.pa_buf[k]), _ptr(tr.fric_buf[k]), _ptr(tr.com_buf[k]), _ptr(tr.enc_buf[k]),
                _ptr(tr.bones_lib.ref), _ptr(tr.ref_last_i32),
                _ptr(tr.frame_buf[k]), _ptr(tr.fresh_buf[k]),
                _ptr(tr._bones_idx_cur), _ptr(tr._bones_idx_prev),
                _ptr(tr._bones_qpos[k]), _ptr(tr._bones_bpos[k]), _ptr(tr._bones_bquat[k]),
                _ptr(tr._bones_blin[k]), _ptr(tr._bones_bang[k]),
                0, _ptr(tape_k), int(sim.fwd_wpb),
                _ptr(tr.a_nm_buf[k]), _ptr(tr.ctrl_buf[k]), _ptr(tr.frame_post[k]),
                _ptr(tr.q_post[k]), _ptr(tr.v_post[k]), _ptr(tr.ws_post),
                _ptr(tr.rew_raw), _ptr(tr.term_f),
                _ptr(tr.prop_post), _ptr(tr.anc_post), _ptr(tr.rerr_post), mb_ptr, st,
            )
            if rc != 0:
                raise RuntimeError(f"bones_step_kin_bm_v5_fwd failed ({rc})")

        with span("fwd_pack_mux_v5"):
            pargs = _StepPackMuxArgs(
                num_worlds=w, obs_hist=tr.obs_hist, goal_steps=tr.task.goal_steps,
                aobs_dim=tr.task.actor_obs_dim, cobs_dim=tr.task.critic_obs_dim,
                anc_a_dim=tr.anc_a_dim, deployable=1,
                use_mberr=1, obs_noise=int(tr.obs_noise),
                step_salt=int(k * 7919 + 17),
                rng_counter=_ptr(tr._v5_rng_counter),
                prop_noise_lim=_ptr(tr._prop_noise_lim),
                anc_noise_lim=_ptr(tr._anc_a_noise_lim),
                q_post=_ptr(tr.q_post[k]), v_post=_ptr(tr.v_post[k]),
                ws_post=_ptr(tr.ws_post), a_nm=_ptr(tr.a_nm_buf[k]),
                rew_raw=_ptr(tr.rew_raw), term_f=_ptr(tr.term_f),
                prop_post=_ptr(tr.prop_post), anc_post=_ptr(tr.anc_post),
                rerr_post=_ptr(tr.rerr_post), mberr_post=mb_ptr,
                frame_post=_ptr(tr.frame_post[k]), ep_k=_ptr(tr.ep_buf[k]),
                max_ep_per_env=_ptr(tr.max_ep_per_env), ref_last=_ptr(tr.ref_last_i32),
                goal_feat=_ptr(tr.goal_feat), fric_k=_ptr(tr.fric_buf[k]),
                enc_k=_ptr(tr.enc_buf[k]), com_k=_ptr(tr.com_buf[k]),
                hist_k=_ptr(tr.hist_buf[k]),
                rst_q=_ptr(rst_q), rst_v=_ptr(rst_v), rst_pa=_ptr(rst_pa),
                rst_frame=_ptr(tr.rst_frames), rst_ep=_ptr(rst_ep_i32),
                rst_fresh=_ptr(rst_fresh_u8), rst_fric=_ptr(rst_fric),
                rst_enc=_ptr(rst_enc), rst_com=_ptr(rst_com),
                rst_prop_noisy=ctypes.c_void_p(0), rst_anc_noisy=ctypes.c_void_p(0),
                rst_hist=_ptr(tr.rst_hist_prop), rst_aobs=_ptr(tr.rst_aobs),
                rst_cobs=_ptr(tr.rst_cobs),
                out_rew=_ptr(tr.rew_all[k]), out_rew_pure=_ptr(tr.rew_pure_all[k]),
                out_term=_ptr(tr.term_all[k]), out_done=_ptr(tr.done_all[k]),
                out_trunc=_ptr(tr.trunc_all[k]), out_bad=_ptr(tr.bad_all[k]),
                out_cobs_post=_ptr(tr.cobs_H_raw) if k == h - 1 else ctypes.c_void_p(0),
                out_aobs_post=ctypes.c_void_p(0),
                out_prop_noisy_post=ctypes.c_void_p(0), out_anc_noisy_post=ctypes.c_void_p(0),
                next_q=_ptr(tr.q_buf[k + 1]), next_v=_ptr(tr.v_buf[k + 1]),
                next_ws=_ptr(tr.ws_buf[k + 1]), next_pa=_ptr(tr.pa_buf[k + 1]),
                next_frame=_ptr(tr.frame_buf[k + 1]), next_ep=_ptr(tr.ep_buf[k + 1]),
                next_fresh=_ptr(tr.fresh_buf[k + 1]), next_fric=_ptr(tr.fric_buf[k + 1]),
                next_enc=_ptr(tr.enc_buf[k + 1]), next_com=_ptr(tr.com_buf[k + 1]),
                next_prop_noisy=ctypes.c_void_p(0), next_anc_noisy=ctypes.c_void_p(0),
                next_hist=_ptr(tr.hist_buf[k + 1]), next_aobs=_ptr(tr.aobs_all[k + 1]),
                next_cobs=_ptr(tr.cobs_all[k + 1]),
                bones_ref=_ptr(tr.bones_lib.ref),
                bones_is_fp16=int(tr.bones_lib.is_fp16),
                obs_noise_start_env=0,
            )
            rc = sim._lib.g1_launch_pack_post_and_mux_v5(ctypes.byref(pargs), st)
            if rc != 0:
                raise RuntimeError(f"pack_post_and_mux_v5 failed ({rc})")

        if tr.task.has_sparse_goal_offsets:
            with span("fwd_sparse_goal_fill"):
                fill_sparse_goal_inplace(
                    tr.frame_buf[k + 1], tr.ref_last_i32, tr.goal_feat, tr.task.goal_offsets_i32,
                    aobs_buf=tr.aobs_all[k + 1], a_gref_off=tr._a_gref_off,
                    cobs_buf=tr.cobs_all[k + 1], c_gref_off=tr._c_gref_off,
                    q0=tr.task.q0,
                )
                if k == h - 1:
                    fill_sparse_goal_inplace(
                        tr.frame_post[k], tr.ref_last_i32, tr.goal_feat, tr.task.goal_offsets_i32,
                        cobs_buf=tr.cobs_H_raw, c_gref_off=tr._c_gref_off,
                        q0=tr.task.q0,
                    )

        with span("fwd_rew_norm"):
            tr.reward_normalizer.update_from_transitions(tr.rew_all[k], tr.done_all[k])

    # Post-rollout curriculum, oracle, SC, momentum aux
    if tr.failure_curr is not None:
        with span("post_curriculum_observe"):
            tr.failure_curr.observe_rollout_graph(
                tr.frame_pre_all[:h], tr.frame_post_all[:h],
                tr.q_post[:h], tr.v_post[:h], tr.a_nm_buf[:h],
                tr._bones_qpos[:h], tr.rew_pure_all[:h], tr.term_all[:h], tr.done_all[:h],
                tr.max_ep_per_env, tr.rst_from_start, tr.rst_rv_target,
                tr.rst_rev_target, tr.rst_rev_lead, tr.rst_max_ep,
            )

    if tr.oracle_mgr is not None:
        with span("post_oracle_observe"):
            tr.oracle_mgr.observe_online_rollout(
                tr.q_buf[:h], tr.v_buf[:h], tr.pa_buf[:h],
                tr.frame_pre_all[:h], tr.term_all[:h], tr.done_all[:h],
                hist_pre_h=tr.hist_buf[:h], frame_post_h=tr.frame_post_all[:h],
                q_post_h=tr.q_post[:h], v_post_h=tr.v_post[:h],
                pa_post_h=tr.a_nm_buf[:h], hist_post_h=tr.hist_buf[1 : h + 1],
                bones_lib=tr.bones_lib,
            )

    if tr.sc_cost is not None:
        with span("post_capsule_sc_fwd_bwd"):
            rc_sc = tr._sc_strided_fn(
                ctypes.c_void_p(tr.sc_cost._handle),
                int(h * w), _ptr(tr.q_post_all[:h]), int(G1_NQ), 7,
                _ptr(tr._bones_qpos), int(G1_NQ), 7, _ptr(tr._sc_bones_qr_idx[:h]),
                ctypes.byref(tr.sc_cost._cfg),
                _ptr(tr._sc_cost_all[:h]), _ptr(tr._sc_dq_all[:h]), st,
            )
            if rc_sc != 0:
                raise RuntimeError(f"capsule_sc_q_strided_fwd_bwd failed ({rc_sc})")
            tr.sc_cost_mean_out.copy_(tr._sc_cost_all[:h].mean() / tr.task.max_reward)

    with span("post_metrics_misc"):
        tr.rew_mean_out.copy_(tr.rew_pure_all[:h].mean() / tr.task.max_reward)
        tr.term_rate_out.copy_(tr.term_all[:h].float().mean())
        alpha_f = tr.alpha_t[0]
        rscale_f = tr.reward_normalizer.get_scale()

    # 2. Terminal Critic V(s_H) & dV/ds_H
    with span("bwd_terminal_critic_v_dv"):
        boot_H = (~tr.term_all[h - 1]) & (~tr.bad_all[h - 1])
        w_b = boot_H.float() * 0.5
        tr.boot_scale[0].copy_(w_b)
        tr.boot_scale[1].copy_(w_b)
        v_H_pair, d_cobs_H, _ = tr.fast_v.value_and_grad_input(
            tr.cobs_H_raw, None, tr.v_ws_H, use_target=True, use_snapshot=False, scale=tr.boot_scale
        )
        v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1])
        dc_sum = d_cobs_H.sum(dim=0)
        if tr.v_bound is not None:
            v_H_min = v_H_min.clamp(-tr.v_bound, tr.v_bound)
        tr.fast_actor.pack.zero_grad()
        tr.phys_w_sum.zero_()
        tr.gq.zero_()
        tr.gv.zero_()
        tr.gpa_next.zero_()
        tr.g_prop.copy_(dc_sum[:, :93]).mul_(gam)
        tr.g_anc.copy_(dc_sum[:, 93:102]).mul_(gam)
        tr.g_rerr.copy_(dc_sum[:, 102:106]).mul_(gam)
        if tr.g_mberr is not None:
            tr.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM]).mul_(gam)
        if tr.d_hist is not None:
            tr.d_hist.zero_()

    # 3. Reverse Horner BPTT (k = H-1 .. 0)
    gq_tot, gv_tot = sim._get_adj_tot_scratch(w, dev)
    gmb_ptr = _ptr(tr.g_mberr) if tr.g_mberr is not None else ctypes.c_void_p(0)
    ic_p = _ptr(tr._bones_idx_cur)
    ip_p = _ptr(tr._bones_idx_prev)

    for k in range(h - 1, -1, -1):
        with span("bwd_aux_and_risk_inject"):
            torch.mul((~tr.bad_all[k]).float(), rscale_f, out=tr.gr_k)
            if tr.sc_cost is not None and tr._sc_dq_all is not None:
                tr.gq[:, 7:36].add_(tr._sc_dq_all[k] * (-tr.gr_k).unsqueeze(-1))
            if tr.actor_fail_penalty > 0.0:
                compute_actor_fail_penalty_grad(
                    tr.q_post[k], tr._bones_qpos[k, :w],
                    P=tr._actor_fail_P_t,
                    z0=0.25, g0=0.80,
                    tau_z=tr.actor_fail_tau_z, tau_g=tr.actor_fail_tau_g,
                    weight=tr.gr_k, gq_accum=tr.gq,
                    quat_order="xyzw",
                )

        tape_k = sim._get_tape_buf(w, k, dev)
        rq_p = _ptr(tr._bones_qpos[k])
        rbp_p = _ptr(tr._bones_bpos[k])
        rbq_p = _ptr(tr._bones_bquat[k])
        rbl_p = _ptr(tr._bones_blin[k])
        rba_p = _ptr(tr._bones_bang[k])
        with span("bwd_physics_adjoint_v4"):
            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg), ctypes.byref(tcfg), with_tp,
                _ptr(tape_k), _ptr(tr.q_post[k]), _ptr(tr.v_post[k]),
                _ptr(tr.ctrl_buf[k]), _ptr(tr.a_nm_buf[k]), _ptr(tr.pa_buf[k]),
                _ptr(tr.fric_buf[k]), _ptr(tr.com_buf[k]),
                rq_p, rbp_p, rbq_p, rbl_p, rba_p,
                ic_p, ip_p, _ptr(tr.fresh_buf[k]),
                _ptr(tr.gq), _ptr(tr.gv), _ptr(tr.gr_k),
                _ptr(tr.g_prop), _ptr(tr.g_anc), _ptr(tr.g_rerr), gmb_ptr,
                _ptr(gq_tot), _ptr(gv_tot), _ptr(tr.gq_in), _ptr(tr.gv_in),
                _ptr(tr.gctrl), _ptr(tr.ga_bm), _ptr(tr.gpa_bm), int(sim.adj_wpb), st,
            )
            if rc != 0:
                raise RuntimeError(f"step_kin_bm_indexed_v4_bwd failed ({rc})")

        with span("bwd_ctrl_rms_v5"):
            bargs = _BwdCtrlRmsArgs(
                num_worlds=w, residual_action=int(sim.residual_action),
                has_gpa_next=int(k < h - 1), is_last_step=int(k == h - 1),
                do_sob_out=0, do_phys_out=1, write_clip_stats=0,
                action_range=float(tr.action_range), kappa=float(tr.kappa), gamma=float(gam),
                a_nm=_ptr(tr.a_nm_buf[k]), frame_post=ic_p,
                ref_qpos_table=rq_p, gctrl=_ptr(tr.gctrl),
                ga_bm=_ptr(tr.ga_bm),
                gpa_next=_ptr(tr.gpa_next) if (k < h - 1) else ctypes.c_void_p(0),
                term_k=_ptr(tr.term_all[k]), done_k=_ptr(tr.done_all[k]),
                trunc_k=_ptr(tr.trunc_all[k]), bad_k=_ptr(tr.bad_all[k]),
                alpha_ptr=_ptr(alpha_f),
                ok_phys=_ptr(tr.ok_phys), ok_suffix=ctypes.c_void_p(0),
                ga_out=_ptr(tr.ga_k), ga_phys_out=_ptr(tr.ga_phys_k),
                sob_ga_out=ctypes.c_void_p(0), sob_valid_out=ctypes.c_void_p(0),
                d_logp_out=_ptr(tr.d_logp_k), phys_w_sum=_ptr(tr.phys_w_sum),
                clip_stats=ctypes.c_void_p(0),
                row_sq=_ptr(tr._v5_row_sq), row_fin_all=_ptr(tr._v5_row_fin_all),
                row_fin_phys=_ptr(tr._v5_row_fin_phys), accum=_ptr(tr._v5_accum),
            )
            rc = sim._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
            if rc != 0:
                raise RuntimeError(f"bwd_ctrl_rms_v5 failed ({rc})")

        with span("bwd_actor_mlp_bwd"):
            tr.fast_actor.pack.g_fp32.mul_(gam)
            tr.fast_actor.sample_bwd(
                tr.ga_phys_k, tr.d_logp_k, tr.eps_buf[k], tr.actor_ws[k],
                deterministic=False, do_dw=True, d_obs_out=(tr.d_aobs_k if k > 0 else None), use_snapshot=False,
            )

        if k > 0:
            with span("bwd_prop_cotangents_v5"):
                rc = sim._lib.g1_launch_bwd_prop_cotangents_v5(
                    w, tr.obs_hist, tr.task.actor_obs_dim, 1,
                    int(tr.g_mberr is not None), float(gam),
                    _ptr(tr.done_all[k - 1]),
                    _ptr(tr.gq_in), _ptr(tr.gv_in), _ptr(tr.gpa_bm), _ptr(tr.d_aobs_k),
                    _ptr(tr.gq), _ptr(tr.gv), _ptr(tr.gpa_next),
                    _ptr(tr.d_hist) if tr.d_hist is not None else ctypes.c_void_p(0),
                    _ptr(tr.g_prop), _ptr(tr.g_anc), _ptr(tr.g_rerr),
                    _ptr(tr.g_mberr) if tr.g_mberr is not None else ctypes.c_void_p(0),
                    st,
                )
                if rc != 0:
                    raise RuntimeError(f"bwd_prop_cotangents_v5 failed ({rc})")

    # Actor Optimizer (NorMuon + Adam + Renorm + BF16 shadow + EMA Polyak + alpha Adam)
    with span("opt_actor_normuon_and_ema"):
        w_norm_const = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8)
        tr.phys_valid_out.copy_(tr.phys_w_sum / (w_norm_const * float(w)))
        eff_w = (tr.phys_w_sum / w_norm_const).clamp_min(1.0)
        tr.fast_actor.pack.g_fp32.mul_(-1.0 / eff_w)
        gn_raw = torch.linalg.norm(tr.fast_actor.pack.g_fp32)
        tr.phys_gnorm_out.copy_(gn_raw)
        bad_a = (~torch.isfinite(gn_raw)) | (tr.phys_w_sum < 0.5)
        if tr.actor_grad_clip > 0.0:
            clip_s = torch.clamp(tr.actor_grad_clip / (gn_raw + 1e-8), max=1.0)
            tr.fast_actor.pack.g_fp32.mul_(torch.where(bad_a, torch.zeros_like(clip_s), clip_s))
        tr.found_inf_a[0].copy_(bad_a.float())
        tr.fast_actor.pack.step(found_inf=tr.found_inf_a, do_renorm=True, do_polyak=True)
        tr.ent_mean_out[0].copy_(-tr.logp_all[:h].mean())
        _temp_adam_step_kernel[(1,)](
            tr.log_temp_t, tr.alpha_t, tr.ent_mean_out,
            tr.temp_m_t, tr.temp_v_t, tr.temp_step_t,
            tr.target_entropy,
            tr.args.lr_actor, tr.args.lr_actor, tr.args.lr_actor_end,
            tr.args.lr_warmup_iters, max(tr.args.lr_decay_iters, 1),
            num_warps=1,
        )

    # 4. Critic TD(lambda) Targets
    with span("crit_td_lambda_targets"):
        tr.v_next_all[h - 1].copy_(v_H_min)
        cobs_mid = tr.cobs_all[1:h].reshape((h - 1) * w, -1)
        v_ws_mid = tr.v_ws_mid if tr.v_ws_mid is not None else tr.fast_v.get_workspace((h - 1) * w, slot=41)
        v_mid_pair = tr.fast_v.forward_values(
            cobs_mid, None, v_ws_mid, use_target=True, use_snapshot=False
        )
        v_mid_min = torch.minimum(v_mid_pair[0], v_mid_pair[1]).view(h - 1, w)
        if tr.v_bound is not None:
            v_mid_min = v_mid_min.clamp(-tr.v_bound, tr.v_bound)
        tr.v_next_all[: h - 1].copy_(v_mid_min)
        g_next = tr.v_next_all[h - 1]
        td_ok = torch.ones((w,), dtype=torch.bool, device=dev)
        for k in range(h - 1, -1, -1):
            r_soft = tr.rew_all[k] * rscale_f - alpha_f * tr.logp_all[k]
            not_term = (~tr.term_all[k]).float()
            not_done = (~tr.done_all[k]).float()
            if k == h - 1:
                g_k = r_soft + gam * not_term * tr.v_next_all[k]
                ok_k = ~tr.bad_all[k]
            else:
                g_k = r_soft + gam * not_term * not_done * ((1.0 - lam) * tr.v_next_all[k] + lam * g_next)
                ok_k = (~tr.bad_all[k]) & (~tr.trunc_all[k]) & (tr.term_all[k] | td_ok)
            if tr.v_bound is not None:
                g_k = g_k.clamp(-tr.v_bound, tr.v_bound)
            tr.v_targ_all[k].copy_(g_k)
            tr.v_valid_all[k].copy_(ok_k.float())
            g_next = g_k
            td_ok = ok_k

    # 4b. Push ring + 4x4096 SimBa Critic updates (NorMuon + Polyak)
    with span("crit_push_ring_and_snap"):
        tr._push_v_ring()
        tr.fast_v.snapshot_target_for_sobolev()

    with span("crit_4x4096_simba_normuon"):
        tr._run_v_updates_from_ring()

    torch.cuda.synchronize(dev)
    totals: dict[str, float] = {}
    if record_events:
        for name, e0, e1 in pairs:
            totals[name] = totals.get(name, 0.0) + float(e0.elapsed_time(e1))
    return totals


def measure_subphase_breakdown(
    tr: MimicDuoTrainer,
    *,
    warmup: int = 3,
    iters: int = 12,
) -> dict[str, Any]:
    for _ in range(warmup):
        run_instrumented_rollout_and_bwd(tr, record_events=False, use_nvtx=False)

    per_phase: dict[str, list[float]] = {}
    for _ in range(iters):
        d = run_instrumented_rollout_and_bwd(tr, record_events=True, use_nvtx=False)
        for k, v in d.items():
            per_phase.setdefault(k, []).append(v)

    summary: dict[str, Any] = {}
    total_median = 0.0
    for k, vals in per_phase.items():
        st = summarize_samples(vals)
        summary[k] = st
        total_median += st["median_ms"]

    # Roll up into macro buckets (a)..(h)
    def _m(key: str) -> float:
        return summary.get(key, {}).get("median_ms", 0.0)

    macro = {
        "a_pre_rollout_reset_oracle_ema_ms": round(
            _m("pre_0a_advance_buffers")
            + _m("pre_0a5_oracle_inject_and_obs")
            + _m("pre_0a6_ema_overwrite_and_obs")
            + _m("pre_0b_sample_reset_pool")
            + _m("pre_0b_reset_obs_and_mid_hist"),
            4,
        ),
        "b_rollout_fwd_loop_24x_ms": round(
            _m("fwd_obs_norm_and_noise")
            + _m("fwd_actor_mlp")
            + _m("fwd_physics_v5")
            + _m("fwd_pack_mux_v5")
            + _m("fwd_sparse_goal_fill")
            + _m("fwd_rew_norm"),
            4,
        ),
        "c_post_rollout_curr_oracle_sc_ms": round(
            _m("post_curriculum_observe")
            + _m("post_oracle_observe")
            + _m("post_capsule_sc_fwd_bwd")
            + _m("post_metrics_misc"),
            4,
        ),
        "d_rollout_bwd_loop_24x_ms": round(
            _m("bwd_terminal_critic_v_dv")
            + _m("bwd_aux_and_risk_inject")
            + _m("bwd_physics_adjoint_v4")
            + _m("bwd_ctrl_rms_v5")
            + _m("bwd_actor_mlp_bwd")
            + _m("bwd_prop_cotangents_v5"),
            4,
        ),
        "e_actor_opt_normuon_ema_ms": round(_m("opt_actor_normuon_and_ema"), 4),
        "f_critic_td_and_4x4096_ms": round(
            _m("crit_td_lambda_targets")
            + _m("crit_push_ring_and_snap")
            + _m("crit_4x4096_simba_normuon"),
            4,
        ),
        "sum_all_subphases_ms": round(total_median, 4),
    }
    return {
        "subphases": summary,
        "macro_buckets": macro,
    }


def measure_graphed_subphases(tr: MimicDuoTrainer, *, iters: int = 25) -> dict[str, Any]:
    """Capture and time EVERY major sub-phase inside its own isolated CUDA Graph (ZERO host launch bias!)."""
    dev = tr.device
    w, h = tr.w, tr.h
    gam = tr.gamma
    lam = tr.td_lambda
    out: dict[str, Any] = {}

    def _cap(name: str, fn: Any) -> None:
        r = _capture_and_time_graph(dev, fn, warmup_capture=2, warmup_replay=6, iters=iters)
        out[name] = r["cuda_event_stats"]

    # 1. Actor MLP forward 24x (B=2048)
    def _fwd_actor_24():
        for k in range(h):
            tr.fast_actor.sample_fwd(tr.aobs_all[k], tr.eps_buf[k], tr.actor_ws[k], deterministic=False, use_snapshot=False)
    _cap("fwd_actor_mlp_24x", _fwd_actor_24)

    # 2. Actor MLP backward 24x (B=2048, incl. g_fp32.mul_(gam))
    def _bwd_actor_24():
        for k in range(h - 1, -1, -1):
            tr.fast_actor.pack.g_fp32.mul_(gam)
            tr.fast_actor.sample_bwd(
                tr.ga_phys_k, tr.d_logp_k, tr.eps_buf[k], tr.actor_ws[k],
                deterministic=False, do_dw=True, d_obs_out=(tr.d_aobs_k if k > 0 else None), use_snapshot=False,
            )
    _cap("bwd_actor_mlp_24x", _bwd_actor_24)

    # 3. Curriculum observe (2,358 graph nodes!)
    if tr.failure_curr is not None:
        _cap("post_curriculum_observe", lambda: tr.failure_curr.observe_rollout_graph(
            tr.frame_pre_all[:h], tr.frame_post_all[:h],
            tr.q_post[:h], tr.v_post[:h], tr.a_nm_buf[:h],
            tr._bones_qpos[:h], tr.rew_pure_all[:h], tr.term_all[:h], tr.done_all[:h],
            tr.max_ep_per_env, tr.rst_from_start, tr.rst_rv_target,
            tr.rst_rev_target, tr.rst_rev_lead, tr.rst_max_ep,
        ))

    # 4. Oracle observe (1,818 graph nodes!)
    if tr.oracle_mgr is not None:
        _cap("post_oracle_observe", lambda: tr.oracle_mgr.observe_online_rollout(
            tr.q_buf[:h], tr.v_buf[:h], tr.pa_buf[:h],
            tr.frame_pre_all[:h], tr.term_all[:h], tr.done_all[:h],
            hist_pre_h=tr.hist_buf[:h], frame_post_h=tr.frame_post_all[:h],
            q_post_h=tr.q_post[:h], v_post_h=tr.v_post[:h],
            pa_post_h=tr.a_nm_buf[:h], hist_post_h=tr.hist_buf[1 : h + 1],
            bones_lib=tr.bones_lib,
        ))

    # 5. Native Capsule SC (H*W=49152)
    if tr.sc_cost is not None:
        def _sc_fn():
            rc_sc = tr._sc_strided_fn(
                ctypes.c_void_p(tr.sc_cost._handle),
                int(h * w), _ptr(tr.q_post_all[:h]), int(G1_NQ), 7,
                _ptr(tr._bones_qpos), int(G1_NQ), 7, _ptr(tr._sc_bones_qr_idx[:h]),
                ctypes.byref(tr.sc_cost._cfg),
                _ptr(tr._sc_cost_all[:h]), _ptr(tr._sc_dq_all[:h]),
                ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
            )
            if rc_sc != 0:
                raise RuntimeError(f"capsule_sc_q_strided_fwd_bwd failed ({rc_sc})")
        _cap("post_capsule_sc_fwd_bwd", _sc_fn)

    # 7. Critic TD(lambda) targets (forward_values(47104) + 24-step reverse TD(lambda))
    if tr.fast_v is not None and tr.v_ws_mid is not None:
        def _td_fn():
            alpha_f = tr.alpha_t[0]
            rscale_f = tr.reward_normalizer.get_scale()
            cobs_mid = tr.cobs_all[1:h].reshape((h - 1) * w, -1)
            v_mid_pair = tr.fast_v.forward_values(cobs_mid, None, tr.v_ws_mid, use_target=True, use_snapshot=False)
            v_mid_min = torch.minimum(v_mid_pair[0], v_mid_pair[1]).view(h - 1, w).clamp(-tr.v_bound, tr.v_bound)
            tr.v_next_all[: h - 1].copy_(v_mid_min)
            g_next = tr.v_next_all[h - 1]
            td_ok = torch.ones((w,), dtype=torch.bool, device=dev)
            for k in range(h - 1, -1, -1):
                r_soft = tr.rew_all[k] * rscale_f - alpha_f * tr.logp_all[k]
                not_term = (~tr.term_all[k]).float()
                not_done = (~tr.done_all[k]).float()
                if k == h - 1:
                    g_k = r_soft + gam * not_term * tr.v_next_all[k]
                    ok_k = ~tr.bad_all[k]
                else:
                    g_k = r_soft + gam * not_term * not_done * ((1.0 - lam) * tr.v_next_all[k] + lam * g_next)
                    ok_k = (~tr.bad_all[k]) & (~tr.trunc_all[k]) & (tr.term_all[k] | td_ok)
                g_k = g_k.clamp(-tr.v_bound, tr.v_bound)
                tr.v_targ_all[k].copy_(g_k)
                tr.v_valid_all[k].copy_(ok_k.float())
                g_next = g_k
                td_ok = ok_k
        _cap("crit_td_lambda_targets", _td_fn)

    # 8. Terminal critic V(s_H) & dV/ds_H
    if tr.fast_v is not None and tr.v_ws_H is not None:
        _cap("bwd_terminal_critic_v_dv", lambda: tr.fast_v.value_and_grad_input(
            tr.cobs_H_raw, None, tr.v_ws_H, use_target=True, use_snapshot=False, scale=tr.boot_scale
        ))

    # 9. Actor Optimizer (NorMuon + Adam + Renorm + BF16 + EMA) — restore weights afterwards!
    w_a_bak = tr.fast_actor.pack.w_fp32.clone()
    t_a_bak = tr.fast_actor.pack.tgt_fp32.clone()
    m_a_bak = tr.fast_actor.pack.m_fp32.clone()
    v_a_bak = tr.fast_actor.pack.v_fp32.clone()
    st_a_bak = tr.fast_actor.pack.step_t.clone()
    _cap("opt_actor_normuon_and_ema", lambda: tr.fast_actor.pack.step(
        found_inf=tr.found_inf_a, do_renorm=True, do_polyak=True
    ))
    tr.fast_actor.pack.w_fp32.copy_(w_a_bak)
    tr.fast_actor.pack.tgt_fp32.copy_(t_a_bak)
    tr.fast_actor.pack.m_fp32.copy_(m_a_bak)
    tr.fast_actor.pack.v_fp32.copy_(v_a_bak)
    tr.fast_actor.pack.step_t.copy_(st_a_bak)
    tr.fast_actor.pack.sync_bf16_shadows()

    # 10. Sparse goal fill 24x
    if tr.task.has_sparse_goal_offsets:
        def _sgoal_fn():
            for k in range(h):
                fill_sparse_goal_inplace(
                    tr.frame_buf[k + 1], tr.ref_last_i32, tr.goal_feat, tr.task.goal_offsets_i32,
                    aobs_buf=tr.aobs_all[k + 1], a_gref_off=tr._a_gref_off,
                    cobs_buf=tr.cobs_all[k + 1], c_gref_off=tr._c_gref_off,
                    q0=tr.task.q0,
                )
        _cap("fwd_sparse_goal_fill_24x", _sgoal_fn)

    # 11. Pre-rollout reset pool + reset obs + mid_hist_from_ref
    def _pre_reset_fn():
        rst = tr._sample_reset_pool()
        tr._obs_from_reset(
            rst["q"], rst["v"], rst["prev_a"], tr.rst_frames,
            rst["friction"], rst["enc_bias"], rst["com"],
            tr.rst_prop_noisy, tr.rst_anc_a_noisy, tr.rst_hist_prop,
            tr.rst_aobs, tr.rst_cobs,
            mid_hist_mask=tr._mid_hist_mask if tr.mid_hist_from_ref else None,
        )
    _cap("pre_0b_reset_pool_and_obs", _pre_reset_fn)

    return out


# ============================================================================
# Modes: breakdown, nsys, ncu, ab_bench
# ============================================================================

def run_mode_breakdown(args: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device(args.device)
    sys_info = collect_system_info(dev)
    tr, cap_s = create_frozen_trainer(
        bones_pt=args.bones_pt,
        device=args.device,
        seed=args.seed,
        mode="graph_overlap",
        ckpt_path=args.ckpt,
        horizon=getattr(args, "horizon", None),
        v_updates=getattr(args, "v_updates", None),
        prior_tables=getattr(args, "prior_tables", None),
        canonical=bool(getattr(args, "canonical", False)),
    )

    result: dict[str, Any] = {
        "system": sys_info,
        "model_dims": {
            "num_envs": tr.w,
            "horizon": tr.h,
            "actor_obs_dim": tr.task.actor_obs_dim,
            "critic_obs_dim": tr.task.critic_obs_dim,
            "action_dim": tr.task.action_dim,
            "n_clips": tr.task.n_clips,
            "n_frames": tr.task.n_frames,
            "actor_params": int(tr.fast_actor.pack.total),
            "critic_params": int(tr.fast_v.pack.total) if tr.fast_v is not None else 0,
            "actor_muon_groups": [
                {"shape": list(shp), "count": len(idxs)} for shp, idxs in tr.fast_actor.pack._muon_groups
            ],
            "critic_muon_groups": [
                {"shape": list(shp), "count": len(idxs)} for shp, idxs in tr.fast_v.pack._muon_groups
            ] if tr.fast_v is not None else [],
            "initial_capture_s": round(cap_s, 3),
        },
        "stages": {},
    }

    stages_to_run = ["stage1", "stage2_full"] if args.stage == "both" else [args.stage]
    for st_name in stages_to_run:
        print(f"\n=== [Training Breakdown] Running {st_name} on {sys_info['gpu_name']} ({sys_info['arch']}) ===", flush=True)
        if st_name == "stage1":
            st_meta = activate_stage1(tr)
        else:
            st_meta = activate_stage2_full(tr, run_exam=(not args.skip_exam))

        ss_pure = time_steady_state(tr, warmup=args.warmup, iters=args.iters, with_periodic_refresh=False)
        ss_full = time_steady_state(tr, warmup=5, iters=args.iters, with_periodic_refresh=True)
        abl = measure_graph_ablations(tr, iters=min(args.iters, 30))
        gsub = measure_graphed_subphases(tr, iters=min(args.iters, 25))
        sub = measure_subphase_breakdown(tr, warmup=3, iters=min(args.iters, 12))

        # Compute Exam amortization if available
        exam_amort: dict[str, Any] = {}
        iter_ms_eff = ss_full["wall_ms_per_iter"]
        if "exam_round0_full" in st_meta:
            ex0_s = st_meta["exam_round0_full"]["wall_s"]
            ex1_s = st_meta["exam_round1_incremental"]["wall_s"]
            # Fraction of wall clock spent in exam if running every 180s (Stage 1) or 60s (Stage 2)
            # In a cycle of (cadence_s + ex_s), exam takes ex_s / (cadence_s + ex_s) of total wall clock,
            # equivalent to adding (ex_s / cadence_s) * iter_ms_eff ms per training iter!
            exam_amort = {
                "stage1_180s_full_exam_pct_wall": round(100.0 * ex0_s / (180.0 + ex0_s), 2),
                "stage1_180s_full_exam_equiv_ms_per_iter": round((ex0_s / 180.0) * iter_ms_eff, 3),
                "stage2_60s_inc_exam_pct_wall": round(100.0 * ex1_s / (60.0 + ex1_s), 2),
                "stage2_60s_inc_exam_equiv_ms_per_iter": round((ex1_s / 60.0) * iter_ms_eff, 3),
                "stage2_60s_full_exam_pct_wall": round(100.0 * ex0_s / (60.0 + ex0_s), 2),
                "stage2_60s_full_exam_equiv_ms_per_iter": round((ex0_s / 60.0) * iter_ms_eff, 3),
            }

        st_out = {
            "meta": st_meta,
            "steady_state_pure_step_iter": ss_pure,
            "steady_state_full_loop_10it_sync": ss_full,
            "graph_ablations": abl,
            "graphed_subphases": gsub,
            "subphase_breakdown_uncaptured": sub,
            "exam_amortization": exam_amort,
        }
        result["stages"][st_name] = st_out

        # Concise console summary
        print(
            f"[{st_name}] pure_step_iter={ss_pure['wall_ms_per_iter']:.2f} ms/it "
            f"(med={ss_pure['cuda_event_stats']['median_ms']:.2f}, IQR={ss_pure['cuda_event_stats']['iqr_ms']:.2f}) | "
            f"full_10it_loop={ss_full['wall_ms_per_iter']:.2f} ms/it | "
            f"graph_ov={abl['derived_deltas_ms']['graph_overlap_ms']:.2f} | "
            f"graph_seq={abl['derived_deltas_ms']['graph_seq_ms']:.2f} | "
            f"no_crit={abl['derived_deltas_ms']['rollout_fwd_plus_bwd_ms'] + abl['derived_deltas_ms']['actor_opt_normuon_ema_ms']:.2f} | "
            f"actor_opt={abl['derived_deltas_ms']['actor_opt_normuon_ema_ms']:.2f} | "
            f"crit_4x4096={abl['derived_deltas_ms']['critic_4x4096_isolated_ms']:.2f} | "
            f"SM_clk={ss_pure['telemetry'].get('sm_clock_mhz', {}).get('median', 0)}MHz "
            f"pwr={ss_pure['telemetry'].get('power_w', {}).get('median', 0)}W",
            flush=True,
        )
        print("  CUDA-Graph-captured isolated subphases (zero host-launch bias, median ms):", flush=True)
        for k, v in sorted(gsub.items(), key=lambda kv: -kv[1]["median_ms"]):
            print(f"    {k:34s}: {v['median_ms']:7.3f} ms (IQR={v['iqr_ms']:.3f})", flush=True)
        if "ema_stream_eager" in abl:
            print(
                f"    {'ema_stream_eager (outside graph)':34s}: {abl['ema_stream_eager']['wall_ms_per_iter']:7.3f} ms "
                f"(graphed={abl['ema_stream_graphed']['wall_ms_per_iter']:.3f} ms)",
                flush=True,
            )
        if "periodic_refresh_10it" in abl:
            print(
                f"    {'periodic_refresh_10it (amort/10)':34s}: {abl['periodic_refresh_10it']['amortized_10it_ms']:7.3f} ms "
                f"(raw={abl['periodic_refresh_10it']['median_ms']:.2f} ms)",
                flush=True,
            )
        if exam_amort:
            print(
                f"    {'exam_round0_full':34s}: {st_meta['exam_round0_full']['wall_s']:.2f} s "
                f"({st_meta['exam_round0_full']['n_swept_clips']} clips, Stage1-180s={exam_amort['stage1_180s_full_exam_pct_wall']}%)",
                flush=True,
            )
            print(
                f"    {'exam_round1_incremental':34s}: {st_meta['exam_round1_incremental']['wall_s']:.2f} s "
                f"({st_meta['exam_round1_incremental']['n_swept_clips']} clips, Stage2-60s={exam_amort['stage2_60s_inc_exam_pct_wall']}%)",
                flush=True,
            )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\n[Training Breakdown] Saved -> {out_p}", flush=True)
    return result


def run_mode_nsys(args: argparse.Namespace) -> None:
    """Clean cudaProfilerApi capture window for nsys (ZERO --cuda-graph-trace=node hang)."""
    if _is_rocm():
        raise RuntimeError(
            "--mode nsys requires NVIDIA CUDA (`cudaProfilerStart`/NVTX). "
            "On AMD ROCm, use `--mode rocm_profile` or `--mode breakdown` instead."
        )
    dev = torch.device(args.device)
    tr, _ = create_frozen_trainer(
        bones_pt=args.bones_pt,
        device=args.device,
        seed=args.seed,
        mode="graph_overlap",
        ckpt_path=args.ckpt,
    )
    if args.stage == "stage1":
        activate_stage1(tr)
    else:
        activate_stage2_full(tr, run_exam=(not args.skip_exam))

    # Warmup outside profiler window
    for i in range(args.warmup):
        tr.step_iter(1000 + i)
    if args.nsys_variant == "kernels":
        for _ in range(2):
            run_instrumented_rollout_and_bwd(tr, record_events=False, use_nvtx=False)
    torch.cuda.synchronize(dev)

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    try:
        if args.nsys_variant == "graph_overlap":
            for i in range(args.iters):
                with _nvtx_range(f"iter_{i:02d}", True):
                    if tr.ema_stream is not None and tr.ema_stream.active:
                        with _nvtx_range("ema_stream_step", True):
                            tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
                    with _nvtx_range("graph_overlap_replay", True):
                        tr._graph.replay()
                    if (i + 1) % 10 == 0 or (i == args.iters - 1):
                        with _nvtx_range("periodic_sync_refresh", True):
                            torch.cuda.synchronize(dev)
                            if tr.failure_curr is not None:
                                tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000 + i, total_iters=16000)
                                tr.failure_curr.refresh_caches(12000 + i)
                            if tr.oracle_mgr is not None:
                                tr.oracle_mgr.update_schedule(wall_s=2000.0, stage2_start_frac=0.55, total_wall_s=2400.0)
        elif args.nsys_variant == "kernels":
            for i in range(args.iters):
                with _nvtx_range(f"kern_iter_{i:02d}", True):
                    if tr.ema_stream is not None and tr.ema_stream.active:
                        with _nvtx_range("ema_stream_step", True):
                            tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
                    run_instrumented_rollout_and_bwd(tr, record_events=False, use_nvtx=True)
                    if i == args.iters - 1 and tr.failure_curr is not None:
                        with _nvtx_range("periodic_refresh", True):
                            tr.failure_curr.update_schedule(wall_s=2000.0, current_iter=12000 + i, total_iters=16000)
                            tr.failure_curr.refresh_caches(12000 + i)
        elif args.nsys_variant == "exam":
            with _nvtx_range("g1cuda_exam_incremental", True):
                tr.exam_runner.run_exam(
                    tr.actor_mod,
                    tr.actor_obs_norm,
                    carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
                    oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
                )
        torch.cuda.synchronize(dev)
    finally:
        cudart.cudaProfilerStop()
    print(f"[nsys] Finished variant={args.nsys_variant} iters={args.iters}", flush=True)


def run_mode_ncu(args: argparse.Namespace) -> None:
    """Isolated single-window cudaProfilerApi driver for `ncu --profile-from-start off`."""
    if _is_rocm():
        raise RuntimeError(
            "--mode ncu requires NVIDIA CUDA (`cudaProfilerStart`). "
            "On AMD ROCm, use `--mode rocm_profile` or `--mode breakdown` instead."
        )
    dev = torch.device(args.device)
    tr, _ = create_frozen_trainer(
        bones_pt=args.bones_pt,
        device=args.device,
        seed=args.seed,
        mode="eager",
        ckpt_path=args.ckpt,
    )
    if args.stage == "stage1":
        activate_stage1(tr)
    else:
        activate_stage2_full(tr, run_exam=False)

    # Warmup 2 uncaptured iters to ensure all JITs / Triton / Warp caches are warm
    for _ in range(2):
        run_instrumented_rollout_and_bwd(tr, record_events=False, use_nvtx=False)
    torch.cuda.synchronize(dev)

    cudart = torch.cuda.cudart()
    cudart.cudaProfilerStart()
    try:
        tgt = args.ncu_target
        if tgt == "full_iter":
            if tr.ema_stream is not None and tr.ema_stream.active:
                tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
            run_instrumented_rollout_and_bwd(tr, record_events=False, use_nvtx=False)
        elif tgt == "capsule_sc":
            rc_sc = tr._sc_strided_fn(
                ctypes.c_void_p(tr.sc_cost._handle),
                int(tr.h * tr.w), _ptr(tr.q_post_all[: tr.h]), int(G1_NQ), 7,
                _ptr(tr._bones_qpos), int(G1_NQ), 7, _ptr(tr._sc_bones_qr_idx[: tr.h]),
                ctypes.byref(tr.sc_cost._cfg),
                _ptr(tr._sc_cost_all[: tr.h]), _ptr(tr._sc_dq_all[: tr.h]),
                ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream),
            )
            if rc_sc != 0:
                raise RuntimeError(f"capsule_sc_q_strided_fwd_bwd failed ({rc_sc})")
        elif tgt == "normuon_actor":
            tr.fast_actor.pack.step(found_inf=tr.found_inf_a, do_renorm=True, do_polyak=True)
        elif tgt == "critic_upd":
            tr._run_v_updates_from_ring()
        elif tgt == "actor_fwd":
            tr.fast_actor.sample_fwd(tr.aobs_all[0], tr.eps_buf[0], tr.actor_ws[0], deterministic=False, use_snapshot=False)
        elif tgt == "actor_bwd":
            tr.fast_actor.sample_bwd(tr.ga_phys_k, tr.d_logp_k, tr.eps_buf[0], tr.actor_ws[0], deterministic=False, do_dw=True, d_obs_out=tr.d_aobs_k, use_snapshot=False)
        elif tgt == "ema_stream":
            tr.ema_stream.step(tr.fast_actor, tr.actor_obs_norm, use_ema=True)
        else:
            raise ValueError(f"Unknown --ncu-target={tgt!r}")
        torch.cuda.synchronize(dev)
    finally:
        cudart.cudaProfilerStop()
    print(f"[ncu] Finished target={args.ncu_target}", flush=True)


def run_mode_ab_bench(args: argparse.Namespace) -> dict[str, Any]:
    """Interleaved ABBA benchmark comparing graph_overlap vs graph_seq."""
    dev = torch.device(args.device)
    sys_info = collect_system_info(dev)
    tr, _ = create_frozen_trainer(
        bones_pt=args.bones_pt,
        device=args.device,
        seed=args.seed,
        mode="graph_overlap",
        ckpt_path=args.ckpt,
    )
    if args.stage == "stage1":
        activate_stage1(tr)
    else:
        activate_stage2_full(tr, run_exam=False)

    # Capture A (graph_overlap) and B (graph_seq)
    g_a = tr._graph
    s_wu = torch.cuda.Stream(device=dev)
    s_wu.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_wu):
        for _ in range(2):
            tr.rollout_and_bwd(overlap_critic=False)
    torch.cuda.current_stream(dev).wait_stream(s_wu)
    torch.cuda.synchronize(dev)
    g_b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b):
        tr.rollout_and_bwd(overlap_critic=False)
    torch.cuda.synchronize(dev)

    trials: dict[str, list[float]] = {"A_graph_overlap": [], "B_graph_seq": []}
    order = ["A_graph_overlap", "B_graph_seq", "B_graph_seq", "A_graph_overlap"]
    phys_id = resolve_physical_gpu_id(dev)
    tel = GpuTelemetrySampler(phys_id, interval_s=0.12)
    tel.start()
    for name in order:
        g = g_a if name.startswith("A_") else g_b
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(dev)
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        eve = [torch.cuda.Event(enable_timing=True) for _ in range(args.iters)]
        for i in range(args.iters):
            evs[i].record()
            g.replay()
            eve[i].record()
        torch.cuda.synchronize(dev)
        trials[name].extend(float(evs[i].elapsed_time(eve[i])) for i in range(args.iters))
    telemetry = tel.stop()

    res = {
        "system": sys_info,
        "stage": args.stage,
        "abba_results": {k: summarize_samples(v) for k, v in trials.items()},
        "telemetry": telemetry,
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    return res


def _classify_gpu_kernel(name: str) -> str:
    """Categorize GPU kernel name into profiling buckets (Physics/Adjoint/V5, GEMM/hipBLAS, Triton, CapsuleSC, PyTorch, Mem/Other)."""
    low = name.lower()
    if "capsule" in low:
        return "CapsuleSC"
    if any(
        tok in low
        for tok in (
            "k_g1_",
            "g1_forward",
            "g1_adjoint",
            "g1_kin",
            "k_step_",
            "k_bm_",
            "k_bones_",
            "k_bwd_ctrl",
            "k_ctrl_of",
            "step_pack_mux",
            "bones_materialize",
            "bm_obs_rew",
            "g1_nablamimic",
            "step_v5::",
            "bm_task::",
            "bones_fk::",
        )
    ):
        return "Physics/Adjoint/V5"
    if any(
        tok in low
        for tok in (
            "cijk_",
            "rocblas",
            "hipblas",
            "gemm",
            "cutlass",
            "cublas",
            "nvjet",
            "ck::tensor_operation",
            "tensile",
        )
    ):
        return "GEMM/hipBLAS"
    if any(
        tok in low
        for tok in (
            "triton",
            "hadamard",
            "normuon",
            "sym_",
            "unit_ln",
            "unit_rms",
            "fused_",
            "hl_gauss",
            "obs_norm",
            "_exam_",
            "pi_body",
            "k_obs_",
            "k_reset_",
            "_fill_sparse_goal",
            "_flat_bf16",
            "_polyak",
        )
    ) or ("::" not in low and low.endswith("_kernel")):
        return "Triton"
    if any(tok in low for tok in ("memcpy", "memset", "hipmemcpy", "hipmemset", "cudamemcpy", "cudamemset")):
        return "Mem/Copy/Other"
    if any(
        tok in low
        for tok in (
            "at::native",
            "elementwise",
            "reduce_kernel",
            "index_",
            "scatter",
            "gather",
            "catarray",
            "fill_kernel",
            "copy_kernel",
            "distribution_",
            "philox",
            "softmax",
            "layer_norm",
            "rms_norm",
        )
    ):
        return "PyTorch/Elementwise"
    return "Other"


def _event_gpu_time_us(evt: Any) -> float:
    for attr in ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total"):
        val = getattr(evt, attr, None)
        if val is not None and float(val) > 0.0:
            return float(val)
    return 0.0


def _event_cpu_time_us(evt: Any) -> float:
    val = getattr(evt, "self_cpu_time_total", None)
    return float(val) if val is not None else 0.0


def run_mode_rocm_profile(args: argparse.Namespace) -> dict[str, Any]:
    """ROCm/HIP (and CUDA) kernel profiler via `torch.profiler.profile(activities=[CPU, CUDA])`.

    Captures full GPU kernel durations, outputs Top-30 GPU kernels by self-GPU time, computes
    category breakdown (Physics/Adjoint/V5 vs GEMM/hipBLAS vs Triton vs CapsuleSC vs PyTorch vs Host/Sync),
    and samples live `amd-smi` (or `nvidia-smi`) telemetry.
    """
    dev = torch.device(args.device)
    sys_info = collect_system_info(dev)
    prof_iters = max(1, int(args.iters))
    warmup_iters = max(1, min(int(args.warmup), 5))
    profile_graphed = bool(getattr(args, "profile_graphed", False))

    tr, cap_s = create_frozen_trainer(
        bones_pt=args.bones_pt,
        device=args.device,
        seed=args.seed,
        mode="graph_overlap" if profile_graphed else "eager",
        ckpt_path=args.ckpt,
        horizon=getattr(args, "horizon", None),
        v_updates=getattr(args, "v_updates", None),
        prior_tables=getattr(args, "prior_tables", None),
        canonical=bool(getattr(args, "canonical", False)),
    )
    if args.stage == "stage1":
        st_meta = activate_stage1(tr)
    else:
        st_meta = activate_stage2_full(tr, run_exam=False)

    ema_active = bool(tr.ema_stream is not None and tr.ema_stream.active)
    # Warmup outside profiler window so Triton/HIP caches & allocators are hot
    for _ in range(warmup_iters):
        if profile_graphed:
            tr.step_iter()
        else:
            tr.rollout_and_bwd(overlap_critic=False, run_ema_stream=ema_active)
    torch.cuda.synchronize(dev)

    phys_id = resolve_physical_gpu_id(dev)
    tel = GpuTelemetrySampler(phys_id, interval_s=0.12)
    tel.start()
    t0 = time.perf_counter()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(prof_iters):
            if profile_graphed:
                tr.step_iter()
            else:
                tr.rollout_and_bwd(overlap_critic=False, run_ema_stream=ema_active)
        torch.cuda.synchronize(dev)
    wall_total_ms = (time.perf_counter() - t0) * 1000.0
    telemetry = tel.stop()

    avgs = prof.key_averages()
    gpu_rows: list[dict[str, Any]] = []
    cpu_self_total_us = 0.0
    for e in avgs:
        dev_type = getattr(e, "device_type", None)
        gpu_us = _event_gpu_time_us(e)
        cpu_us = _event_cpu_time_us(e)
        is_device_evt = (dev_type == torch.profiler.DeviceType.CUDA) or (
            dev_type is None and gpu_us > 0.0 and cpu_us == 0.0
        )
        if is_device_evt and gpu_us > 0.0:
            gpu_rows.append(
                {
                    "name": str(e.key),
                    "category": _classify_gpu_kernel(str(e.key)),
                    "calls": int(e.count),
                    "total_us": gpu_us,
                }
            )
        else:
            cpu_self_total_us += cpu_us

    # Fallback if profiler aggregates device time on CPU ops (e.g., certain graph replay traces)
    if not gpu_rows:
        for e in avgs:
            gpu_us = _event_gpu_time_us(e)
            if gpu_us > 0.0:
                gpu_rows.append(
                    {
                        "name": str(e.key),
                        "category": _classify_gpu_kernel(str(e.key)),
                        "calls": int(e.count),
                        "total_us": gpu_us,
                    }
                )

    gpu_rows.sort(key=lambda r: r["total_us"], reverse=True)
    gpu_total_us = sum(r["total_us"] for r in gpu_rows)
    gpu_total_ms = gpu_total_us / 1000.0
    gpu_per_iter_ms = gpu_total_ms / prof_iters
    wall_per_iter_ms = wall_total_ms / prof_iters
    host_sync_gap_ms = max(0.0, wall_per_iter_ms - gpu_per_iter_ms)

    top30: list[dict[str, Any]] = []
    for rank, r in enumerate(gpu_rows[:30], start=1):
        tot_ms = r["total_us"] / 1000.0
        top30.append(
            {
                "rank": rank,
                "name": r["name"],
                "category": r["category"],
                "calls": r["calls"],
                "calls_per_iter": round(r["calls"] / prof_iters, 2),
                "total_ms": round(tot_ms, 4),
                "per_iter_ms": round(tot_ms / prof_iters, 4),
                "avg_us": round(r["total_us"] / max(r["calls"], 1), 2),
                "pct_gpu_time": round(100.0 * r["total_us"] / max(gpu_total_us, 1e-9), 2),
            }
        )

    cat_acc: dict[str, dict[str, Any]] = {}
    for r in gpu_rows:
        c = r["category"]
        entry = cat_acc.setdefault(c, {"total_us": 0.0, "calls": 0, "unique_kernels": 0})
        entry["total_us"] += r["total_us"]
        entry["calls"] += r["calls"]
        entry["unique_kernels"] += 1

    categories: dict[str, dict[str, Any]] = {}
    for c, v in sorted(cat_acc.items(), key=lambda kv: -kv[1]["total_us"]):
        tot_ms = v["total_us"] / 1000.0
        categories[c] = {
            "total_ms": round(tot_ms, 4),
            "per_iter_ms": round(tot_ms / prof_iters, 4),
            "pct_gpu_time": round(100.0 * v["total_us"] / max(gpu_total_us, 1e-9), 2),
            "pct_wall_time": round(100.0 * tot_ms / max(wall_total_ms, 1e-9), 2),
            "calls": int(v["calls"]),
            "unique_kernels": int(v["unique_kernels"]),
        }
    categories["Host/Sync (wall - GPU)"] = {
        "total_ms": round(host_sync_gap_ms * prof_iters, 4),
        "per_iter_ms": round(host_sync_gap_ms, 4),
        "pct_gpu_time": 0.0,
        "pct_wall_time": round(100.0 * host_sync_gap_ms / max(wall_per_iter_ms, 1e-9), 2),
        "calls": prof_iters,
        "unique_kernels": 0,
    }

    res = {
        "system": sys_info,
        "stage": args.stage,
        "stage_meta": st_meta,
        "profile_graphed": profile_graphed,
        "iters": prof_iters,
        "horizon": tr.h,
        "num_envs": tr.w,
        "capture_s": round(cap_s, 3),
        "summary": {
            "wall_total_ms": round(wall_total_ms, 3),
            "wall_per_iter_ms": round(wall_per_iter_ms, 3),
            "gpu_total_ms": round(gpu_total_ms, 3),
            "gpu_per_iter_ms": round(gpu_per_iter_ms, 3),
            "host_sync_gap_per_iter_ms": round(host_sync_gap_ms, 3),
            "cpu_self_per_iter_ms": round((cpu_self_total_us / 1000.0) / prof_iters, 3),
            "gpu_busy_ratio_pct": round(100.0 * gpu_per_iter_ms / max(wall_per_iter_ms, 1e-9), 2),
            "total_unique_gpu_kernels": len(gpu_rows),
        },
        "category_breakdown": categories,
        "top30_gpu_kernels": top30,
        "telemetry": telemetry,
    }

    print(
        f"\n=== [rocm_profile] {sys_info['gpu_name']} ({sys_info['arch']}) | stage={args.stage} H={tr.h} W={tr.w} iters={prof_iters} ===",
        flush=True,
    )
    print(
        f"  wall={wall_per_iter_ms:.2f} ms/it | gpu_sum={gpu_per_iter_ms:.2f} ms/it "
        f"| host/sync_gap={host_sync_gap_ms:.2f} ms/it ({res['summary']['gpu_busy_ratio_pct']:.1f}% GPU-busy) "
        f"| unique_kernels={len(gpu_rows)}",
        flush=True,
    )
    if telemetry:
        clk_m = telemetry.get("sm_clock_mhz", {}).get("median", 0)
        pwr_m = telemetry.get("power_w", {}).get("median", 0)
        pwr_l = telemetry.get("power_w", {}).get("limit", 0)
        t_max = telemetry.get("temp_c_max", 0)
        print(f"  telemetry ({telemetry.get('backend')}): clk={clk_m}MHz pwr={pwr_m}/{pwr_l}W temp_max={t_max}C", flush=True)
    print("\n  Category Breakdown (per iter):", flush=True)
    for cname, cv in categories.items():
        print(
            f"    {cname:24s}: {cv['per_iter_ms']:8.3f} ms/it | "
            f"{cv['pct_gpu_time']:5.1f}% GPU | {cv['pct_wall_time']:5.1f}% wall | calls={cv['calls']}",
            flush=True,
        )
    print("\n  Top-30 GPU Kernels by Self-GPU Time:", flush=True)
    for k in top30:
        short = k["name"] if len(k["name"]) <= 72 else (k["name"][:69] + "...")
        print(
            f"    #{k['rank']:2d} [{k['category']:18s}] {k['per_iter_ms']:7.3f} ms/it "
            f"({k['pct_gpu_time']:5.1f}%, {k['calls_per_iter']:6.1f}x, avg={k['avg_us']:7.1f}us)  {short}",
            flush=True,
        )

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\n[rocm_profile] Saved -> {out_p}", flush=True)
    return res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Full-Training Profiler for MimicDuo (CUDA & AMD ROCm)")
    ap.add_argument("--mode", default="breakdown", choices=["breakdown", "rocm_profile", "nsys", "ncu", "ab_bench"])
    ap.add_argument("--stage", default="both", choices=["stage1", "stage2", "stage2_full", "both"])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--bones-pt", required=True, help="Path to compact BONES-SEED .pt or mmap directory")
    ap.add_argument("--prior-tables", default=None, help="Optional prior tables .pt path")
    ap.add_argument("--horizon", type=int, default=None, help="Optional BPTT horizon override (e.g. 12 or 24)")
    ap.add_argument("--v-updates", type=int, default=None, help="Optional critic updates-per-iter override (e.g. 2 or 3)")
    ap.add_argument("--canonical", action="store_true", default=False, help="Enable canonical pi_body + 32-atom HL-Gauss flags")
    ap.add_argument("--profile-graphed", action="store_true", default=False, help="In rocm_profile mode, profile CUDA/HIP Graph replay instead of uncaptured kernels")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None, help="Optional trained checkpoint for realistic Stage-2 policy behavior")
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument("--skip-exam", action="store_true", default=False)
    ap.add_argument("--nsys-variant", default="graph_overlap", choices=["graph_overlap", "kernels", "exam"])
    ap.add_argument(
        "--ncu-target",
        default="full_iter",
        choices=["full_iter", "capsule_sc", "normuon_actor", "critic_upd", "actor_fwd", "actor_bwd", "ema_stream"],
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.stage == "stage2":
        args.stage = "stage2_full"
    if args.mode == "breakdown":
        run_mode_breakdown(args)
    elif args.mode == "rocm_profile":
        if args.stage == "both":
            args.stage = "stage2_full"
        run_mode_rocm_profile(args)
    elif args.mode == "nsys":
        if args.stage == "both":
            args.stage = "stage2_full"
        run_mode_nsys(args)
    elif args.mode == "ncu":
        if args.stage == "both":
            args.stage = "stage2_full"
        run_mode_ncu(args)
    elif args.mode == "ab_bench":
        if args.stage == "both":
            args.stage = "stage2_full"
        run_mode_ab_bench(args)


if __name__ == "__main__":
    main()
