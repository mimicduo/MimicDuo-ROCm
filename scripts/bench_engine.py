#!/usr/bin/env python3
"""Paper-aligned MotrixGrad-HIP standalone physics engine microbenchmark.

Matches the exact `bones_seed_dyn` corpus, batch sizes (`512..16384`), 4x5ms & 2x10ms
control-step regimes, HIP-graph replay, isolated subprocess protocol (3 independent runs
x 10 warmup + 40 timed steps, median-of-medians), and memory metrics of Table 1 / Fig. 3
in the MimicDuo paper.

Usage:
    uv run scripts/bench_engine.py \
        --mmap-dir /dev/shm/mimicduo_bones_cache \
        --worlds 512,1024,2048,4096,8192,16384 \
        --configs 4x5ms,2x10ms \
        --runs 3 \
        --out results/engine_bench_rocm.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    return quat / np.maximum(norm, 1e-12)


def _wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.array(q_wxyz, copy=True)
    q[..., 3:7] = q_wxyz[..., [4, 5, 6, 3]]
    return q


def _world_to_body_angvel_wxyz(quat_wxyz: np.ndarray, omega_world: np.ndarray) -> np.ndarray:
    q = _normalize_quat_wxyz(np.asarray(quat_wxyz, dtype=np.float64))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    wx, wy, wz = omega_world[..., 0], omega_world[..., 1], omega_world[..., 2]
    bx = r00 * wx + r10 * wy + r20 * wz
    by = r01 * wx + r11 * wy + r21 * wz
    bz = r02 * wx + r12 * wy + r22 * wz
    return np.stack([bx, by, bz], axis=-1)


def _load_ref_array(mmap_dir: Path | None, bones_pt: Path | None) -> np.ndarray:
    if mmap_dir is not None:
        meta_path = mmap_dir / "meta.pt"
        ref_bin = mmap_dir / "ref.bin"
        if not ref_bin.is_file():
            raise FileNotFoundError(f"ref.bin not found in {mmap_dir}")
        import torch

        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        n_frames = int(meta["n_frames"])
        return np.memmap(ref_bin, dtype=np.float16, mode="r", shape=(n_frames, 71))
    if bones_pt is not None:
        import torch

        data = torch.load(bones_pt, map_location="cpu", weights_only=False)
        return data["ref"].numpy()
    raise ValueError("Provide either --mmap-dir or --bones-pt")


def make_bones_seed_dyn(
    W: int,
    *,
    mmap_dir: Path | None = None,
    bones_pt: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact paper `bones_seed_dyn` active dynamic corpus (seed=0)."""
    ref = _load_ref_array(mmap_dir, bones_pt)
    n_total = int(ref.shape[0])

    rng = np.random.default_rng(0)
    n_scan = min(n_total - 1, max(400_000, W * 12))
    scan_idx = np.linspace(0, n_total - 2, n_scan, dtype=np.int64)
    cand = np.asarray(ref[scan_idx], dtype=np.float32)

    finite = np.isfinite(cand).all(axis=1)
    qnorm = np.linalg.norm(cand[:, 3:7], axis=1)
    z = cand[:, 2]
    valid = finite & (qnorm > 0.9) & (z >= 0.25) & (z <= 1.60)
    valid_pos = np.nonzero(valid)[0]
    cand_v = cand[valid_pos]
    idx_v = scan_idx[valid_pos]

    v_lin = np.linalg.norm(cand_v[:, 36:39], axis=1)
    v_ang = np.linalg.norm(cand_v[:, 39:42], axis=1)
    v_jnt = np.linalg.norm(cand_v[:, 42:71], axis=1)
    z_v = cand_v[:, 2]

    b_lin = np.nonzero(v_lin >= np.percentile(v_lin, 75))[0]
    b_ang = np.nonzero(v_ang >= np.percentile(v_ang, 75))[0]
    b_ext_z = np.nonzero((z_v < 0.68) | (z_v > 0.80))[0]
    b_jnt = np.nonzero(v_jnt >= np.percentile(v_jnt, 75))[0]

    n1 = int(round(0.35 * W))
    n2 = int(round(0.25 * W))
    n3 = int(round(0.20 * W))
    n4 = W - (n1 + n2 + n3)

    picked_parts = []
    for bucket, cnt in ((b_lin, n1), (b_ang, n2), (b_ext_z, n3), (b_jnt, n4)):
        if bucket.size == 0:
            bucket = np.arange(cand_v.shape[0])
        replace = bucket.size < cnt
        picked_parts.append(rng.choice(bucket, size=cnt, replace=replace))

    picked_local = np.concatenate(picked_parts, axis=0)
    rng.shuffle(picked_local)
    sel = cand_v[picked_local].astype(np.float64)
    sel_global_idx = idx_v[picked_local]

    q_wxyz = sel[:, 0:36].copy()
    q_wxyz[:, 3:7] = _normalize_quat_wxyz(q_wxyz[:, 3:7])

    v_body = sel[:, 36:71].copy()
    v_body[:, 3:6] = _world_to_body_angvel_wxyz(q_wxyz[:, 3:7], sel[:, 39:42])

    next_rows = np.asarray(ref[sel_global_idx + 1], dtype=np.float64)
    pos_jump = np.linalg.norm(next_rows[:, 0:3] - sel[:, 0:3], axis=1)
    jnt_jump = np.max(np.abs(next_rows[:, 7:36] - sel[:, 7:36]), axis=1)
    same_clip = np.isfinite(next_rows).all(axis=1) & (pos_jump < 0.25) & (jnt_jump < 0.5)
    u = np.where(same_clip[:, None], next_rows[:, 7:36], q_wxyz[:, 7:36])

    q_xyzw = _wxyz_to_xyzw(q_wxyz).astype(np.float32)
    return q_xyzw, v_body.astype(np.float32), u.astype(np.float32)


def _gpu_used_gib(dev: Any) -> float:
    import torch

    free_b, total_b = torch.cuda.mem_get_info(dev)
    return float(total_b - free_b) / (1024.0 ** 3)


def _run_worker(args: argparse.Namespace) -> None:
    import torch

    sys.path.insert(0, str(ROOT))
    from mimicduo.engine.sim import G1CudaSim

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    corpus = np.load(args.corpus_npz)
    W = int(args.worker_worlds)
    q_np = np.ascontiguousarray(corpus["q"][:W], dtype=np.float32)
    v_np = np.ascontiguousarray(corpus["v"][:W], dtype=np.float32)
    u_np = np.ascontiguousarray(corpus["u"][:W], dtype=np.float32)

    if args.worker_config == "4x5ms":
        substeps, dt_step = 4, 0.005
    elif args.worker_config == "2x10ms":
        substeps, dt_step = 2, 0.010
    else:
        raise ValueError(f"Unsupported config: {args.worker_config}")

    warmup = int(args.warmup)
    iters = int(args.iters)

    def time_gpu(fn) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            ts.append(float(s.elapsed_time(e)))
        return float(np.median(ts)), float(np.min(ts))

    torch.cuda.reset_peak_memory_stats(dev)
    q0 = torch.from_numpy(q_np).to(dev)
    v0 = torch.from_numpy(v_np).to(dev)
    u0 = torch.from_numpy(u_np).to(dev)
    q_out = torch.empty_like(q0)
    v_out = torch.empty_like(v0)

    sim = G1CudaSim(
        num_worlds=W,
        substeps=substeps,
        dt=dt_step,
        max_iterations=12,
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        device=dev,
    )

    # Phase 1: Forward-only (record_tape=False, HIP-graph replay matching Paper Table 1)
    sim.enable_stats()
    sim.clear_warm_start()
    sim.step_into(q0, v0, u0, q_out, v_out, substeps=substeps, clear_ws=False, record_tape=False)
    torch.cuda.synchronize(dev)
    stats = sim.read_stats()
    sim.disable_stats()

    g_fwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fwd):
        sim.step_into(q0, v0, u0, q_out, v_out, substeps=substeps, clear_ws=False, record_tape=False)
    torch.cuda.synchronize(dev)

    fwd_ms, fwd_min_ms = time_gpu(lambda: g_fwd.replay())
    mean_iters = float(sim._iters.float().mean().item())
    if not (torch.isfinite(q_out).all() and torch.isfinite(v_out).all()):
        raise RuntimeError("Non-finite forward state detected during benchmark")
    fwd_alloc_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
    fwd_vram_gib = _gpu_used_gib(dev)

    # Phase 2: Differentiable VJP (record_tape=True + implicit adjoint, HIP-graph replay)
    tape_stride = int(sim.tape_bytes_per_substep)
    tape_u8 = torch.empty((substeps, W, tape_stride), dtype=torch.uint8, device=dev)
    rng = np.random.default_rng(1)
    gqo = torch.from_numpy(rng.standard_normal(q_np.shape).astype(np.float32)).to(dev)
    gvo = torch.from_numpy(rng.standard_normal(v_np.shape).astype(np.float32)).to(dev)
    gqi = torch.empty_like(q0)
    gvi = torch.empty_like(v0)
    gctrl = torch.empty_like(u0)

    sim.step_into(q0, v0, u0, q_out, v_out, substeps=substeps, clear_ws=False, record_tape=True, tape_u8=tape_u8)
    sim.adjoint_into(tape_u8, u0, gqo, gvo, gqi, gvi, gctrl, substeps=substeps)
    torch.cuda.synchronize(dev)

    g_fwd_tape = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_fwd_tape):
        sim.step_into(q0, v0, u0, q_out, v_out, substeps=substeps, clear_ws=False, record_tape=True, tape_u8=tape_u8)

    g_bwd = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_bwd):
        sim.adjoint_into(tape_u8, u0, gqo, gvo, gqi, gvi, gctrl, substeps=substeps)

    g_vjp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_vjp):
        sim.step_into(q0, v0, u0, q_out, v_out, substeps=substeps, clear_ws=False, record_tape=True, tape_u8=tape_u8)
        sim.adjoint_into(tape_u8, u0, gqo, gvo, gqi, gvi, gctrl, substeps=substeps)
    torch.cuda.synchronize(dev)

    fwd_tape_ms, _ = time_gpu(lambda: g_fwd_tape.replay())
    bwd_ms, bwd_min_ms = time_gpu(lambda: g_bwd.replay())
    vjp_ms, vjp_min_ms = time_gpu(lambda: g_vjp.replay())
    if not (torch.isfinite(gqi).all() and torch.isfinite(gvi).all() and torch.isfinite(gctrl).all()):
        raise RuntimeError("Non-finite adjoint gradient detected during benchmark")

    vjp_alloc_gib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3)
    vjp_vram_gib = _gpu_used_gib(dev)

    props = torch.cuda.get_device_properties(dev)
    out = {
        "W": W,
        "config": args.worker_config,
        "substeps": substeps,
        "dt": dt_step,
        "gpu_name": str(props.name),
        "arch": str(getattr(props, "gcnArchName", "")).split(":")[0],
        "fwd_wpb": int(sim.fwd_wpb),
        "adj_wpb": int(sim.adj_wpb),
        "tape_bytes_per_substep": tape_stride,
        "fwd_ms": fwd_ms,
        "fwd_min_ms": fwd_min_ms,
        "fwd_tape_ms": fwd_tape_ms,
        "bwd_ms": bwd_ms,
        "bwd_min_ms": bwd_min_ms,
        "vjp_ms": vjp_ms,
        "vjp_min_ms": vjp_min_ms,
        "fwd_Msteps_s": float(W) / (1000.0 * fwd_ms),
        "vjp_Msteps_s": float(W) / (1000.0 * vjp_ms),
        "fwd_alloc_gib": fwd_alloc_gib,
        "vjp_alloc_gib": vjp_alloc_gib,
        "fwd_vram_gib": fwd_vram_gib,
        "vjp_vram_gib": vjp_vram_gib,
        "mean_newton_iters": mean_iters,
        "nonconv": int(stats["nonconv"]),
        "failed": int(stats["failed"]),
        "con_overflow": int(stats["con_overflow"]),
    }
    sim.close()
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mmap-dir", type=Path, default=None, help="Directory with ref.bin + meta.pt")
    ap.add_argument("--bones-pt", type=Path, default=None, help="Compact bones_seed_129514_compact.pt")
    ap.add_argument("--worlds", type=str, default="512,1024,2048,4096,8192,16384")
    ap.add_argument("--configs", type=str, default="4x5ms,2x10ms")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "engine_bench_rocm.json")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--corpus-npz", type=Path, default=None)
    ap.add_argument("--worker-worlds", type=int, default=0)
    ap.add_argument("--worker-config", type=str, default="4x5ms")
    args = ap.parse_args()

    if args.worker:
        _run_worker(args)
        return

    if args.mmap_dir is None and args.bones_pt is None:
        ap.error("Specify either --mmap-dir or --bones-pt")

    worlds = [int(x) for x in args.worlds.split(",") if x.strip()]
    configs = [x.strip() for x in args.configs.split(",") if x.strip()]
    max_w = max(worlds)

    src_desc = str(args.mmap_dir or args.bones_pt)
    print(f"[bench_engine] Building paper `bones_seed_dyn` corpus (W_max={max_w}) from {src_desc} ...")
    q_all, v_all, u_all = make_bones_seed_dyn(max_w, mmap_dir=args.mmap_dir, bones_pt=args.bones_pt)

    env = os.environ.copy()
    env.setdefault("HIP_VISIBLE_DEVICES", "0")
    env.setdefault("ROCR_VISIBLE_DEVICES", "0")
    env["PYTHONPATH"] = f"{ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")

    results: dict[str, list[dict[str, Any]]] = {cfg: [] for cfg in configs}
    with tempfile.TemporaryDirectory(prefix="mimicduo_rocm_eng_") as tmpdir:
        corpus_npz = Path(tmpdir) / "bones_seed_dyn.npz"
        np.savez(corpus_npz, q=q_all, v=v_all, u=u_all)

        for cfg in configs:
            print(
                f"\n=== MotrixGrad-HIP ({cfg}, bones_seed_dyn, HIP-graph, "
                f"{args.runs} isolated runs x {args.warmup}w+{args.iters}t) ==="
            )
            print(
                f"{'W':>6} | {'Fwd ms':>7} | {'Bwd ms':>7} | {'VJP ms':>7} | "
                f"{'Fwd M/s':>7} | {'VJP M/s':>7} | {'FwdAlloc':>8} | {'VJPAlloc':>8} | "
                f"{'FwdVRAM':>8} | {'VJPVRAM':>8} | {'Iters':>5}"
            )
            print("-" * 108)
            for W in worlds:
                run_recs = []
                for _ in range(args.runs):
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--corpus-npz", str(corpus_npz),
                        "--worker-worlds", str(W),
                        "--worker-config", cfg,
                        "--warmup", str(args.warmup),
                        "--iters", str(args.iters),
                        "--device", str(args.device),
                    ]
                    cp = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
                    line = [l for l in cp.stdout.splitlines() if l.strip().startswith("{")][-1]
                    run_recs.append(json.loads(line))

                def med(k: str) -> float:
                    return float(np.median([x[k] for x in run_recs]))

                fwd_ms = med("fwd_ms")
                bwd_ms = med("bwd_ms")
                vjp_ms = med("vjp_ms")
                row = {
                    "W": W,
                    "config": cfg,
                    "runs": args.runs,
                    "gpu_name": run_recs[0]["gpu_name"],
                    "arch": run_recs[0]["arch"],
                    "fwd_wpb": run_recs[0]["fwd_wpb"],
                    "adj_wpb": run_recs[0]["adj_wpb"],
                    "tape_bytes_per_substep": run_recs[0]["tape_bytes_per_substep"],
                    "fwd_ms": fwd_ms,
                    "bwd_ms": bwd_ms,
                    "vjp_ms": vjp_ms,
                    "fwd_tape_ms": med("fwd_tape_ms"),
                    "fwd_Msteps_s": float(W) / (1000.0 * fwd_ms),
                    "vjp_Msteps_s": float(W) / (1000.0 * vjp_ms),
                    "fwd_alloc_gib": med("fwd_alloc_gib"),
                    "vjp_alloc_gib": med("vjp_alloc_gib"),
                    "fwd_vram_gib": med("fwd_vram_gib"),
                    "vjp_vram_gib": med("vjp_vram_gib"),
                    "mean_newton_iters": med("mean_newton_iters"),
                    "nonconv": max(x["nonconv"] for x in run_recs),
                    "failed": max(x["failed"] for x in run_recs),
                    "con_overflow": max(x["con_overflow"] for x in run_recs),
                }
                results[cfg].append(row)
                print(
                    f"{W:6d} | {fwd_ms:7.3f} | {bwd_ms:7.3f} | {vjp_ms:7.3f} | "
                    f"{row['fwd_Msteps_s']:7.2f} | {row['vjp_Msteps_s']:7.2f} | "
                    f"{row['fwd_alloc_gib']:8.3f} | {row['vjp_alloc_gib']:8.3f} | "
                    f"{row['fwd_vram_gib']:8.3f} | {row['vjp_vram_gib']:8.3f} | "
                    f"{row['mean_newton_iters']:5.2f}"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": "bones_seed_dyn",
        "protocol": f"{args.runs} isolated processes x ({args.warmup} warmup + {args.iters} timed), HIP-graph replay, median of medians",
        "control_dt_s": 0.020,
        "results": results,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
