#!/usr/bin/env python3
"""Paired Sim2Sim Gap Analyzer: MotrixGrad-HIP (ROCm) vs MuJoCo-Warp (CUDA).

Compares pre-evaluated MotrixGrad (`scripts/eval_bones_motrixgrad.py --save-per-clip`) and
MuJoCo-Warp (`MimicDuo/scripts/eval_bones_unified.py --save-per-clip`) JSON outputs, reporting
paired aggregate metrics, exact (MuJoCo-Warp - MotrixGrad) deltas, per-clip Pearson r, MAE,
and failure-agreement confusion counts across all paired clips.

Usage:
    uv run scripts/eval_sim2sim_gap.py \
      --motrixgrad-json eval_out/bones_seed_motrixgrad.json \
      --mjwarp-json eval_out/bones_seed_mjwarp_scON.json \
      --out eval_out/sim2sim_gap.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DELTA_KEYS = [
    "norm_return",
    "success_rate_pct",
    "strict_success_rate_pct",
    "alive_frac_pct",
    "E_mpjpe_mm",
    "E_g_mpjpe_mm",
    "jerr_rad",
    "E_ori_body_deg",
    "E_ori_root_deg",
    "action_rate",
]


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".sim2sim_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.write("\n")
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def compare_eval_jsons(motrixgrad_json: Path, mjwarp_json: Path) -> dict[str, Any]:
    """Compare two already-evaluated JSON files (from eval_bones_motrixgrad.py & eval_bones_unified.py)."""
    g1_res = json.loads(motrixgrad_json.read_text(encoding="utf-8"))
    mjw_res = json.loads(mjwarp_json.read_text(encoding="utf-8"))

    present_keys = [k for k in DELTA_KEYS if k in g1_res and k in mjw_res]
    delta = {k: round(float(mjw_res[k]) - float(g1_res[k]), 5) for k in present_keys}

    g1_pc = g1_res.get("per_clip")
    mjw_pc = mjw_res.get("per_clip")
    paired_stats: dict[str, Any] = {}
    if isinstance(g1_pc, dict) and isinstance(mjw_pc, dict):
        names = sorted(set(g1_pc.keys()) & set(mjw_pc.keys()))
        if names:
            r_g1 = np.array([float(g1_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            r_mjw = np.array([float(mjw_pc[k]["norm_return"]) for k in names], dtype=np.float64)
            f_g1 = np.array([bool(g1_pc[k]["failed"]) for k in names], dtype=bool)
            f_mjw = np.array([bool(mjw_pc[k]["failed"]) for k in names], dtype=bool)
            pearson = float(np.corrcoef(r_g1, r_mjw)[0, 1]) if (r_g1.std() > 1e-12 and r_mjw.std() > 1e-12) else 1.0
            diff = r_mjw - r_g1
            paired_stats = {
                "n_paired_clips": int(len(names)),
                "pearson_r_norm_return": round(pearson, 5),
                "mean_clip_return_diff_mjw_minus_g1": round(float(diff.mean()), 6),
                "mean_abs_clip_return_diff": round(float(np.abs(diff).mean()), 6),
                "rmse_clip_return_diff": round(float(np.sqrt(np.mean(diff * diff))), 6),
                "both_pass_clips": int((~f_g1 & ~f_mjw).sum()),
                "only_mjwarp_fail_clips": int((~f_g1 & f_mjw).sum()),
                "only_g1cuda_fail_clips": int((f_g1 & ~f_mjw).sum()),
                "both_fail_clips": int((f_g1 & f_mjw).sum()),
            }
            if "strict_success" in g1_pc[names[0]] and "strict_success" in mjw_pc[names[0]]:
                s_g1 = np.array([bool(g1_pc[k]["strict_success"]) for k in names], dtype=bool)
                s_mjw = np.array([bool(mjw_pc[k]["strict_success"]) for k in names], dtype=bool)
                paired_stats["both_strict_pass_clips"] = int((s_g1 & s_mjw).sum())
                paired_stats["only_mjwarp_strict_nonpass_clips"] = int((s_g1 & ~s_mjw).sum())
                paired_stats["only_g1cuda_strict_nonpass_clips"] = int((~s_g1 & s_mjw).sum())
                paired_stats["both_strict_nonpass_clips"] = int((~s_g1 & ~s_mjw).sum())

    summary_keys = present_keys + ["n_clips", "n_failed", "eval_s", "ret_p1", "ret_p5", "ret_median", "self_contact_rate_pct"]
    return {
        "mode": "offline_json_pair",
        "motrixgrad_json": str(motrixgrad_json.resolve()),
        "mjwarp_json": str(mjwarp_json.resolve()),
        "method": mjw_res.get("method", g1_res.get("method")),
        "ckpt": mjw_res.get("ckpt", g1_res.get("ckpt")),
        "policy_mode": mjw_res.get("policy_mode", g1_res.get("policy_mode")),
        "mjwarp_self_collision_physics": bool(mjw_res.get("self_collision_physics", False)),
        "g1cuda": {k: g1_res[k] for k in summary_keys if k in g1_res},
        "mjwarp": {k: mjw_res[k] for k in summary_keys if k in mjw_res},
        "delta_mjwarp_minus_g1cuda": delta,
        "paired_stats": paired_stats,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--motrixgrad-json",
        "--g1cuda-json",
        dest="motrixgrad_json",
        type=Path,
        default=None,
        help="Pre-evaluated MotrixGrad-HIP JSON (offline pair mode)",
    )
    ap.add_argument("--mjwarp-json", type=Path, default=None, help="Pre-evaluated MuJoCo-Warp JSON (offline pair mode)")
    ap.add_argument("--method", default=None, help="Unused on ROCm (MuJoCo-Warp requires CUDA; use offline JSON pair mode)")
    ap.add_argument("--ckpt", type=Path, default=None, help="Unused on ROCm (use offline JSON pair mode)")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.motrixgrad_json is None or args.mjwarp_json is None:
        raise SystemExit(
            "MimicDuo-ROCm sim2sim gap analysis runs in offline JSON-pair mode: pass BOTH "
            "--motrixgrad-json (from scripts/eval_bones_motrixgrad.py --save-per-clip) and "
            "--mjwarp-json (from MimicDuo CUDA scripts/eval_bones_unified.py --save-per-clip)."
        )
    payload = compare_eval_jsons(args.motrixgrad_json, args.mjwarp_json)
    _write_json_atomic(args.out.resolve(), payload)
    ps = payload.get("paired_stats", {})
    d = payload["delta_mjwarp_minus_g1cuda"]
    print(
        f"[SIM2SIM OFFLINE] paired={ps.get('n_paired_clips', 'N/A')} "
        f"dRet={d.get('norm_return', 0.0):+.5f} dMPJPE={d.get('E_mpjpe_mm', 0.0):+.3f}mm "
        f"r={ps.get('pearson_r_norm_return', 'N/A')} -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
