"""Native HIP NN extension builder and ctypes loader for ROCm.

Compiles `mimicduo/nn/rocm_nn_ops.cu` -> `build/libg1hip_nn_<arch>.so` lazily (or explicitly)
and exposes zero-alloc, hipGraph-capturable C ABI wrappers. Toggleable via
`MIMICDUO_ROCM_NATIVE_NN=0` (defaults to enabled on ROCm when hipcc/.so is available).
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import torch

_NN_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _NN_DIR.parent.parent
_SRC_CU = _NN_DIR / "rocm_nn_ops.cu"
_BUILD_DIR = _REPO_ROOT / "build"

_LIB_CACHE: ctypes.CDLL | None = None
_LIB_TRIED: bool = False


def rocm_native_nn_enabled() -> bool:
    if torch.version.hip is None:
        return False
    return os.environ.get("MIMICDUO_ROCM_NATIVE_NN", "1").strip().lower() not in ("0", "false", "no", "off")


def _find_hipcc() -> str | None:
    rocm_home = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME")
    cands = [
        os.environ.get("HIPCC"),
        shutil.which("hipcc"),
        str(Path(rocm_home) / "bin" / "hipcc") if rocm_home else None,
        "/opt/rocm/bin/hipcc",
    ]
    for c in cands:
        if c and Path(c).is_file():
            return c
    return None


def _detect_hip_arch(device_idx: int = 0) -> str:
    env_arch = os.environ.get("G1_HIP_ARCH") or os.environ.get("AMDGPU_TARGET")
    if env_arch:
        return env_arch.split(":")[0].strip()
    props = torch.cuda.get_device_properties(device_idx)
    gcn = getattr(props, "gcnArchName", "")
    if gcn:
        return str(gcn).split(":")[0].strip()
    return f"gfx{props.major}{props.minor}0"


def build_rocm_nn_library(*, force: bool = False, verbose: bool = False, arch: str | None = None) -> Path:
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    target_arch = arch or _detect_hip_arch()
    out_so = _BUILD_DIR / f"libg1hip_nn_{target_arch}.so"
    if not force and out_so.exists() and out_so.stat().st_mtime >= _SRC_CU.stat().st_mtime:
        return out_so
    hipcc = _find_hipcc()
    if hipcc is None:
        raise FileNotFoundError("hipcc not found for rocm_nn_ops.cu")
    cmd = [
        hipcc,
        "-O3",
        "-std=c++17",
        f"--offload-arch={target_arch}",
        # Keep the native wave size for each GPU, including Wave64 on gfx942.
        "-fgpu-flush-denormals-to-zero",
        "-fno-gpu-rdc",
        "-munsafe-fp-atomics",
        "-fPIC",
        "-shared",
        *(["-Rpass-analysis=kernel-resource-usage"] if verbose else []),
        "-x", "hip",
        str(_SRC_CU),
        "-o", str(out_so),
    ]
    if verbose:
        print(f"[rocm_nn_build] Compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return out_so


def _bind_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.g1nn_unit_ln_fwd_sym.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32,
        i64, i64, i64, i64, i64, i64,
        f32, i32, i32, i32, vp,
    ]
    lib.g1nn_unit_ln_fwd_sym.restype = i32

    lib.g1nn_unit_ln_bwd_sym.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32,
        i64, i64, i64, i64, i64, i64,
        i32, i32, vp,
    ]
    lib.g1nn_unit_ln_bwd_sym.restype = i32

    lib.g1nn_hlg_target_val_ce_dlogits.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        i32, i32, f32, f32, f32, f32, f32,
        i32, i32, i32, vp,
    ]
    lib.g1nn_hlg_target_val_ce_dlogits.restype = i32

    lib.g1nn_fill_sparse_goal_bones.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i64, i64, i64, i64,
        i32, i32, i32, i32, vp,
    ]
    lib.g1nn_fill_sparse_goal_bones.restype = i32

    lib.g1nn_normuon_prep_sym.argtypes = [vp, vp, vp, vp, vp, vp, f32, i32, i32, i32, i32, vp]
    lib.g1nn_normuon_prep_sym.restype = i32

    lib.g1nn_normuon_sq_sum_bf16.argtypes = [vp, vp, i32, i32, i32, vp]
    lib.g1nn_normuon_sq_sum_bf16.restype = i32

    lib.g1nn_normuon_rms_accum.argtypes = [vp, vp, vp, i32, i32, i32, f32, vp]
    lib.g1nn_normuon_rms_accum.restype = i32

    lib.g1nn_normuon_rms_accum_white.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, i32, f32, vp]
    lib.g1nn_normuon_rms_accum_white.restype = i32

    lib.g1nn_unit_rms_bwd_sym_gen.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, f32, f32,
        i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.g1nn_unit_rms_bwd_sym_gen.restype = i32

    lib.g1nn_actor_emb_rms_bwd_sym_hoist.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i64, i32, f32, f32,
        i32, i32, i32, i32, vp,
    ]
    lib.g1nn_actor_emb_rms_bwd_sym_hoist.restype = i32

    lib.g1nn_packed_policy_head_bwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, f32, f32, f32, f32, f32, f32,
        i32, i32, i32, i32, i32, i32, vp,
    ]
    lib.g1nn_packed_policy_head_bwd.restype = i32

    lib.g1nn_add_sym_dw_swap.argtypes = [vp, vp, i32, i32, i32, vp]
    lib.g1nn_add_sym_dw_swap.restype = i32

    lib.g1nn_add_sym_dw_gen.argtypes = [vp, vp, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.g1nn_add_sym_dw_gen.restype = i32

    lib.g1nn_unit_rms_bwd_primal_to_sym.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        i32, i32, i32, i64, i64, i32, vp,
    ]
    lib.g1nn_unit_rms_bwd_primal_to_sym.restype = i32

    lib.g1nn_fused_obs_norm_ens_rms_sym_fwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, f32, f32,
        i32, i32, i32, i32, i32, vp,
    ]
    lib.g1nn_fused_obs_norm_ens_rms_sym_fwd.restype = i32

    lib.g1nn_fused_obs_norm_split_ge_rms_sym_fwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, i32, i32,
        f32, f32, i32, i32, vp,
    ]
    lib.g1nn_fused_obs_norm_split_ge_rms_sym_fwd.restype = i32

    lib.g1nn_fused_goal_tanh_emb_rms_sym_fwd.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        i32, i32, i32, i32, i32, i32, i32, i32, f32, vp,
    ]
    lib.g1nn_fused_goal_tanh_emb_rms_sym_fwd.restype = i32

    lib.g1nn_add_sym_dw_swap_splitk.argtypes = [vp, vp, i32, i32, i32, vp]
    lib.g1nn_add_sym_dw_swap_splitk.restype = i32

    lib.g1nn_add_sym_dw_gen_splitk.argtypes = [vp, vp, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32, vp]
    lib.g1nn_add_sym_dw_gen_splitk.restype = i32


def get_rocm_nn_lib() -> ctypes.CDLL | None:
    global _LIB_CACHE, _LIB_TRIED
    if not rocm_native_nn_enabled():
        return None
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if _LIB_TRIED:
        return None
    _LIB_TRIED = True
    try:
        so_path = build_rocm_nn_library(force=False, verbose=False)
        lib = ctypes.CDLL(str(so_path))
        _bind_signatures(lib)
        _LIB_CACHE = lib
    except Exception:
        _LIB_CACHE = None
    return _LIB_CACHE


def cur_hip_stream(device: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)


_TUNABLE_INIT_DONE: bool = False


def maybe_init_rocm_tunableop(device_idx: int = 0) -> bool:
    """Load shipped offline-tuned TunableOp CSV on matching ROCm arch (zero online tuning).

    Toggleable via `MIMICDUO_ROCM_TUNABLEOP=0` or `PYTORCH_TUNABLEOP_ENABLED=0`.
    Safe inside hipGraph because `tuning_enable(False)` guarantees zero runtime tuning.
    """
    global _TUNABLE_INIT_DONE
    if torch.version.hip is None:
        return False
    if _TUNABLE_INIT_DONE:
        try:
            return bool(torch.cuda.tunable.is_enabled())
        except Exception:
            return False
    _TUNABLE_INIT_DONE = True
    if os.environ.get("MIMICDUO_ROCM_TUNABLEOP", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    env_pt = os.environ.get("PYTORCH_TUNABLEOP_ENABLED")
    if env_pt is not None and env_pt.strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        if torch.cuda.tunable.is_enabled():
            # Respect user's already-configured TunableOp session (e.g. offline tuning run).
            return True
        arch = _detect_hip_arch(device_idx)
        csv_path = _NN_DIR / f"tunableop_{arch}.csv"
        if not csv_path.is_file():
            return False
        torch.cuda.tunable.enable(True)
        torch.cuda.tunable.tuning_enable(False)
        return bool(torch.cuda.tunable.read_file(str(csv_path)))
    except Exception:
        return False


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build MimicDuo native ROCm NN extension")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if up to date")
    parser.add_argument("--arch", type=str, default=None, help="Override AMDGPU target (e.g. gfx1100)")
    parser.add_argument("--quiet", action="store_true", help="Suppress build output")
    args = parser.parse_args()
    if torch.version.hip is None:
        if not args.quiet:
            print("[rocm_nn_build] Non-ROCm PyTorch build detected; skipping native HIP NN build.")
        return
    out = build_rocm_nn_library(force=args.force, verbose=not args.quiet, arch=args.arch)
    if not args.quiet:
        print(f"[rocm_nn_build] Built {out}")


if __name__ == "__main__":
    main()
