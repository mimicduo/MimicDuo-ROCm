#!/usr/bin/env python3
"""Download, resample, pack, and fingerprint-verify the canonical 129,514-clip BONES-SEED catalog.

Builds the exact 50 Hz float16 compact archive (`bones_seed_129514_compact.pt`, 47,334,592 frames,
262.97 hours, shape `[47_334_592, 71]`) directly from HuggingFace `bones-studio/seed` (`g1.tar.gz` +
`metadata/seed_metadata_v004.parquet`) and MimicNow's canonical 129,514 clip index, then verifies all
three SHA-256 digests against `results/bones_seed_129514_fingerprint.json`.

Subcommands:
  download       Download pinned `g1.tar.gz`, `seed_metadata_v004.parquet`, and `bones_seed_paper_129514_indices.txt`.
  pack           Stream `g1.tar.gz` -> 50 Hz resampling -> fp16 `bones_seed_129514_compact.pt` + fingerprint check.
  from-mimicnow  Convert an existing MimicNow `g1_50hz` store (`states.npy` + `library.json`) -> `.pt` in ~20 s.
  verify         Verify an existing `bones_seed_129514_compact.pt` against `results/bones_seed_129514_fingerprint.json`.

Prerequisites:
  uv sync --extra data
  # Request gated access at https://huggingface.co/datasets/bones-studio/seed and export HF_TOKEN=...

Usage:
  export HF_TOKEN=hf_...
  uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
  uv run scripts/prepare_bones_seed.py pack \
      --data-dir data/raw/bones_seed \
      --out data/library/bones_seed_129514_compact.pt \
      --workers 16
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


def compute_names_sha256(names: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode("utf-8")).hexdigest()

HF_REPO = "bones-studio/seed"
HF_REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
HF_FILES = ("g1.tar.gz", "metadata/seed_metadata_v004.parquet", "LICENSE.md", "README.md")
ARCHIVE_SHA256 = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"
METADATA_SHA256 = "7cbe5624f91ae19af3feee69cff74b2cf553fb26367c8edc4b674c3d8ea97e7d"
INDICES_URL = "https://raw.githubusercontent.com/wangyenjen/MimicNow/main/configs/bones_seed_paper_129514_indices.txt"
INDICES_FILENAME = "bones_seed_paper_129514_indices.txt"
DEFAULT_FINGERPRINT_JSON = REPO_ROOT / "results" / "bones_seed_129514_fingerprint.json"

SOURCE_FPS = 120.0
CONTROL_DT = 0.02
REF_DIM = 71


# ============================================================================
# Hashing & Fingerprint Verification
# ============================================================================


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(16 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _catalog_sha256(sorted_paths: list[str]) -> str:
    return hashlib.sha256("".join(f"{p}\n" for p in sorted_paths).encode("utf-8")).hexdigest()


def _sorted_name_length_tsv_sha256(names: list[str], lengths: list[int]) -> str:
    rows = sorted(zip(names, lengths))
    payload = "".join(f"{n}\t{int(l)}\n" for n, l in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_compact_pt(
    pt_path: Path,
    *,
    fingerprint_json: Path = DEFAULT_FINGERPRINT_JSON,
    catalog_sha: str | None = None,
) -> dict[str, Any]:
    """Verify clip count, frame count, dtype, shape, and SHA-256 digests against the reference fingerprint."""
    pack = torch.load(pt_path, map_location="cpu", weights_only=True, mmap=True)
    ref = pack["ref"]
    names = list(pack["names"])
    starts = [int(x) for x in pack["starts"]]
    lengths = [int(x) for x in pack["lengths"]]

    n_clips = len(names)
    total_frames = int(ref.shape[0])
    if ref.ndim != 2 or int(ref.shape[1]) != REF_DIM:
        raise ValueError(f"Expected ref shape [N, {REF_DIM}], got {tuple(ref.shape)}")
    if not (n_clips == len(starts) == len(lengths)):
        raise ValueError("Length mismatch among names, starts, and lengths")
    if sum(lengths) != total_frames:
        raise ValueError(f"sum(lengths)={sum(lengths)} != ref.shape[0]={total_frames}")

    names_sha = compute_names_sha256(names)
    tsv_sha = _sorted_name_length_tsv_sha256(names, lengths)
    summary: dict[str, Any] = {
        "path": str(pt_path.resolve()),
        "n_clips": n_clips,
        "total_frames": total_frames,
        "ref_shape": list(ref.shape),
        "ref_dtype": str(ref.dtype).replace("torch.", ""),
        "motion_names_sha256": names_sha,
        "sha256_sorted_name_length_tsv": tsv_sha,
    }
    if catalog_sha is not None:
        summary["catalog_sha256"] = catalog_sha

    if fingerprint_json.is_file():
        fp = json.loads(fingerprint_json.read_text(encoding="utf-8"))
        checks = [
            ("n_clips", n_clips, int(fp["n_clips"])),
            ("total_frames", total_frames, int(fp["total_frames"])),
            ("ref_dtype", summary["ref_dtype"], str(fp["ref_dtype"])),
            ("motion_names_sha256", names_sha, str(fp["motion_names_sha256"])),
            ("sha256_sorted_name_length_tsv", tsv_sha, str(fp["sha256_sorted_name_length_tsv"])),
        ]
        if catalog_sha is not None and "catalog_sha256" in fp:
            checks.append(("catalog_sha256", catalog_sha, str(fp["catalog_sha256"])))
        mismatches = [(k, got, exp) for k, got, exp in checks if got != exp]
        if mismatches:
            detail = "; ".join(f"{k}: got {got!r} != expected {exp!r}" for k, got, exp in mismatches)
            raise ValueError(f"BONES-SEED fingerprint verification FAILED: {detail}")
        summary["fingerprint_verified"] = True
    else:
        summary["fingerprint_verified"] = False
    return summary


# ============================================================================
# Exact 120 Hz CSV -> 50 Hz 71-D Resampling (Pure NumPy + SciPy, Zero MuJoCo)
# ============================================================================


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin_t = np.sin(theta)
    a = alpha[:, None]
    near = sin_t < 1e-6
    safe_sin = np.where(near, 1.0, sin_t)
    w0 = np.where(near, 1.0 - a, np.sin((1.0 - a) * theta) / safe_sin)
    w1 = np.where(near, a, np.sin(a * theta) / safe_sin)
    q = w0 * q0 + w1 * q1
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def _so3_log_batch(R: np.ndarray) -> np.ndarray:
    """Exact log map SO(3) -> R^3 via SciPy Rotation.as_rotvec."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_rotvec()


def _gradient_fd(x: np.ndarray, dt: float) -> np.ndarray:
    g = np.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2.0 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def decode_and_resample_csv_bytes(payload: bytes, source_fps: float = SOURCE_FPS) -> tuple[np.ndarray, int]:
    """Decode one BONES-SEED 120 Hz G1 CSV payload -> (float16 `[T_50hz, 71]`, source_frames)."""
    from scipy.spatial.transform import Rotation

    text = payload.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, [])
    root_cols = ["Frame", "root_translateX", "root_translateY", "root_translateZ", "root_rotateX", "root_rotateY", "root_rotateZ"]
    joint_cols = [f"{name}_dof" for name in G1_JOINT_NAMES]
    expected_cols = root_cols + joint_cols
    if len(header) != 36 or set(header) != set(expected_cols):
        raise ValueError(f"Unexpected BONES-SEED CSV header ({len(header)} cols)")
    col_idx = {c: i for i, c in enumerate(header)}

    arr = np.loadtxt(io.StringIO(text), delimiter=",", skiprows=1, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_in = int(arr.shape[0])
    if n_in < 2 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid CSV with {n_in} rows or non-finite values")

    frames_col = arr[:, col_idx["Frame"]]
    if not np.array_equal(frames_col, np.arange(n_in, dtype=np.float64)):
        raise ValueError("Non-contiguous Frame column in BONES-SEED CSV")

    p_in = arr[:, [col_idx[c] for c in root_cols[1:4]]] / 100.0
    euler_deg = arr[:, [col_idx[c] for c in root_cols[4:7]]]
    q_xyzw = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()
    quat_in = q_xyzw[:, [3, 0, 1, 2]]
    q_in = np.deg2rad(arr[:, [col_idx[c] for c in joint_cols]])

    # Exact 50 Hz frame count matching MimicNow & canonical BONES-SEED 129,514 fingerprint
    n_out = int(np.floor(((n_in - 1) / source_fps) / CONTROL_DT)) + 1
    if n_out < 2:
        raise ValueError(f"Resampled clip has fewer than 2 frames ({n_out})")

    t = np.arange(n_out, dtype=np.float64) * CONTROL_DT * source_fps
    i0 = np.minimum(np.floor(t).astype(np.int64), n_in - 2)
    a = np.clip(t - i0.astype(np.float64), 0.0, 1.0)

    p = p_in[i0] * (1.0 - a[:, None]) + p_in[i0 + 1] * a[:, None]
    q = q_in[i0] * (1.0 - a[:, None]) + q_in[i0 + 1] * a[:, None]
    quat = _quat_slerp_wxyz(quat_in[i0], quat_in[i0 + 1], a)
    # Canonical positive-w hemisphere for clean fp16 packing
    quat = np.where(quat[:, :1] < 0.0, -quat, quat)
    R = _quat_wxyz_to_mat(quat)

    v = _gradient_fd(p, CONTROL_DT)
    qd = _gradient_fd(q, CONTROL_DT)
    w = np.zeros_like(p)
    if n_out >= 3:
        w[1:-1] = _so3_log_batch(np.matmul(R[2:], np.swapaxes(R[:-2], -1, -2))) / (2.0 * CONTROL_DT)
    w[0] = _so3_log_batch((R[1] @ R[0].T)[None])[0] / CONTROL_DT
    w[-1] = _so3_log_batch((R[-1] @ R[-2].T)[None])[0] / CONTROL_DT

    ref_f16 = np.concatenate((p, quat, q, v, w, qd), axis=-1).astype(np.float16)
    if not np.isfinite(ref_f16).all():
        raise ValueError("Non-finite value after float16 cast")
    return ref_f16, n_in


def _worker_convert_clip(
    payload: bytes,
    filename: str,
    expected_source_frames: int,
    expected_out_frames: int,
    start_row: int,
    mmap_path: str,
    total_frames: int,
) -> str:
    ref_f16, src_n = decode_and_resample_csv_bytes(payload)
    if src_n != expected_source_frames:
        raise ValueError(f"{filename}: CSV has {src_n} rows != metadata {expected_source_frames}")
    if ref_f16.shape[0] != expected_out_frames:
        raise ValueError(f"{filename}: resampled len {ref_f16.shape[0]} != expected {expected_out_frames}")
    mm = np.memmap(mmap_path, dtype=np.float16, mode="r+", shape=(total_frames, REF_DIM))
    mm[start_row : start_row + expected_out_frames] = ref_f16
    return filename


def _select_indices(indices_path: Path, sorted_catalog: list[str]) -> tuple[list[str], str]:
    cat_sha = _catalog_sha256(sorted_catalog)
    idx_list: list[int] = []
    for raw_line in indices_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].split()
            if len(parts) == 2 and parts[0] == "catalog-sha256" and parts[1] != cat_sha:
                raise ValueError(
                    f"{indices_path} catalog-sha256 mismatch: file has {parts[1]}, metadata has {cat_sha}"
                )
            continue
        idx_list.append(int(line))
    if not idx_list or len(set(idx_list)) != len(idx_list):
        raise ValueError(f"Invalid or duplicate indices in {indices_path}")
    if min(idx_list) < 0 or max(idx_list) >= len(sorted_catalog):
        raise ValueError(f"Index out of range 0..{len(sorted_catalog) - 1} in {indices_path}")
    return [sorted_catalog[i] for i in idx_list], cat_sha


# ============================================================================
# Subcommands
# ============================================================================


def cmd_download(args: argparse.Namespace) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface-hub is required for download. Install with: uv sync --extra data"
        ) from exc

    dest = args.data_dir.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    for fname in HF_FILES:
        print(f"[download] fetching {HF_REPO}@{HF_REVISION[:12]}:{fname} ...", flush=True)
        try:
            local = Path(
                hf_hub_download(
                    repo_id=HF_REPO,
                    filename=fname,
                    repo_type="dataset",
                    revision=HF_REVISION,
                    local_dir=dest,
                    token=token,
                )
            )
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            raise SystemExit(
                f"Download of {fname} failed ({type(exc).__name__}, HTTP {status}). "
                f"Request access at https://huggingface.co/datasets/{HF_REPO} and export HF_TOKEN."
            ) from None
        if not args.skip_sha_check:
            if fname == "g1.tar.gz":
                got = _file_sha256(local)
                if got != ARCHIVE_SHA256:
                    raise SystemExit(f"g1.tar.gz SHA-256 mismatch: got {got}, expected {ARCHIVE_SHA256}")
                print(f"[download] verified g1.tar.gz SHA-256 ({got[:12]})", flush=True)
            elif fname == "metadata/seed_metadata_v004.parquet":
                got = _file_sha256(local)
                if got != METADATA_SHA256:
                    raise SystemExit(f"seed_metadata_v004.parquet SHA-256 mismatch: got {got}, expected {METADATA_SHA256}")
                print(f"[download] verified seed_metadata_v004.parquet SHA-256 ({got[:12]})", flush=True)

    idx_dst = dest / INDICES_FILENAME
    print(f"[download] fetching canonical 129,514 index -> {idx_dst} ...", flush=True)
    urllib.request.urlretrieve(INDICES_URL, idx_dst)
    print(f"[download] ready in {dest}", flush=True)


def cmd_pack(args: argparse.Namespace) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to read seed_metadata_v004.parquet. Install with: uv sync --extra data"
        ) from exc

    t0 = time.perf_counter()
    data_dir = args.data_dir.expanduser().resolve()
    archive = data_dir / "g1.tar.gz"
    meta_pq = data_dir / "metadata" / "seed_metadata_v004.parquet"
    indices_file = (
        args.clip_indices.expanduser().resolve()
        if args.clip_indices is not None
        else (data_dir / INDICES_FILENAME)
    )
    for req in (archive, meta_pq):
        if not req.is_file():
            raise FileNotFoundError(f"Required input not found: {req} (run `prepare_bones_seed.py download` first)")
    if not args.all_clips and not indices_file.is_file():
        raise FileNotFoundError(
            f"Clip index file not found: {indices_file} (run `prepare_bones_seed.py download` or pass --clip-indices)"
        )

    rows = pq.read_table(meta_pq, columns=["move_g1_path", "move_duration_frames"]).to_pylist()
    source_frames = {str(r["move_g1_path"]): int(r["move_duration_frames"]) for r in rows}
    sorted_catalog = sorted(source_frames.keys())
    cat_sha = _catalog_sha256(sorted_catalog)

    if args.all_clips:
        selected_paths = sorted_catalog
    else:
        selected_paths, cat_sha = _select_indices(indices_file, sorted_catalog)
    if args.limit is not None and args.limit > 0:
        selected_paths = selected_paths[: int(args.limit)]

    names: list[str] = []
    starts: list[int] = []
    lengths: list[int] = []
    clip_plan: dict[str, tuple[int, int, int]] = {}
    offset = 0
    for p in selected_paths:
        src_n = source_frames[p]
        n_out = int(np.floor(((src_n - 1) / SOURCE_FPS) / CONTROL_DT)) + 1
        names.append(Path(p).stem)
        starts.append(offset)
        lengths.append(n_out)
        clip_plan[p] = (src_n, n_out, offset)
        offset += n_out

    total_frames = offset
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[pack] selected {len(names):,} clips ({total_frames:,} frames, "
        f"{total_frames * REF_DIM * 2 / (1024**3):.2f} GiB fp16, catalog_sha={cat_sha[:12]})",
        flush=True,
    )

    fd, mm_tmp_name = tempfile.mkstemp(prefix=".bones_ref_", suffix=".bin", dir=str(out_path.parent))
    os.close(fd)
    mm_tmp = Path(mm_tmp_name)
    try:
        # Allocate raw fp16 backing file
        mm = np.memmap(mm_tmp, dtype=np.float16, mode="w+", shape=(total_frames, REF_DIM))
        mm.flush()
        del mm

        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        n_workers = max(1, int(args.workers))
        done_count = 0
        seen: set[str] = set()
        pending = set()

        with ProcessPoolExecutor(max_workers=n_workers) as pool, tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                mname = member.name.removeprefix("./")
                if mname not in clip_plan:
                    continue
                if not member.isfile() or mname in seen:
                    raise ValueError(f"Invalid or duplicate archive member: {mname}")
                seen.add(mname)
                src_n, n_out, start_row = clip_plan[mname]
                extracted = tar.extractfile(member)
                assert extracted is not None
                payload = extracted.read()
                pending.add(
                    pool.submit(
                        _worker_convert_clip,
                        payload,
                        mname,
                        src_n,
                        n_out,
                        start_row,
                        str(mm_tmp),
                        total_frames,
                    )
                )
                if len(pending) >= 4 * n_workers:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        fut.result()
                        done_count += 1
                        if done_count % 5000 == 0:
                            print(
                                f"  [pack] {done_count:,}/{len(clip_plan):,} clips ({time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )
                if len(seen) == len(clip_plan):
                    break
            for fut in pending:
                fut.result()
                done_count += 1

        if len(seen) != len(clip_plan):
            missing = sorted(set(clip_plan) - seen)[:5]
            raise RuntimeError(f"Missing {len(clip_plan) - len(seen)} clips in {archive}: {missing}")

        print(f"[pack] resampled {done_count:,} clips in {time.perf_counter() - t0:.1f}s; saving {out_path} ...", flush=True)
        ref_mm = np.memmap(mm_tmp, dtype=np.float16, mode="r", shape=(total_frames, REF_DIM))
        ref_tensor = torch.from_numpy(np.array(ref_mm, copy=False))
        pt_tmp = out_path.with_suffix(".pt.tmp")
        try:
            torch.save({"ref": ref_tensor, "names": names, "starts": starts, "lengths": lengths}, pt_tmp)
            pt_tmp.replace(out_path)
        finally:
            pt_tmp.unlink(missing_ok=True)
            del ref_tensor, ref_mm
    finally:
        mm_tmp.unlink(missing_ok=True)

    if not args.all_clips and args.limit is None and not args.no_verify:
        summary = verify_compact_pt(out_path, fingerprint_json=args.fingerprint_json, catalog_sha=cat_sha)
        print(f"[pack] FINGERPRINT VERIFIED: {json.dumps(summary, indent=2)}", flush=True)
    else:
        print(
            f"[pack] wrote {out_path} ({len(names):,} clips, {total_frames:,} frames) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )


def cmd_from_mimicnow(args: argparse.Namespace) -> None:
    """Fast converter from an existing MimicNow `g1_50hz` store (`states.npy` + `library.json`)."""
    from scipy.spatial.transform import Rotation

    t0 = time.perf_counter()
    store = args.mimicnow_store.expanduser().resolve()
    states_path = store / "states.npy"
    lib_path = store / "library.json"
    if not states_path.is_file() or not lib_path.is_file():
        raise FileNotFoundError(f"Expected states.npy and library.json under {store}")

    lib = json.loads(lib_path.read_text(encoding="utf-8"))
    clips = lib["clips"]
    names = [str(c["name"]) for c in clips]
    starts = [int(c["start"]) for c in clips]
    lengths = [int(c["resampled_frames"]) for c in clips]

    states = np.load(states_path, mmap_mode="r")
    n_frames = int(states.shape[0])
    if states.ndim != 2 or int(states.shape[1]) != 76:
        raise ValueError(f"Expected MimicNow states.npy shape (N, 76), got {states.shape}")
    if sum(lengths) != n_frames:
        raise ValueError(f"library.json total frames {sum(lengths)} != states.npy rows {n_frames}")

    ref_t = torch.empty((n_frames, REF_DIM), dtype=torch.float16)
    ref_np = ref_t.numpy()
    chunk = 262_144
    for s in range(0, n_frames, chunk):
        e = min(s + chunk, n_frames)
        blk = np.asarray(states[s:e], dtype=np.float32)
        p = blk[:, 0:3]
        R = blk[:, 3:12].reshape(-1, 3, 3)
        v = blk[:, 12:15]
        w = blk[:, 15:18]
        q = blk[:, 18:47]
        qd = blk[:, 47:76]
        q_xyzw = Rotation.from_matrix(R).as_quat()
        quat = q_xyzw[:, [3, 0, 1, 2]]
        quat = np.where(quat[:, :1] < 0.0, -quat, quat)
        ref_np[s:e, 0:3] = p
        ref_np[s:e, 3:7] = quat
        ref_np[s:e, 7:36] = q
        ref_np[s:e, 36:39] = v
        ref_np[s:e, 39:42] = w
        ref_np[s:e, 42:71] = qd

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pt_tmp = out_path.with_suffix(".pt.tmp")
    try:
        torch.save({"ref": ref_t, "names": names, "starts": starts, "lengths": lengths}, pt_tmp)
        pt_tmp.replace(out_path)
    finally:
        pt_tmp.unlink(missing_ok=True)

    print(f"[from-mimicnow] wrote {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    if not args.no_verify:
        summary = verify_compact_pt(out_path, fingerprint_json=args.fingerprint_json)
        print(f"[from-mimicnow] FINGERPRINT VERIFIED: {json.dumps(summary, indent=2)}", flush=True)


def cmd_verify(args: argparse.Namespace) -> None:
    summary = verify_compact_pt(
        args.bones_pt.expanduser().resolve(),
        fingerprint_json=args.fingerprint_json.expanduser().resolve(),
    )
    print(json.dumps(summary, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download g1.tar.gz, seed_metadata_v004.parquet, and 129,514 index")
    p_dl.add_argument("--data-dir", type=Path, default=Path("data/raw/bones_seed"))
    p_dl.add_argument("--skip-sha-check", action="store_true", default=False)

    p_pk = sub.add_parser("pack", help="Stream g1.tar.gz -> 50 Hz fp16 bones_seed_129514_compact.pt")
    p_pk.add_argument("--data-dir", type=Path, default=Path("data/raw/bones_seed"))
    p_pk.add_argument("--clip-indices", type=Path, default=None)
    p_pk.add_argument("--all-clips", action="store_true", default=False, help="Pack all 142,220 clips instead of 129,514")
    p_pk.add_argument("--limit", type=int, default=None, help="Pack only first N clips (for smoke tests)")
    p_pk.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p_pk.add_argument("--out", type=Path, default=Path("data/library/bones_seed_129514_compact.pt"))
    p_pk.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    p_pk.add_argument("--no-verify", action="store_true", default=False)

    p_mn = sub.add_parser("from-mimicnow", help="Convert an existing MimicNow g1_50hz store -> compact .pt")
    p_mn.add_argument("--mimicnow-store", type=Path, required=True)
    p_mn.add_argument("--out", type=Path, default=Path("data/library/bones_seed_129514_compact.pt"))
    p_mn.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    p_mn.add_argument("--no-verify", action="store_true", default=False)

    p_vf = sub.add_parser("verify", help="Verify an existing bones_seed_129514_compact.pt against fingerprint JSON")
    p_vf.add_argument("--bones-pt", type=Path, required=True)
    p_vf.add_argument("--fingerprint-json", type=Path, default=DEFAULT_FINGERPRINT_JSON)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "pack":
        cmd_pack(args)
    elif args.cmd == "from-mimicnow":
        cmd_from_mimicnow(args)
    elif args.cmd == "verify":
        cmd_verify(args)


if __name__ == "__main__":
    main()
