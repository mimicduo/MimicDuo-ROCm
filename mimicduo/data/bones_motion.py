"""Ultra-Low-VRAM fp16 BONES-SEED GPU Motion Library & Scalable 1M-Bin Sampler.

Designed for 129,487 clips / 47,343,979 frames (bones_seed_compact.pt, 6.26 GiB fp16):
  - Keeps ONLY ref (N, 71) fp16 (~6.26 GiB) + last_i32 (~0.18 GiB) + clip_id_i32 (~0.18 GiB)
    + clip/1s-bin tables (~0.014 GiB) on GPU -> <= 6.65 GiB total VRAM!
  - NEVER precomputes (47.3M, 14, 3) body poses or (47.3M, 68) goal_feat!
  - Materializes exact qpos_xyzw, qvel (body-frame qvel[3:6] = R^T @ root_w), 14-body FK
    (exact MuJoCo mjOBJ_BODY COM linear velocity), goal_ref (680D), and ref_grav_z on the fly
    via fused CUDA kernel g1_launch_bones_materialize_ref (< 0.02 ms for W=4096, 100% CUDA-Graph-safe).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mimicduo.engine.task_ops import BM_NUM_BODIES, G1_NQ, G1_NV, G1TaskEngine

from mimicduo.data.motion import (
    BIN_SIZE,
    DEFAULT_BAKED_MODEL,
    FUTURE,
    GOAL_FRAME_DIM,
    MAX_REWARD,
    Q0_NP_F64,
)

BONES_REF_COLS = 71


def compute_names_sha256(names: list[str]) -> str:
    """Canonical compact-JSON clip-order SHA-256 matching `results/bones_seed_129514_fingerprint.json`."""
    payload = json.dumps(list(names), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_legacy_names_sha256(names: list[str]) -> tuple[str, str]:
    """Legacy newline-delimited SHA-256 digests (commit 6290208 pre-unification compatibility)."""
    joined = "\n".join(names).encode("utf-8")
    return (
        hashlib.sha256(joined).hexdigest(),
        hashlib.sha256(joined + b"\n").hexdigest(),
    )


def verify_names_sha256(
    saved_sha: str | None,
    names: list[str],
    *,
    label: str,
    expected_sha: str | None = None,
) -> str:
    """Verify stored clip-order SHA-256 against canonical compact-JSON fingerprint.

    Returns ``"canonical"`` on exact match, ``"legacy"`` (with explicit ``DeprecationWarning``)
    if it matches a pre-v3.1.1 newline-delimited hash of the exact same ordered names, and raises
    ``ValueError`` on missing, stale, or reordered catalog fingerprints.
    """
    canon = expected_sha if expected_sha else compute_names_sha256(names)
    if not saved_sha:
        raise ValueError(f"{label} is missing required 'names_sha256' fingerprint (expected {canon[:12]})")
    s = str(saved_sha)
    if s == canon:
        return "canonical"
    leg_no_nl, leg_nl = compute_legacy_names_sha256(names)
    if s == leg_no_nl or s == leg_nl:
        warnings.warn(
            f"{label} uses legacy newline-delimited names_sha256 ({s[:12]}); "
            f"rebuild with v3.1.1+ to store canonical compact-JSON fingerprint ({canon[:12]}).",
            DeprecationWarning,
            stacklevel=2,
        )
        return "legacy"
    raise ValueError(
        f"{label} names_sha256 mismatch (stale or reordered catalog!): "
        f"got {s[:16]}, expected canonical {canon[:16]}"
    )


def export_bones_mmap_dir(bones_pt: str | Path, out_dir: str | Path) -> Path:
    """Export a compact BONES .pt archive to a zero-copy raw mmap directory (`ref.bin` + `meta.pt`)."""
    src = Path(bones_pt).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    pack = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    ref = pack["ref"].contiguous()
    if ref.ndim != 2 or ref.shape[1] != BONES_REF_COLS or ref.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Unsupported ref shape/dtype: {ref.shape} / {ref.dtype}")
    names = list(pack["names"])
    starts_np = np.asarray(pack["starts"], dtype=np.int64)
    lengths_np = np.asarray(pack["lengths"], dtype=np.int64)
    ref_bin = dst / "ref.bin"
    tmp_bin = dst / "ref.bin.tmp"
    ref_np = ref.numpy()
    ref_np.tofile(str(tmp_bin))
    tmp_bin.replace(ref_bin)
    meta = {
        "format": "bones_mmap_v1",
        "names": names,
        "starts": starts_np,
        "lengths": lengths_np,
        "n_frames": int(ref.shape[0]),
        "n_clips": int(len(names)),
        "ref_cols": int(BONES_REF_COLS),
        "ref_dtype": "float16" if ref.dtype == torch.float16 else "float32",
        "names_sha256": compute_names_sha256(names),
        "source_pt": str(src),
    }
    tmp_meta = dst / "meta.pt.tmp"
    torch.save(meta, tmp_meta)
    tmp_meta.replace(dst / "meta.pt")
    return dst



def _repeat_interleave_1d(vals: torch.Tensor, repeats: torch.Tensor, *, total: int | None = None) -> torch.Tensor:
    """ROCm-safe 1D repeat_interleave (avoids PyTorch 2.9+rocm6.4 hipErrorIllegalState on gfx1100)."""
    if vals.device.type != "cuda" or torch.version.hip is None:
        return torch.repeat_interleave(vals, repeats, output_size=total)
    rep64 = repeats.to(torch.int64)
    cum = torch.cumsum(rep64, dim=0)
    n_out = int(total) if total is not None else (int(cum[-1].item()) if cum.numel() > 0 else 0)
    if n_out == 0:
        return torch.empty((0,), dtype=vals.dtype, device=vals.device)
    if n_out < (1 << 31) - 1:
        pos = torch.arange(n_out, dtype=torch.int32, device=vals.device)
        idx = torch.searchsorted(cum.to(torch.int32), pos, right=True)
    else:
        pos = torch.arange(n_out, dtype=torch.int64, device=vals.device)
        idx = torch.searchsorted(cum, pos, right=True)
    return vals[idx]


class BonesMotionLibGPU:
    """Compact GPU-resident fp16/fp32 motion library with zero-alloc CUDA FK materializer."""

    def __init__(
        self,
        source: str | Path | dict[str, Any],
        *,
        device: str | torch.device = "cuda:0",
        q0_np: np.ndarray | None = None,
        model_path: str | Path = DEFAULT_BAKED_MODEL,
        engine: G1TaskEngine | None = None,
        fps: float = 50.0,
        async_ref_h2d: bool = False,
        async_min_frames: int = 500_000,
        async_chunk_frames: int = 1_000_000,
    ):
        self.device = torch.device(device)
        self.fps = float(fps)
        self.model_path = Path(model_path).resolve()
        self.is_bones = True
        self._q0_np = Q0_NP_F64.astype(np.float32) if q0_np is None else np.asarray(q0_np, dtype=np.float32)
        self._ref_mm: Any = None
        self._ref_dma_thread: threading.Thread | None = None
        self._ref_dma_stream: torch.cuda.Stream | None = None
        self._ref_dma_err: BaseException | None = None
        self._ref_ready: bool = True
        self._last_async_used: bool = False
        self._last_async_thread_started: bool = False
        self._last_async_chunks: int = 0
        self._last_async_tail_rows: int = 0
        self._last_async_buffer_reuses: int = 0
        self.source_dir: Path | None = None
        self._names_sha256_cache: str | None = None
        _deferred_meta_sha: tuple[str | None, str] | None = None

        if isinstance(source, dict):
            pack = source
            self.source_path: str | None = None
            ref_cpu = pack["ref"]
            names = list(pack["names"])
            starts_np = np.asarray(pack["starts"], dtype=np.int64)
            lengths_np = np.asarray(pack["lengths"], dtype=np.int64)
        else:
            p = Path(source).resolve()
            self.source_path = str(p)
            if p.is_dir() and (p / "meta.pt").is_file() and (p / "ref.bin").is_file():
                self.source_dir = p
                meta = torch.load(p / "meta.pt", map_location="cpu", weights_only=False)
                names = list(meta["names"])
                starts_np = np.asarray(meta["starts"], dtype=np.int64)
                lengths_np = np.asarray(meta["lengths"], dtype=np.int64)
                n_frames_m = int(meta["n_frames"])
                dt_str = str(meta.get("ref_dtype", "float16"))
                np_dt = np.float16 if dt_str == "float16" else np.float32
                _deferred_meta_sha = (meta.get("names_sha256"), str(p / "meta.pt"))
                mm = np.memmap(p / "ref.bin", dtype=np_dt, mode="r", shape=(n_frames_m, BONES_REF_COLS))
                self._ref_mm = mm
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    ref_cpu = torch.frombuffer(
                        memoryview(mm), dtype=(torch.float16 if dt_str == "float16" else torch.float32)
                    ).view(n_frames_m, BONES_REF_COLS)
            else:
                pack = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                if not isinstance(pack, dict) or not {"ref", "names", "starts", "lengths"} <= pack.keys():
                    raise ValueError("Compact BONES library must contain keys: ref, names, starts, lengths")
                ref_cpu = pack["ref"]
                names = list(pack["names"])
                starts_np = np.asarray(pack["starts"], dtype=np.int64)
                lengths_np = np.asarray(pack["lengths"], dtype=np.int64)

        if not isinstance(ref_cpu, torch.Tensor) or ref_cpu.ndim != 2 or ref_cpu.shape[1] != BONES_REF_COLS:
            raise ValueError(f"Expected ref shape (N, 71), got {getattr(ref_cpu, 'shape', None)}")
        if ref_cpu.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"Expected ref dtype fp16 or fp32, got {ref_cpu.dtype}")

        if len(names) == 0 or not (len(names) == len(starts_np) == len(lengths_np)):
            raise ValueError("Invalid compact clip metadata (names/starts/lengths mismatch)")
        if int(lengths_np.min()) < 2:
            raise ValueError(f"All clips must have length >= 2, got min={int(lengths_np.min())}")
        if int(lengths_np.sum()) != int(ref_cpu.shape[0]):
            raise ValueError(
                f"Sum of clip lengths ({int(lengths_np.sum())}) != ref.shape[0] ({int(ref_cpu.shape[0])})"
            )

        self.names: list[str] = names
        self.n_clips = int(len(names))
        self.n_frames = int(ref_cpu.shape[0])
        self.starts_np = starts_np
        self.lengths_np = lengths_np

        dev = self.device
        # 1. Core compact trajectory table: (N_frames, 71) fp16 (~6.26 GiB for BONES-SEED)
        #    When async_ref_h2d=True on CUDA for large libraries, overlap double-buffered pinned PCIe DMA
        #    with model/curriculum initialization so H2D hides completely behind __init__!
        self.is_fp16 = bool(ref_cpu.dtype == torch.float16)
        min_async = max(int(async_min_frames), 1)
        chunk_cfg = max(int(async_chunk_frames), 1)
        use_async_dma = bool(async_ref_h2d and dev.type == "cuda" and ref_cpu.device.type == "cpu" and self.n_frames >= min_async)
        if use_async_dma:
            self._last_async_used = True
            self.ref = torch.empty((self.n_frames, BONES_REF_COLS), dtype=ref_cpu.dtype, device=dev)
            dma_stream = torch.cuda.Stream(device=dev)
            self._ref_dma_stream = dma_stream
            self._ref_ready = False
            ref_src = ref_cpu
            ref_dst = self.ref

            def _dma_worker() -> None:
                try:
                    self._last_async_thread_started = True
                    torch.cuda.set_device(dev)
                    chunk_rows = chunk_cfg  # default 1_000_000 (~142 MB fp16 staging chunk)
                    bufs = [
                        torch.empty((min(chunk_rows, self.n_frames), BONES_REF_COLS), dtype=ref_src.dtype, pin_memory=True)
                        for _ in range(2)
                    ]
                    evs = [torch.cuda.Event() for _ in range(2)]
                    idx = 0
                    reuses = 0
                    tail_rows = 0
                    src_is_contig = bool(ref_src.is_contiguous())
                    src_base = int(ref_src.data_ptr()) if src_is_contig else 0
                    row_bytes = int(BONES_REF_COLS * ref_src.element_size())
                    for s in range(0, self.n_frames, chunk_rows):
                        e = min(s + chunk_rows, self.n_frames)
                        bi = idx & 1
                        if idx >= 2:
                            evs[bi].synchronize()
                            reuses += 1
                        tail_rows = int(e - s)
                        if src_is_contig:
                            ctypes.memmove(int(bufs[bi].data_ptr()), src_base + int(s) * row_bytes, tail_rows * row_bytes)
                        else:
                            bufs[bi][:tail_rows].copy_(ref_src[s:e])
                        with torch.cuda.stream(dma_stream):
                            ref_dst[s:e].copy_(bufs[bi][:tail_rows], non_blocking=True)
                            evs[bi].record(dma_stream)
                        idx += 1
                    self._last_async_chunks = int(idx)
                    self._last_async_tail_rows = int(tail_rows)
                    self._last_async_buffer_reuses = int(reuses)
                    dma_stream.synchronize()
                except BaseException as exc:  # pragma: no cover
                    self._ref_dma_err = exc

            t_dma = threading.Thread(target=_dma_worker, name="bones_ref_dma", daemon=True)
            self._ref_dma_thread = t_dma
            t_dma.start()
        else:
            self.ref = ref_cpu.to(device=dev).contiguous()
            self._ref_ready = True

        # Overlap clip-name SHA-256 verification behind background PCIe DMA!
        if _deferred_meta_sha is not None:
            saved_sha, sha_label = _deferred_meta_sha
            canon_sha = compute_names_sha256(names)
            if saved_sha:
                verify_names_sha256(saved_sha, names, label=sha_label, expected_sha=canon_sha)
            self._names_sha256_cache = canon_sha

        # 2. Compact int32 clip & per-frame indices (~0.36 GiB total for 47.34M frames)
        self.starts_i32 = torch.from_numpy(starts_np.astype(np.int32)).to(dev).contiguous()
        self.lengths_i32 = torch.from_numpy(lengths_np.astype(np.int32)).to(dev).contiguous()
        self.clip_end_i32 = (self.starts_i32 + self.lengths_i32 - 1).contiguous()

        clips_i32 = torch.arange(self.n_clips, dtype=torch.int32, device=dev)
        self.clip_id_i32 = _repeat_interleave_1d(clips_i32, self.lengths_i32, total=self.n_frames).contiguous()
        self.last_i32 = self.clip_end_i32[self.clip_id_i32.long()].contiguous()

        # 3. 1-second bin tables (~12 MB for ~1.01M bins; ZERO n_frames-sized bins/cdf arrays!)
        bins_per_clip = (self.lengths_i32 + (BIN_SIZE - 1)) // BIN_SIZE
        self.bins_per_clip_i32 = bins_per_clip.contiguous()
        self.clip_bin_offset_i32 = (
            torch.cumsum(bins_per_clip.to(torch.int64), dim=0) - bins_per_clip.to(torch.int64)
        ).to(torch.int32).contiguous()
        self.bin_clip_i32 = _repeat_interleave_1d(clips_i32, bins_per_clip).contiguous()
        self.n_bins = int(self.bin_clip_i32.shape[0])
        local_bin = (
            torch.arange(self.n_bins, dtype=torch.int32, device=dev)
            - self.clip_bin_offset_i32[self.bin_clip_i32.long()]
        )
        self.bin_start_i32 = (self.starts_i32[self.bin_clip_i32.long()] + local_bin * BIN_SIZE).contiguous()
        # Number of VALID (non-terminal: f < clip_end) frames in each 1s bin (0 .. 50)
        rem_valid = self.clip_end_i32[self.bin_clip_i32.long()] - self.bin_start_i32
        self.bin_valid_len_i32 = rem_valid.clamp(min=0, max=BIN_SIZE).contiguous()

        # Lightweight compatibility aliases (NO n_frames int64 arrays!)
        self.starts = self.starts_i32
        self.lengths = self.lengths_i32
        self._engine: G1TaskEngine | None = engine
        self._ws_cache: dict[tuple[int, int, int, bool], dict[str, torch.Tensor]] = {}

    @property
    def names_sha256(self) -> str:
        if self._names_sha256_cache is None:
            self._names_sha256_cache = compute_names_sha256(self.names)
        return self._names_sha256_cache

    def wait_ref_ready(self) -> None:
        """Ensure any background async pinned-DMA H2D transfer of `self.ref` has completed."""
        if self._ref_ready:
            return
        if self._ref_dma_thread is not None:
            self._ref_dma_thread.join()
            self._ref_dma_thread = None
        if self._ref_dma_err is not None:
            err = self._ref_dma_err
            self._ref_dma_err = None
            raise RuntimeError("Background BONES ref H2D DMA failed") from err
        if self._ref_dma_stream is not None and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).wait_stream(self._ref_dma_stream)
            self._ref_dma_stream = None
        self._ref_ready = True

    def bind_engine(self, engine: G1TaskEngine) -> None:
        """Bind an existing G1TaskEngine so materialize() reuses its CUDA context & model constants."""
        self._engine = engine

    def _get_engine(self) -> G1TaskEngine:
        if self._engine is None:
            self._engine = G1TaskEngine(
                num_envs=1,
                max_horizon=0,
                device=self.device,
                model_path=self.model_path,
                q0=self._q0_np,
            )
        return self._engine

    def memory_bytes(self) -> int:
        """Exact GPU memory footprint (bytes) of all resident motion library tensors."""
        ts = (
            self.ref,
            self.starts_i32,
            self.lengths_i32,
            self.clip_end_i32,
            self.clip_id_i32,
            self.last_i32,
            self.bins_per_clip_i32,
            self.clip_bin_offset_i32,
            self.bin_clip_i32,
            self.bin_start_i32,
            self.bin_valid_len_i32,
        )
        return int(sum(t.numel() * t.element_size() for t in ts))

    @torch.no_grad()
    def frame_to_bin(self, frames: torch.Tensor) -> torch.Tensor:
        """O(1) GPU frame -> 1s-bin index mapping with zero n_frames-sized bin arrays."""
        f_i64 = frames if frames.dtype == torch.long else frames.long()
        c = self.clip_id_i32[f_i64].long()
        return self.clip_bin_offset_i32[c].long() + torch.div(
            f_i64 - self.starts_i32[c].long(), BIN_SIZE, rounding_mode="floor"
        )

    @torch.no_grad()
    def frame_last(self, frames: torch.Tensor) -> torch.Tensor:
        """Return clip last frame index for each frame in `frames` (int64 or int32 matching input)."""
        f_i64 = frames if frames.dtype == torch.long else frames.long()
        out = self.last_i32[f_i64]
        return out.to(frames.dtype)

    def allocate_workspace(
        self,
        num_worlds: int,
        *,
        goal_steps: int = FUTURE,
        goal_out_dim: int = 0,
        with_prev: bool = False,
        with_goal_bf16: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Preallocate fixed-address [W, ...] materialization workspace (CUDA-Graph-safe)."""
        W = int(num_worlds)
        odim = int(goal_out_dim) if goal_out_dim > 0 else int(goal_steps) * GOAL_FRAME_DIM
        dev = self.device
        ws: dict[str, torch.Tensor] = {
            "qpos_xyzw": torch.empty((2 * W if with_prev else W, G1_NQ), dtype=torch.float32, device=dev),
            "qvel": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "body_pos": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "body_quat_wxyz": torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev),
            "body_lin_vel": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "body_ang_vel": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "goal_ref": torch.empty((W, odim), dtype=torch.float32, device=dev),
            "ref_grav_z": torch.empty((W,), dtype=torch.float32, device=dev),
            "idx_cur": torch.arange(W, dtype=torch.int32, device=dev),
            "idx_prev": torch.arange(W, 2 * W, dtype=torch.int32, device=dev),
        }
        if with_goal_bf16:
            ws["goal_ref_bf16"] = torch.empty((W, odim), dtype=torch.bfloat16, device=dev)
        return ws

    @torch.no_grad()
    def materialize(
        self,
        frames: torch.Tensor,
        *,
        prev_frames: torch.Tensor | None = None,
        goal_steps: int = FUTURE,
        out: dict[str, torch.Tensor] | None = None,
        out_qpos: torch.Tensor | None = None,
        out_qvel: torch.Tensor | None = None,
        out_bpos: torch.Tensor | None = None,
        out_bquat: torch.Tensor | None = None,
        out_blin: torch.Tensor | None = None,
        out_bang: torch.Tensor | None = None,
        out_goal_f32: torch.Tensor | None = None,
        out_goal_bf16: torch.Tensor | None = None,
        out_ref_grav_z: torch.Tensor | None = None,
        engine: G1TaskEngine | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Materialize full reference batch into static [W, ...] buffers (zero-alloc if `out` or `out_*` given)."""
        if not self._ref_ready:
            self.wait_ref_ready()
        f_i32 = frames if frames.dtype == torch.int32 else frames.to(torch.int32)
        p_i32 = (
            None
            if prev_frames is None
            else (prev_frames if prev_frames.dtype == torch.int32 else prev_frames.to(torch.int32))
        )
        W = int(f_i32.shape[0])
        has_kw_out = any(
            x is not None
            for x in (out_qpos, out_qvel, out_bpos, out_bquat, out_blin, out_bang, out_goal_f32, out_goal_bf16, out_ref_grav_z)
        )
        if out is None and not has_kw_out:
            out = self.allocate_workspace(W, goal_steps=goal_steps, with_prev=(p_i32 is not None))
        eng = self._get_engine() if engine is None else engine
        if out is not None:
            qp = out.get("qpos_xyzw", out_qpos)
            qv = out.get("qvel", out_qvel)
            bp = out.get("body_pos", out_bpos)
            bq = out.get("body_quat_wxyz", out_bquat)
            bl = out.get("body_lin_vel", out_blin)
            ba = out.get("body_ang_vel", out_bang)
            g_f32 = out.get("goal_ref", out_goal_f32)
            g_bf16 = out.get("goal_ref_bf16", out_goal_bf16)
            gz = out.get("ref_grav_z", out_ref_grav_z)
        else:
            qp, qv = out_qpos, out_qvel
            bp, bq, bl, ba = out_bpos, out_bquat, out_blin, out_bang
            g_f32, g_bf16, gz = out_goal_f32, out_goal_bf16, out_ref_grav_z
        odim = 0
        if g_f32 is not None:
            odim = int(g_f32.shape[-1])
        elif g_bf16 is not None:
            odim = int(g_bf16.shape[-1])
        eng.bones_materialize_ref(
            self.ref,
            f_i32,
            ref_last_i32=self.last_i32,
            prev_frames_i32=p_i32,
            goal_steps=int(goal_steps) if (g_f32 is not None or g_bf16 is not None) else 0,
            goal_out_dim=odim,
            out_qpos_xyzw=qp,
            out_qvel=qv,
            out_body_pos=bp,
            out_body_quat_wxyz=bq,
            out_body_lin_vel=bl,
            out_body_ang_vel=ba,
            out_goal_ref_f32=g_f32,
            out_goal_ref_bf16=g_bf16,
            out_ref_grav_z=gz,
        )
        return out

    @torch.no_grad()
    def decode_qpos_qvel(
        self,
        frames: torch.Tensor,
        *,
        need_qvel: bool = True,
        need_grav_z: bool = False,
        out_qpos: torch.Tensor | None = None,
        out_qvel: torch.Tensor | None = None,
        out_grav_z: torch.Tensor | None = None,
        engine: G1TaskEngine | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Fast zero-FK decode of qpos_xyzw [W, 36], body-frame qvel [W, 35], and optional ref_grav_z [W]."""
        if not self._ref_ready:
            self.wait_ref_ready()
        f_i32 = frames if frames.dtype == torch.int32 else frames.to(torch.int32)
        W = int(f_i32.shape[0])
        dev = self.device
        qp = out_qpos if out_qpos is not None else torch.empty((W, G1_NQ), dtype=torch.float32, device=dev)
        qv = (
            (out_qvel if out_qvel is not None else torch.empty((W, G1_NV), dtype=torch.float32, device=dev))
            if need_qvel
            else None
        )
        gz = (
            (out_grav_z if out_grav_z is not None else torch.empty((W,), dtype=torch.float32, device=dev))
            if need_grav_z
            else None
        )
        eng = self._get_engine() if engine is None else engine
        eng.bones_materialize_ref(
            self.ref,
            f_i32,
            out_qpos_xyzw=qp,
            out_qvel=qv,
            out_ref_grav_z=gz,
        )
        return qp, qv, gz

    @torch.no_grad()
    def decode_joints(self, frames: torch.Tensor) -> torch.Tensor:
        """Fast zero-FK decode of reference 29 joint positions [..., 29] fp32."""
        f_i64 = frames if frames.dtype == torch.long else frames.long()
        return self.ref[f_i64, 7:36].float()

    @torch.no_grad()
    def goal_ref(
        self,
        frames: torch.Tensor,
        *,
        goal_steps: int = FUTURE,
        out: torch.Tensor | None = None,
        engine: G1TaskEngine | None = None,
    ) -> torch.Tensor:
        """Gather `goal_steps` future reference goal features clamped at clip end -> [..., goal_steps*68]."""
        orig_shape = frames.shape
        flat_i32 = frames.reshape(-1)
        if flat_i32.dtype != torch.int32:
            flat_i32 = flat_i32.to(torch.int32)
        N = int(flat_i32.shape[0])
        gdim = int(goal_steps) * GOAL_FRAME_DIM
        out_flat = (
            out.reshape(N, gdim)
            if out is not None
            else torch.empty((N, gdim), dtype=torch.float32, device=self.device)
        )
        eng = self._get_engine() if engine is None else engine
        eng.bones_materialize_ref(
            self.ref,
            flat_i32,
            ref_last_i32=self.last_i32,
            goal_steps=int(goal_steps),
            goal_out_dim=gdim,
            out_goal_ref_f32=out_flat,
        )
        return out_flat.reshape(*orig_shape, gdim)
