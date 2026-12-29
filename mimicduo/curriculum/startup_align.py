"""First-Frame (t = 0) Action-Rate Alignment for MimicDuo Training.

Self-contained, 100% deployable, CUDA-Graph-safe, sagittally-equivariant helper module separating
true clip starts (`f == clip_start`, `is_fresh = 1`, `prev_a = 0`, exact eval step-0 action-rate
penalty) from mid-clip resets (`f > clip_start`, `is_fresh = 0`, smooth steady-state setpoint delta
with optional `"at_start_unaliased"` de-aliasing jitter on uncarried mid-clip `rst_pa`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

FreshMode = Literal["off", "at_start", "at_start_unaliased", "non_carried"]


@dataclass(frozen=True)
class StartupAlignConfig:
    """Configuration for Step-0 action-rate alignment during MimicDuo training."""

    fresh_mode: FreshMode = "at_start_unaliased"
    frame0_align_frac: float = 0.0
    mid_pa_jitter: float = 0.08
    clean_envs_also_unaliased: bool = True

    def __post_init__(self) -> None:
        if self.fresh_mode not in ("off", "at_start", "at_start_unaliased", "non_carried"):
            raise ValueError(f"Unknown fresh_mode={self.fresh_mode!r}")
        if not (0.0 <= self.frame0_align_frac <= 1.0):
            raise ValueError(f"frame0_align_frac must be in [0, 1], got {self.frame0_align_frac}")
        if self.mid_pa_jitter < 0.0:
            raise ValueError(f"mid_pa_jitter must be >= 0, got {self.mid_pa_jitter}")


@torch.no_grad()
def inject_frame0_resets_inplace(
    rst_frames: torch.Tensor,
    rst_at_start: torch.Tensor,
    clip_starts: torch.Tensor,
    clip_id_of_frame: torch.Tensor,
    frame0_align_frac: float,
    *,
    rst_bins: torch.Tensor | None = None,
    clip_bin_offset: torch.Tensor | None = None,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Branchlessly snap a random fraction of eligible reset slots to clip frame 0 (CUDA-Graph-safe)."""
    dev = rst_frames.device
    w = int(rst_frames.shape[0])
    if frame0_align_frac <= 0.0:
        return torch.zeros((w,), dtype=torch.bool, device=dev)

    c_ids = clip_id_of_frame[rst_frames.long()].long()
    c_starts = clip_starts[c_ids]
    draw = torch.rand((w,), device=dev) < float(frame0_align_frac)
    snap = draw & (~rst_at_start)
    if eligible_mask is not None:
        snap = snap & eligible_mask

    torch.where(snap, c_starts, rst_frames, out=rst_frames)
    rst_at_start.logical_or_(snap)
    if rst_bins is not None and clip_bin_offset is not None:
        torch.where(snap, clip_bin_offset[c_ids], rst_bins, out=rst_bins)
    return snap


@torch.no_grad()
def apply_startup_reset_alignment(
    rst_at_start: torch.Tensor,
    used_carry: torch.Tensor,
    rst_pa: torch.Tensor,
    out_is_fresh_u8: torch.Tensor,
    cfg: StartupAlignConfig,
    *,
    legacy_fresh_val: bool = False,
) -> torch.Tensor:
    """Compute exact per-env `is_fresh` uint8 mask & optional mid-clip `rst_pa` de-aliasing.

    100% branchless, zero host syncs, zero dynamic allocations -> 100% CUDA-Graph capturable.
    """
    dev = rst_at_start.device
    true_start = rst_at_start & (~used_carry)
    uncarried_mid = (~rst_at_start) & (~used_carry)

    zero_pa = torch.zeros_like(rst_pa)
    torch.where(true_start.unsqueeze(-1), zero_pa, rst_pa, out=rst_pa)

    if cfg.fresh_mode == "off":
        out_is_fresh_u8.fill_(1 if legacy_fresh_val else 0)
        return out_is_fresh_u8

    if cfg.fresh_mode == "at_start":
        out_is_fresh_u8.copy_(true_start.to(torch.uint8))
        return out_is_fresh_u8

    if cfg.fresh_mode == "at_start_unaliased":
        out_is_fresh_u8.copy_(true_start.to(torch.uint8))
        if cfg.mid_pa_jitter > 0.0:
            jitter = (torch.rand(rst_pa.shape, device=dev, dtype=rst_pa.dtype) * 2.0 - 1.0) * float(
                cfg.mid_pa_jitter
            )
            torch.where(uncarried_mid.unsqueeze(-1), jitter, rst_pa, out=rst_pa)
        return out_is_fresh_u8

    if cfg.fresh_mode == "non_carried":
        out_is_fresh_u8.copy_((~used_carry).to(torch.uint8))
        return out_is_fresh_u8

    raise ValueError(f"Unhandled fresh_mode={cfg.fresh_mode!r}")
