"""Stateless deterministic per-clip push perturbation tables for robustness evaluation.

Perturbations are keyed strictly by `(seed, clip_id, push_idx, profile_name)` via SplitMix64 so
every shared `(clip_id, step)` prefix receives the bit-exact same impulse regardless of `num_envs`,
clip scheduling order, or early terminations.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

PUSH_PROFILES: dict[str, tuple[float, float, int]] = {
    "clean": (0.0, 0.0, 125),
    "light_push": (0.5, 1.0, 125),
    "strong_push": (1.0, 2.0, 125),
}


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Stateless vectorized SplitMix64 bijective mixer over uint64 arrays."""
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z


def generate_clip_push_table(
    num_clips: int,
    max_pushes: int,
    *,
    seed: int,
    profile_name: str,
    lin_mag: float,
    ang_mag: float,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Build deterministic per-(seed, clip_id, push_idx, profile_name) impulse tables.

    Every entry depends strictly on `(seed, profile_name, clip_id, push_idx, lin_mag, ang_mag)` —
    100% invariant to `num_envs`, scheduling order, and early terminations on shared prefixes.
    Returns `(dv_table [num_clips, max_pushes, 3], dw_table [num_clips, max_pushes, 3], push_table_sha256)`.
    """
    n_c = int(num_clips)
    n_p = max(int(max_pushes), 0)
    if n_c <= 0 or n_p == 0 or (float(lin_mag) == 0.0 and float(ang_mag) == 0.0):
        dv_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        dw_np = np.zeros((max(n_c, 0), n_p, 3), dtype=np.float32)
        sha = hashlib.sha256(
            f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
            + dv_np.tobytes()
            + dw_np.tobytes()
        ).hexdigest()
        return (
            torch.from_numpy(dv_np).to(device=device),
            torch.from_numpy(dw_np).to(device=device),
            sha,
        )

    key_bytes = hashlib.blake2b(
        f"mimicduo_push_v1:{int(seed)}:{str(profile_name)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    base_key = np.uint64(int.from_bytes(key_bytes, "little", signed=False))

    clip_ids = np.arange(n_c, dtype=np.uint64)[:, None, None]
    push_ids = np.arange(n_p, dtype=np.uint64)[None, :, None]
    axes = np.arange(6, dtype=np.uint64)[None, None, :]

    with np.errstate(over="ignore"):
        state = (
            base_key
            ^ (clip_ids * np.uint64(0xD6E8FEB86659FD93))
            ^ (push_ids * np.uint64(0xA5A3564E27F8862D))
            ^ (axes * np.uint64(0x9E3779B97F4A7C15))
        )
    rnd_u64 = _splitmix64(state)
    u01 = (rnd_u64 >> np.uint64(11)).astype(np.float64) * (1.0 / float(1 << 53))
    u_pm1 = (2.0 * u01 - 1.0).astype(np.float32)
    dv_np = np.ascontiguousarray(u_pm1[:, :, 0:3] * np.float32(lin_mag), dtype=np.float32)
    dw_np = np.ascontiguousarray(u_pm1[:, :, 3:6] * np.float32(ang_mag), dtype=np.float32)
    sha = hashlib.sha256(
        f"mimicduo_push_v1:{int(seed)}:{profile_name}:{n_c}:{n_p}:".encode("utf-8")
        + dv_np.tobytes()
        + dw_np.tobytes()
    ).hexdigest()
    return (
        torch.from_numpy(dv_np).to(device=device),
        torch.from_numpy(dw_np).to(device=device),
        sha,
    )


def lookup_clip_push(
    dv_table: torch.Tensor,
    dw_table: torch.Tensor,
    clip_ids: torch.Tensor,
    ep_steps: torch.Tensor,
    push_every: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Look up deterministic per-clip, per-push-index impulses for due environments."""
    push_idx = torch.div(ep_steps.long(), int(push_every), rounding_mode="floor") - 1
    max_p = int(dv_table.shape[1])
    if max_p <= 0:
        z = torch.zeros((int(clip_ids.numel()), 3), dtype=torch.float32, device=dv_table.device)
        return z, z
    if bool((push_idx < 0).any().item()) or bool((push_idx >= max_p).any().item()):
        raise IndexError(
            f"push_idx out of range [0, {max_p - 1}]: min={int(push_idx.min().item())}, max={int(push_idx.max().item())}"
        )
    c_i64 = clip_ids.long()
    return dv_table[c_i64, push_idx], dw_table[c_i64, push_idx]
