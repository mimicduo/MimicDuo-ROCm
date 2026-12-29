"""Symmetric actor/critic networks, pi_body kinematics, HL-Gauss distributional critic, and NorMuon."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "FastActor",
    "FastDoubleCritic",
    "FastRewardNormalizer",
    "FastRunningNorm",
    "FlashSACActor",
    "FlashSACDoubleCritic",
    "FlatGSACPack",
    "G1LocalPiBodyTorch",
    "G1TrackingTask",
    "PI_BODY_DIM",
    "build_aobs_map",
    "build_cobs_map",
    "launch_pi_body_bwd",
    "launch_pi_body_fwd",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "FastRewardNormalizer": ("mimicduo.nn.fast_kernels", "FastRewardNormalizer"),
    "FastRunningNorm": ("mimicduo.nn.fast_kernels", "FastRunningNorm"),
    "FlatGSACPack": ("mimicduo.nn.fast_kernels", "FlatGSACPack"),
    "FastActor": ("mimicduo.nn.fast_nets", "FastActor"),
    "FastDoubleCritic": ("mimicduo.nn.fast_nets", "FastDoubleCritic"),
    "FlashSACActor": ("mimicduo.nn.networks", "FlashSACActor"),
    "FlashSACDoubleCritic": ("mimicduo.nn.networks", "FlashSACDoubleCritic"),
    "G1TrackingTask": ("mimicduo.nn.networks", "G1TrackingTask"),
    "PI_BODY_DIM": ("mimicduo.nn.pi_body", "PI_BODY_DIM"),
    "G1LocalPiBodyTorch": ("mimicduo.nn.pi_body", "G1LocalPiBodyTorch"),
    "launch_pi_body_bwd": ("mimicduo.nn.pi_body", "launch_pi_body_bwd"),
    "launch_pi_body_fwd": ("mimicduo.nn.pi_body", "launch_pi_body_fwd"),
    "build_aobs_map": ("mimicduo.nn.sym", "build_aobs_map"),
    "build_cobs_map": ("mimicduo.nn.sym", "build_cobs_map"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
