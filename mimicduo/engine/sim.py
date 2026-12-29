"""Thin adapter forwarding ``mimicduo.engine.sim`` to ``motrixgrad.g1.sim``."""

from __future__ import annotations

from motrixgrad.g1.sim import (
    DEFAULT_BAKED,
    G1_FLAG_CON_OVERFLOW,
    G1_FLAG_FAILED,
    G1_FLAG_NONCONV,
    G1_MAX_CONTACTS,
    G1_NB,
    G1_NQ,
    G1_NU,
    G1_NUM_LINKS,
    G1_NV,
    G1_TAPE_BYTES,
    G1CudaSim,
    G1Kinematics,
    _G1AdjConfig,
    _G1SimConfig,
    _ptr,
)

__all__ = [
    "DEFAULT_BAKED",
    "G1_NB",
    "G1_NUM_LINKS",
    "G1_NQ",
    "G1_NV",
    "G1_NU",
    "G1_MAX_CONTACTS",
    "G1_TAPE_BYTES",
    "G1_FLAG_NONCONV",
    "G1_FLAG_FAILED",
    "G1_FLAG_CON_OVERFLOW",
    "G1CudaSim",
    "G1Kinematics",
    "_G1SimConfig",
    "_G1AdjConfig",
    "_ptr",
]
