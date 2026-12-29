"""Thin adapter forwarding ``mimicduo.engine.capsule_sc`` to ``motrixgrad.g1.capsule_sc``."""

from __future__ import annotations

from motrixgrad.g1.capsule_sc import (
    DEFAULT_CAPSULE_BIN,
    MAX_STEP_REWARD,
    NativeCapsuleLegSeparator,
    NativeCapsuleSelfCollisionCost,
    _CapsuleSCConfig,
    _check_cuda_rc,
    _get_lib,
    _load_model_handle,
    _stream_ptr,
)

__all__ = [
    "DEFAULT_CAPSULE_BIN",
    "MAX_STEP_REWARD",
    "NativeCapsuleSelfCollisionCost",
    "NativeCapsuleLegSeparator",
    "_CapsuleSCConfig",
    "_get_lib",
    "_load_model_handle",
    "_stream_ptr",
    "_check_cuda_rc",
]
