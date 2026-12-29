"""MimicDuo production CUDA-Graph training configuration, runner, and CLI."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "MimicDuoTrainer",
    "apply_bare_sim_overrides",
    "build_argparser",
    "resolve_tier1_tables_path",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "apply_bare_sim_overrides": ("mimicduo.train.config", "apply_bare_sim_overrides"),
    "build_argparser": ("mimicduo.train.config", "build_argparser"),
    "resolve_tier1_tables_path": ("mimicduo.train.config", "resolve_tier1_tables_path"),
    "MimicDuoTrainer": ("mimicduo.train.runner", "MimicDuoTrainer"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
