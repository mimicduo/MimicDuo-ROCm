"""MimicDuo: Differentiable First-Order Max-Ent Whole-Body Humanoid Motion Tracking on CUDA."""
from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BonesFailureCurriculum",
    "BonesFastExam",
    "BonesMotionLibGPU",
    "G1CudaSim",
    "G1TaskEngine",
    "MimicDuoTrainer",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BonesFailureCurriculum": ("mimicduo.curriculum.failure_curriculum", "BonesFailureCurriculum"),
    "BonesFastExam": ("mimicduo.curriculum.exam", "BonesFastExam"),
    "BonesMotionLibGPU": ("mimicduo.data.bones_motion", "BonesMotionLibGPU"),
    "G1CudaSim": ("mimicduo.engine.sim", "G1CudaSim"),
    "G1TaskEngine": ("mimicduo.engine.task_ops", "G1TaskEngine"),
    "MimicDuoTrainer": ("mimicduo.train.runner", "MimicDuoTrainer"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        import importlib

        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
