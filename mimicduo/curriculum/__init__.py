"""Failure-driven BONES curriculum, fast real-physics exam, oracle branch, and EMA stream."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "BonesFailureCurriculum",
    "BonesFastExam",
    "COS_HALF_STRICT_ORI",
    "OracleBranchManager",
    "OracleStatePool",
    "RealPhysicsCarryBank",
    "RealPhysicsEMAStream",
    "STRICT_ORI_MAX_BAD_STEPS",
    "STRICT_ORI_RAD",
    "StartupAlignConfig",
    "_ExamSymFastActor",
    "build_mirror_bin_map",
    "build_mirror_clip_groups",
    "compute_bones_reference_clusters",
    "save_curriculum_cache",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "RealPhysicsEMAStream": ("mimicduo.curriculum.ema_stream", "RealPhysicsEMAStream"),
    "BonesFastExam": ("mimicduo.curriculum.exam", "BonesFastExam"),
    "_ExamSymFastActor": ("mimicduo.curriculum.exam", "_ExamSymFastActor"),
    "COS_HALF_STRICT_ORI": ("mimicduo.curriculum.failure_curriculum", "COS_HALF_STRICT_ORI"),
    "STRICT_ORI_MAX_BAD_STEPS": ("mimicduo.curriculum.failure_curriculum", "STRICT_ORI_MAX_BAD_STEPS"),
    "STRICT_ORI_RAD": ("mimicduo.curriculum.failure_curriculum", "STRICT_ORI_RAD"),
    "BonesFailureCurriculum": ("mimicduo.curriculum.failure_curriculum", "BonesFailureCurriculum"),
    "RealPhysicsCarryBank": ("mimicduo.curriculum.failure_curriculum", "RealPhysicsCarryBank"),
    "build_mirror_bin_map": ("mimicduo.curriculum.failure_curriculum", "build_mirror_bin_map"),
    "build_mirror_clip_groups": ("mimicduo.curriculum.failure_curriculum", "build_mirror_clip_groups"),
    "compute_bones_reference_clusters": ("mimicduo.curriculum.failure_curriculum", "compute_bones_reference_clusters"),
    "save_curriculum_cache": ("mimicduo.curriculum.failure_curriculum", "save_curriculum_cache"),
    "OracleBranchManager": ("mimicduo.curriculum.oracle_branch", "OracleBranchManager"),
    "OracleStatePool": ("mimicduo.curriculum.oracle_branch", "OracleStatePool"),
    "StartupAlignConfig": ("mimicduo.curriculum.startup_align", "StartupAlignConfig"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
