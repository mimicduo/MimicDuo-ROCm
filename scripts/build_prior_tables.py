#!/usr/bin/env python3
"""Build GPU-ready offline risky-moment & rare-posture CSR prior sampling tables for MimicDuo-ROCm.

Computes the 7 kinematic risky-moment classes and Fibonacci-sphere rare-posture visit intervals
directly from a compact BONES-SEED `.pt` archive (zero external motion store required), verifies
clip count and canonical `compact_json_v1` `names_sha256`, and writes a validated `.pt` CSR table
file for MimicDuo-ROCm training.

Usage (standalone — recommended):
    uv run scripts/build_prior_tables.py \
        --bones-pt /path/to/bones_seed_129514_compact.pt \
        --out /path/to/bones_seed_129514_prior_tables.pt

Optional compatibility mode (converting precomputed compact/{moments.npy,postures.npy,meta.json}):
    uv run scripts/build_prior_tables.py \
        --source-store /path/to/motion_store \
        --bones-pt /path/to/bones_seed_129514_compact.pt \
        --out /path/to/bones_seed_129514_prior_tables.pt
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    """Canonical compact_json_v1 SHA-256 matching mimicduo.data.bones_motion.compute_names_sha256."""
    return hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode("utf-8")).hexdigest()


KINDS = (
    "in the air",
    "pelvis up or down by .25 m",
    "on one foot for .5 s",
    "hands, knees or trunk on the floor",
    "pelvis below .5 m",
    "turning faster than 3 rad/s",
    "the clip starts inside the floor",
)
DEEP = 0.12
NEAR = 0.10
STEP = 5
WINDOW = 9

POSTURE_DIRECTIONS = 32
POSTURE_HEIGHTS = (0.2, 0.4, 0.6)
POSTURE_TOTAL = POSTURE_DIRECTIONS * (len(POSTURE_HEIGHTS) + 1)
POSTURE_FEWEST = 8
POSTURE_MOST_FRAC = 0.04


def _quat_wxyz_to_mat_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    out[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[..., 0, 1] = 2.0 * (x * y - w * z)
    out[..., 0, 2] = 2.0 * (x * z + w * y)
    out[..., 1, 0] = 2.0 * (x * y + w * z)
    out[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[..., 1, 2] = 2.0 * (y * z - w * x)
    out[..., 2, 0] = 2.0 * (x * z - w * y)
    out[..., 2, 1] = 2.0 * (y * z + w * x)
    out[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def _quat_wxyz_to_row2_np(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), axis=-1)


def _fib_directions(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    polar = np.arccos(1.0 - 2.0 * (k + 0.5) / n)
    around = np.pi * (1.0 + 5.0**0.5) * k
    return np.stack((np.cos(around) * np.sin(polar), np.sin(around) * np.sin(polar), np.cos(polar)), axis=1)


class _KinTreeNP:
    def __init__(
        self,
        body_names: list[str],
        parent: list[int],
        joint_idx: list[int],
        axes: np.ndarray,
        off_p: np.ndarray,
        off_R: np.ndarray,
        surf_body: np.ndarray,
        surf_point: np.ndarray,
        surf_radius: np.ndarray,
        source_desc: str,
    ):
        self.body_names = body_names
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = axes.astype(np.float32)
        self.off_p = off_p.astype(np.float32)
        self.off_R = off_R.astype(np.float32)
        self.surf_body = surf_body.astype(np.int32)
        self.surf_point = surf_point.astype(np.float32)
        self.surf_radius = surf_radius.astype(np.float32)
        self.source_desc = source_desc


def _load_kintree_from_mjcf(mjcf_path: Path, directions: int = 128) -> _KinTreeNP:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    jname_to_idx = {name: i for i, name in enumerate(G1_JOINT_NAMES)}
    bodies: list[str] = []
    parent: list[int] = []
    joint_idx: list[int] = []
    axes, off_p, off_r = [], [], []
    mj_to_local: dict[int, int] = {}
    for b in range(1, m.nbody):
        if m.body_jntnum[b] == 0:
            continue
        name = m.body(b).name
        jid = int(m.body_jntadr[b])
        mj_to_local[b] = len(bodies)
        bodies.append(name)
        if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            parent.append(-1)
            joint_idx.append(-1)
        else:
            parent.append(mj_to_local[int(m.body_parentid[b])])
            joint_idx.append(jname_to_idx[m.joint(jid).name])
        axes.append(m.jnt_axis[jid].tolist())
        off_p.append(m.body_pos[b].tolist())
        off_r.append(m.body_quat[b].tolist())

    dirs = _fib_directions(directions)
    s_body: list[int] = []
    s_pts: list[np.ndarray] = []
    s_rad: list[float] = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        gtype = int(m.geom_type[g])
        if gtype == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        size = m.geom_size[g]
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            v0 = int(m.mesh_vertadr[mid])
            vn = int(m.mesh_vertnum[mid])
            verts = m.mesh_vert[v0 : v0 + vn]
            pts = verts[np.unique((verts @ dirs.T).argmax(0))]
            rad = 0.0
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            pts = np.zeros((1, 3), dtype=np.float64)
            rad = float(size[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            pts = np.array([[0.0, 0.0, float(size[1])], [0.0, 0.0, -float(size[1])]], dtype=np.float64)
            rad = float(size[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            turn = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            rim = np.stack((size[0] * np.cos(turn), size[0] * np.sin(turn), np.zeros(16)), axis=-1)
            pts = np.concatenate((rim + [0.0, 0.0, size[1]], rim - [0.0, 0.0, size[1]]), axis=0)
            rad = 0.0
        else:
            continue

        x = m.geom_pos[g] + pts @ _quat_wxyz_to_mat_np(m.geom_quat[g]).T
        b = int(m.geom_bodyid[g])
        while b > 0 and b not in mj_to_local:
            x = m.body_pos[b] + x @ _quat_wxyz_to_mat_np(m.body_quat[b]).T
            b = int(m.body_parentid[b])
        if b not in mj_to_local:
            continue
        loc_b = mj_to_local[b]
        s_body.extend([loc_b] * len(x))
        s_pts.append(x)
        s_rad.extend([rad] * len(x))

    return _KinTreeNP(
        body_names=bodies,
        parent=parent,
        joint_idx=joint_idx,
        axes=np.asarray(axes, dtype=np.float32),
        off_p=np.asarray(off_p, dtype=np.float32),
        off_R=_quat_wxyz_to_mat_np(np.asarray(off_r, dtype=np.float32)),
        surf_body=np.asarray(s_body, dtype=np.int32),
        surf_point=np.concatenate(s_pts, axis=0).astype(np.float32),
        surf_radius=np.asarray(s_rad, dtype=np.float32),
        source_desc=f"mjcf:{mjcf_path.name}",
    )


def _load_kintree_from_baked(model_path: Path | None = None) -> _KinTreeNP:
    from mimicduo.data.motion import DEFAULT_BAKED_MODEL, _G1CudaModelStruct

    resolved = DEFAULT_BAKED_MODEL if model_path is None else model_path
    raw = resolved.read_bytes()
    if len(raw) != ctypes.sizeof(_G1CudaModelStruct):
        raise ValueError(f"Unexpected baked model size {len(raw)} in {resolved}")
    m = _G1CudaModelStruct.from_buffer_copy(raw)

    joint_body_names = [
        "pelvis",
        "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
        "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
        "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
        "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
        "waist_yaw_link", "waist_roll_link", "torso_link",
        "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
        "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
        "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
        "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
    ]
    axis_vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    nb = int(m.num_bodies)
    if nb != len(joint_body_names):
        raise ValueError(f"Expected {len(joint_body_names)} baked bodies, got {nb}")

    parent: list[int] = []
    joint_idx: list[int] = []
    axes = np.zeros((nb, 3), dtype=np.float32)
    off_p = np.zeros((nb, 3), dtype=np.float32)
    off_q_wxyz = np.zeros((nb, 4), dtype=np.float32)
    for b in range(nb):
        if b == 0:
            parent.append(-1)
            joint_idx.append(-1)
            off_q_wxyz[b] = [1.0, 0.0, 0.0, 0.0]
        else:
            parent.append(int(m.parent[b]))
            joint_idx.append(b - 1)
            ax = int(m.axis_id[b])
            axes[b] = axis_vecs[ax if 0 <= ax < 3 else 1]
            p4 = m.p2j_pos[b]
            q4 = m.p2j_quat[b]
            off_p[b] = [p4.x, p4.y, p4.z]
            off_q_wxyz[b] = [q4.w, q4.x, q4.y, q4.z]

    s_body: list[int] = []
    s_pts: list[list[float]] = []
    s_rad: list[float] = []
    for k in range(int(m.num_pts)):
        pt = m.pts[k]
        b = int(pt.body_idx)
        if not (0 <= b < nb):
            continue
        s_body.append(b)
        s_pts.append([float(pt.local_x), float(pt.local_y), float(pt.local_z)])
        s_rad.append(float(pt.radius))

    return _KinTreeNP(
        body_names=joint_body_names,
        parent=parent,
        joint_idx=joint_idx,
        axes=axes,
        off_p=off_p,
        off_R=_quat_wxyz_to_mat_np(off_q_wxyz),
        surf_body=np.asarray(s_body, dtype=np.int32),
        surf_point=np.asarray(s_pts, dtype=np.float32),
        surf_radius=np.asarray(s_rad, dtype=np.float32),
        source_desc=f"baked:{resolved.name}",
    )


def _load_default_kintree(mjcf_override: Path | None = None) -> _KinTreeNP:
    candidates: list[Path] = []
    if mjcf_override is not None:
        candidates.append(mjcf_override.expanduser().resolve())
    else:
        candidates.extend([
            REPO_ROOT / "assets" / "g1_eval" / "g1_eval.xml",
            REPO_ROOT / "assets" / "scene_g1_mode_b.xml",
        ])
    for cand in candidates:
        if cand.is_file():
            try:
                return _load_kintree_from_mjcf(cand)
            except ImportError:
                break
    return _load_kintree_from_baked(None)


def _compute_sides(tree: _KinTreeNP) -> np.ndarray:
    names = [tree.body_names[int(b)] for b in tree.surf_body]
    side = np.array([0 if "left_ankle" in n else 1 if "right_ankle" in n else 2 for n in names], dtype=np.int32)
    is_knee = np.array(["knee" in n for n in names], dtype=bool)
    side[is_knee & (tree.surf_point[:, 2] < -0.15)] = -1
    return side


def _make_lowest_fn(tree: _KinTreeNP, side: np.ndarray):
    parts: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = [[] for _ in tree.parent]
    for b, k in sorted(set(zip(tree.surf_body.tolist(), side.tolist()))):
        if k < 0:
            continue
        own = (tree.surf_body == b) & (side == k)
        x = tree.surf_point[own]
        rad = tree.surf_radius[own]
        centre = 0.5 * (x.min(0) + x.max(0))
        reach = float((np.linalg.norm(x - centre, axis=1) + rad).max())
        parts[b].append((k, x, rad[:, None], centre, reach))

    n_sides = int(side.max()) + 1

    def along(r: tuple[np.ndarray, np.ndarray, np.ndarray], v: np.ndarray) -> np.ndarray:
        return r[0] * v[0] + r[1] * v[1] + r[2] * v[2]

    def lowest(p: np.ndarray, R_row2: np.ndarray, q: np.ndarray) -> np.ndarray:
        out = np.full((n_sides, len(p)), np.inf, dtype=np.float32)
        rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        heights: list[np.ndarray] = []
        for b, pid in enumerate(tree.parent):
            if pid < 0:
                r = (R_row2[:, 0].astype(np.float32), R_row2[:, 1].astype(np.float32), R_row2[:, 2].astype(np.float32))
                z = p[:, 2].astype(np.float32)
            else:
                z = heights[pid] + along(rows[pid], tree.off_p[b])
                x0 = along(rows[pid], tree.off_R[b, :, 0])
                y0 = along(rows[pid], tree.off_R[b, :, 1])
                w0 = along(rows[pid], tree.off_R[b, :, 2])
                a = tree.axes[b]
                angle = q[:, tree.joint_idx[b]].astype(np.float32)
                c, s = np.cos(angle), np.sin(angle)
                d = (1.0 - c) * (x0 * a[0] + y0 * a[1] + w0 * a[2])
                r = (
                    c * x0 + s * (y0 * a[2] - w0 * a[1]) + d * a[0],
                    c * y0 + s * (w0 * a[0] - x0 * a[2]) + d * a[1],
                    c * w0 + s * (x0 * a[1] - y0 * a[0]) + d * a[2],
                )
            rows.append(r)
            heights.append(z)
            for k, x, rad, centre, reach in parts[b]:
                near = np.flatnonzero(z + along(r, centre) - reach < NEAR)
                for chunk in np.split(near, range(512, len(near), 512)):
                    if chunk.size == 0:
                        continue
                    r_mat = np.stack((r[0][chunk], r[1][chunk], r[2][chunk]), axis=0)
                    out[k, chunk] = np.minimum(out[k, chunk], z[chunk] + (x @ r_mat - rad).min(0))
        return out.T

    return lowest


def _moment_kinds_chunk(lowest_fn, p, R_row2, turn, q, start, end) -> np.ndarray:
    count = (end - start) // STEP + 1
    first = np.repeat(np.cumsum(count) - count, count)
    i = np.arange(len(first))
    frame = np.repeat(start, count) + STEP * (i - first)
    left, right, rest = lowest_fn(p[frame], R_row2[frame], q[frame]).T
    z = p[frame, 2]

    def seen(y: np.ndarray, poses: int = WINDOW) -> np.ndarray:
        c = np.concatenate(([0], np.cumsum(y)))
        return c[i + 1] > c[np.maximum(i + 1 - poses, first)]

    def lasts(y: np.ndarray, poses: int) -> np.ndarray:
        c = np.concatenate(([0], np.cumsum(y)))
        return seen((i + 1 - poses >= first) & (c[i + 1] - c[np.maximum(i + 1 - poses, 0)] == poses), WINDOW - poses + 1)

    past = np.stack([z[np.maximum(i - k, first)] for k in range(WINDOW)])
    one_foot = (((left < 0.03) & (right > 0.05)) | ((right < 0.03) & (left > 0.05))) & (rest >= 0.03)
    found = (
        lasts(np.minimum(np.minimum(left, right), rest) > 0.05, 2),
        past.max(0) - past.min(0) > 0.25,
        lasts(one_foot, 6),
        seen(rest < 0.03),
        seen(z < 0.5),
        seen(np.abs(turn[frame]) > 3.0),
    )
    kind = np.select(found, range(1, 7), 0).astype(np.uint8)
    n = np.append(np.diff(frame), 0)
    n = np.where(i == np.repeat(np.cumsum(count) - 1, count), np.repeat(end, count) - frame + 1, n)
    return np.repeat(kind, n)


def _stretches(kind: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    clip = np.repeat(np.arange(len(start)), end - start + 1)
    new = np.flatnonzero(np.r_[True, (np.diff(kind.astype(np.int16)) != 0) | (np.diff(clip) != 0)])
    last = np.append(new[1:], len(kind)) - 1
    rows = np.stack((kind[new], clip[new], new - start[clip[new]], last - start[clip[new]]), axis=1).astype(np.int32)
    rows = rows[rows[:, 0] > 0]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def _starts_inside(depth: np.ndarray) -> np.ndarray:
    clip = np.flatnonzero(depth > DEEP)
    return np.stack((np.full_like(clip, len(KINDS)), clip, np.zeros_like(clip), np.zeros_like(clip)), axis=1).astype(
        np.int32
    )


def _postures_from_ref(ref_np: np.ndarray, starts: np.ndarray, ends: np.ndarray, chunk_clips: int = 2000) -> np.ndarray:
    axes = _fib_directions(POSTURE_DIRECTIONS).astype(np.float32)
    count = (ends - starts) // STEP + 1
    clip = np.repeat(np.arange(len(starts), dtype=np.int64), count)
    step = STEP * (np.arange(len(clip), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count))
    frame = starts[clip] + step
    kind = np.empty(len(clip), dtype=np.int64)
    n_heights = len(POSTURE_HEIGHTS) + 1
    for i in range(0, len(starts), chunk_clips):
        lo, hi = np.searchsorted(clip, (i, i + chunk_clips))
        f_sl = frame[lo:hi]
        down = _quat_wxyz_to_row2_np(ref_np[f_sl, 3:7])
        h = ref_np[f_sl, 2].astype(np.float32)
        kind[lo:hi] = 1 + np.argmax(down @ axes.T, axis=1) * n_heights + np.digitize(h, POSTURE_HEIGHTS)

    lengths_minus_1 = ends - starts
    new = np.flatnonzero(np.r_[True, (np.diff(kind) != 0) | (np.diff(clip) != 0)])
    end_idx = np.append(new[1:], len(kind)) - 1
    rows = np.stack(
        (kind[new], clip[new], step[new], np.minimum(step[end_idx] + STEP - 1, lengths_minus_1[clip[new]])),
        axis=1,
    )
    rows = rows[np.lexsort((rows[:, 2] - rows[:, 3], rows[:, 1], rows[:, 0]))]
    rows = rows[np.r_[True, (np.diff(rows[:, 0]) != 0) | (np.diff(rows[:, 1]) != 0)]]
    clips_per_p = np.bincount(rows[:, 0], minlength=POSTURE_TOTAL + 1)
    keep = (clips_per_p >= POSTURE_FEWEST) & (clips_per_p <= POSTURE_MOST_FRAC * len(starts))
    return rows[keep[rows[:, 0]]].astype(np.int32)


_G_REF: np.ndarray | None = None
_G_STARTS: np.ndarray | None = None
_G_ENDS: np.ndarray | None = None
_G_LOWEST = None
_G_LOWEST_ALL = None
_G_CHUNK_CLIPS: int = 500


def _moments_worker(clip_i: int) -> tuple[np.ndarray, np.ndarray]:
    assert _G_REF is not None and _G_STARTS is not None and _G_ENDS is not None
    a = _G_STARTS[clip_i : clip_i + _G_CHUNK_CLIPS]
    b = _G_ENDS[clip_i : clip_i + _G_CHUNK_CLIPS]
    f0 = int(a[0])
    f1 = int(b[-1]) + 1
    sl = _G_REF[f0:f1]
    a_loc = a - f0
    b_loc = b - f0
    p = sl[:, 0:3].astype(np.float32)
    R_row2 = _quat_wxyz_to_row2_np(sl[:, 3:7])
    q = sl[:, 7:36].astype(np.float32)
    turn = sl[:, 41].astype(np.float32)
    own = _stretches(_moment_kinds_chunk(_G_LOWEST, p, R_row2, turn, q, a_loc, b_loc), a_loc, b_loc)
    own[:, 1] += clip_i
    first_depth = -_G_LOWEST_ALL(p[a_loc], R_row2[a_loc], q[a_loc])[:, 0]
    return own, first_depth


def compute_moments_and_postures_from_compact(
    ref_np: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    *,
    mjcf_path: Path | None = None,
    workers: int = 16,
    clips_per_chunk: int = 500,
) -> tuple[np.ndarray, np.ndarray, str]:
    ends = starts + lengths - 1
    tree = _load_default_kintree(mjcf_path)
    side = _compute_sides(tree)
    lowest_fn = _make_lowest_fn(tree, side)
    lowest_all_fn = _make_lowest_fn(tree, np.zeros_like(side))

    t0 = time.perf_counter()
    post_np = _postures_from_ref(ref_np, starts, ends)
    t_post = time.perf_counter() - t0

    t1 = time.perf_counter()
    global _G_REF, _G_STARTS, _G_ENDS, _G_LOWEST, _G_LOWEST_ALL, _G_CHUNK_CLIPS
    _G_REF = ref_np
    _G_STARTS = starts
    _G_ENDS = ends
    _G_LOWEST = lowest_fn
    _G_LOWEST_ALL = lowest_all_fn
    _G_CHUNK_CLIPS = int(clips_per_chunk)

    chunk_starts = list(range(0, len(starts), int(clips_per_chunk)))
    n_workers = max(1, min(int(workers), os.cpu_count() or 1, len(chunk_starts)))
    if n_workers == 1 or sys.platform == "win32":
        results = [_moments_worker(i) for i in chunk_starts]
    else:
        with mp.get_context("fork").Pool(n_workers) as pool:
            results = pool.map(_moments_worker, chunk_starts, chunksize=1)

    rows_list, depths_list = zip(*results)
    mom_np = np.concatenate(list(rows_list) + [_starts_inside(np.concatenate(depths_list))], axis=0)
    mom_np = mom_np[np.argsort(mom_np[:, 0], kind="stable")]
    t_mom = time.perf_counter() - t1

    print(
        f"[build_prior_tables] computed directly from compact ref ({tree.source_desc}): "
        f"postures={len(post_np):,} ({t_post:.1f}s), moments={len(mom_np):,} ({t_mom:.1f}s, {n_workers} workers)",
        flush=True,
    )
    return mom_np, post_np, tree.source_desc


def build_csr_payload(mom_np: np.ndarray, post_np: np.ndarray, names: list[str]) -> dict[str, Any]:
    n_clips = len(names)
    assert mom_np.ndim == 2 and mom_np.shape[1] == 4
    mom_kind0 = mom_np[:, 0].astype(np.int64) - 1
    if len(mom_kind0) > 0:
        assert mom_kind0.min() >= 0 and mom_kind0.max() <= 6
    order_m = np.argsort(mom_kind0, kind="stable")
    mom_s = mom_np[order_m]
    mk = mom_kind0[order_m]

    mom_off = np.zeros((8,), dtype=np.int32)
    active_kinds: list[int] = []
    for k in range(7):
        cnt = int((mk == k).sum())
        mom_off[k + 1] = mom_off[k] + cnt
        if cnt > 0:
            active_kinds.append(k)

    assert post_np.ndim == 2 and post_np.shape[1] == 4
    uniq_p, inv_p = np.unique(post_np[:, 0], return_inverse=True)
    order_p = np.argsort(inv_p, kind="stable")
    post_s = post_np[order_p]
    pi = inv_p[order_p]
    n_postures = int(len(uniq_p))
    post_off = np.zeros((n_postures + 1,), dtype=np.int32)
    for p in range(n_postures):
        post_off[p + 1] = post_off[p] + int((pi == p).sum())

    names_sha = compute_names_sha256(names)
    return {
        "format": "mimicduo_tier1_tables_v1",
        "n_clips": int(n_clips),
        "names_sha256": names_sha,
        "names_sha256_format": "compact_json_v1",
        "mom_off": torch.from_numpy(mom_off),
        "mom_clip": torch.from_numpy(np.ascontiguousarray(mom_s[:, 1], dtype=np.int32)),
        "mom_first": torch.from_numpy(np.ascontiguousarray(mom_s[:, 2], dtype=np.int32)),
        "mom_last": torch.from_numpy(np.ascontiguousarray(mom_s[:, 3], dtype=np.int32)),
        "mom_active_kinds": torch.tensor(active_kinds, dtype=torch.int32),
        "post_off": torch.from_numpy(post_off),
        "post_clip": torch.from_numpy(np.ascontiguousarray(post_s[:, 1], dtype=np.int32)),
        "post_first": torch.from_numpy(np.ascontiguousarray(post_s[:, 2], dtype=np.int32)),
        "post_last": torch.from_numpy(np.ascontiguousarray(post_s[:, 3], dtype=np.int32)),
        "post_raw_ids": torch.from_numpy(np.ascontiguousarray(uniq_p, dtype=np.int32)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--bones-pt",
        type=Path,
        default=None,
        help="Compact BONES-SEED `.pt` archive (computes risky moments & rare postures directly if --source-store is omitted)",
    )
    ap.add_argument(
        "--source-store",
        dest="source_store",
        default=None,
        type=Path,
        help="Optional precomputed store containing compact/{moments.npy,postures.npy,meta.json}",
    )
    ap.add_argument("--mjcf", type=Path, default=None, help="Optional G1 MJCF XML for floor-surface kinematics")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--out", required=True, type=Path, help="Output `.pt` prior sampling table path")
    args = ap.parse_args(argv)

    if args.bones_pt is None and args.source_store is None:
        ap.error("Provide --bones-pt /path/to/bones_seed_129514_compact.pt (recommended) or --source-store.")

    if args.source_store is not None:
        compact = args.source_store.expanduser().resolve() / "compact"
        mom_np = np.load(compact / "moments.npy")
        post_np = np.load(compact / "postures.npy")
        meta = json.loads((compact / "meta.json").read_text(encoding="utf-8"))
        names = list(meta["names"])
        if args.bones_pt is not None:
            bp = torch.load(args.bones_pt.expanduser().resolve(), map_location="cpu", weights_only=True, mmap=True)
            bp_names = list(bp["names"])
            if len(bp_names) != len(names):
                raise ValueError(f"Clip count mismatch: source store has {len(names)}, bones-pt has {len(bp_names)}")
            mism = sum(1 for a, b in zip(names, bp_names) if a != b)
            if mism > 0:
                raise ValueError(f"Clip name order mismatch on {mism} clips between {args.source_store} and {args.bones_pt}")
    else:
        assert args.bones_pt is not None
        bp_path = args.bones_pt.expanduser().resolve()
        if not bp_path.is_file():
            raise FileNotFoundError(f"Compact motion archive not found: {bp_path}")
        bp = torch.load(bp_path, map_location="cpu", weights_only=True, mmap=True)
        ref_np = bp["ref"].numpy()
        names = list(bp["names"])
        starts = np.asarray(bp["starts"], dtype=np.int64)
        lengths = np.asarray(bp["lengths"], dtype=np.int64)
        mom_np, post_np, _ = compute_moments_and_postures_from_compact(
            ref_np,
            starts,
            lengths,
            mjcf_path=args.mjcf,
            workers=args.workers,
        )

    payload = build_csr_payload(mom_np, post_np, names)

    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)

    mom_off = payload["mom_off"].numpy()
    kind_counts = [int(mom_off[k + 1] - mom_off[k]) for k in range(7)]
    print(
        f"[build_prior_tables] wrote {out_path}: n_clips={payload['n_clips']:,} "
        f"moments={len(payload['mom_clip']):,} per_kind={kind_counts} "
        f"active_kinds={payload['mom_active_kinds'].tolist()} "
        f"postures={len(payload['post_raw_ids'])} visits={len(payload['post_clip']):,} "
        f"names_sha256={payload['names_sha256'][:12]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
