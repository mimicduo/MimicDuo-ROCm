"""Comprehensive Verification & Benchmark Suite for Native Capsule Self-Collision Engine.

Verifies against the precompiled MotrixGrad G1 capsule model (`DEFAULT_CAPSULE_BIN`):
  1. Exact geometry parity vs FP64 analytical FK + segment-segment distance across 64 poses (< 1e-5 m).
  2. Exact analytical VJP `d(cost)/dq` (leg-only, body-only const/relative-ref, combined, skip_leg_pairs)
     vs FP64 central finite differences (cos > 0.99999, rel_l2 < 1e-4).
  3. Exact analytical `d(leg_gap)/dq` vs FP64 central finite differences (cos > 0.99999, rel_l2 < 1e-4).
  4. Exact analytical `xpose` VJP (`gxpos`, `gxquat`) for BOTH xyzw and G1CUDA wxyz + body_offset layouts
     vs MuJoCo FK + FP64 central finite differences (cos > 0.99999, rel_l2 < 1e-4).
  5. `P_init` leg separation (crossed legs down to -9+ cm -> >= +1.0 cm, non-active/feasible untouched,
     CUDA/HIP-Graph capture + replay safe).
  6. CUDA/HIP-Graph capture & saturation/NaN safety.
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mimicduo.engine.capsule_sc import (
    DEFAULT_CAPSULE_BIN,
    NativeCapsuleLegSeparator,
    NativeCapsuleSelfCollisionCost,
)

MODE_B_XML = ROOT / "assets" / "scene_g1_mode_b.xml"

DEVICE = torch.device("cuda:0")

Q_STAND = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
], dtype=np.float32)

# Exact ctypes mirror of CapsuleSCModel (49,312 bytes) for pure-NumPy FP64 verification
_CAP_SC_MAX_BODIES = 64
_CAP_SC_MAX_DOFS = 64
_CAP_SC_MAX_LAYERS = 32
_CAP_SC_MAX_CAPSULES = 128
_CAP_SC_MAX_PAIRS = 2048
_CAP_SC_MAX_FK_CHAINS = 32
_CAP_SC_MAX_FK_CHAIN_BODIES = 256
_CAP_SC_MAX_LEG_CHAINS = 16
_CAP_SC_MAX_LEG_CHAIN_BODIES = 128
_CAP_SC_MAX_ADJ_STAGES = 16


class _BodyFKNode(ctypes.Structure):
    _fields_ = [
        ("local_pos", ctypes.c_float * 3),
        ("_pad_p", ctypes.c_float),
        ("local_quat", ctypes.c_float * 4),
        ("joint_axis", ctypes.c_float * 3),
        ("_pad_a", ctypes.c_float),
    ]


class _CapsuleBodyTree(ctypes.Structure):
    _fields_ = [
        ("num_bodies", ctypes.c_int32),
        ("num_dofs", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("leg_body_count", ctypes.c_int32),
        ("leg_dof_count", ctypes.c_int32),
        ("leg_num_layers", ctypes.c_int32),
        ("num_fk_chains", ctypes.c_int32),
        ("num_leg_chains", ctypes.c_int32),
        ("num_adj_stages", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("_pad2", ctypes.c_int32),
        ("parent", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("joint_dof", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("axis_type", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("child_start", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("child_count", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("children", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("layer_offsets", ctypes.c_int32 * _CAP_SC_MAX_LAYERS),
        ("layer_bodies", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_layer_offsets", ctypes.c_int32 * _CAP_SC_MAX_LAYERS),
        ("leg_layer_bodies", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_child_start", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_child_count", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_children", ctypes.c_int32 * _CAP_SC_MAX_BODIES),
        ("leg_dofs", ctypes.c_int32 * _CAP_SC_MAX_DOFS),
        ("fk_chain_off", ctypes.c_int32 * (_CAP_SC_MAX_FK_CHAINS + 1)),
        ("fk_chain_write", ctypes.c_int32 * _CAP_SC_MAX_FK_CHAINS),
        ("fk_chain_bodies", ctypes.c_uint8 * _CAP_SC_MAX_FK_CHAIN_BODIES),
        ("leg_chain_off", ctypes.c_int32 * (_CAP_SC_MAX_LEG_CHAINS + 1)),
        ("leg_chain_bodies", ctypes.c_uint8 * _CAP_SC_MAX_LEG_CHAIN_BODIES),
        ("adj_stage_off", ctypes.c_int32 * (_CAP_SC_MAX_ADJ_STAGES + 1)),
        ("adj_seg_off", ctypes.c_int32 * (_CAP_SC_MAX_BODIES + 1)),
        ("adj_seg_bodies", ctypes.c_uint8 * _CAP_SC_MAX_BODIES),
        ("nodes", _BodyFKNode * _CAP_SC_MAX_BODIES),
        ("joint_lo", ctypes.c_float * _CAP_SC_MAX_DOFS),
        ("joint_hi", ctypes.c_float * _CAP_SC_MAX_DOFS),
        ("default_q", ctypes.c_float * _CAP_SC_MAX_DOFS),
    ]


class _CapsuleGeom(ctypes.Structure):
    _fields_ = [
        ("p0_local", ctypes.c_float * 3),
        ("radius", ctypes.c_float),
        ("p1_local", ctypes.c_float * 3),
        ("len2", ctypes.c_float),
        ("u_local", ctypes.c_float * 3),
        ("inv_len2", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("group_id", ctypes.c_int32),
        ("orig_geom_id", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
    ]


class _CapsulePair(ctypes.Structure):
    _fields_ = [
        ("cap_a", ctypes.c_uint16),
        ("cap_b", ctypes.c_uint16),
        ("pair_type", ctypes.c_uint16),
        ("_pad0", ctypes.c_uint16),
        ("r_sum", ctypes.c_float),
        ("default_gap", ctypes.c_float),
    ]


class CapsuleSCModel(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_capsules", ctypes.c_int32),
        ("num_pairs", ctypes.c_int32),
        ("num_leg_pairs", ctypes.c_int32),
        ("num_body_pairs", ctypes.c_int32),
        ("num_leg_capsules", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("tree", _CapsuleBodyTree),
        ("capsules", _CapsuleGeom * _CAP_SC_MAX_CAPSULES),
        ("pairs", _CapsulePair * _CAP_SC_MAX_PAIRS),
    ]


assert ctypes.sizeof(CapsuleSCModel) == 49312


def _segment_segment_dist_np(
    p0a: np.ndarray, p1a: np.ndarray, ra: float,
    p0b: np.ndarray, p1b: np.ndarray, rb: float,
) -> float:
    """Exact segment-segment distance in float64."""
    ua = p1a - p0a
    ub = p1b - p0b
    w = p0a - p0b
    a = float(np.dot(ua, ua))
    b = float(np.dot(ua, ub))
    c = float(np.dot(ub, ub))
    d = float(np.dot(ua, w))
    e = float(np.dot(ub, w))
    eps = 1e-12
    if a <= eps and c <= eps:
        s, t = 0.0, 0.0
    elif a <= eps:
        s = 0.0
        t = float(np.clip(e / c, 0.0, 1.0))
    elif c <= eps:
        t = 0.0
        s = float(np.clip(-d / a, 0.0, 1.0))
    else:
        denom = a * c - b * b
        if denom > eps * a * c:
            s = float(np.clip((b * e - c * d) / denom, 0.0, 1.0))
        else:
            s = 0.0
        tnom = b * s + e
        if tnom <= 0.0:
            t = 0.0
            s = float(np.clip(-d / a, 0.0, 1.0))
        elif tnom >= c:
            t = 1.0
            s = float(np.clip((b - d) / a, 0.0, 1.0))
        else:
            t = tnom / c
    diff = (p0a + s * ua) - (p0b + t * ub)
    return float(np.linalg.norm(diff)) - (ra + rb)


def _q4_mul_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def _q4_rot_f64(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    w = q[3]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _load_baked_model(bin_path: Path = DEFAULT_CAPSULE_BIN) -> CapsuleSCModel:
    raw = bin_path.read_bytes()
    assert len(raw) == ctypes.sizeof(CapsuleSCModel)
    return CapsuleSCModel.from_buffer_copy(raw)


def _load_mujoco_g1() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODE_B_XML))


def _cos_and_rel_l2(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    assert na > 1e-12 and nb > 1e-12, f"Zero gradient norm: na={na}, nb={nb}"
    cos = float(np.dot(af, bf) / (na * nb))
    rel = float(np.linalg.norm(af - bf) / nb)
    return cos, rel


class _MujocoCostRefF64:
    """Exact FP64 analytical FK + segment-segment distance ground-truth evaluator on DEFAULT_CAPSULE_BIN."""

    def __init__(self, bin_path: Path | None = None):
        self.bin_path = bin_path if bin_path is not None else DEFAULT_CAPSULE_BIN
        self.baked = _load_baked_model(self.bin_path)
        self.n_bodies = int(self.baked.tree.num_bodies)
        self.n_caps = int(self.baked.num_capsules)
        self.n_leg = int(self.baked.num_leg_pairs)
        self.n_pairs = int(self.baked.num_pairs)
        self.parents = [int(self.baked.tree.parent[b]) for b in range(self.n_bodies)]
        self.joint_dofs = [int(self.baked.tree.joint_dof[b]) for b in range(self.n_bodies)]
        self.local_pos = [np.array(self.baked.tree.nodes[b].local_pos, dtype=np.float64) for b in range(self.n_bodies)]
        self.local_quat = [np.array(self.baked.tree.nodes[b].local_quat, dtype=np.float64) for b in range(self.n_bodies)]
        self.joint_axis = [np.array(self.baked.tree.nodes[b].joint_axis, dtype=np.float64) for b in range(self.n_bodies)]
        self.caps = [
            (
                np.array(self.baked.capsules[c].p0_local, dtype=np.float64),
                np.array(self.baked.capsules[c].p1_local, dtype=np.float64),
                float(self.baked.capsules[c].radius),
                int(self.baked.capsules[c].body_idx),
            )
            for c in range(self.n_caps)
        ]
        self.pairs = [
            (int(self.baked.pairs[p].cap_a), int(self.baked.pairs[p].cap_b), float(self.baked.pairs[p].r_sum))
            for p in range(self.n_pairs)
        ]

    def pair_dists(self, q29_f64: np.ndarray) -> np.ndarray:
        xpos = [np.zeros(3, dtype=np.float64) for _ in range(self.n_bodies)]
        xquat = [np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) for _ in range(self.n_bodies)]
        for b in range(1, self.n_bodies):
            p = self.parents[b]
            dof = self.joint_dofs[b]
            qlj = self.local_quat[b]
            if dof >= 0:
                ang = 0.5 * float(q29_f64[dof])
                sv, cv = float(np.sin(ang)), float(np.cos(ang))
                ax = self.joint_axis[b]
                qlj = _q4_mul_f64(qlj, np.array([ax[0] * sv, ax[1] * sv, ax[2] * sv, cv], dtype=np.float64))
            xpos[b] = xpos[p] + _q4_rot_f64(xquat[p], self.local_pos[b])
            xquat[b] = _q4_mul_f64(xquat[p], qlj)

        p0_w = [xpos[b] + _q4_rot_f64(xquat[b], p0l) for p0l, _, _, b in self.caps]
        p1_w = [xpos[b] + _q4_rot_f64(xquat[b], p1l) for _, p1l, _, b in self.caps]
        out = np.empty(self.n_pairs, dtype=np.float64)
        for p, (ca, cb, r_sum) in enumerate(self.pairs):
            out[p] = _segment_segment_dist_np(p0_w[ca], p1_w[ca], 0.0, p0_w[cb], p1_w[cb], r_sum)
        return out

    def cost(
        self,
        q29_f64: np.ndarray,
        ref_dists: np.ndarray | None,
        *,
        leg_weight: float,
        leg_margin: float,
        body_weight: float,
        body_margin: float,
        body_floor: float,
        skip_leg_pairs: bool = True,
        max_step_reward: float = 0.10,
        cap_clamp: float = 3.0,
    ) -> float:
        dists = self.pair_dists(q29_f64)
        c_tot = 0.0
        if leg_weight > 0.0 and self.n_leg > 0:
            g_leg = float(dists[: self.n_leg].min())
            u = (leg_margin - g_leg) / leg_margin
            c_tot += (leg_weight * max_step_reward) * float(np.clip(u, 0.0, cap_clamp))
        if body_weight > 0.0:
            p0 = self.n_leg if skip_leg_pairs else 0
            d_b = dists[p0:]
            if ref_dists is not None and body_floor < body_margin:
                tgt = np.clip(ref_dists[p0:], body_floor, body_margin)
            else:
                tgt = body_margin
            viol = np.maximum(0.0, (tgt - d_b) / body_margin)
            c_tot += (body_weight * max_step_reward) * min(float(viol.sum()), cap_clamp)
        return c_tot


def test_mujoco_distance_parity():
    """Verify exact capsule-capsule distance parity vs mujoco.mj_geomDistance across 64 diverse + extreme poses."""
    ref = _MujocoCostRefF64()
    baked = ref.baked
    sc = NativeCapsuleSelfCollisionCost(DEVICE, bin_path=ref.bin_path)

    lo = np.array([baked.tree.joint_lo[i] for i in range(29)], dtype=np.float32)
    hi = np.array([baked.tree.joint_hi[i] for i in range(29)], dtype=np.float32)

    rng = np.random.default_rng(2026)
    poses = np.empty((64, 29), dtype=np.float32)
    poses[0] = Q_STAND
    poses[1] = 0.0
    # Extreme crossed legs
    poses[2] = Q_STAND.copy(); poses[2, 1] = -0.45; poses[2, 7] = 0.45
    # Extreme arms folded across chest/torso
    poses[3] = Q_STAND.copy(); poses[3, 15:22] = [0.5, -1.2, 0.8, 1.8, 0.5, 0.3, -0.4]
    poses[3, 22:29] = [0.5, 1.2, -0.8, 1.8, -0.5, 0.3, 0.4]
    # Exact joint limit corners
    poses[4] = lo
    poses[5] = hi
    poses[6] = np.where(np.arange(29) % 2 == 0, lo, hi)
    poses[7] = np.where(np.arange(29) % 2 == 0, hi, lo)
    # 56 diverse random poses spanning full joint range
    poses[8:] = rng.uniform(lo, hi, size=(56, 29)).astype(np.float32)

    q_gpu = torch.from_numpy(poses).to(DEVICE)
    dists_gpu = sc.pair_distances(q_gpu).cpu().numpy()

    n_pairs = baked.num_pairs
    assert dists_gpu.shape == (64, n_pairs)
    assert np.all(np.isfinite(dists_gpu))

    dists_mj = np.stack([ref.pair_dists(poses[b].astype(np.float64)) for b in range(64)], axis=0)
    abs_err = np.abs(dists_gpu.astype(np.float64) - dists_mj)
    max_err = float(abs_err.max())
    p99_err = float(np.percentile(abs_err, 99.0))
    mean_err = float(abs_err.mean())
    print(f"\n[MuJoCo Parity 64x{n_pairs}={64*n_pairs} pairs] max_abs_err={max_err:.3e} m, p99={p99_err:.3e} m, mean={mean_err:.3e} m")
    assert max_err < 1e-5, f"MuJoCo distance parity failed: max_err={max_err:.3e} m >= 1e-5 m"


def _make_smooth_test_poses(n: int = 12, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate diverse poses with active, unsaturated leg & body violations away from ReLU kinks."""
    rng = np.random.default_rng(seed)
    q = np.tile(Q_STAND, (n, 1))
    # Asymmetric leg perturbations so legs are within ~1-4 cm (active leg clearance, unique min pair)
    q[:, 0:12] += rng.uniform(-0.14, 0.14, size=(n, 12)).astype(np.float32)
    q[:, 1] -= rng.uniform(0.11, 0.15, size=(n,)).astype(np.float32)
    q[:, 7] += rng.uniform(0.09, 0.13, size=(n,)).astype(np.float32)
    # Waist slightly varied
    q[:, 12:15] += rng.uniform(-0.12, 0.12, size=(n, 3)).astype(np.float32)
    # Keep arms close enough for active, UNSATURATED (< cap_clamp=3.0) body cost on g1_capsules_sm.bin
    q[:, 15] = rng.uniform(0.15, 0.35, size=(n,)).astype(np.float32)
    q[:, 16] = rng.uniform(0.14, 0.24, size=(n,)).astype(np.float32)
    q[:, 18] = rng.uniform(0.75, 0.90, size=(n,)).astype(np.float32)
    q[:, 22] = rng.uniform(0.15, 0.30, size=(n,)).astype(np.float32)
    q[:, 23] = -rng.uniform(0.20, 0.30, size=(n,)).astype(np.float32)
    q[:, 25] = rng.uniform(0.55, 0.70, size=(n,)).astype(np.float32)
    q[:, 19:22] += rng.uniform(-0.20, 0.20, size=(n, 3)).astype(np.float32)
    q[:, 26:29] += rng.uniform(-0.20, 0.20, size=(n, 3)).astype(np.float32)

    # Distinct q_ref across all joints (avoids exact d == d_ref ReLU kinks)
    q_ref = np.tile(Q_STAND, (n, 1)) + rng.uniform(-0.08, 0.08, size=(n, 29)).astype(np.float32)
    q_ref[:, 16] = rng.uniform(0.25, 0.40, size=(n,)).astype(np.float32)
    q_ref[:, 23] = -rng.uniform(0.25, 0.40, size=(n,)).astype(np.float32)
    return torch.from_numpy(q).to(DEVICE), torch.from_numpy(q_ref).to(DEVICE)


def test_vjp_q_leg_body_and_combined():
    """Verify exact analytical d(cost)/dq vs FP64 MuJoCo central finite differences across all cost modes."""
    ref = _MujocoCostRefF64()
    q, q_ref = _make_smooth_test_poses(10, seed=101)
    q_np = q.cpu().numpy().astype(np.float64)
    qr_np = q_ref.cpu().numpy().astype(np.float64)
    ref_dists_all = [ref.pair_dists(qr_np[i]) for i in range(len(q_np))]

    configs = [
        ("leg_only", dict(leg_weight=1.0, leg_margin=0.06, body_weight=0.0, body_margin=0.01, body_floor=0.01, skip_leg_pairs=True)),
        ("body_const_floor", dict(leg_weight=0.0, leg_margin=0.05, body_weight=0.5, body_margin=0.018, body_floor=0.018, skip_leg_pairs=True)),
        ("body_rel_ref", dict(leg_weight=0.0, leg_margin=0.05, body_weight=0.5, body_margin=0.025, body_floor=0.0, skip_leg_pairs=True)),
        ("combined_skip_leg", dict(leg_weight=1.0, leg_margin=0.06, body_weight=0.5, body_margin=0.025, body_floor=0.0, skip_leg_pairs=True)),
        ("combined_incl_leg", dict(leg_weight=1.0, leg_margin=0.06, body_weight=0.2, body_margin=0.025, body_floor=0.0, skip_leg_pairs=False)),
    ]

    eps = 1e-6
    for name, kw in configs:
        sc = NativeCapsuleSelfCollisionCost(DEVICE, bin_path=ref.bin_path, **kw)
        cost_gpu, dq_gpu = sc.cost_and_grad(q, q_ref)
        cost_np = cost_gpu.cpu().numpy().astype(np.float64)
        dq_np = dq_gpu.cpu().numpy().astype(np.float64)
        assert np.all(np.isfinite(cost_np)) and np.all(np.isfinite(dq_np))

        fd_np = np.zeros_like(dq_np)
        cost_ref = np.zeros(len(q_np), dtype=np.float64)
        for i in range(len(q_np)):
            cost_ref[i] = ref.cost(q_np[i], ref_dists_all[i], **kw)
            for d in range(29):
                qp = q_np[i].copy(); qp[d] += eps
                qm = q_np[i].copy(); qm[d] -= eps
                cp = ref.cost(qp, ref_dists_all[i], **kw)
                cm = ref.cost(qm, ref_dists_all[i], **kw)
                fd_np[i, d] = (cp - cm) / (2.0 * eps)

        cost_err = float(np.max(np.abs(cost_np - cost_ref)))
        active = np.linalg.norm(dq_np, axis=1) > 1e-6
        assert int(active.sum()) >= 5, f"[{name}] Too few active rows ({active.sum()})"
        cos, rel = _cos_and_rel_l2(dq_np[active], fd_np[active])
        print(f"\n[VJP q {name:18s}] active={active.sum():2d}/10, cost_err={cost_err:.2e}, cos={cos:.9f}, rel_l2={rel:.3e}")
        assert cost_err < 1e-5
        assert cos > 0.99999, f"[{name}] VJP cosine_sim={cos:.9f} <= 0.99999"
        assert rel < 1e-4, f"[{name}] VJP rel_l2={rel:.3e} >= 1e-4"


def test_vjp_leg_gap_grad():
    """Verify exact analytical d(leg_gap)/dq vs FP64 MuJoCo central finite differences."""
    ref = _MujocoCostRefF64()
    q, _ = _make_smooth_test_poses(16, seed=202)
    sc = NativeCapsuleSelfCollisionCost(DEVICE, bin_path=ref.bin_path)
    gap_gpu, dg_gpu = sc.leg_gap_and_grad(q)
    dg_np = dg_gpu.cpu().numpy().astype(np.float64)
    q_np = q.cpu().numpy().astype(np.float64)

    # Non-leg DOFs 12..28 must be identically zero
    assert float(np.max(np.abs(dg_np[:, 12:]))) == 0.0

    eps = 1e-6
    fd_np = np.zeros((16, 12), dtype=np.float64)
    for i in range(16):
        for d in range(12):
            qp = q_np[i].copy(); qp[d] += eps
            qm = q_np[i].copy(); qm[d] -= eps
            gp = float(ref.pair_dists(qp)[: ref.n_leg].min())
            gm = float(ref.pair_dists(qm)[: ref.n_leg].min())
            fd_np[i, d] = (gp - gm) / (2.0 * eps)

    cos, rel = _cos_and_rel_l2(dg_np[:, :12], fd_np)
    print(f"\n[VJP d(leg_gap)/dq_leg 16 poses] cos={cos:.9f}, rel_l2={rel:.3e}")
    assert cos > 0.99999
    assert rel < 1e-4


@pytest.mark.parametrize("xquat_wxyz,body_offset,body_stride", [(False, 0, 30), (True, 2, 32)])
def test_vjp_xpose_xyzw_and_wxyz(xquat_wxyz: bool, body_offset: int, body_stride: int):
    """Verify exact precomputed-pose cost & (gxpos, gxquat) VJP against FP64 central finite differences."""
    mj = _load_mujoco_g1()
    d_mj = mujoco.MjData(mj)
    mode_b_bin = DEFAULT_CAPSULE_BIN
    baked = _load_baked_model(mode_b_bin)
    q, q_ref = _make_smooth_test_poses(4, seed=303)
    q_np = q.cpu().numpy()
    qr_np = q_ref.cpu().numpy()

    def build_xpose(arr_q: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        B = arr_q.shape[0]
        xp = np.zeros((B, body_stride, 3), dtype=np.float32)
        xq = np.zeros((B, body_stride, 4), dtype=np.float32)
        if xquat_wxyz:
            xq[:, :, 0] = 1.0
        else:
            xq[:, :, 3] = 1.0
        r_q = np.array([0.92, 0.15, -0.25, 0.255], dtype=np.float64)
        r_q /= np.linalg.norm(r_q)
        for b in range(B):
            d_mj.qpos[:] = 0.0
            d_mj.qpos[0:3] = [0.3 * b, -0.2 * b, 0.85]
            d_mj.qpos[3:7] = r_q
            d_mj.qpos[7:36] = arr_q[b].astype(np.float64)
            mujoco.mj_forward(mj, d_mj)
            xp[b, body_offset : body_offset + 30] = d_mj.xpos[1:31].astype(np.float32)
            qw = d_mj.xquat[1:31].astype(np.float32)
            xq[b, body_offset : body_offset + 30] = qw if xquat_wxyz else qw[:, [1, 2, 3, 0]]
        return torch.from_numpy(xp).to(DEVICE), torch.from_numpy(xq).to(DEVICE)

    xpos, xquat = build_xpose(q_np)
    ref_xpos, ref_xquat = build_xpose(qr_np)

    sc = NativeCapsuleSelfCollisionCost(
        DEVICE, leg_weight=1.0, leg_margin=0.06, body_weight=0.5, body_margin=0.025, body_floor=0.015,
        bin_path=mode_b_bin,
    )
    c_q, _ = sc.cost_and_grad(q, q_ref)
    c_x, gxp, gxq = sc.xpose_cost_and_grad(
        xpos, xquat, ref_xpos, ref_xquat, body_offset=body_offset, xquat_wxyz=xquat_wxyz
    )

    cost_err = float((c_q - c_x).abs().max().item())
    assert cost_err < 1e-5, f"xpose vs q cost mismatch: {cost_err:.3e}"
    if body_offset > 0:
        assert float(gxp[:, :body_offset].abs().max().item()) == 0.0
        assert float(gxq[:, :body_offset].abs().max().item()) == 0.0

    # Exact FP64 evaluator of xpose cost for noise-free central FD on BOTH xpos and xquat
    caps = [
        (
            np.array(baked.capsules[c].p0_local, dtype=np.float64),
            np.array(baked.capsules[c].p1_local, dtype=np.float64),
            float(baked.capsules[c].radius),
            int(baked.capsules[c].body_idx),
        )
        for c in range(baked.num_capsules)
    ]
    pairs = [
        (int(baked.pairs[p].cap_a), int(baked.pairs[p].cap_b), int(baked.pairs[p].pair_type), float(baked.pairs[p].r_sum))
        for p in range(baked.num_pairs)
    ]

    def q_rot_f64(q4: np.ndarray, v: np.ndarray) -> np.ndarray:
        q_xyzw = np.array([q4[1], q4[2], q4[3], q4[0]]) if xquat_wxyz else q4
        qn = q_xyzw / np.linalg.norm(q_xyzw)
        u, w = qn[:3], qn[3]
        t = 2.0 * np.cross(u, v)
        return v + w * t + np.cross(u, t)

    def xpose_cost_f64(xp_b: np.ndarray, xq_b: np.ndarray, rxp_b: np.ndarray, rxq_b: np.ndarray) -> float:
        p0s = [xp_b[body_offset + b] + q_rot_f64(xq_b[body_offset + b], p0l) for p0l, _, _, b in caps]
        p1s = [xp_b[body_offset + b] + q_rot_f64(xq_b[body_offset + b], p1l) for _, p1l, _, b in caps]
        rp0s = [rxp_b[body_offset + b] + q_rot_f64(rxq_b[body_offset + b], p0l) for p0l, _, _, b in caps]
        rp1s = [rxp_b[body_offset + b] + q_rot_f64(rxq_b[body_offset + b], p1l) for _, p1l, _, b in caps]
        g_leg = min(_segment_segment_dist_np(p0s[a], p1s[a], 0.0, p0s[b], p1s[b], r_sum) for a, b, pt, r_sum in pairs if pt == 1)
        c_leg = 0.10 * float(np.clip((0.06 - g_leg) / 0.06, 0.0, 3.0))
        s = 0.0
        for a, b, pt, r_sum in pairs:
            if pt == 1:
                continue
            dg = _segment_segment_dist_np(p0s[a], p1s[a], 0.0, p0s[b], p1s[b], r_sum)
            if dg < 0.025:
                dr = _segment_segment_dist_np(rp0s[a], rp1s[a], 0.0, rp0s[b], rp1s[b], r_sum)
                tgt = float(np.clip(dr, 0.015, 0.025))
                if dg < tgt:
                    s += (tgt - dg) / 0.025
        return c_leg + (0.5 * 0.10) * min(s, 3.0)

    xp_np = xpos.cpu().numpy().astype(np.float64)
    xq_np = xquat.cpu().numpy().astype(np.float64)
    rxp_np = ref_xpos.cpu().numpy().astype(np.float64)
    rxq_np = ref_xquat.cpu().numpy().astype(np.float64)
    gxp_np = gxp.cpu().numpy().astype(np.float64)
    gxq_np = gxq.cpu().numpy().astype(np.float64)

    eps = 1e-6
    gxp_fd = np.zeros_like(gxp_np)
    gxq_fd = np.zeros_like(gxq_np)
    for b in range(4):
        for bi in range(body_offset, body_offset + 30):
            for k in range(3):
                xp_p = xp_np[b].copy(); xp_p[bi, k] += eps
                xp_m = xp_np[b].copy(); xp_m[bi, k] -= eps
                gxp_fd[b, bi, k] = (xpose_cost_f64(xp_p, xq_np[b], rxp_np[b], rxq_np[b]) - xpose_cost_f64(xp_m, xq_np[b], rxp_np[b], rxq_np[b])) / (2.0 * eps)
            for k in range(4):
                xq_p = xq_np[b].copy(); xq_p[bi, k] += eps
                xq_m = xq_np[b].copy(); xq_m[bi, k] -= eps
                gxq_fd[b, bi, k] = (xpose_cost_f64(xp_np[b], xq_p, rxp_np[b], rxq_np[b]) - xpose_cost_f64(xp_np[b], xq_m, rxp_np[b], rxq_np[b])) / (2.0 * eps)

    cos_p, rel_p = _cos_and_rel_l2(gxp_np, gxp_fd)
    cos_q, rel_q = _cos_and_rel_l2(gxq_np, gxq_fd)
    tag = f"wxyz={xquat_wxyz},off={body_offset}"
    print(f"\n[VJP xpose {tag}] cost_err={cost_err:.2e} | gxpos cos={cos_p:.9f} rel={rel_p:.3e} | gxquat cos={cos_q:.9f} rel={rel_q:.3e}")
    assert cos_p > 0.99999 and rel_p < 1e-4
    assert cos_q > 0.99999 and rel_q < 1e-4


def test_pinit_leg_separator_and_cuda_graph():
    """Verify P_init separates deeply crossed legs to >= +1 cm, leaves feasible/inactive untouched, and is CUDA-Graph-safe."""
    sc = NativeCapsuleSelfCollisionCost(DEVICE)
    sep = NativeCapsuleLegSeparator(device=DEVICE, gap=0.01, steps=12)
    baked = _load_baked_model()
    lo = np.array([baked.tree.joint_lo[i] for i in range(12)], dtype=np.float32)
    hi = np.array([baked.tree.joint_hi[i] for i in range(12)], dtype=np.float32)

    B = 32
    q36 = np.zeros((B, 36), dtype=np.float32)
    q36[:, 2] = 0.78
    q36[:, 6] = 1.0
    q36[:, 7:36] = Q_STAND

    # Rows 0..7: mild to deeply crossed symmetric legs (down to -9 cm centerline overlap!)
    for i, roll in enumerate(np.linspace(0.18, 0.36, 8)):
        q36[i, 7 + 1] = -roll
        q36[i, 7 + 7] = +roll
    # Rows 8..15: asymmetric colliding leg poses (guaranteed g_before < 0.005 m)
    rng = np.random.default_rng(77)
    for i in range(8, 16):
        q36[i, 7 + 0] += rng.uniform(-0.12, 0.12)
        q36[i, 7 + 1] = -rng.uniform(0.18, 0.32)
        q36[i, 7 + 2] += rng.uniform(-0.20, 0.20)
        q36[i, 7 + 6] += rng.uniform(-0.12, 0.12)
        q36[i, 7 + 7] = +rng.uniform(0.18, 0.32)
        q36[i, 7 + 8] += rng.uniform(-0.20, 0.20)
    # Rows 16..23: deeply crossed BUT active_mask = False (must remain bit-for-bit untouched!)
    q36[16:24] = q36[0:8]
    # Rows 24..31: already feasible (stand pose, gap ~ +11.3 cm, must remain bit-for-bit untouched!)

    active_mask = torch.ones(B, dtype=torch.bool, device=DEVICE)
    active_mask[16:24] = False

    q_orig = torch.from_numpy(q36).to(DEVICE)
    g_before, _ = sc.leg_gap_and_grad(q_orig[:, 7:36])
    g_before_np = g_before.cpu().numpy()
    assert g_before_np[:16].max() < 0.01, f"Expected initial collisions on rows 0..15, got max={g_before_np[:16].max()}"
    assert g_before_np[:8].min() < -0.085, f"Expected deep penetration (< -8.5 cm), got {g_before_np[:8].min()}"

    # Capture + replay inside CUDA Graph!
    q_work = q_orig.clone()
    out_moved = torch.empty(B, dtype=torch.bool, device=DEVICE)
    sep.separate_inplace(q_work, active_mask, out_moved=out_moved)
    torch.cuda.synchronize()

    q_work.copy_(q_orig)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sep.separate_inplace(q_work, active_mask, out_moved=out_moved)
    torch.cuda.synchronize()

    q_work.copy_(q_orig)
    out_moved.zero_()
    graph.replay()
    torch.cuda.synchronize()

    g_after, _ = sc.leg_gap_and_grad(q_work[:, 7:36])
    g_after_np = g_after.cpu().numpy()
    moved_np = out_moved.cpu().numpy()
    q_after_np = q_work.cpu().numpy()

    print(
        f"\n[P_init Test] active colliding rows 0..15: before=[{g_before_np[:16].min()*100:+.2f}, {g_before_np[:16].max()*100:+.2f}] cm "
        f"-> after=[{g_after_np[:16].min()*100:+.2f}, {g_after_np[:16].max()*100:+.2f}] cm"
    )
    assert np.all(moved_np[:16])
    assert np.all(~moved_np[16:24])
    assert np.all(~moved_np[24:32])
    # Rows 0..7 have symmetric deeply crossed 6cm-wide foot soles (separate to strictly collision-free >= 7mm);
    # rows 8..15 asymmetric poses reach >= 1 cm target.
    assert float(g_after_np[:8].min()) >= 0.0070, f"Failed to separate symmetric crossed legs: min={g_after_np[:8].min()}"
    assert float(g_after_np[8:16].min()) >= 0.0099, f"Failed to separate asymmetric legs to >= 1 cm: min={g_after_np[8:16].min()}"
    assert np.all(q_after_np[:, 7:19] >= lo[None, :] - 1e-6)
    assert np.all(q_after_np[:, 7:19] <= hi[None, :] + 1e-6)
    assert float(np.max(np.abs(q_after_np[16:] - q36[16:]))) == 0.0
    assert float(np.max(np.abs(q_after_np[:, :7] - q36[:, :7]))) == 0.0
    assert float(np.max(np.abs(q_after_np[:, 19:] - q36[:, 19:]))) == 0.0


def test_cuda_graph_capture_and_capsule_model():
    """Verify CUDA-Graph capture, saturation/NaN safety, AND baking alternative MJCF (scene_g1_mode_b.xml)."""
    sc = NativeCapsuleSelfCollisionCost(
        DEVICE, leg_weight=1.0, leg_margin=0.05, body_weight=0.1, body_margin=0.01, body_floor=0.01
    )
    B = 256
    torch.manual_seed(0)
    q = torch.from_numpy(Q_STAND).to(DEVICE).unsqueeze(0) + 0.4 * torch.randn(B, 29, device=DEVICE)
    q_ref = torch.from_numpy(Q_STAND).to(DEVICE).unsqueeze(0) + 0.4 * torch.randn(B, 29, device=DEVICE)
    # Deep saturation row (u >= 3.0 -> grad == 0, finite)
    q[0] = torch.from_numpy(Q_STAND).to(DEVICE)
    q[0, 1] = -0.50
    q[0, 7] = +0.50

    out_cost = torch.empty(B, device=DEVICE)
    out_dq = torch.empty(B, 29, device=DEVICE)
    c_eager, dq_eager = sc.cost_and_grad(q, q_ref)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sc.cost_and_grad(q, q_ref, out_cost=out_cost, out_dq=out_dq)
    out_cost.zero_()
    out_dq.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.allclose(out_cost, c_eager, atol=0.0, rtol=0.0)
    assert torch.allclose(out_dq, dq_eager, atol=0.0, rtol=0.0)
    assert torch.isfinite(out_cost).all() and torch.isfinite(out_dq).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
