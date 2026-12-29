#!/usr/bin/env python3
"""Standalone MotrixGrad-HIP Full-Library Strict Deterministic Evaluator (BONES-SEED 129,514 clips).

Evaluates MimicDuo deployable policies (`FlashSACActor` checkpoints) under strict deterministic
MotrixGrad physics (4 x 5 ms = 20 ms, max_iters=12, zero noise, zero DR, friction=1.0, longest-first
clip recycling, up to 16,384 parallel environments) with exact BeyondMimic reward, termination,
14-body kinematic error, strict SO(3) orientation SR (> 57 deg, <= 10 steps), and native GPU capsule
self-contact probe — with ZERO third-party simulator/baseline dependencies (pure `mimicduo` + PyTorch).

Outputs the exact paper-aligned JSON schema plus MotrixGrad solver audit stats (`nonconv`, `failed`,
`con_overflow`, `substeps`), directly compatible with `scripts/eval_sim2sim_gap.py` offline JSON-pair
comparison against MuJoCo-Warp evaluations.

Usage:
    HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES=0 uv run scripts/eval_bones_motrixgrad.py \
        --method mimicduo --ckpt runs/mimicduo_rocm_s0/ckpt/ckpt_035000.pt \
        --dataset bones_seed --motion-pt /path/to/bones_seed_129514_compact.pt \
        --out eval_out/bones_seed_motrixgrad.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mimicduo.data.bones_motion import BonesMotionLibGPU
from mimicduo.data.motion import (
    ANCHOR_K,
    BM_LINK_IDX,
    DT as CONTROL_DT,
    G1_NU as NUM_JOINTS,
    G1RobotConst,
    MAX_REWARD as MAX_STEP_REWARD,
    SCALE_AVEL as NM_SCALE_AVEL,
    SCALE_JVEL as NM_SCALE_JVEL,
    TORSO_LINK_ID,
)
from mimicduo.engine.capsule_sc import DEFAULT_CAPSULE_BIN, NativeCapsuleSelfCollisionCost
from mimicduo.engine.task_ops import DEFAULT_NABLA_BAKED, G1TaskEngine
from mimicduo.nn.fast_nets import FastRunningNorm
from mimicduo.nn.networks import FlashSACActor
from mimicduo.nn.pi_body import G1LocalPiBodyTorch

METHODS = ("mimicduo", "symsapo", "gsac")
DATASETS = ("bones_seed", "lafan1")

# PartyMimic strict orientation error threshold: 57 deg (0.99483767 rad), <= 10 steps (0.2 s)
STRICT_ORI_RAD = math.radians(57.0)
STRICT_ORI_MAX_BAD_STEPS = 10

DEFAULT_G1_MODEL = DEFAULT_NABLA_BAKED
DEFAULT_SC_BIN = DEFAULT_CAPSULE_BIN


# ============================================================================
# Pure-PyTorch Geometry Helpers (Zero External Dependencies)
# ============================================================================

def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mg_eval_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion [..., 4] (w, x, y, z) -> [..., 3, 3] rotation matrix."""
    qn = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    w, x, y, z = qn.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _matvec(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.matmul(R, v.unsqueeze(-1)).squeeze(-1)


def _yaw_mat_exact(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation matrix (eps=1e-9)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    z, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, one), dim=-1).reshape(R.shape[:-2] + (3, 3))


def _mat_to_6d_colmajor(R: torch.Tensor) -> torch.Tensor:
    """Column-major 6D rotation [col0(3), col1(3)] matching MimicDuo / NablaMimic / GSAC."""
    return torch.cat((R[..., :, 0], R[..., :, 1]), dim=-1)


def _rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Exact geodesic rotation angle in radians in [0, pi] between rotation matrices."""
    tr = (Ra * Rb).sum(dim=(-1, -2))
    cos = torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)


def _compute_tilt_ori6d_colmajor(R_robot: torch.Tensor, R_ref: torch.Tensor) -> torch.Tensor:
    """Yaw-cancelled IMU-only relative tilt rot6d (column-major)."""
    R_tilt = torch.matmul(_yaw_mat_exact(R_robot).transpose(-1, -2), R_robot)
    R_ref_tilt = torch.matmul(_yaw_mat_exact(R_ref).transpose(-1, -2), R_ref)
    rel_tilt = torch.matmul(R_tilt.transpose(-1, -2), R_ref_tilt)
    return _mat_to_6d_colmajor(rel_tilt)


# ============================================================================
# Standalone MimicDuo Deployable Policy Adapter (Zero Privileged Leakage)
# ============================================================================

class MimicDuoEvalAdapter:
    """Self-contained deployable `FlashSACActor` evaluator over `BonesMotionLibGPU` + `G1RobotConst`."""

    def __init__(
        self,
        mlib: BonesMotionLibGPU,
        robot: G1RobotConst,
        num_envs: int,
        ckpt_path: Path,
        method: str,
        policy_mode: str,
        device: torch.device,
        *,
        residual_action_override: bool | None = None,
        allow_non_deployable: bool = False,
    ) -> None:
        self.mlib = mlib
        self.robot = robot
        self.num_envs = int(num_envs)
        self.device = device
        self.method = str(method)
        self.policy_mode = str(policy_mode)

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cargs = ck.get("args", {}) or {}
        if isinstance(ck.get("learner"), Mapping):
            learner = ck["learner"]
            cfg = learner.get("cfg", ck.get("cfg", cargs)) or {}
            sd_online = learner.get("actor")
            sd_ema = learner.get("eval_actor") or learner.get("actor_ema")
            nsd = learner.get("actor_obs_norm")
            key_prefix = "learner."
        else:
            cfg = ck.get("cfg", cargs) or {}
            sd_online = ck.get("actor")
            sd_ema = ck.get("eval_actor") or ck.get("actor_ema")
            nsd = ck.get("actor_obs_norm")
            key_prefix = ""

        if policy_mode == "online":
            assert sd_online is not None, f"Online actor state_dict missing in {ckpt_path}"
            sd = sd_online
            self.actor_key = f"{key_prefix}actor"
            self.resolved_policy_mode = "online"
        else:
            if sd_ema is not None:
                sd = sd_ema
                self.actor_key = f"{key_prefix}eval_actor"
                self.resolved_policy_mode = "ema"
            else:
                assert sd_online is not None, f"No actor weights found in {ckpt_path}"
                sd = sd_online
                self.actor_key = f"{key_prefix}actor"
                self.resolved_policy_mode = "online_fallback"

        actor_obs_mode = str(cargs.get("actor_obs_mode", "deployable"))
        self.obs_hist_len = int(cargs.get("obs_hist", 10))
        raw_goal_offsets = cargs.get("goal_offsets", cfg.get("goal_offsets", None))
        parsed_goal_offsets: tuple[int, ...] | None = None
        if raw_goal_offsets is not None:
            if isinstance(raw_goal_offsets, str):
                toks = [t.strip() for t in raw_goal_offsets.split(",") if t.strip()]
                if toks:
                    parsed_goal_offsets = tuple(int(t) for t in toks)
            else:
                seq = tuple(int(x) for x in raw_goal_offsets)
                if seq:
                    parsed_goal_offsets = seq
            if parsed_goal_offsets is not None and any(x < 0 for x in parsed_goal_offsets):
                raise ValueError(f"Invalid negative goal_offsets in {ckpt_path}: {parsed_goal_offsets}")
        self.goal_steps = (
            len(parsed_goal_offsets)
            if parsed_goal_offsets is not None
            else int(cargs.get("goal_steps", 8))
        )
        goal_offsets = parsed_goal_offsets if parsed_goal_offsets is not None else tuple(range(self.goal_steps))
        self._goal_offsets = torch.tensor(goal_offsets, dtype=torch.int64, device=device)

        self.ori_mode = str(cargs.get("ori_mode", "full6d"))
        self.anchor_body = str(cargs.get("root_anchor_mode", cfg.get("root_anchor_mode", "torso")))
        self.obs_ori_hist = bool(cargs.get("obs_ori_hist", cfg.get("obs_ori_hist", False)))
        self.goal_rel_pos_full6d = bool(cargs.get("goal_rel_pos_full6d", cfg.get("goal_rel_pos_full6d", False)))
        self.action_range = float(cargs.get("action_range", 2.0))
        self.obs_applied_action = bool(cargs.get("obs_applied_action", cfg.get("obs_applied_action", False)))
        self.uses_residual_action = (
            bool(cargs.get("residual_action", True))
            if residual_action_override is None
            else bool(residual_action_override)
        )

        cfg_eff = dict(cfg)
        if isinstance(ck.get("actor_arch"), Mapping):
            cfg_eff.update(ck["actor_arch"])
        if isinstance(cfg.get("actor_arch"), Mapping):
            cfg_eff.update(cfg["actor_arch"])
        cfg_eff.setdefault("algo", "symsapo" if method == "mimicduo" else method)

        actor = FlashSACActor.from_checkpoint(sd, cfg=cfg_eff, cargs=cargs, device=device)
        actor.eval()
        input_dim = int(actor.input_dim)
        action_dim = int(actor.action_dim)
        emb_norm = str(actor.emb_norm_type)

        # Strictly verify ZERO privileged observation leakage
        goal_frame_dim = 73 if self.goal_rel_pos_full6d else 68
        self.hist_frame_dim = 99 if self.obs_ori_hist else 93
        hist_total_dim = self.obs_hist_len * self.hist_frame_dim + (0 if self.obs_ori_hist else 6)
        base_deployable_dim = hist_total_dim + self.goal_steps * goal_frame_dim
        self.use_pi_body = bool(cargs.get("actor_pi_body", cfg.get("use_pi_body", False))) or (
            input_dim == base_deployable_dim + 224
        )
        expected_deployable_dim = base_deployable_dim + (224 if self.use_pi_body else 0)
        if actor_obs_mode != "deployable" or input_dim != expected_deployable_dim:
            if not allow_non_deployable:
                raise ValueError(
                    f"Privileged observation leakage guard tripped for {ckpt_path}: "
                    f"actor_obs_mode={actor_obs_mode!r}, input_dim={input_dim}, "
                    f"expected deployable dim={expected_deployable_dim} "
                    f"(obs_hist={self.obs_hist_len}, obs_ori_hist={self.obs_ori_hist}, "
                    f"use_pi_body={self.use_pi_body}, goal_steps={self.goal_steps}, "
                    f"goal_rel_pos_full6d={self.goal_rel_pos_full6d})."
                )
        assert input_dim == expected_deployable_dim, (
            f"Actor input_dim={input_dim} != expected deployable dim={expected_deployable_dim}"
        )
        self.deployable_verified = True

        self.pi_body_fn = G1LocalPiBodyTorch(device=device) if self.use_pi_body else None
        self.action_prior_rho = float(cargs.get("action_prior_rho", cfg.get("action_prior_rho", 0.0)))
        self.default_q = robot.q0.to(device).float()
        self.alpha = robot.action_scale.to(device).float()
        self.inv_alpha = robot.inv_action_scale.to(device).float()
        self.ctrl_lo = robot.ctrl_lo.to(device).float()
        self.ctrl_hi = robot.ctrl_hi.to(device).float()
        kd_over_kp = (robot.kv.to(device).float() / robot.kp.to(device).float())
        self._prior_vel_coeff = (self.action_prior_rho * kd_over_kp) / self.alpha

        self.actor = actor
        self.obs_norm: FastRunningNorm | None = None
        if nsd is not None:
            self.obs_norm = FastRunningNorm(
                int(nsd["dim"]),
                device=device,
                eps=float(nsd["eps"]),
                clip=float(nsd["clip"]),
            )
            self.obs_norm.load_state_dict(nsd)

        sym_tag = "_sym" if emb_norm == "rms" else ""
        ge_tag = f"_ge{actor.goal_enc_dim}" if actor.goal_enc_dim > 0 else ""
        pb_tag = "_pibody" if self.use_pi_body else ""
        if actor.is_pyramid and actor.hidden_dims is not None:
            trunk_tag = "pyr" + "x".join(str(d) for d in actor.hidden_dims)
        else:
            trunk_tag = f"h{actor.hidden_dim}b{len(actor.encoder)}"
        self.policy_type = f"{method}/flashsac{sym_tag}{ge_tag}{pb_tag}_{trunk_tag}_{self.ori_mode}"

        self.proprio_hist = torch.zeros(
            (self.num_envs, self.obs_hist_len, self.hist_frame_dim), dtype=torch.float32, device=device
        )
        self.prev_a_nm = torch.zeros((self.num_envs, NUM_JOINTS), dtype=torch.float32, device=device)
        self.fresh = torch.ones((self.num_envs,), dtype=torch.bool, device=device)
        self._action_tanh_buf = torch.empty((self.num_envs, action_dim), dtype=torch.float32, device=device)

    def restart(self) -> None:
        self.prev_a_nm.zero_()
        self.fresh.fill_(True)

    def restart_rows(self, env_ids: torch.Tensor) -> None:
        self.prev_a_nm[env_ids] = 0.0
        self.fresh[env_ids] = True

    def _ref_slices(self, frames: torch.Tensor):
        row = self.mlib.ref[frames].float()
        ref_p = row[..., 0:3]
        ref_R = _quat_wxyz_to_mat(row[..., 3:7])
        ref_q = row[..., 7:36]
        ref_v = row[..., 36:39]
        ref_w = row[..., 39:42]
        ref_qd = row[..., 42:71]
        return ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd

    def _compute_goal_ref_68d(self, f: torch.Tensor) -> torch.Tensor:
        clip_end = self.mlib.last_i32[f].to(torch.int64)
        idx = torch.minimum(f.to(torch.int64).unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self._ref_slices(idx.reshape(-1))
        grav = -ref_R[..., 2, :]
        w_body = _matvec(ref_R.transpose(-1, -2), ref_w)
        lin_h = _matvec(_yaw_mat_exact(ref_R).transpose(-1, -2), ref_v)
        feat = torch.cat(
            (
                ref_q - self.default_q,
                ref_qd * NM_SCALE_JVEL,
                grav,
                w_body * NM_SCALE_AVEL,
                lin_h,
                ref_p[..., 2:3],
            ),
            dim=-1,
        )
        return feat.reshape(B, K * 68)

    def _compute_goal_ref_73d(self, f: torch.Tensor) -> torch.Tensor:
        clip_end = self.mlib.last_i32[f].to(torch.int64)
        idx = torch.minimum(f.to(torch.int64).unsqueeze(-1) + self._goal_offsets.unsqueeze(0), clip_end.unsqueeze(-1))
        B, K = idx.shape
        cur_p, cur_R = self._ref_slices(f.to(torch.int64))[:2]
        heading_t = _yaw_mat_exact(cur_R).transpose(-1, -2).unsqueeze(1)
        ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd = self._ref_slices(idx.reshape(-1))
        ref_p = ref_p.reshape(B, K, 3)
        ref_R = ref_R.reshape(B, K, 3, 3)
        ref_v = ref_v.reshape(B, K, 3)
        ref_w = ref_w.reshape(B, K, 3)
        ref_q = ref_q.reshape(B, K, NUM_JOINTS)
        ref_qd = ref_qd.reshape(B, K, NUM_JOINTS)
        dp3 = _matvec(heading_t, ref_p - cur_p.unsqueeze(1))
        rot6d = _mat_to_6d_colmajor(torch.matmul(heading_t, ref_R))
        Rt = ref_R.transpose(-1, -2)
        v_local = _matvec(Rt, ref_v)
        w_local = _matvec(Rt, ref_w) * NM_SCALE_AVEL
        feat = torch.cat(
            (dp3, rot6d, v_local, w_local, ref_q - self.default_q, ref_qd * NM_SCALE_JVEL),
            dim=-1,
        )
        return feat.reshape(B, K * 73)

    @torch.inference_mode()
    def act(
        self,
        q_sim: torch.Tensor,
        v_sim: torch.Tensor,
        torso_quat_wxyz: torch.Tensor,
        ref_torso_quat_wxyz: torch.Tensor,
        f_cur: torch.Tensor,
    ) -> torch.Tensor:
        """Compute deterministic action in env action space: q_tgt = default_q + alpha * env_action."""
        qwxyz = torch.cat((q_sim[:, 6:7], q_sim[:, 3:6]), dim=-1)
        R = _quat_wxyz_to_mat(qwxyz)
        w_body = v_sim[:, 3:6]
        q = q_sim[:, 7:36]
        qd = v_sim[:, 6:35]
        grav_b = -R[..., 2, :]

        # Anchor orientation 6D
        if self.ori_mode == "tilt_only":
            ref_R_cur = _quat_wxyz_to_mat(self.mlib.ref[f_cur.to(torch.int64), 3:7].float())
            ori6 = _compute_tilt_ori6d_colmajor(R, ref_R_cur)
        elif self.anchor_body == "pelvis":
            ref_R_cur = _quat_wxyz_to_mat(self.mlib.ref[f_cur.to(torch.int64), 3:7].float())
            ori6 = _mat_to_6d_colmajor(torch.matmul(R.transpose(-1, -2), ref_R_cur))
        else:
            R_torso = _quat_wxyz_to_mat(torso_quat_wxyz)
            R_ref_torso = _quat_wxyz_to_mat(ref_torso_quat_wxyz)
            ori6 = _mat_to_6d_colmajor(torch.matmul(R_torso.transpose(-1, -2), R_ref_torso))

        prop = torch.cat(
            (
                q - self.default_q,
                qd * NM_SCALE_JVEL,
                w_body * NM_SCALE_AVEL,
                grav_b,
                self.prev_a_nm,
            ),
            dim=-1,
        )
        frame_feat = torch.cat((prop, ori6), dim=-1) if self.obs_ori_hist else prop
        shifted = torch.cat((self.proprio_hist[:, 1:], frame_feat.unsqueeze(1)), dim=1)
        self.proprio_hist.copy_(
            torch.where(
                self.fresh[:, None, None],
                frame_feat.unsqueeze(1).expand_as(self.proprio_hist),
                shifted,
            )
        )
        self.fresh.zero_()
        hist_flat = self.proprio_hist.reshape(self.num_envs, self.obs_hist_len * self.hist_frame_dim)

        g_ref = self._compute_goal_ref_73d(f_cur) if self.goal_rel_pos_full6d else self._compute_goal_ref_68d(f_cur)

        f_next = torch.minimum(f_cur + 1, self.mlib.last_i32[f_cur.to(torch.int64)])
        f_next_i64 = f_next.to(torch.int64)

        if self.use_pi_body:
            assert self.pi_body_fn is not None
            up_rob = R[..., 2, :]
            _, ref_R1, _, ref_w1, ref_q1, ref_qd1 = self._ref_slices(f_next_i64)
            w_ref_loc = _matvec(ref_R1.transpose(-1, -2), ref_w1)
            up_ref = ref_R1[..., 2, :]
            pi_b = self.pi_body_fn.compute(q, qd, w_body, up_rob, ref_q1, ref_qd1, w_ref_loc, up_ref)
            raw = (
                torch.cat((hist_flat, pi_b, g_ref), dim=-1)
                if self.obs_ori_hist
                else torch.cat((hist_flat, ori6, pi_b, g_ref), dim=-1)
            )
        else:
            raw = (
                torch.cat((hist_flat, g_ref), dim=-1)
                if self.obs_ori_hist
                else torch.cat((hist_flat, ori6, g_ref), dim=-1)
            )

        aobs = self.obs_norm.apply_fwd_copy(raw) if self.obs_norm is not None else raw

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            self.actor.explore_in_place(aobs, self._action_tanh_buf, deterministic=True, use_amp=False)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        a_nm = self._action_tanh_buf * self.action_range
        if self.action_prior_rho != 0.0:
            ref_qd1 = self.mlib.ref[f_next_i64, 42:71].float()
            a_nm = a_nm + ref_qd1 * self._prior_vel_coeff.unsqueeze(0)

        if self.uses_residual_action:
            base = self.mlib.ref[f_next_i64, 7:36].float()
        else:
            base = self.default_q.unsqueeze(0)

        q_target = torch.clamp(base + self.alpha * a_nm, self.ctrl_lo, self.ctrl_hi)
        if self.obs_applied_action:
            self.prev_a_nm.copy_((q_target - base) * self.inv_alpha)
        else:
            self.prev_a_nm.copy_(a_nm)
        return (q_target - self.default_q) * self.inv_alpha


# ============================================================================
# Native MotrixGrad-HIP Full-Library Deterministic Evaluation Loop
# ============================================================================

@torch.inference_mode()
def run_motrixgrad_evaluation(
    mlib: BonesMotionLibGPU,
    robot: G1RobotConst,
    adapter: MimicDuoEvalAdapter,
    *,
    clip_indices: np.ndarray,
    num_envs: int,
    device: torch.device,
    g1_model: Path = DEFAULT_G1_MODEL,
    dt: float = 0.005,
    substeps: int = 4,
    max_iters: int = 12,
    refill_every: int = 1,
    enable_self_contact_probe: bool = True,
    sc_bin: Path = DEFAULT_SC_BIN,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all selected clips once from frame 0 in strict deterministic MotrixGrad physics."""
    num_clips = int(clip_indices.shape[0])
    num_envs = int(num_envs)
    assert 1 <= num_envs <= num_clips, f"num_envs={num_envs} must be in [1, {num_clips}]"

    sim = G1TaskEngine(
        num_envs,
        max_horizon=0,
        substeps=int(substeps),
        dt=float(dt),
        max_iterations=int(max_iters),
        solver_tol=1e-4,
        floor_friction=1.0,
        use_implicit_stiffness=True,
        warm_start=True,
        clamp_mode=1,
        residual_action=False,
        action_rate_setpoint=False,
        w_action_rate=-0.10,
        term_height=0.25,
        term_tilt=0.8,
        anchor_pelvis=True,
        device=device,
        model_path=g1_model,
    )
    sim.enable_stats()

    sc_probe: NativeCapsuleSelfCollisionCost | None = None
    sc_dists_buf: torch.Tensor | None = None
    if enable_self_contact_probe:
        sc_probe = NativeCapsuleSelfCollisionCost(device=device, bin_path=sc_bin)
        sc_dists_buf = torch.empty((num_envs, sc_probe.num_pairs), dtype=torch.float32, device=device)

    default_q = robot.q0.to(device).float()
    alpha = robot.action_scale.to(device).float()
    kp = robot.kp.to(device).float()
    kd = robot.kv.to(device).float()
    effort_thr = 0.99 * robot.effort.to(device).float()
    ctrl_lo = robot.ctrl_lo.to(device).float()
    ctrl_hi = robot.ctrl_hi.to(device).float()
    soft_lo = robot.soft_lo.to(device).float()
    soft_hi = robot.soft_hi.to(device).float()
    bm_link_idx = robot.bm_link_idx.to(device)

    # Safe parked standing pose for idle/diverged slots
    park_q = torch.zeros((36,), dtype=torch.float32, device=device)
    park_q[2] = 0.78
    park_q[6] = 1.0
    park_q[7:36] = default_q
    park_v = torch.zeros((35,), dtype=torch.float32, device=device)

    # Longest-first clip recycling over the selected clips (local index 0..num_clips-1)
    sel_lens = np.asarray([int(mlib.lengths[int(c)]) for c in clip_indices], dtype=np.int64)
    sel_starts = np.asarray([int(mlib.starts[int(c)]) for c in clip_indices], dtype=np.int32)
    sel_names = [str(mlib.names[int(c)]) for c in clip_indices]

    local_order_np = np.argsort(-sel_lens, kind="stable")
    local_order = torch.from_numpy(local_order_np).to(device=device, dtype=torch.long)
    ordered_starts = torch.from_numpy(sel_starts[local_order_np]).to(device=device, dtype=torch.int32)

    assigned = local_order[:num_envs].clone()
    next_clip = num_envs

    # Pre-allocated reference materialization buffers (zero per-step allocations)
    ref_qp_cur = torch.empty((num_envs, 36), dtype=torch.float32, device=device)
    ref_qv_cur = torch.empty((num_envs, 35), dtype=torch.float32, device=device)
    ref_bp_cur = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)
    ref_bq_cur = torch.empty((num_envs, 14, 4), dtype=torch.float32, device=device)
    ref_bl_cur = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)
    ref_ba_cur = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)

    ref_qp_nxt = torch.empty((num_envs, 36), dtype=torch.float32, device=device)
    ref_qv_nxt = torch.empty((num_envs, 35), dtype=torch.float32, device=device)
    ref_bp_nxt = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)
    ref_bq_nxt = torch.empty((num_envs, 14, 4), dtype=torch.float32, device=device)
    ref_bl_nxt = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)
    ref_ba_nxt = torch.empty((num_envs, 14, 3), dtype=torch.float32, device=device)

    # Initial reset at frame 0 of assigned clips
    f_cur = ordered_starts[:num_envs].clone()
    sim.bones_materialize_ref(
        mlib.ref,
        f_cur,
        ref_last_i32=mlib.last_i32,
        out_qpos_xyzw=ref_qp_cur,
        out_qvel=ref_qv_cur,
        out_body_pos=ref_bp_cur,
        out_body_quat_wxyz=ref_bq_cur,
        out_body_lin_vel=ref_bl_cur,
        out_body_ang_vel=ref_ba_cur,
    )
    q_sim = ref_qp_cur.clone()
    v_sim = ref_qv_cur.clone()
    ws_sim: torch.Tensor | None = None
    a_prev = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)
    _, xquat_cur, _ = sim.kin_fwd(q_sim, v_sim)
    torso_quat_cur = xquat_cur[:, TORSO_LINK_ID].clone()
    ref_torso_quat_cur = ref_bq_cur[:, ANCHOR_K].clone()
    adapter.restart()

    # Per-clip accumulators (size num_clips + 1: last slot is sink for inactive envs -> zero-sync)
    S = num_clips + 1
    sink = torch.full((num_envs,), num_clips, dtype=torch.long, device=device)
    clip_returns = torch.zeros(S, dtype=torch.float64, device=device)
    clip_steps = torch.zeros(S, dtype=torch.int64, device=device)
    clip_failed_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_ori_bad_cnt = torch.zeros(S, dtype=torch.int64, device=device)
    clip_l_mpjpe_sum = torch.zeros(S, dtype=torch.float64, device=device)
    clip_sc_cnt = torch.zeros(S, dtype=torch.int64, device=device)

    # Global active-step accumulators (FP64 on GPU -> zero precision drift over 47M frames)
    tot_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_g_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_l_mpjpe = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l1 = torch.zeros((), dtype=torch.float64, device=device)
    tot_jerr_l2 = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_body = torch.zeros((), dtype=torch.float64, device=device)
    tot_ori_root = torch.zeros((), dtype=torch.float64, device=device)
    tot_vel = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc = torch.zeros((), dtype=torch.float64, device=device)
    tot_acc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_act_rate = torch.zeros((), dtype=torch.float64, device=device)
    tot_jlim_viol = torch.zeros((), dtype=torch.float64, device=device)
    tot_torque_sat = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_steps = torch.zeros((), dtype=torch.float64, device=device)
    tot_sc_pairs = torch.zeros((), dtype=torch.float64, device=device)

    prev_body_v = torch.zeros((num_envs, 14, 3), dtype=torch.float32, device=device)
    prev_ref_body_v = torch.zeros((num_envs, 14, 3), dtype=torch.float32, device=device)
    has_prev_vel = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    slot_done = torch.zeros((num_envs,), dtype=torch.bool, device=device)
    zeros_action = torch.zeros((num_envs, NUM_JOINTS), dtype=torch.float32, device=device)
    is_fresh_zero = torch.zeros((num_envs,), dtype=torch.uint8, device=device)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_eval_start = time.perf_counter()
    step_idx = 0

    try:
        while True:
            active = (assigned >= 0) & (~slot_done)
            env_action = adapter.act(q_sim, v_sim, torso_quat_cur, ref_torso_quat_cur, f_cur)
            env_action = torch.where(active.unsqueeze(-1), env_action, zeros_action)
            ctrl = torch.clamp(default_q.unsqueeze(0) + alpha.unsqueeze(0) * env_action, ctrl_lo, ctrl_hi)

            q_next, v_next, ws_next, xpos, xquat_wxyz, cvel = sim.step_kin_notape(
                q_sim, v_sim, ws_sim, ctrl, None, None
            )
            nonfinite = (~torch.isfinite(q_next).all(dim=-1)) | (~torch.isfinite(v_next).all(dim=-1))

            q_safe = torch.where(nonfinite.unsqueeze(-1), park_q.unsqueeze(0), q_next)
            v_safe = torch.where(nonfinite.unsqueeze(-1), park_v.unsqueeze(0), v_next)
            ws_safe = torch.where(nonfinite.unsqueeze(-1), park_v.unsqueeze(0), ws_next)

            # Next reference frame (clamped to clip end) with exact analytic body velocities via kin_fwd
            clip_end_i32 = mlib.last_i32[f_cur.to(torch.int64)]
            f1 = torch.minimum(f_cur + 1, clip_end_i32)
            sim.bones_materialize_ref(
                mlib.ref,
                f1,
                ref_last_i32=mlib.last_i32,
                out_qpos_xyzw=ref_qp_nxt,
                out_qvel=ref_qv_nxt,
                out_body_pos=ref_bp_nxt,
                out_body_quat_wxyz=ref_bq_nxt,
            )
            _, _, ref_cvel_nxt = sim.kin_fwd(ref_qp_nxt, ref_qv_nxt)
            ref_bl_nxt.copy_(ref_cvel_nxt[:, bm_link_idx, 3:6])
            ref_ba_nxt.copy_(ref_cvel_nxt[:, bm_link_idx, 0:3])

            # Exact BeyondMimic reward & termination via native MotrixGrad kernel
            rew, _tpen, term_f, _prop, _anc, _rerr = sim.bm_obs_rew_notape(
                q_safe,
                v_safe,
                xpos,
                xquat_wxyz,
                cvel,
                env_action,
                a_prev,
                None,
                ref_qp_nxt,
                ref_qp_cur,
                None,
                ref_bp_nxt,
                ref_bq_nxt,
                ref_bl_nxt,
                ref_ba_nxt,
                is_fresh_zero,
                return_terms=False,
            )
            rew = torch.where(
                nonfinite,
                torch.zeros_like(rew),
                torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=0.0),
            )
            term = (term_f > 0.5) | nonfinite
            clip_end = (f_cur + 1) >= clip_end_i32
            done = term | clip_end

            # 14-body kinematic error & deployment smoothness metrics
            p1 = q_safe[:, 0:3]
            R1 = _quat_wxyz_to_mat(torch.cat((q_safe[:, 6:7], q_safe[:, 3:6]), dim=-1))
            q1 = q_safe[:, 7:36]
            qd1 = v_safe[:, 6:35]

            body_p = xpos[:, bm_link_idx]
            body_R = _quat_wxyz_to_mat(xquat_wxyz[:, bm_link_idx])
            body_v = cvel[:, bm_link_idx, 3:6]

            ref_p = ref_qp_nxt[:, 0:3]
            ref_R = _quat_wxyz_to_mat(torch.cat((ref_qp_nxt[:, 6:7], ref_qp_nxt[:, 3:6]), dim=-1))
            ref_q = ref_qp_nxt[:, 7:36]
            ref_body_p = ref_bp_nxt
            ref_body_R = _quat_wxyz_to_mat(ref_bq_nxt)
            ref_body_v = ref_bl_nxt

            delta_R = _yaw_mat_exact(torch.matmul(R1, ref_R.transpose(-1, -2)))
            anchor = torch.cat((p1[..., :2], ref_p[..., 2:3]), dim=-1)
            ref_body_p_re = anchor.unsqueeze(-2) + _matvec(
                delta_R.unsqueeze(-3), ref_body_p - ref_p.unsqueeze(-2)
            )
            ref_body_R_re = torch.matmul(delta_R.unsqueeze(-3), ref_body_R)

            g_mpjpe_m = torch.linalg.norm(body_p - ref_body_p, dim=-1).mean(dim=-1)
            l_mpjpe_m = torch.linalg.norm(body_p - ref_body_p_re, dim=-1).mean(dim=-1)
            dq = q1 - ref_q
            jerr_l1 = dq.abs().mean(dim=-1)
            jerr_l2 = torch.linalg.norm(dq, dim=-1) * (1.0 / math.sqrt(NUM_JOINTS))
            ori_body_rad = _rot_angle(ref_body_R_re, body_R).mean(dim=-1)
            ori_root_rad = _rot_angle(ref_R, R1)
            vel_err = torch.linalg.norm(body_v - ref_body_v, dim=-1).mean(dim=-1)
            acc_err = torch.linalg.norm((body_v - prev_body_v) - (ref_body_v - prev_ref_body_v), dim=-1).mean(
                dim=-1
            ) * (1.0 / CONTROL_DT)
            act_rate = ((env_action - a_prev) ** 2).sum(dim=-1)
            jlim_viol = ((q1 < soft_lo) | (q1 > soft_hi)).any(dim=-1).to(torch.float64)
            q_tgt = default_q + alpha * env_action
            tau = kp * (q_tgt - q1) - kd * qd1
            torque_sat_frac = (tau.abs() >= effort_thr).to(torch.float64).mean(dim=-1)

            # Passive GPU capsule self-contact probe
            if sc_probe is not None and sc_dists_buf is not None:
                sc_probe.pair_distances(q1, out_dists=sc_dists_buf)
                sc_pair_cnt = (sc_dists_buf < 0.0).sum(dim=-1)
                sc_any = (sc_pair_cnt > 0).to(torch.int64)
            else:
                sc_pair_cnt = None
                sc_any = None

            # Accumulate per-clip & global stats (sink index for inactive slots -> zero host sync)
            idx_safe = torch.where(active, assigned, sink)
            act_f = active.to(torch.float64)
            act_i = active.to(torch.int64)

            clip_returns.scatter_add_(0, idx_safe, rew.to(torch.float64) * act_f)
            clip_steps.scatter_add_(0, idx_safe, act_i)
            clip_failed_cnt.scatter_add_(0, idx_safe, (term & active).to(torch.int64))
            clip_ori_bad_cnt.scatter_add_(0, idx_safe, ((ori_root_rad > STRICT_ORI_RAD) & active).to(torch.int64))
            clip_l_mpjpe_sum.scatter_add_(0, idx_safe, l_mpjpe_m.to(torch.float64) * act_f)
            if sc_any is not None and sc_pair_cnt is not None:
                clip_sc_cnt.scatter_add_(0, idx_safe, sc_any * act_i)
                tot_sc_steps += (sc_any.to(torch.float64) * act_f).sum()
                tot_sc_pairs += (sc_pair_cnt.to(torch.float64) * act_f).sum()

            tot_steps += act_f.sum()
            tot_g_mpjpe += (g_mpjpe_m.to(torch.float64) * act_f).sum()
            tot_l_mpjpe += (l_mpjpe_m.to(torch.float64) * act_f).sum()
            tot_jerr_l1 += (jerr_l1.to(torch.float64) * act_f).sum()
            tot_jerr_l2 += (jerr_l2.to(torch.float64) * act_f).sum()
            tot_ori_body += (ori_body_rad.to(torch.float64) * act_f).sum()
            tot_ori_root += (ori_root_rad.to(torch.float64) * act_f).sum()
            tot_vel += (vel_err.to(torch.float64) * act_f).sum()
            acc_mask = (active & has_prev_vel).to(torch.float64)
            tot_acc += (acc_err.to(torch.float64) * acc_mask).sum()
            tot_acc_steps += acc_mask.sum()
            tot_act_rate += (act_rate.to(torch.float64) * act_f).sum()
            tot_jlim_viol += (jlim_viol * act_f).sum()
            tot_torque_sat += (torque_sat_frac * act_f).sum()

            prev_body_v = body_v
            prev_ref_body_v = ref_body_v
            has_prev_vel = active & (~done)
            slot_done = slot_done | (done & active)

            q_sim = q_safe
            v_sim = v_safe
            ws_sim = ws_safe
            f_cur = f1
            a_prev = env_action
            ref_qp_cur.copy_(ref_qp_nxt)
            torso_quat_cur = xquat_wxyz[:, TORSO_LINK_ID]
            ref_torso_quat_cur = ref_bq_nxt[:, ANCHOR_K]
            step_idx += 1

            # Periodic clip recycling & termination check (1 host sync every refill_every steps)
            if (step_idx % refill_every) == 0:
                if bool(slot_done.any().item()):
                    done_ids = torch.nonzero(slot_done, as_tuple=False).squeeze(-1)
                    n_done = int(done_ids.numel())
                    n_take = min(n_done, num_clips - next_clip)
                    if n_take > 0:
                        reset_ids = done_ids[:n_take]
                        new_clips = local_order[next_clip : next_clip + n_take]
                        new_starts = ordered_starts[next_clip : next_clip + n_take]
                        next_clip += n_take

                        assigned[reset_ids] = new_clips
                        slot_done[reset_ids] = False
                        has_prev_vel[reset_ids] = False
                        f_cur[reset_ids] = new_starts

                        rq_sub = torch.empty((n_take, 36), dtype=torch.float32, device=device)
                        rv_sub = torch.empty((n_take, 35), dtype=torch.float32, device=device)
                        rbq_sub = torch.empty((n_take, 14, 4), dtype=torch.float32, device=device)
                        sim.bones_materialize_ref(
                            mlib.ref,
                            new_starts,
                            ref_last_i32=mlib.last_i32,
                            out_qpos_xyzw=rq_sub,
                            out_qvel=rv_sub,
                            out_body_quat_wxyz=rbq_sub,
                        )
                        q_sim[reset_ids] = rq_sub
                        v_sim[reset_ids] = rv_sub
                        if ws_sim is not None:
                            ws_sim[reset_ids] = 0.0
                        ref_qp_cur[reset_ids] = rq_sub
                        a_prev[reset_ids] = 0.0
                        _, xq_sub, _ = sim.kin_fwd(rq_sub, rv_sub)
                        torso_quat_cur[reset_ids] = xq_sub[:, TORSO_LINK_ID]
                        ref_torso_quat_cur[reset_ids] = rbq_sub[:, ANCHOR_K]
                        adapter.restart_rows(reset_ids)

                    if n_done > n_take:
                        idle_ids = done_ids[n_take:]
                        assigned[idle_ids] = -1
                        slot_done[idle_ids] = False
                        has_prev_vel[idle_ids] = False
                        q_sim[idle_ids] = park_q
                        v_sim[idle_ids] = park_v
                        if ws_sim is not None:
                            ws_sim[idle_ids] = 0.0
                        a_prev[idle_ids] = 0.0

                    if next_clip >= num_clips and not bool((assigned >= 0).any().item()):
                        break
    finally:
        torch.cuda.synchronize(device)
        eval_s = time.perf_counter() - t_eval_start
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        g1_stats = sim.read_stats()
        sim.close()

    # Finalize exact per-clip & aggregate metrics
    returns = clip_returns[:num_clips].cpu().numpy()
    steps = clip_steps[:num_clips].cpu().numpy()
    failed = clip_failed_cnt[:num_clips].cpu().numpy() > 0
    ori_bad = clip_ori_bad_cnt[:num_clips].cpu().numpy()
    clip_mpjpe_m = clip_l_mpjpe_sum[:num_clips].cpu().numpy() / np.maximum(steps, 1)
    clip_sc_steps = clip_sc_cnt[:num_clips].cpu().numpy()
    clip_sc = clip_sc_steps > 0

    max_steps_per_clip = np.maximum(sel_lens - 1, 1)
    max_returns = max_steps_per_clip.astype(np.float64) * float(MAX_STEP_REWARD)
    norm_returns = returns / max_returns

    n_failed = int(failed.sum())
    strict_ok = (~failed) & (ori_bad <= STRICT_ORI_MAX_BAD_STEPS)

    q_vals = np.quantile(norm_returns, [0.0, 0.01, 0.05, 0.10, 0.50, 0.90])
    worst_idx = np.argsort(norm_returns, kind="stable")[:10]
    worst10 = [
        {
            "clip_idx": int(i),
            "name": sel_names[int(i)],
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(sel_lens[int(i)]),
            "failed": bool(failed[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
        }
        for i in worst_idx
    ]
    failed_idx = np.where(failed)[0]
    if failed_idx.size > 0:
        failed_idx = failed_idx[np.argsort(norm_returns[failed_idx], kind="stable")][:250]
    failed_clips_list = [
        {
            "clip_idx": int(i),
            "name": sel_names[int(i)],
            "norm_return": round(float(norm_returns[int(i)]), 6),
            "steps": int(steps[int(i)]),
            "clip_len": int(sel_lens[int(i)]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[int(i)] * 1000.0), 3),
            "ori_bad_steps": int(ori_bad[int(i)]),
            "sc_steps": int(clip_sc_steps[int(i)]),
        }
        for i in failed_idx
    ]

    denom_steps = max(float(tot_steps.item()), 1.0)
    denom_acc = max(float(tot_acc_steps.item()), 1.0)
    e_ori_body_rad = float(tot_ori_body.item()) / denom_steps
    e_ori_root_rad = float(tot_ori_root.item()) / denom_steps

    is_rocm = bool(getattr(torch.version, "hip", None))
    result: dict[str, Any] = {
        # Coverage & stability
        "n_clips": int(num_clips),
        "n_failed": n_failed,
        "success_rate_pct": round(100.0 * (1.0 - n_failed / num_clips), 4),
        "strict_success_rate_pct": round(100.0 * float(strict_ok.mean()), 4),
        "alive_frac_pct": round(100.0 * float(steps.sum()) / float(max_steps_per_clip.sum()), 4),
        "self_contact_rate_pct": round(100.0 * float(tot_sc_steps.item()) / denom_steps, 4),
        "self_contact_pairs_per_step": round(float(tot_sc_pairs.item()) / denom_steps, 5),
        "clips_with_self_contact_pct": round(100.0 * float(clip_sc.mean()), 4),
        # Tracking return & tail distribution
        "norm_return": round(float(norm_returns.mean()), 6),
        "norm_return_framew": round(float(returns.sum() / max_returns.sum()), 6),
        "ret_min": round(float(q_vals[0]), 6),
        "ret_p1": round(float(q_vals[1]), 6),
        "ret_p5": round(float(q_vals[2]), 6),
        "ret_p10": round(float(q_vals[3]), 6),
        "ret_median": round(float(q_vals[4]), 6),
        "ret_p90": round(float(q_vals[5]), 6),
        "worst10_clips": worst10,
        "failed_clips": failed_clips_list,
        # Kinematics & deployment smoothness (14 tracked bodies)
        "E_g_mpjpe_mm": round(float(tot_g_mpjpe.item()) / denom_steps * 1000.0, 3),
        "E_mpjpe_mm": round(float(tot_l_mpjpe.item()) / denom_steps * 1000.0, 3),
        "jerr_rad": round(float(tot_jerr_l1.item()) / denom_steps, 5),
        "jerr_l2_rad": round(float(tot_jerr_l2.item()) / denom_steps, 5),
        "E_ori_body_rad": round(e_ori_body_rad, 5),
        "E_ori_body_deg": round(math.degrees(e_ori_body_rad), 4),
        "E_ori_root_deg": round(math.degrees(e_ori_root_rad), 4),
        "E_vel_mps": round(float(tot_vel.item()) / denom_steps, 5),
        "E_acc_mps2": round(float(tot_acc.item()) / denom_acc, 5),
        "action_rate": round(float(tot_act_rate.item()) / denom_steps, 5),
        "joint_limit_viol_rate_pct": round(100.0 * float(tot_jlim_viol.item()) / denom_steps, 4),
        "torque_sat_rate_pct": round(100.0 * float(tot_torque_sat.item()) / denom_steps, 4),
        # Runtime & metadata
        "engine": "motrixgrad_hip" if is_rocm else "motrixgrad_cuda",
        "backend": "rocm" if is_rocm else "cuda",
        "gpu_name": torch.cuda.get_device_name(device),
        "g1_model": str(g1_model.resolve()),
        "g1_dt": float(dt),
        "g1_substeps": int(substeps),
        "g1_max_iters": int(max_iters),
        "g1_stats": g1_stats,
        "eval_s": round(eval_s, 3),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "policy_type": adapter.policy_type,
        "policy_mode": adapter.policy_mode,
        "resolved_policy_mode": adapter.resolved_policy_mode,
        "actor_key": adapter.actor_key,
        "deployable_verified": adapter.deployable_verified,
        "uses_residual_action": adapter.uses_residual_action,
        "self_collision_physics": False,
        "self_contact_probe_enabled": bool(enable_self_contact_probe),
        "num_envs": num_envs,
        "refill_every": int(refill_every),
        "total_active_steps": int(round(denom_steps)),
        "vector_steps": int(step_idx),
    }

    per_clip = {
        sel_names[i]: {
            "norm_return": round(float(norm_returns[i]), 6),
            "steps": int(steps[i]),
            "clip_len": int(sel_lens[i]),
            "failed": bool(failed[i]),
            "strict_success": bool(strict_ok[i]),
            "ori_bad_steps": int(ori_bad[i]),
            "mean_mpjpe_mm": round(float(clip_mpjpe_m[i] * 1000.0), 3),
            "has_self_contact": bool(clip_sc[i]),
        }
        for i in range(num_clips)
    }
    return result, per_clip


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Standalone MotrixGrad-HIP Full-Library Strict Deterministic Evaluator."
    )
    ap.add_argument("--method", default="mimicduo", choices=METHODS)
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to MimicDuo checkpoint (.pt)")
    ap.add_argument("--dataset", default="bones_seed", choices=DATASETS)
    ap.add_argument("--motion-pt", type=Path, default=None, help="Path to compact BONES-SEED .pt archive")
    ap.add_argument("--bones-mmap-dir", type=Path, default=None, help="Path to zero-copy BONES mmap dir")
    ap.add_argument("--subset", type=int, default=0, help="Evaluate first N clips (0 = full library)")
    ap.add_argument("--num-envs", type=int, default=16384, help="Parallel environments (default: 16384)")
    ap.add_argument("--policy-mode", default="ema", choices=("ema", "online"))
    ap.add_argument(
        "--g1-model",
        type=Path,
        default=DEFAULT_G1_MODEL,
        help="Baked MotrixGrad model binary (default: packaged motrixgrad-g1-rocm g1_supermimic.bin)",
    )
    ap.add_argument("--g1-dt", type=float, default=0.005)
    ap.add_argument("--g1-substeps", type=int, default=4)
    ap.add_argument("--g1-max-iters", type=int, default=12)
    ap.add_argument(
        "--sc-bin",
        type=Path,
        default=DEFAULT_SC_BIN,
        help="Baked capsule self-collision binary for passive SC probe (default: packaged motrixgrad-g1-rocm g1_capsules_sm.bin)",
    )
    ap.add_argument(
        "--no-self-contact-probe",
        action="store_true",
        default=False,
        help="Disable GPU capsule self-contact probe",
    )
    ap.add_argument(
        "--refill-every",
        type=int,
        default=0,
        help="Clip-recycling check cadence in steps (0 = auto: 1 for <=256 clips, 10 for >256)",
    )
    ap.add_argument("--out", "--out-json", dest="out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--save-per-clip", action="store_true", help="Include full per_clip dict in JSON")
    ap.add_argument("--residual-action", dest="residual_action", action="store_true", default=None)
    ap.add_argument("--no-residual-action", dest="residual_action", action="store_false")
    ap.add_argument("--compile", dest="compile", action="store_true", default=False)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--allow-non-deployable", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0")
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()

    ckpt_path = args.ckpt.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    source: Path | None = args.bones_mmap_dir if args.bones_mmap_dir is not None else args.motion_pt
    if source is None:
        raise ValueError("Provide either --motion-pt /path/to/bones_seed_129514_compact.pt or --bones-mmap-dir /path/to/cache")
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Motion dataset path not found: {source}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)

    mlib = BonesMotionLibGPU(str(source), device=device)
    mlib.wait_ref_ready()
    total_clips = int(mlib.n_clips)
    if args.subset > 0 and args.subset < total_clips:
        clip_indices = np.arange(int(args.subset), dtype=np.int64)
    else:
        clip_indices = np.arange(total_clips, dtype=np.int64)

    num_clips = int(clip_indices.shape[0])
    num_envs = min(int(args.num_envs), num_clips)
    if num_envs <= 0:
        raise ValueError(f"Invalid num_envs={num_envs} for num_clips={num_clips}")

    refill_every = (1 if num_clips <= 256 else 10) if args.refill_every <= 0 else int(args.refill_every)

    robot = G1RobotConst(device=device, model_path=args.g1_model.resolve())
    adapter = MimicDuoEvalAdapter(
        mlib,
        robot,
        num_envs,
        ckpt_path,
        args.method,
        args.policy_mode,
        device,
        residual_action_override=args.residual_action,
        allow_non_deployable=args.allow_non_deployable,
    )

    result, per_clip = run_motrixgrad_evaluation(
        mlib,
        robot,
        adapter,
        clip_indices=clip_indices,
        num_envs=num_envs,
        device=device,
        g1_model=args.g1_model.resolve(),
        dt=args.g1_dt,
        substeps=args.g1_substeps,
        max_iters=args.g1_max_iters,
        refill_every=refill_every,
        enable_self_contact_probe=not args.no_self_contact_probe,
        sc_bin=args.sc_bin.resolve(),
    )

    result["method"] = args.method
    result["dataset"] = args.dataset if args.motion_pt is None else str(source)
    result["subset"] = int(args.subset)
    result["ckpt"] = str(ckpt_path)
    result["total_s"] = round(time.perf_counter() - t_total, 3)

    if args.save_per_clip:
        result["per_clip"] = per_clip

    if args.out is not None:
        _atomic_write_json(args.out.resolve(), result)

    print(
        f"[MotrixGrad EVAL] method={args.method} ({result['policy_type']}, mode={result['resolved_policy_mode']}) "
        f"clips={result['n_clips']} SR={result['success_rate_pct']:.3f}% "
        f"strictSR={result['strict_success_rate_pct']:.3f}% ret={result['norm_return']:.5f} "
        f"MPJPE={result['E_mpjpe_mm']:.2f}mm SC={result['self_contact_rate_pct']:.3f}% "
        f"eval_s={result['eval_s']:.2f}s peak_vram={result['peak_vram_gb']:.2f}GB",
        flush=True,
    )
    if args.out is not None:
        print(f"Saved -> {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
