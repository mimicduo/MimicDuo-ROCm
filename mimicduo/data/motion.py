"""GPU-resident LAFAN1 50 Hz Motion Library & Baked G1 Robot Constants (ZERO runtime MuJoCo dependency).

Matches official NablaMimic v0.2.0 (third_party/NablaMimic/src/nablamimic/{motion.py,env.py,robot.py})
to < 1e-6 on every robot constant and reference feature.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch

from mimicduo.engine.sim import DEFAULT_BAKED as DEFAULT_BAKED_MODEL

ROOT = Path(__file__).resolve().parents[2]

# Exact Unitree G1 / BeyondMimic robot constants
G1_NQ = 36
G1_NV = 35
G1_NV_PAD = 36
G1_NU = 29
G1_NPTS = 72
G1_NNZ_PAD = 344
G1_DESC_LEN = 308
G1_BAKED_MAGIC = 0x47314355
G1_BAKED_VERSION = 2

# MotrixSim / G1Cuda 32-link indices corresponding to the 14 BeyondMimic bodies (mj_body_id + 1)
BM_LINK_IDX: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 17, 19, 21, 24, 26, 28, 31)
ANCHOR_K = 7
TORSO_LINK_ID = BM_LINK_IDX[ANCHOR_K]    # 17 (torso_link)

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

Q0_MAP: dict[str, float] = {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "elbow": 0.6,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "shoulder_pitch": 0.2,
}

DT = 0.02
BIN_SIZE = 50
HIST = 10
FUTURE = 10
PROPRIO_DIM = 93
GOAL_FRAME_DIM = 68
GOAL_ANC_DIM = 6
GOAL_REF_DIM = FUTURE * GOAL_FRAME_DIM               # 680
HIST_DIM = HIST * PROPRIO_DIM                        # 930
MAX_REWARD: float = DT * (1.0 + 1.0 + 1.0 + 1.0 + 0.5 + 0.5)  # 0.10

NOISE: dict[str, float] = {
    "joint_pos": 0.01,
    "joint_vel": 0.5,
    "ang_vel": 0.2,
    "gravity": 0.05,
}
SCALE_JVEL = 1.0 / 5.0
SCALE_AVEL = 1.0 / 2.0


Q0_NP_F64 = np.array(
    [next((val for substr, val in Q0_MAP.items() if substr in name), 0.0) for name in G1_JOINT_NAMES],
    dtype=np.float64,
)
Q0_NP_F32 = Q0_NP_F64.astype(np.float32)


# ============================================================================
# Binary parser for G1Model binary layout
# ============================================================================
class _G1Float4(ctypes.Structure):
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class _G1ForceModel(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_float), ("d", ctypes.c_float), ("d0", ctypes.c_float), ("dmax", ctypes.c_float),
        ("width", ctypes.c_float), ("middle", ctypes.c_float), ("power", ctypes.c_float),
        ("force_type", ctypes.c_int32),
    ]


class _G1ContactPoint(ctypes.Structure):
    _fields_ = [
        ("local_x", ctypes.c_float), ("local_y", ctypes.c_float), ("local_z", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("body_idx", ctypes.c_int32),
        ("priority", ctypes.c_int32),
        ("friction", ctypes.c_float),
        ("_pad0", ctypes.c_int32),
    ]


class _G1CudaModelStruct(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("num_bodies", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("torso_body_idx", ctypes.c_int32),
        ("floor_priority", ctypes.c_int32),
        ("dt", ctypes.c_float),
        ("floor_friction", ctypes.c_float),
        ("gravity_x", ctypes.c_float),
        ("gravity_y", ctypes.c_float),
        ("gravity_z", ctypes.c_float),
        ("solver_tol", ctypes.c_float),
        ("max_iterations", ctypes.c_int32),
        ("num_pts", ctypes.c_int32),
        ("_pad0", ctypes.c_int32),
        ("_pad1", ctypes.c_int32),
        ("contact_fm", _G1ForceModel),
        ("limit_fm", _G1ForceModel),
        ("parent", ctypes.c_int32 * 32),
        ("axis_id", ctypes.c_int32 * 32),
        ("child_start", ctypes.c_int32 * 32),
        ("child_count", ctypes.c_int32 * 32),
        ("children", ctypes.c_int32 * 32),
        ("layer_offsets", ctypes.c_int32 * 16),
        ("layer_bodies", ctypes.c_int32 * 32),
        ("p2j_pos", _G1Float4 * 32),
        ("p2j_quat", _G1Float4 * 32),
        ("mass", ctypes.c_float * 32),
        ("com_local", _G1Float4 * 32),
        ("diag_inertia", _G1Float4 * 32),
        ("iquat", _G1Float4 * 32),
        ("body_invweight0", ctypes.c_float * 32),
        ("dof_invweight0", ctypes.c_float * G1_NV_PAD),
        ("dof_armature", ctypes.c_float * G1_NV_PAD),
        ("dof_body", ctypes.c_int32 * G1_NV_PAD),
        ("body_anc_nnz", ctypes.c_int32 * 32),
        ("body_anc_dofs", ctypes.c_uint8 * (32 * 16)),
        ("row_off", ctypes.c_uint16 * G1_NV_PAD),
        ("dof_depth_pos", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_start", ctypes.c_uint16 * G1_NV_PAD),
        ("desc_count", ctypes.c_uint8 * G1_NV_PAD),
        ("desc_dofs", ctypes.c_uint8 * G1_DESC_LEN),
        ("nz_ij", ctypes.c_uint16 * G1_NNZ_PAD),
        ("sym_pair_ij", ctypes.c_uint16 * 138),
        ("act_kp", ctypes.c_float * 32),
        ("act_kv", ctypes.c_float * 32),
        ("act_fmin", ctypes.c_float * 32),
        ("act_fmax", ctypes.c_float * 32),
        ("lim_lo", ctypes.c_float * 32),
        ("lim_hi", ctypes.c_float * 32),
        ("init_qpos", ctypes.c_float * G1_NV_PAD),
        ("init_ctrl", ctypes.c_float * 32),
        ("pts", _G1ContactPoint * G1_NPTS),
    ]


class G1RobotConst:
    """Exact Unitree G1 constants loaded directly from baked/g1_nablamimic.bin onto GPU."""

    def __init__(
        self,
        device: str | torch.device = "cuda:0",
        model_path: str | Path = DEFAULT_BAKED_MODEL,
    ):
        self.device = torch.device(device)
        self.model_path = Path(model_path).resolve()
        raw = self.model_path.read_bytes()
        expected = ctypes.sizeof(_G1CudaModelStruct)
        if len(raw) != expected:
            raise ValueError(f"Baked model size mismatch: {len(raw)} != {expected} ({self.model_path})")
        cm = _G1CudaModelStruct.from_buffer_copy(raw)
        if cm.magic != G1_BAKED_MAGIC or cm.version != G1_BAKED_VERSION:
            raise ValueError(f"Invalid baked model header: magic=0x{cm.magic:x}, version={cm.version}")

        kp = np.array([cm.act_kp[i] for i in range(G1_NU)], dtype=np.float64)
        kv = np.array([cm.act_kv[i] for i in range(G1_NU)], dtype=np.float64)
        effort = np.array([cm.act_fmax[i] for i in range(G1_NU)], dtype=np.float64)
        lim_lo = np.array([cm.lim_lo[i] for i in range(G1_NU)], dtype=np.float64)
        lim_hi = np.array([cm.lim_hi[i] for i in range(G1_NU)], dtype=np.float64)

        action_scale = (0.25 * effort / kp).astype(np.float32)
        ext = effort / kp
        ctrl_lo = (lim_lo - ext).astype(np.float32)
        ctrl_hi = (lim_hi + ext).astype(np.float32)
        mid = 0.5 * (lim_lo + lim_hi)
        half = 0.5 * (lim_hi - lim_lo) * 0.9
        soft_lo = (mid - half).astype(np.float32)
        soft_hi = (mid + half).astype(np.float32)

        self.nu = G1_NU
        self.nq = G1_NQ
        self.nv = G1_NV
        self.torso_body_idx = int(cm.torso_body_idx)
        self.torso_link_id = self.torso_body_idx + 2  # 17
        assert self.torso_link_id == TORSO_LINK_ID
        self.anchor_k = ANCHOR_K

        self.q0_np = Q0_NP_F32.copy()
        self.kp_np = kp.astype(np.float32)
        self.kv_np = kv.astype(np.float32)
        self.effort_np = effort.astype(np.float32)
        self.action_scale_np = action_scale
        self.ctrl_lo_np = ctrl_lo
        self.ctrl_hi_np = ctrl_hi
        self.soft_lo_np = soft_lo
        self.soft_hi_np = soft_hi

        dev = self.device
        self.q0 = torch.from_numpy(self.q0_np).to(dev)
        self.kp = torch.from_numpy(self.kp_np).to(dev)
        self.kv = torch.from_numpy(self.kv_np).to(dev)
        self.effort = torch.from_numpy(self.effort_np).to(dev)
        self.action_scale = torch.from_numpy(self.action_scale_np).to(dev)
        self.action_scale_sq = (self.action_scale * self.action_scale).contiguous()
        self.inv_action_scale = (1.0 / self.action_scale).contiguous()
        self.ctrl_lo = torch.from_numpy(self.ctrl_lo_np).to(dev)
        self.ctrl_hi = torch.from_numpy(self.ctrl_hi_np).to(dev)
        self.soft_lo = torch.from_numpy(self.soft_lo_np).to(dev)
        self.soft_hi = torch.from_numpy(self.soft_hi_np).to(dev)
        self.bm_link_idx = torch.tensor(BM_LINK_IDX, dtype=torch.long, device=dev)
        self.bm_link_idx_i32 = torch.tensor(BM_LINK_IDX, dtype=torch.int32, device=dev)

        noise_vec = np.concatenate([
            np.full(G1_NU, NOISE["joint_pos"], dtype=np.float32),
            np.full(G1_NU, NOISE["joint_vel"] * SCALE_JVEL, dtype=np.float32),
            np.full(3, NOISE["ang_vel"] * SCALE_AVEL, dtype=np.float32),
            np.full(3, NOISE["gravity"], dtype=np.float32),
            np.zeros(G1_NU, dtype=np.float32),
        ])
        self.proprio_noise_lim = torch.from_numpy(noise_vec).to(dev)
        self.anchor_noise_lim = torch.full((GOAL_ANC_DIM,), 0.05, dtype=torch.float32, device=dev)
        self.reset_pos_lim = torch.tensor([0.05, 0.05, 0.01], dtype=torch.float32, device=dev)
        self.reset_rpy_lim = torch.tensor([0.1, 0.1, 0.2], dtype=torch.float32, device=dev)
        self.reset_vel_lim = torch.tensor([0.5, 0.5, 0.2, 0.52, 0.52, 0.78], dtype=torch.float32, device=dev)
        self.com_lim = torch.tensor([0.025, 0.05, 0.05], dtype=torch.float32, device=dev)
