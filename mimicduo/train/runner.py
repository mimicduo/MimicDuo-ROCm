"""Production CUDA-Graph `graph_overlap` Trainer (`MimicDuoTrainer`) on G1CUDA.

Implements the streamlined MimicDuo v3.1.1 architecture:
  - Pelvis-anchored 100% deployable `pi_body` (`pi_skip=3`) symmetric pyramid actor (`NorMuon` + input whitening),
  - Privileged symmetric 32-atom HL-Gauss distributional double state-value critic (`NorMuon`),
  - Long-horizon differentiable physics BPTT (`H=12 -> 24`, `vU=2 -> 3`) through native CUDA V5 fused step kernels,
  - Dual-stream async Critic & EMAStream hiding (`graph_overlap`), native CUDA Capsule Self-Collision,
    Failure Curriculum + Tier-1 tables + `BonesFastExam`, and OracleBranch off-state replay.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import triton
import triton.language as tl

from mimicduo.curriculum.ema_stream import RealPhysicsEMAStream
from mimicduo.curriculum.exam import BonesFastExam
from mimicduo.curriculum.failure_curriculum import BonesFailureCurriculum
from mimicduo.curriculum.oracle_branch import OracleBranchManager
from mimicduo.curriculum.startup_align import (
    StartupAlignConfig,
    apply_startup_reset_alignment,
    inject_frame0_resets_inplace,
)
from mimicduo.data.sampler import ScalableBonesSampler
from mimicduo.engine.capsule_sc import NativeCapsuleSelfCollisionCost as G1SelfCollisionCost
from mimicduo.engine.sim import G1_NQ, G1_NU, G1_NV, _ptr
from mimicduo.engine.task_ops import (
    BM_ANCHOR_DIM,
    BM_MBERR_DIM,
    BM_NUM_BODIES,
    BM_PROPRIO_DIM,
    BM_ROOT_ERR_DIM,
    G1TaskEngine,
    _BwdCtrlRmsArgs,
    _StepPackMuxArgs,
)
from mimicduo.nn.fast_kernels import (
    FastRewardNormalizer,
    FastRunningNorm,
    _temp_adam_step_kernel,
    compute_actor_fail_penalty_grad,
    fill_sparse_goal_inplace,
    fused_td_lambda_scan,
    pack_gsac_obs_bf16,
    parse_goal_offsets,
    resolve_target_entropy,
)
from mimicduo.nn.fast_nets import FastActor, FastDoubleCritic
from mimicduo.nn.networks import FlashSACActor, FlashSACDoubleCritic, G1TrackingTask
from mimicduo.nn.pi_body import PI_BODY_DIM, launch_pi_body_bwd, launch_pi_body_fwd
from mimicduo.nn.sym import build_aobs_map, build_cobs_map
from mimicduo.train.config import (
    DEFAULT_SC_BIN,
    apply_bare_sim_overrides,
    parse_int_tuple,
    resolve_tier1_tables_path,
)


# ============================================================================
# Fused Triton Graph-Node-Collapse Kernels
# ============================================================================


@triton.jit
def _sapo_hash_u32(a, b, c):
    x = (a.to(tl.uint32) * tl.full((), 0x9E3779B1, tl.uint32)) ^ (
        b.to(tl.uint32) * tl.full((), 0x85EBCA77, tl.uint32)
    ) ^ (c.to(tl.uint32) * tl.full((), 0xC2B2AE3D, tl.uint32))
    x = x ^ (x >> 16)
    x = x * tl.full((), 0x7FEB352D, tl.uint32)
    x = x ^ (x >> 15)
    x = x * tl.full((), 0x846CA68B, tl.uint32)
    x = x ^ (x >> 16)
    return x


@triton.jit
def _advance_h_to_0_kernel(
    Q_SRC, Q_DST,
    V_SRC, V_DST,
    WS_SRC, WS_DST,
    PA_SRC, PA_DST,
    FR_SRC, FR_DST,
    EP_SRC, EP_DST,
    FRESH_SRC, FRESH_DST,
    FRIC_SRC, FRIC_DST,
    ENC_SRC, ENC_DST,
    COM_SRC, COM_DST,
    HIST_SRC, HIST_DST,
    AOBS_SRC, AOBS_DST,
    COBS_SRC, COBS_DST,
    HIST_ELEMS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    COBS_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    o64 = tl.arange(0, 64)
    m36 = o64 < 36
    m35 = o64 < 35
    o32 = tl.arange(0, 32)
    m29 = o32 < 29
    m3 = o32 < 3

    tl.store(Q_DST + w * 36 + o64, tl.load(Q_SRC + w * 36 + o64, mask=m36, other=0.0), mask=m36)
    tl.store(V_DST + w * 35 + o64, tl.load(V_SRC + w * 35 + o64, mask=m35, other=0.0), mask=m35)
    tl.store(WS_DST + w * 35 + o64, tl.load(WS_SRC + w * 35 + o64, mask=m35, other=0.0), mask=m35)
    tl.store(PA_DST + w * 29 + o32, tl.load(PA_SRC + w * 29 + o32, mask=m29, other=0.0), mask=m29)
    tl.store(FR_DST + w, tl.load(FR_SRC + w))
    tl.store(EP_DST + w, tl.load(EP_SRC + w))
    tl.store(FRESH_DST + w, tl.load(FRESH_SRC + w))
    tl.store(FRIC_DST + w, tl.load(FRIC_SRC + w))
    tl.store(ENC_DST + w * 29 + o32, tl.load(ENC_SRC + w * 29 + o32, mask=m29, other=0.0), mask=m29)
    tl.store(COM_DST + w * 3 + o32, tl.load(COM_SRC + w * 3 + o32, mask=m3, other=0.0), mask=m3)

    hb = w * HIST_ELEMS
    for off in tl.static_range(0, HIST_ELEMS, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < HIST_ELEMS
        tl.store(HIST_DST + hb + idx, tl.load(HIST_SRC + hb + idx, mask=m, other=0.0), mask=m)

    ab = w * AOBS_DIM
    for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < AOBS_DIM
        tl.store(AOBS_DST + ab + idx, tl.load(AOBS_SRC + ab + idx, mask=m, other=0.0), mask=m)

    cb = w * COBS_DIM
    for off in tl.static_range(0, COBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < COBS_DIM
        tl.store(COBS_DST + cb + idx, tl.load(COBS_SRC + cb + idx, mask=m, other=0.0), mask=m)


@triton.jit
def _fill_mid_hist_bones_kernel(
    FR_ptr,
    EB_ptr,
    MID_MASK_ptr,
    CLIP_ID_ptr,
    STARTS_ptr,
    REF_ptr,
    Q0_ptr,
    PROP_NLIM_ptr,
    RNG_ptr,
    OUT_H_ptr,
    OUT_AOBS_ptr,
    H_HIST: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    OBS_NOISE: tl.constexpr,
    WRITE_AOBS: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    if tl.load(MID_MASK_ptr + w) == 0:
        return

    fr = tl.load(FR_ptr + w)
    cid = tl.load(CLIP_ID_ptr + fr.to(tl.int64)).to(tl.int64)
    c_start = tl.load(STARTS_ptr + cid)
    lag = (H_HIST - 1) - h_idx.to(tl.int32)
    f_h = tl.maximum(c_start, fr - lag).to(tl.int64)

    seed = tl.load(RNG_ptr).to(tl.int64) if OBS_NOISE else tl.full((), 0, tl.int64)

    o32 = tl.arange(0, 32)
    m29 = o32 < 29
    q_j = tl.load(REF_ptr + f_h * 71 + 7 + o32, mask=m29, other=0.0).to(tl.float32)
    q0_j = tl.load(Q0_ptr + o32, mask=m29, other=0.0)
    eb_j = tl.load(EB_ptr + w * 29 + o32, mask=m29, other=0.0)
    p_pos = q_j - q0_j + eb_j
    qd_j = tl.load(REF_ptr + f_h * 71 + 42 + o32, mask=m29, other=0.0).to(tl.float32) * 0.2

    qw = tl.load(REF_ptr + f_h * 71 + 3).to(tl.float32)
    qx = tl.load(REF_ptr + f_h * 71 + 4).to(tl.float32)
    qy = tl.load(REF_ptr + f_h * 71 + 5).to(tl.float32)
    qz = tl.load(REF_ptr + f_h * 71 + 6).to(tl.float32)
    inv_n = 1.0 / tl.maximum(tl.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-8)
    qw = qw * inv_n
    qx = qx * inv_n
    qy = qy * inv_n
    qz = qz * inv_n

    wx = tl.load(REF_ptr + f_h * 71 + 39).to(tl.float32)
    wy = tl.load(REF_ptr + f_h * 71 + 40).to(tl.float32)
    wz = tl.load(REF_ptr + f_h * 71 + 41).to(tl.float32)
    tcx = 2.0 * ((-qy) * wz - (-qz) * wy)
    tcy = 2.0 * ((-qz) * wx - (-qx) * wz)
    tcz = 2.0 * ((-qx) * wy - (-qy) * wx)
    wlx = (wx + qw * tcx + ((-qy) * tcz - (-qz) * tcy)) * 0.5
    wly = (wy + qw * tcy + ((-qz) * tcx - (-qx) * tcz)) * 0.5
    wlz = (wz + qw * tcz + ((-qx) * tcy - (-qy) * tcx)) * 0.5
    gx = -2.0 * (qx * qz - qw * qy)
    gy = -2.0 * (qy * qz + qw * qx)
    gz = 2.0 * (qx * qx + qy * qy) - 1.0

    p_act = tl.zeros((32,), dtype=tl.float32)
    if OBS_NOISE:
        scale_u = 2.0 / 16777216.0
        u0 = (_sapo_hash_u32(w, h_idx * 128 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p_pos = p_pos + u0 * tl.load(PROP_NLIM_ptr + o32, mask=m29, other=0.0)
        u1 = (_sapo_hash_u32(w, h_idx * 128 + 29 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        qd_j = qd_j + u1 * tl.load(PROP_NLIM_ptr + 29 + o32, mask=m29, other=0.0)
        u2 = (_sapo_hash_u32(w, h_idx * 128 + 64 + o32, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p_act = u2 * tl.load(PROP_NLIM_ptr + 64 + o32, mask=m29, other=0.0)

        u58 = (_sapo_hash_u32(w, h_idx * 128 + 58, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u59 = (_sapo_hash_u32(w, h_idx * 128 + 59, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u60 = (_sapo_hash_u32(w, h_idx * 128 + 60, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u61 = (_sapo_hash_u32(w, h_idx * 128 + 61, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u62 = (_sapo_hash_u32(w, h_idx * 128 + 62, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        u63 = (_sapo_hash_u32(w, h_idx * 128 + 63, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        wlx = wlx + u58 * tl.load(PROP_NLIM_ptr + 58)
        wly = wly + u59 * tl.load(PROP_NLIM_ptr + 59)
        wlz = wlz + u60 * tl.load(PROP_NLIM_ptr + 60)
        gx = gx + u61 * tl.load(PROP_NLIM_ptr + 61)
        gy = gy + u62 * tl.load(PROP_NLIM_ptr + 62)
        gz = gz + u63 * tl.load(PROP_NLIM_ptr + 63)

    h_dst = (w * H_HIST + h_idx) * 93
    tl.store(OUT_H_ptr + h_dst + o32, p_pos.to(tl.bfloat16), mask=m29)
    tl.store(OUT_H_ptr + h_dst + 29 + o32, qd_j.to(tl.bfloat16), mask=m29)
    tl.store(OUT_H_ptr + h_dst + 58, wlx.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 59, wly.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 60, wlz.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 61, gx.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 62, gy.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 63, gz.to(tl.bfloat16))
    tl.store(OUT_H_ptr + h_dst + 64 + o32, p_act.to(tl.bfloat16), mask=m29)

    if WRITE_AOBS:
        a_dst = w * AOBS_DIM + h_idx * 93
        tl.store(OUT_AOBS_ptr + a_dst + o32, p_pos.to(tl.bfloat16), mask=m29)
        tl.store(OUT_AOBS_ptr + a_dst + 29 + o32, qd_j.to(tl.bfloat16), mask=m29)
        tl.store(OUT_AOBS_ptr + a_dst + 58, wlx.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 59, wly.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 60, wlz.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 61, gx.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 62, gy.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 63, gz.to(tl.bfloat16))
        tl.store(OUT_AOBS_ptr + a_dst + 64 + o32, p_act.to(tl.bfloat16), mask=m29)


@triton.jit
def _fused_reset_aobs_pack_kernel(
    PROP_ptr,
    ANC_ptr,
    PROP_NLIM_ptr,
    ANC_NLIM_ptr,
    RNG_ptr,
    OUT_P_ptr,
    OUT_A_ptr,
    OUT_H_ptr,
    OUT_AOBS_ptr,
    W_OFF,
    H_HIST: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    OBS_NOISE: tl.constexpr,
):
    lw = tl.program_id(0).to(tl.int64)
    abs_w = lw + W_OFF
    seed = (tl.load(RNG_ptr).to(tl.int64) + 17) if OBS_NOISE else tl.full((), 0, tl.int64)
    scale_u = 2.0 / 16777216.0

    o128 = tl.arange(0, 128)
    m93 = o128 < 93
    p = tl.load(PROP_ptr + lw * 93 + o128, mask=m93, other=0.0).to(tl.float32)
    if OBS_NOISE:
        up = (_sapo_hash_u32(abs_w, o128, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        p = p + up * tl.load(PROP_NLIM_ptr + o128, mask=m93, other=0.0)
    p16 = p.to(tl.bfloat16)
    tl.store(OUT_P_ptr + lw * 93 + o128, p16, mask=m93)

    h_base = lw * (H_HIST * 93)
    a_base = lw * AOBS_DIM
    for j in tl.static_range(0, H_HIST):
        tl.store(OUT_H_ptr + h_base + j * 93 + o128, p16, mask=m93)
        tl.store(OUT_AOBS_ptr + a_base + j * 93 + o128, p16, mask=m93)

    o16 = tl.arange(0, 16)
    m6 = o16 < 6
    anc = tl.load(ANC_ptr + lw * ANC_STRIDE + 3 + o16, mask=m6, other=0.0).to(tl.float32)
    if OBS_NOISE:
        ua = (_sapo_hash_u32(abs_w, 256 + o16, seed) & 0x00FFFFFF).to(tl.float32) * scale_u - 1.0
        anc = anc + ua * tl.load(ANC_NLIM_ptr + o16, mask=m6, other=0.0)
    anc16 = anc.to(tl.bfloat16)
    tl.store(OUT_A_ptr + lw * 6 + o16, anc16, mask=m6)
    tl.store(OUT_AOBS_ptr + a_base + H_HIST * 93 + o16, anc16, mask=m6)


@triton.jit
def _merge_oracle_ema_flags_kernel(
    BR_VALID_ptr,
    EMA_OVER_ptr,
    ENV_FS_ptr,
    ENV_RV_ptr,
    ENV_REV_ptr,
    RST_HIST_ptr,
    RST_AOBS_ptr,
    RST_COBS_ptr,
    HIST0_ptr,
    AOBS0_ptr,
    COBS0_ptr,
    BR_ONLY_OUT_ptr,
    S_DIRTY,
    BR_START,
    W_BR,
    HAS_ORACLE: tl.constexpr,
    HAS_EMA: tl.constexpr,
    HAS_FC: tl.constexpr,
    HIST_ELEMS: tl.constexpr,
    AOBS_DIM: tl.constexpr,
    COBS_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    w = S_DIRTY + i
    is_ema = (tl.load(EMA_OVER_ptr + w) != 0) if HAS_EMA else tl.full((), 0, tl.int1)
    br_idx = w - BR_START
    in_br = HAS_ORACLE and (br_idx >= 0) and (br_idx < W_BR)
    is_br_raw = (tl.load(BR_VALID_ptr + br_idx) != 0) if in_br else tl.full((), 0, tl.int1)
    is_br_only = is_br_raw & (~is_ema)
    if in_br:
        tl.store(BR_ONLY_OUT_ptr + br_idx, tl.where(is_br_only, 1, 0).to(tl.uint8))

    if not (is_ema | is_br_only):
        return

    if HAS_FC:
        tl.store(ENV_FS_ptr + w, tl.where(is_ema, 1, 0).to(tl.uint8))
        tl.store(ENV_RV_ptr + w, tl.full((), -1, tl.int32))
        tl.store(ENV_REV_ptr + w, tl.full((), -1, tl.int32))

    cb_src = i * COBS_DIM
    cb_dst = w * COBS_DIM
    for off in tl.static_range(0, COBS_DIM, BLOCK_G):
        idx = off + tl.arange(0, BLOCK_G)
        m = idx < COBS_DIM
        tl.store(COBS0_ptr + cb_dst + idx, tl.load(RST_COBS_ptr + cb_src + idx, mask=m, other=0.0), mask=m)

    if is_br_only:
        hb_src = i * HIST_ELEMS
        hb_dst = w * HIST_ELEMS
        for off in tl.static_range(0, HIST_ELEMS, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            m = idx < HIST_ELEMS
            tl.store(HIST0_ptr + hb_dst + idx, tl.load(RST_HIST_ptr + hb_src + idx, mask=m, other=0.0), mask=m)
        ab_src = i * AOBS_DIM
        ab_dst = w * AOBS_DIM
        for off in tl.static_range(0, AOBS_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            m = idx < AOBS_DIM
            tl.store(AOBS0_ptr + ab_dst + idx, tl.load(RST_AOBS_ptr + ab_src + idx, mask=m, other=0.0), mask=m)


@triton.jit
def _bwd_inject_gr_sc_kernel(
    BAD_ptr,
    RSCALE_ptr,
    SC_DQ_ptr,
    GR_ptr,
    GQ_ptr,
    HAS_SC: tl.constexpr,
):
    w = tl.program_id(0).to(tl.int64)
    bad = tl.load(BAD_ptr + w) != 0
    rscale = tl.load(RSCALE_ptr)
    gr = tl.where(bad, 0.0, rscale)
    tl.store(GR_ptr + w, gr)
    if HAS_SC:
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        gq = tl.load(GQ_ptr + w * 36 + 7 + o32, mask=m29, other=0.0)
        sc = tl.load(SC_DQ_ptr + w * 29 + o32, mask=m29, other=0.0)
        tl.store(GQ_ptr + w * 36 + 7 + o32, gq - sc * gr, mask=m29)


@triton.jit
def _bwd_inject_gr_sc_fail_kernel(
    BAD_ptr,
    RSCALE_ptr,
    SC_DQ_ptr,
    Q_ptr,
    REF_Q_ptr,
    P_ptr,
    GR_ptr,
    GQ_ptr,
    Z0,
    G0,
    INV_TAU_Z,
    INV_TAU_G,
    INV_SIG_Z0,
    INV_SIG_G0,
    Q_SCALE,
    Q_DEADZONE,
    HAS_SC: tl.constexpr,
    HAS_FAIL: tl.constexpr,
    HAS_QTRACK: tl.constexpr,
):
    """Fused gr_k + capsule self-collision grad + deadzone joint-angle tracking grad + smooth actor-fail-penalty grad into gq[w, 36]."""
    w = tl.program_id(0).to(tl.int64)
    row = w * 36
    bad = tl.load(BAD_ptr + w) != 0
    rscale = tl.load(RSCALE_ptr).to(tl.float32)
    gr = tl.where(bad, 0.0, rscale)
    tl.store(GR_ptr + w, gr)

    if HAS_SC or HAS_QTRACK:
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        gq = tl.load(GQ_ptr + row + 7 + o32, mask=m29, other=0.0).to(tl.float32)
        sc_dq = tl.zeros((32,), dtype=tl.float32)
        if HAS_SC:
            sc_dq = tl.load(SC_DQ_ptr + w * 29 + o32, mask=m29, other=0.0).to(tl.float32)
        dq = sc_dq
        if HAS_QTRACK:
            q_cur = tl.load(Q_ptr + row + 7 + o32, mask=m29, other=0.0).to(tl.float32)
            q_ref = tl.load(REF_Q_ptr + row + 7 + o32, mask=m29, other=0.0).to(tl.float32)
            err = q_cur - q_ref
            # Deadzone Huber barrier (deadzone=Q_DEADZONE, Huber slope cap=0.35 rad)
            # with strict SC priority (zeroed when opposing active capsule self-collision grad)
            excess = tl.minimum(tl.maximum(tl.abs(err) - Q_DEADZONE, 0.0), 0.35)
            q_dq = Q_SCALE * tl.where(err >= 0.0, excess, -excess)
            if HAS_SC:
                q_dq = tl.where(sc_dq * q_dq < 0.0, 0.0, q_dq)
            dq = dq + q_dq
        tl.store(GQ_ptr + row + 7 + o32, gq - dq * gr, mask=m29)

    if HAS_FAIL:
        p_eff = tl.load(P_ptr).to(tl.float32)
        qz = tl.load(Q_ptr + row + 2).to(tl.float32)
        qx = tl.load(Q_ptr + row + 3).to(tl.float32)
        qy = tl.load(Q_ptr + row + 4).to(tl.float32)
        rqz = tl.load(REF_Q_ptr + row + 2).to(tl.float32)
        rqx = tl.load(REF_Q_ptr + row + 3).to(tl.float32)
        rqy = tl.load(REF_Q_ptr + row + 4).to(tl.float32)

        z_err = qz - rqz
        gz = 2.0 * (qx * qx + qy * qy) - 1.0
        rgz = 2.0 * (rqx * rqx + rqy * rqy) - 1.0
        g_err = gz - rgz

        fin = (
            ((z_err - z_err) == 0.0)
            & ((g_err - g_err) == 0.0)
            & ((qx - qx) == 0.0)
            & ((qy - qy) == 0.0)
            & ((p_eff - p_eff) == 0.0)
            & ((gr - gr) == 0.0)
        )
        z_s = tl.where(fin, z_err, 0.0)
        g_s = tl.where(fin, g_err, 0.0)
        qx_s = tl.where(fin, qx, 0.0)
        qy_s = tl.where(fin, qy, 0.0)

        dz = tl.abs(z_s)
        ddz = tl.where(z_s > 0.0, 1.0, tl.where(z_s < 0.0, -1.0, 0.0))
        dg = tl.abs(g_s)
        ddg = tl.where(g_s > 0.0, 1.0, tl.where(g_s < 0.0, -1.0, 0.0))

        uz = (Z0 - dz) * INV_TAU_Z
        ug = (G0 - dg) * INV_TAU_G
        ez = tl.exp(-tl.abs(uz))
        eg = tl.exp(-tl.abs(ug))
        iz = 1.0 / (1.0 + ez)
        ig = 1.0 / (1.0 + eg)
        pz = tl.where(uz >= 0.0, iz, ez * iz)
        om_pz = tl.where(uz >= 0.0, ez * iz, iz)
        pg = tl.where(ug >= 0.0, ig, eg * ig)
        om_pg = tl.where(ug >= 0.0, eg * ig, ig)

        sz_raw = pz * INV_SIG_Z0
        st_raw = pg * INV_SIG_G0
        sz = tl.minimum(1.0, sz_raw)
        st = tl.minimum(1.0, st_raw)

        scale = tl.where(fin, gr * p_eff, 0.0)
        act_z = (dz > 0.0).to(tl.float32)
        act_g = (dg > 0.0).to(tl.float32)
        dr_dz = -scale * st * act_z * (sz_raw * om_pz * INV_TAU_Z) * ddz
        dr_dg = -scale * sz * act_g * (st_raw * om_pg * INV_TAU_G) * ddg

        old_z = tl.load(GQ_ptr + row + 2).to(tl.float32)
        old_x = tl.load(GQ_ptr + row + 3).to(tl.float32)
        old_y = tl.load(GQ_ptr + row + 4).to(tl.float32)
        tl.store(GQ_ptr + row + 2, old_z + dr_dz)
        tl.store(GQ_ptr + row + 3, old_x + dr_dg * (4.0 * qx_s))
        tl.store(GQ_ptr + row + 4, old_y + dr_dg * (4.0 * qy_s))


@triton.jit
def _push_v_ring_cobs_kernel(
    SRC_COBS_ptr,
    DST_RING_COBS_ptr,
    PTR_ptr,
    N_ELEMS,
    SLOT_STRIDE,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.load(PTR_ptr).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N_ELEMS
    vals = tl.load(SRC_COBS_ptr + off, mask=m, other=0)
    tl.store(DST_RING_COBS_ptr + slot * SLOT_STRIDE + off, vals, mask=m)


@triton.jit
def _push_v_ring_meta_kernel(
    SRC_TARG_ptr,
    SRC_VAL_ptr,
    DST_RING_TARG_ptr,
    DST_RING_VAL_ptr,
    PTR_ptr,
    FILL_ptr,
    HW,
    V_BUF_ITERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    slot = tl.load(PTR_ptr).to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < HW
    t = tl.load(SRC_TARG_ptr + off, mask=m, other=0.0)
    v = tl.load(SRC_VAL_ptr + off, mask=m, other=0.0)
    base = slot * HW
    tl.store(DST_RING_TARG_ptr + base + off, t, mask=m)
    tl.store(DST_RING_VAL_ptr + base + off, v, mask=m)


@triton.jit
def _advance_v_ring_ptr_kernel(PTR_ptr, FILL_ptr, V_BUF_ITERS: tl.constexpr):
    p = tl.load(PTR_ptr).to(tl.int64) + 1
    p = tl.where(p >= V_BUF_ITERS, 0, p).to(PTR_ptr.dtype.element_ty)
    tl.store(PTR_ptr, p)
    f = tl.load(FILL_ptr).to(tl.int64) + 1
    f = tl.minimum(f, V_BUF_ITERS).to(FILL_ptr.dtype.element_ty)
    tl.store(FILL_ptr, f)


class MimicDuoTrainer:
    """Production 100% CUDA-Graph `graph_overlap` MimicDuo trainer on G1CUDA."""

    def __init__(self, args: argparse.Namespace):
        apply_bare_sim_overrides(args)
        self.args = args
        self.device = torch.device(args.device)
        dev = self.device
        if dev.type != "cuda":
            raise RuntimeError(f"MimicDuoTrainer requires a CUDA device, got {dev}")

        self.term_pen = tuple(getattr(args, "term_penalty", (2.0, 0.08, 0.10)))
        self.goal_offsets = parse_goal_offsets(getattr(args, "goal_offsets", "0,1,2,3,8,16,28,44"))
        if self.goal_offsets is not None:
            args.goal_steps = len(self.goal_offsets)

        self.root_anchor_mode = "pelvis"
        self.anchor_pelvis = True
        self.bare_sim = bool(getattr(args, "bare_sim", False))
        self.use_pi_body = bool(getattr(args, "actor_pi_body", True))
        self.pi_body_dim = PI_BODY_DIM if self.use_pi_body else 0

        bones_src = getattr(args, "bones_mmap_dir", None) or getattr(args, "bones_pt", None)
        if not bones_src:
            raise ValueError("Specify either --bones-mmap-dir or --bones-pt for BONES-SEED motion library.")

        self.task = G1TrackingTask(
            device=dev,
            clips=args.clips,
            goal_steps=args.goal_steps,
            goal_offsets=self.goal_offsets,
            action_range=float(args.action_range),
            residual_action=True,
            term_penalty=self.term_pen,
            bones_pt=bones_src,
            max_episode_steps=args.max_episode_steps,
            actor_obs_mode="deployable",
            obs_hist=args.obs_hist,
            use_mberr=True,
            ori_mode="full6d",
            baked_path=args.g1_model,
            anchor_pelvis=True,
            use_pi_body=self.use_pi_body,
            async_ref_h2d=True,
        )
        self.is_bones = True
        assert self.task.bones_lib is not None
        self.bones_lib = self.task.bones_lib

        tp_w, tp_dz0, tp_dg0 = self.term_pen
        self.w_action_rate = float(getattr(args, "w_action_rate", -0.10))
        task_kw: dict[str, Any] = dict(
            substeps=args.g1_substeps,
            dt=args.g1_dt,
            max_iterations=args.g1_max_iters,
            solver_tol=1e-4,
            floor_friction=float(getattr(args, "train_floor_friction", 0.3)),
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=dev,
            model_path=args.g1_model,
            residual_action=True,
            action_rate_setpoint=True,
            w_action_rate=self.w_action_rate,
            w_action_acc=0.0,
            tp_w=tp_w,
            tp_dz0=tp_dz0,
            tp_dtilt0=tp_dg0,
            anchor_pelvis=True,
        )
        self._task_kw_base = dict(task_kw)

        self.w = int(args.num_envs)
        self.h = int(args.horizon)
        self.h_max = max(
            self.h,
            int(getattr(args, "mid_horizon", 0) or self.h),
            int(getattr(args, "stage2_horizon", 0) or self.h),
        )
        self.sim = G1TaskEngine(self.w, max_horizon=self.h_max, **task_kw)
        self.sim.warmup()
        self.bones_lib.bind_engine(self.sim)

        # Symmetric observation maps & running normalizers
        aobs_sym = build_aobs_map("deployable", args.obs_hist, self.task.goal_steps, use_pi_body=self.use_pi_body)
        cobs_sym = build_cobs_map(self.task.goal_steps, True)
        self.actor_obs_norm = FastRunningNorm(self.task.actor_obs_dim, device=dev, eps=args.obs_norm_eps, sym_map=aobs_sym)
        self.critic_obs_norm = FastRunningNorm(self.task.critic_obs_dim, device=dev, eps=args.obs_norm_eps, sym_map=cobs_sym)

        goal_enc_dim = int(getattr(args, "goal_enc_dim", 64))
        goal_dim = int(self.task.actor_goal_ref_dim) if goal_enc_dim > 0 else 0
        goal_enc_hidden = parse_int_tuple(getattr(args, "goal_enc_hidden", "512,256")) if goal_enc_dim > 0 else ()
        self.pi_skip = max(int(getattr(args, "pi_skip", 3)), 0)
        goal_frame_dim = int(self.task.actor_goal_ref_dim) // max(int(self.task.goal_steps), 1)
        goal_skip_dim = (min(self.pi_skip, int(self.task.goal_steps)) * goal_frame_dim) if (goal_enc_dim > 0 and self.pi_skip > 0) else 0
        actor_hidden_dims = parse_int_tuple(getattr(args, "actor_hidden_dims", "2048,1024,512,256")) or None
        self.action_head_beta = float(getattr(args, "action_head_beta", 1.0))
        self.startup_cfg = StartupAlignConfig(
            fresh_mode=str(getattr(args, "fresh_mode", "at_start_unaliased")),  # type: ignore[arg-type]
            frame0_align_frac=float(getattr(args, "frame0_align_frac", 0.35)),
            mid_pa_jitter=float(getattr(args, "mid_pa_jitter", 0.35)),
        )

        # Symmetric deployable pyramid Actor + Polyak EMA shadow
        self.actor_mod = FlashSACActor(
            num_blocks=args.actor_blocks,
            input_dim=self.task.actor_obs_dim,
            hidden_dim=args.actor_hidden,
            action_dim=self.task.action_dim,
            norm_type="ln",
            emb_norm_type="rms",
            act="silu",
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
            mean_scale=args.actor_mean_scale,
            std_bias_init=args.std_bias_init,
            goal_dim=goal_dim,
            goal_enc_dim=goal_enc_dim,
            goal_enc_hidden=goal_enc_hidden,
            goal_skip_dim=goal_skip_dim,
            hidden_dims=actor_hidden_dims,
            action_head_beta=self.action_head_beta,
            device=dev,
        ).to(dev)
        has_ema = (float(args.actor_ema_tau) > 0.0) or (args.ema_tau_start is not None)
        self.eval_actor_mod = copy.deepcopy(self.actor_mod).to(dev) if has_ema else None
        if self.eval_actor_mod is not None:
            self.eval_actor_mod.eval()
            for p in self.eval_actor_mod.parameters():
                p.requires_grad_(False)

        self.action_range = float(self.task.action_range)
        self.critic_dist = "hlg"
        self.v_updates_target = max(int(args.v_updates), 1)
        _early_vu = int(getattr(args, "early_v_updates", 0) or 0)
        _mid_vu = int(getattr(args, "mid_v_updates", 0) or 0)
        self.v_updates = max(_early_vu, 1) if _early_vu > 0 else self.v_updates_target
        self.v_updates_max = max(self.v_updates_target, self.v_updates, _mid_vu, 1)
        self.save_critic_in_wall_ckpt = getattr(args, "save_critic_in_wall_ckpt", True)
        self.lr_decay_start = int(getattr(args, "lr_decay_start", 0))
        self._q0_f32 = self.task.q0.to(dev).float().contiguous()

        self.fast_actor = FastActor(
            self.actor_mod,
            eval_actor=self.eval_actor_mod,
            lr_init=args.lr_actor,
            lr_peak=args.lr_actor,
            lr_end=args.lr_actor_end,
            warmup_steps=args.lr_warmup_iters,
            decay_steps=max(args.lr_decay_iters, 1),
            max_norm=0.0,
            ema_tau=args.actor_ema_tau,
            ema_tau_start=args.ema_tau_start,
            ema_ramp_steps=args.ema_ramp_steps,
            ema_tau_mid=float(getattr(args, "ema_tau_mid", 0.0)),
            ema_mid_steps=int(getattr(args, "ema_mid_steps", 0)),
            ema_end_steps=int(getattr(args, "ema_end_steps", 0)),
            opt_type="normuon",
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.actor_obs_norm,
            sym_in_map=aobs_sym,
            use_sym_fast_gemm=True,
            hoist_goal_bwd=True,
            pi_muon_in=bool(getattr(args, "pi_muon_in", True)),
            pi_white=float(getattr(args, "pi_white", 0.2)),
            pi_white_every=int(getattr(args, "pi_white_every", 10)),
            pi_white_in_only=bool(getattr(args, "pi_white_in_only", True)),
            actor_wd=float(getattr(args, "actor_wd", 0.0)),
            actor_wd_head=bool(getattr(args, "actor_wd_head", True)),
        )
        self.fast_actor.pack.decay_start = self.lr_decay_start
        self.fast_actor.pack.lr_mid = float(getattr(args, "lr_actor_mid", 0.0))
        self.fast_actor.pack.lr_mid_step = int(getattr(args, "lr_mid_iters", 0))

        # Privileged symmetric 32-atom HL-Gauss double critic + target
        self.v_mod = FlashSACDoubleCritic(
            num_blocks=args.critic_blocks,
            input_dim=self.task.critic_obs_dim,
            hidden_dim=args.critic_hidden,
            num_bins=args.num_atoms,
            min_v=args.critic_min_v,
            max_v=args.critic_max_v,
            num_qs=2,
            norm_type="ln",
            emb_norm_type="rms",
            act="silu",
            critic_type="c51",
            critic_dist="hlg",
            zero_init_head=args.zero_init_critic_head,
            device=dev,
        ).to(dev)
        self.target_v_mod = copy.deepcopy(self.v_mod).to(dev)
        self.target_v_mod.eval()
        for p in self.target_v_mod.parameters():
            p.requires_grad_(False)

        crit_step_mult = self.v_updates_target
        self.fast_v = FastDoubleCritic(
            self.v_mod,
            self.target_v_mod,
            lr_init=args.lr_critic,
            lr_peak=args.lr_critic,
            lr_end=args.lr_critic_end,
            warmup_steps=args.lr_warmup_iters * crit_step_mult,
            decay_steps=max(args.lr_decay_iters * crit_step_mult, 1),
            max_norm=args.critic_grad_clip,
            tau=args.tau,
            cobs_dim=self.task.critic_obs_dim,
            action_dim=0,
            critic_dist="hlg",
            hlg_sigma_ratio=args.hlg_sigma_ratio,
            opt_type="normuon",
            muon_lr_mult=args.muon_lr_mult,
            muon_steps=args.muon_steps,
            obs_norm=self.critic_obs_norm,
            sym_cobs_map=cobs_sym,
            use_sym_fast_gemm=True,
        )
        self.fast_v.pack.decay_start = self.lr_decay_start * crit_step_mult
        self.fast_v.pack.lr_mid = float(getattr(args, "lr_critic_mid", 0.0))
        self.fast_v.pack.lr_mid_step = int(getattr(args, "lr_mid_iters", 0)) * crit_step_mult

        # Auto-tuned SAC entropy temperature
        self.target_entropy = resolve_target_entropy(self.task.action_dim, args.target_sigma)
        self.log_temp_t = torch.tensor([math.log(max(args.temp_init, 1e-6))], dtype=torch.float32, device=dev)
        self.alpha_t = torch.tensor([max(args.temp_init, 1e-6)], dtype=torch.float32, device=dev)
        self.temp_m_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_v_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.temp_step_t = torch.zeros((1,), dtype=torch.int32, device=dev)

        self.reward_normalizer = FastRewardNormalizer(gamma=args.gamma, g_max=5.0, device=dev)
        self.reward_normalizer._ensure_g_r_shape(self.w)

        _mw_s = getattr(args, "max_wall_s", None)
        self.total_wall_s: float | None = (
            float(args.max_wall_mins) * 60.0
            if getattr(args, "max_wall_mins", None) is not None
            else (float(_mw_s) if (_mw_s is not None and float(_mw_s) > 0.0) else None)
        )

        # Failure Curriculum + Tier-1 Tables (strict explicit-path precedence & order-fingerprint validation)
        self.failure_curr: BonesFailureCurriculum | None = None
        if args.reset_sampling == "failure_curriculum":
            t1_shares_active = (
                float(getattr(args, "tier1_moments_share", 0.0)) > 0.0
                or float(getattr(args, "tier1_moments_late_share", -1.0)) > 0.0
                or float(getattr(args, "tier1_postures_share", 0.0)) > 0.0
                or float(getattr(args, "tier1_postures_late_share", -1.0)) > 0.0
            )
            t1_pt_arg = resolve_tier1_tables_path(
                getattr(args, "tier1_tables", "") or None,
                getattr(self.bones_lib, "source_dir", None),
                shares_active=t1_shares_active,
            )
            self.failure_curr = BonesFailureCurriculum(
                self.bones_lib,
                self.w,
                args.max_episode_steps,
                review_share=float(args.review_share),
                reverse_share=float(args.reverse_share),
                start_iters=int(args.review_start_iters),
                review_capacity=int(args.review_capacity),
                review_levels=int(args.review_levels),
                review_recent=int(args.review_recent),
                reverse_max_lead=int(args.reverse_max_lead),
                reverse_top_k=int(args.reverse_top_k),
                use_carried_states=True,
                seed=int(args.seed),
                review_share_end=getattr(args, "review_share_end", None),
                reverse_share_end=getattr(args, "reverse_share_end", None),
                stage2_start_frac=float(getattr(args, "stage2_start_frac", 0.55)),
                stage2_ramp_frac=float(getattr(args, "stage2_ramp_frac", 0.20)),
                total_wall_s=self.total_wall_s,
                exam_every_s=float(args.exam_every_s) if float(args.exam_every_s) > 0.0 else 300.0,
                exam_every_s_stage2=getattr(args, "exam_every_s_stage2", None),
                real_falls_only=bool(getattr(args, "real_falls_only", False)),
                stage2_real_falls_only=bool(getattr(args, "stage2_real_falls_only", True)),
                real_fall_top_k=int(getattr(args, "real_fall_top_k", 0)),
                real_fall_fallback_top_k=int(getattr(args, "real_fall_fallback_top_k", 2048)),
                frontier_share=float(getattr(args, "frontier_share", 0.25)),
                frontier_share_end=getattr(args, "frontier_share_end", None),
                frontier_win_frames=int(getattr(args, "frontier_win_frames", 50)),
                hard_floor_q=float(getattr(args, "hard_floor_q", 0.001)),
                tier1_tables_pt=t1_pt_arg,
                tier1_moments_share=float(getattr(args, "tier1_moments_share", 0.0)),
                tier1_moments_late_share=float(getattr(args, "tier1_moments_late_share", -1.0)),
                tier1_postures_share=float(getattr(args, "tier1_postures_share", 0.0)),
                tier1_postures_late_share=float(getattr(args, "tier1_postures_late_share", -1.0)),
                tier1_stage2_scale=float(getattr(args, "tier1_stage2_scale", 1.0)),
                stage2_start_iter=int(getattr(args, "stage2_start_iter", -1)),
                stage2_ramp_iters=int(getattr(args, "stage2_ramp_iters", -1)),
                curriculum_cache_pt=(getattr(args, "curriculum_cache", "") or None),
            )
            self.sampler: Any = self.failure_curr
        else:
            self.sampler = ScalableBonesSampler(
                self.bones_lib,
                self.w,
                mode=args.reset_sampling,
                def_share=args.def_share,
                fail_reset=args.fail_reset,
            )

        # OracleBranch parallel off-state replay
        self.hist_frame_dim = int(self.task.hist_frame_dim)
        oracle_frac = float(getattr(args, "oracle_branch_frac", 0.35))
        self.oracle_mgr: OracleBranchManager | None = None
        if oracle_frac > 0.0:
            w_online = max(1, min(self.w - 1, int(self.w * (1.0 - oracle_frac))))
            self.oracle_mgr = OracleBranchManager(
                total_envs=self.w,
                w_online=w_online,
                branch_start=w_online,
                branch_count=self.w - w_online,
                obs_hist=int(self.task.obs_hist),
                proprio_dim=self.hist_frame_dim,
                hard_frac=float(getattr(args, "oracle_hard_frac", 0.50)),
                hard_frac_end=float(getattr(args, "oracle_hard_frac_end", 0.65)),
                branch_clean_physics=False,
                device=dev,
            )

        # Actor-only deadzone joint-angle tracking barrier (fused into _bwd_inject_gr_sc_fail_kernel)
        self.w_q_track = float(getattr(args, "w_q_track", 0.0))
        self.q_track_deadzone = float(getattr(args, "q_track_deadzone", 0.18))

        # Native Analytic CUDA Capsule Self-Collision
        sc_bin = getattr(args, "sc_bin", None) or str(DEFAULT_SC_BIN)
        self.sc_cost: G1SelfCollisionCost | None = (
            G1SelfCollisionCost(
                dev,
                leg_weight=float(args.sc_leg_weight),
                leg_margin=float(args.sc_leg_margin),
                body_weight=float(args.sc_body_weight),
                body_margin=float(args.sc_body_margin),
                body_floor=float(args.sc_body_floor),
                quad_barrier=False,
                project_soft_limits=bool(getattr(args, "sc_project_soft_limits", True)),
                soft_limit_ratio=float(getattr(args, "sc_soft_limit_ratio", 0.90)),
                bin_path=sc_bin,
            )
            if (float(args.sc_leg_weight) > 0.0 or float(args.sc_body_weight) > 0.0)
            else None
        )

        # Real-Physics Incremental Full-Library Exam
        self.exam_runner: BonesFastExam | None = (
            BonesFastExam(
                self.bones_lib,
                self.task,
                width=int(args.exam_width),
                dt=0.005,
                substeps=4,
                max_iters=12,
                model_path=args.g1_model,
                residual_action=True,
                action_range=self.action_range,
                obs_hist=int(self.task.obs_hist),
                goal_steps=int(self.task.goal_steps),
                segment=int(args.exam_segment),
                runup=int(args.exam_runup),
                incremental=bool(getattr(args, "exam_incremental", True)),
                near_thresh=float(getattr(args, "exam_near_thresh", 0.35)),
                rot_period=int(getattr(args, "exam_rot_period", 8)),
                first_frac=float(getattr(args, "exam_first_frac", 1.0)),
                reexam_include_mirror=bool(getattr(args, "exam_reexam_mirror", True)),
                legacy_idx_shard=bool(getattr(args, "exam_legacy_shard", False)),
                track_ori_bad=bool(getattr(args, "exam_track_ori_bad", False)),
                anchor_pelvis=True,
            )
            if (float(args.exam_every_s) > 0.0 or int(getattr(args, "exam_every_iters", 0)) > 0)
            else None
        )
        if self.exam_runner is not None:
            self.exam_runner._default_fast_actor = self.fast_actor

        # Real-Physics EMA Deployment Stream
        self.ema_stream_frac = float(getattr(args, "ema_stream_frac", 0.25))
        self.ema_stream: RealPhysicsEMAStream | None = (
            RealPhysicsEMAStream(
                self.task,
                width=int(getattr(args, "ema_stream_width", 2048)),
                steps_per_iter=int(getattr(args, "ema_stream_steps", 2)),
                dt=float(args.g1_dt),
                substeps=int(args.g1_substeps),
                max_iters=int(args.g1_max_iters),
                floor_friction=1.0,
                model_path=args.g1_model,
                residual_action=True,
                action_range=self.action_range,
                obs_hist=int(self.task.obs_hist),
                goal_steps=int(self.task.goal_steps),
                priority_mix=float(getattr(args, "ema_stream_priority_mix", 0.0)),
                use_bf16_actor=True,
                anchor_pelvis=True,
                device=dev,
            )
            if self.ema_stream_frac > 0.0
            else None
        )

        # Actor-Only Late Explicit Survival Barrier (zero-recapture GPU P_t)
        self.actor_fail_penalty = float(getattr(args, "actor_fail_penalty", 0.75))
        self.actor_fail_tau_z = float(getattr(args, "actor_fail_tau_z", 0.015))
        self.actor_fail_tau_g = float(getattr(args, "actor_fail_tau_g", 0.03))
        self._actor_fail_P_t = torch.zeros((1,), dtype=torch.float32, device=dev)

        # Mid-Clip History De-Aliasing
        self.mid_hist_from_ref = bool(getattr(args, "mid_hist_from_ref", True))
        self._rst_used_carry = torch.zeros((self.w,), dtype=torch.bool, device=dev)
        self._mid_hist_mask = torch.zeros((self.w,), dtype=torch.bool, device=dev)

        # Static rollout hyperparameters
        w, h, hmax = self.w, self.h, self.h_max
        self.gamma = float(args.gamma)
        self.td_lambda = float(args.td_lambda)
        self.kappa = float(getattr(args, "sob_kappa", 2.0))
        self.actor_grad_clip = float(args.actor_grad_clip)
        self.v_bound = max(abs(float(args.critic_min_v)), abs(float(args.critic_max_v)))
        self.dr = bool(getattr(args, "dr", True))
        self.obs_noise = bool(getattr(args, "obs_noise", True))
        self.reset_noise = bool(getattr(args, "reset_noise", True))
        self.obs_hist = int(self.task.obs_hist)
        self.anc_a_dim = 6
        self._pi_prop_off = (self.obs_hist - 1) * self.hist_frame_dim
        self._pi_body_off = self.obs_hist * self.hist_frame_dim + self.anc_a_dim
        self._a_gref_off = self.task.actor_obs_dim - self.task.actor_goal_ref_dim
        self._c_gref_off = 106 + BM_MBERR_DIM
        self.norm_stride = max(h // 4, 1)

        # Tier-1 #4: Initial velocity perturbation (`reset_push`, disabled under `--bare-sim`)
        self.reset_push = float(getattr(args, "reset_push", 0.25))
        self.reset_push_size = float(getattr(args, "reset_push_size", 1.6))
        self.reset_push_no_start = bool(getattr(args, "reset_push_no_start", False))
        self.reset_push_start_frac = float(getattr(args, "reset_push_start_frac", 0.0))
        self.reset_push_start_iter = int(getattr(args, "reset_push_start_iter", -1))
        self.reset_push_ramp_iters = max(int(getattr(args, "reset_push_ramp_iters", 0)), 0)
        self.reset_push_init_scale = float(min(max(float(getattr(args, "reset_push_init_scale", 0.25)), 0.0), 1.0))
        _rp_delayed = self.reset_push_start_iter > 0 or self.reset_push_start_frac > 0.0
        _rp_init_s = 0.0 if _rp_delayed else (self.reset_push_init_scale if self.reset_push_ramp_iters > 0 else 1.0)
        self._reset_push_scale_t = torch.tensor([_rp_init_s], dtype=torch.float32, device=dev)
        _rpl = torch.empty((1, G1_NV), dtype=torch.float32, device=dev)
        _rpl[0, 0:3] = 0.6 * self.reset_push_size
        _rpl[0, 3:6] = 1.2 * self.reset_push_size
        _rpl[0, 6:35] = 1.5 * self.reset_push_size
        self._reset_push_lim = _rpl

        if args.max_episode_steps > 125:
            mep = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)
            mep[: (3 * w) // 4] = 125
            self.max_ep_per_env = mep
        else:
            self.max_ep_per_env = torch.full((w,), args.max_episode_steps, dtype=torch.int32, device=dev)

        # BONES reference materialization scratch
        self.ref_last_i32 = self.task.ref_last_i32.contiguous()
        self.goal_feat = self.bones_lib.ref
        self._bones_qpos = torch.empty((hmax, 2 * w, G1_NQ), dtype=torch.float32, device=dev)
        self._bones_bpos = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_bquat = torch.empty((hmax, w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
        self._bones_blin = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_bang = torch.empty((hmax, w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_rst_qpos = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self._bones_rst_bpos = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_rst_bquat = torch.empty((w, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev)
        self._bones_rst_blin = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_rst_bang = torch.empty((w, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev)
        self._bones_idx_cur = torch.arange(w, dtype=torch.int32, device=dev)
        self._bones_idx_prev = torch.arange(w, 2 * w, dtype=torch.int32, device=dev)
        self._prop_noise_lim = self.task._proprio_noise_lim.contiguous()
        self._anc_a_noise_lim = self.task._anchor_noise_lim[3:9].contiguous()

        # Contiguous rollout trajectory backing (zero-copy [H, W, ...] views)
        self.q_buf_all = torch.empty((hmax + 1, w, G1_NQ), dtype=torch.float32, device=dev)
        self.v_buf_all = torch.empty((hmax + 1, w, G1_NV), dtype=torch.float32, device=dev)
        self.ws_buf_all = torch.empty((hmax + 1, w, G1_NV), dtype=torch.float32, device=dev)
        self.pa_buf_all = torch.empty((hmax + 1, w, G1_NU), dtype=torch.float32, device=dev)
        self.frame_buf_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self.ep_buf_all = torch.empty((hmax + 1, w), dtype=torch.int32, device=dev)
        self.fresh_buf_all = torch.empty((hmax + 1, w), dtype=torch.uint8, device=dev)
        self.fric_buf_all = torch.empty((hmax + 1, w), dtype=torch.float32, device=dev)
        self.enc_buf_all = torch.empty((hmax + 1, w, G1_NU), dtype=torch.float32, device=dev)
        self.com_buf_all = torch.empty((hmax + 1, w, 3), dtype=torch.float32, device=dev)
        self.hist_buf_all = torch.empty((hmax + 1, w, self.obs_hist, self.hist_frame_dim), dtype=torch.bfloat16, device=dev)

        self.q_buf = [self.q_buf_all[k] for k in range(hmax + 1)]
        self.v_buf = [self.v_buf_all[k] for k in range(hmax + 1)]
        self.ws_buf = [self.ws_buf_all[k] for k in range(hmax + 1)]
        self.pa_buf = [self.pa_buf_all[k] for k in range(hmax + 1)]
        self.frame_buf = [self.frame_buf_all[k] for k in range(hmax + 1)]
        self.ep_buf = [self.ep_buf_all[k] for k in range(hmax + 1)]
        self.fresh_buf = [self.fresh_buf_all[k] for k in range(hmax + 1)]
        self.fric_buf = [self.fric_buf_all[k] for k in range(hmax + 1)]
        self.enc_buf = [self.enc_buf_all[k] for k in range(hmax + 1)]
        self.com_buf = [self.com_buf_all[k] for k in range(hmax + 1)]
        self.hist_buf = [self.hist_buf_all[k] for k in range(hmax + 1)]

        self.aobs_all = torch.empty((hmax + 1, w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.cobs_all = torch.empty((hmax + 1, w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.logp_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.rew_pure_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.term_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.done_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.trunc_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)
        self.bad_all = torch.empty((hmax, w), dtype=torch.bool, device=dev)

        self.q_post_all = torch.empty((hmax, w, G1_NQ), dtype=torch.float32, device=dev)
        self.v_post_all = torch.empty((hmax, w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
        self.a_nm_buf_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev)
        self.q_post = [self.q_post_all[k] for k in range(hmax)]
        self.v_post = [self.v_post_all[k] for k in range(hmax)]
        self.ws_post = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.ctrl_buf = [self.ctrl_buf_all[k] for k in range(hmax)]
        self.a_nm_buf = [self.a_nm_buf_all[k] for k in range(hmax)]
        self.frame_post_all = torch.empty((hmax, w), dtype=torch.int32, device=dev)
        self.frame_post = [self.frame_post_all[k] for k in range(hmax)]
        self.frame_pre_all = self.frame_buf_all[:hmax]

        self.rew_raw = torch.empty((w,), dtype=torch.float32, device=dev)
        self.term_f = torch.empty((w,), dtype=torch.float32, device=dev)
        self.prop_post = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.anc_post = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rerr_post = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.mberr_post = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev)
        self.cobs_H_raw = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)

        # Reset pool scratch
        self.rst_frames = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_bins = torch.empty((w,), dtype=torch.int32, device=dev)
        self.rst_max_ep = torch.full((w,), int(args.max_episode_steps), dtype=torch.int32, device=dev)
        self.rst_at_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_from_start = torch.ones((w,), dtype=torch.bool, device=dev)
        self.rst_rv_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_target = torch.full((w,), -1, dtype=torch.int32, device=dev)
        self.rst_rev_lead = torch.zeros((w,), dtype=torch.int32, device=dev)
        self.rst_rew = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_term = torch.empty((w,), dtype=torch.float32, device=dev)
        self.rst_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.rst_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.rst_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.rst_mberr = torch.empty((w, BM_MBERR_DIM), dtype=torch.float32, device=dev)
        self.rst_prop_noisy = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.bfloat16, device=dev)
        self.rst_anc_a_noisy = torch.empty((w, self.anc_a_dim), dtype=torch.bfloat16, device=dev)
        self.rst_hist_prop = torch.empty((w, self.obs_hist, self.hist_frame_dim), dtype=torch.bfloat16, device=dev)
        self.rst_aobs = torch.empty((w, self.task.actor_obs_dim), dtype=torch.bfloat16, device=dev)
        self.rst_cobs = torch.empty((w, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self._zero_u8 = torch.zeros((w,), dtype=torch.uint8, device=dev)
        self._rst_fresh_u8 = torch.empty((w,), dtype=torch.uint8, device=dev)

        # Native CUDA Capsule SC scratch (strided zero-copy fast path)
        self._sc_cost_all = torch.empty((hmax, w), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_dq_all = torch.empty((hmax, w, G1_NU), dtype=torch.float32, device=dev) if self.sc_cost is not None else None
        self._sc_strided_fn: Any = None
        self._sc_bones_qr_idx: torch.Tensor | None = None
        if self.sc_cost is not None and hasattr(self.sc_cost._lib, "g1_launch_capsule_sc_q_strided_fwd_bwd"):
            _sc_sfn = self.sc_cost._lib.g1_launch_capsule_sc_q_strided_fwd_bwd
            _sc_sfn.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            _sc_sfn.restype = ctypes.c_int
            self._sc_strided_fn = _sc_sfn
            k_ar = torch.arange(hmax, dtype=torch.int32, device=dev).unsqueeze(1)
            w_ar = torch.arange(w, dtype=torch.int32, device=dev).unsqueeze(0)
            self._sc_bones_qr_idx = (k_ar * (2 * w) + w_ar).contiguous()
        self.sc_cost_mean_out = torch.zeros((), dtype=torch.float32, device=dev)

        # Actor & Critic workspaces
        self.eps_buf = [torch.empty((w, G1_NU), dtype=torch.float32, device=dev) for _ in range(hmax)]
        self.actor_ws = self.fast_actor.get_deferred_workspaces(w, hmax, slot_base=40)
        self.v_batch = min(int(args.v_batch_size), h * w)
        self.v_ws_H = self.fast_v.get_workspace(w, slot=40)
        self.v_ws_mid: Any = None
        self.v_ws_mid_a: Any = None
        self.v_ws_mid_b: Any = None
        self.v_mid_pair_buf: torch.Tensor | None = None
        self._vmid_h_split: int = 0
        self._init_vmid_workspaces(h)
        self.v_ws_train = self.fast_v.get_workspace(self.v_batch, slot=0)
        self.v_cobs_all_mb = torch.empty((self.v_updates_max, self.v_batch, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_targ_all_mb = torch.empty((self.v_updates_max, self.v_batch), dtype=torch.float32, device=dev)
        self.v_valid_all_mb = torch.empty((self.v_updates_max, self.v_batch), dtype=torch.float32, device=dev)

        # Soft-TD(lambda) targets & multi-iter state-value ring buffer (always >= 2 for graph_overlap)
        self.v_next_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_targ_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_valid_all = torch.empty((hmax, w), dtype=torch.float32, device=dev)
        self.v_buf_iters = max(int(args.v_buf_iters), 2)
        self._init_v_ring(h)

        # 3-level hardware stream priority hierarchy: main (highest) > aux (medium) > crit/ema (lowest)
        lo_p, hi_p = torch.cuda.Stream.priority_range()
        self._main_stream_prio = int(hi_p)
        aux_p = max(int(hi_p), -1) if hi_p < lo_p else int(lo_p)
        bg_p = int(lo_p)
        self._cap_stream = torch.cuda.Stream(device=dev, priority=self._main_stream_prio)
        self.stream_crit = torch.cuda.Stream(device=dev, priority=bg_p)
        self.stream_aux = torch.cuda.Stream(device=dev, priority=aux_p)
        # Consolidate EMA stream onto stream_aux (3 non-default streams total -> zero ROCm GPU_MAX_HW_QUEUES=4 AQL aliasing!)
        self.stream_ema = self.stream_aux

        self.ev_fork = torch.cuda.Event()
        self.ev_rst_fork = torch.cuda.Event()
        self.ev_rst_done = torch.cuda.Event()
        self.ev_vmid_a_ready = torch.cuda.Event()
        self.ev_fwd_done = torch.cuda.Event()
        self.ev_vH_done = torch.cuda.Event()
        self.ev_sc_done = torch.cuda.Event()
        self.ev_aux_done = torch.cuda.Event()
        self.ev_ema_fork = torch.cuda.Event()
        self.ev_crit_done = torch.cuda.Event()
        self.ev_ema_done = torch.cuda.Event()
        self._ema_ref_cnt: int = 0
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)
        self._br_only_buf = (
            torch.zeros((self.oracle_mgr.w_branch,), dtype=torch.bool, device=dev)
            if self.oracle_mgr is not None
            else None
        )

        # Adjoint scratch
        self.gq = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gq_in = torch.empty((w, G1_NQ), dtype=torch.float32, device=dev)
        self.gv_in = torch.empty((w, G1_NV), dtype=torch.float32, device=dev)
        self.gctrl = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_bm = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gpa_next = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.ga_phys_k = torch.empty((w, G1_NU), dtype=torch.float32, device=dev)
        self.gr_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_logp_k = torch.empty((w,), dtype=torch.float32, device=dev)
        self.d_aobs_k = torch.empty((w, self.task.actor_obs_dim), dtype=torch.float32, device=dev)
        self.g_prop = torch.empty((w, BM_PROPRIO_DIM), dtype=torch.float32, device=dev)
        self.g_anc = torch.empty((w, BM_ANCHOR_DIM), dtype=torch.float32, device=dev)
        self.g_rerr = torch.empty((w, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev)
        self.g_mberr = torch.zeros((w, BM_MBERR_DIM), dtype=torch.float32, device=dev)
        self.d_hist = (
            torch.zeros((w, self.obs_hist, self.hist_frame_dim), dtype=torch.float32, device=dev)
            if self.obs_hist > 1
            else None
        )
        self.boot_scale = torch.empty((2, w), dtype=torch.float32, device=dev)
        self.ok_phys = torch.empty((w,), dtype=torch.bool, device=dev)
        self.phys_w_sum = torch.zeros((), dtype=torch.float32, device=dev)

        # Fixed scalar metrics
        self.rew_mean_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.term_rate_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.v_loss_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.v_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.ent_mean_out = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.phys_gnorm_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.phys_valid_out = torch.zeros((), dtype=torch.float32, device=dev)
        self.found_inf_a = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.found_inf_v = torch.zeros((1,), dtype=torch.float32, device=dev)

        # V5 deep step-level CUDA fusion scratch & counter
        self._v5_rng_counter = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._v5_row_sq = torch.empty((w,), dtype=torch.float32, device=dev)
        self._v5_row_fin_all = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_row_fin_phys = torch.empty((w,), dtype=torch.uint8, device=dev)
        self._v5_accum = torch.zeros((6,), dtype=torch.float32, device=dev)

        # Pre-allocate physics tape & adjoint scratch BEFORE graph capture
        for k in range(self.h_max):
            self.sim._get_tape_buf(w, k, dev)
        self.sim._get_adj_tot_scratch(w, dev)

        self._graph: torch.cuda.CUDAGraph | None = None
        self._graph_with_ema: torch.cuda.CUDAGraph | None = None
        self._graph_with_ema_ref: torch.cuda.CUDAGraph | None = None
        self.env_steps = 0
        self.actor_updates = 0
        self.critic_updates = 0
        self.bones_lib.wait_ref_ready()
        self.reset_all()

    def _init_vmid_workspaces(self, h_cur: int) -> None:
        """Allocate split Target-V mid workspaces (`n_a + n_b == (H-1)*W`)."""
        w = self.w
        if h_cur > 3:
            h_split = (h_cur // 2) + 1
            self._vmid_h_split = h_split
            self.v_ws_mid_a = self.fast_v.get_workspace((h_split - 1) * w, slot=43)
            self.v_ws_mid_b = self.fast_v.get_workspace((h_cur - h_split) * w, slot=44)
            self.v_mid_pair_buf = torch.empty((2, (h_cur - 1) * w), dtype=torch.float32, device=self.device)
            self.v_ws_mid = None
        elif h_cur > 1:
            self._vmid_h_split = 0
            self.v_ws_mid = self.fast_v.get_workspace((h_cur - 1) * w, slot=41)
            self.v_ws_mid_a = None
            self.v_ws_mid_b = None
            self.v_mid_pair_buf = None
        else:
            self._vmid_h_split = 0
            self.v_ws_mid = None
            self.v_ws_mid_a = None
            self.v_ws_mid_b = None
            self.v_mid_pair_buf = None

    def _init_v_ring(self, h_cur: int) -> None:
        hw = h_cur * self.w
        dev = self.device
        self.v_ring_cobs = torch.empty((self.v_buf_iters, hw, self.task.critic_obs_dim), dtype=torch.bfloat16, device=dev)
        self.v_ring_targ = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_valid = torch.empty((self.v_buf_iters, hw), dtype=torch.float32, device=dev)
        self.v_ring_ptr = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.v_ring_fill = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._v_ring_n_tot = self.v_buf_iters * hw

    @torch.no_grad()
    def _fill_mid_hist_from_ref_inplace(
        self,
        fr_i32: torch.Tensor,
        eb: torch.Tensor,
        mid_hist_mask: torch.Tensor,
        out_h: torch.Tensor,
        *,
        out_aobs: torch.Tensor | None = None,
    ) -> None:
        if self.obs_hist <= 1:
            return
        n_w = int(fr_i32.shape[0])
        _fill_mid_hist_bones_kernel[(n_w, self.obs_hist - 1)](
            fr_i32,
            eb,
            mid_hist_mask.view(torch.uint8),
            self.bones_lib.clip_id_i32,
            self.bones_lib.starts_i32,
            self.bones_lib.ref,
            self._q0_f32,
            self._prop_noise_lim,
            self._v5_rng_counter,
            out_h,
            out_aobs if out_aobs is not None else self.rst_aobs,
            H_HIST=self.obs_hist,
            AOBS_DIM=self.task.actor_obs_dim,
            OBS_NOISE=1 if self.obs_noise else 0,
            WRITE_AOBS=1 if out_aobs is not None else 0,
            num_warps=2,
        )

    @torch.no_grad()
    def _sample_reset_pool(self) -> dict[str, torch.Tensor]:
        """Sample reset frames & states with FailureCurriculum, Carried States, Startup Align & reset_push."""
        if self.failure_curr is not None:
            self.failure_curr.sample_reset_pool(
                self.rst_frames,
                self.rst_bins,
                self.rst_max_ep,
                self.rst_at_start,
                self.rst_rv_target,
                self.rst_rev_target,
                self.rst_rev_lead,
            )
        else:
            self.sampler.sample_frames_into(self.rst_frames)
            c_ids = self.bones_lib.clip_id_i32[self.rst_frames.long()].long()
            self.rst_at_start.copy_(self.rst_frames == self.bones_lib.starts_i32[c_ids])

        if self.startup_cfg.frame0_align_frac > 0.0:
            inject_frame0_resets_inplace(
                self.rst_frames,
                self.rst_at_start,
                self.bones_lib.starts_i32,
                self.bones_lib.clip_id_i32,
                self.startup_cfg.frame0_align_frac,
                rst_bins=self.rst_bins if self.failure_curr is not None else None,
                clip_bin_offset=self.bones_lib.clip_bin_offset_i32 if self.failure_curr is not None else None,
            )

        st = self.task.sample_reset_states(self.rst_frames.long(), dr=self.dr, reset_noise=self.reset_noise)

        used_carry = torch.zeros((self.w,), dtype=torch.bool, device=self.device)
        if self.failure_curr is not None and self.failure_curr.carry_bank is not None:
            used_carry = self.failure_curr.carry_bank.lookup_and_apply(
                self.rst_frames, self.rst_bins, self.rst_at_start, st["q"], st["v"], st["prev_a"]
            )
            st["frame"] = self.rst_frames.long()
        self._rst_used_carry.copy_(used_carry)
        self._mid_hist_mask.copy_((~self.rst_at_start) & (~used_carry))
        self.rst_from_start.copy_(self.rst_at_start | used_carry)

        if self.reset_push > 0.0:
            push_m = (torch.rand((self.w,), device=self.device) < self.reset_push) & (~used_carry)
            if self.reset_push_no_start:
                push_m = push_m & (~self.rst_at_start)
            dv = (torch.rand((self.w, G1_NV), device=self.device) * 2.0 - 1.0) * (self._reset_push_lim * self._reset_push_scale_t[0])
            st["v"].add_(torch.where(push_m.unsqueeze(-1), dv, torch.zeros_like(dv)))

        apply_startup_reset_alignment(
            self.rst_at_start,
            used_carry,
            st["prev_a"],
            self._rst_fresh_u8,
            self.startup_cfg,
            legacy_fresh_val=not (self.task.smooth_reset_action_rate and (self.dr or self.reset_noise)),
        )
        st["is_fresh"] = self._rst_fresh_u8
        return st

    @torch.no_grad()
    def _fill_pi_body(
        self, aobs: torch.Tensor, fr_i32: torch.Tensor, skip_mask_u8: torch.Tensor | None = None
    ) -> None:
        if not self.use_pi_body:
            return
        launch_pi_body_fwd(
            self.sim,
            aobs,
            fr_i32,
            self.ref_last_i32,
            prop_off=self._pi_prop_off,
            pi_off=self._pi_body_off,
            bones_ref=self.bones_lib.ref,
            bones_is_fp16=bool(self.bones_lib.is_fp16),
            skip_mask_u8=skip_mask_u8,
        )

    @torch.no_grad()
    def _obs_from_reset(
        self,
        q, v, pa, fr_i32, fric, eb, com,
        out_p, out_a, out_h, out_aobs, out_cobs,
        *,
        mid_hist_mask: torch.Tensor | None = None,
        row_slice: slice | None = None,
        need_aobs: bool = True,
    ) -> None:
        if row_slice is not None:
            w_off = int(row_slice.start or 0)
            q_s, v_s, pa_s, fr_s = q[row_slice], v[row_slice], pa[row_slice], fr_i32[row_slice]
            fric_s, eb_s, com_s = fric[row_slice], eb[row_slice], com[row_slice]
            n_sub = int(fr_s.shape[0])
            out_p_s, out_a_s, out_h_s = out_p[:n_sub], out_a[:n_sub], out_h[:n_sub]
            out_aobs_s, out_cobs_s = out_aobs[:n_sub], out_cobs[:n_sub]
        else:
            w_off = 0
            q_s, v_s, pa_s, fr_s = q, v, pa, fr_i32
            fric_s, eb_s, com_s = fric, eb, com
            n_sub = self.w
            out_p_s, out_a_s, out_h_s, out_aobs_s, out_cobs_s = out_p, out_a, out_h, out_aobs, out_cobs

        tcfg = self.sim._make_task_cfg()
        st = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        mb_sub = self.rst_mberr[:n_sub]
        self.bones_lib.materialize(
            fr_s,
            out_qpos=self._bones_rst_qpos[:n_sub],
            out_bpos=self._bones_rst_bpos[:n_sub],
            out_bquat=self._bones_rst_bquat[:n_sub],
            out_blin=self._bones_rst_blin[:n_sub],
            out_bang=self._bones_rst_bang[:n_sub],
        )
        idx_p = _ptr(self._bones_idx_cur[:n_sub])
        rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
            ctypes.byref(tcfg), n_sub, 0,
            _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(eb_s),
            _ptr(self._bones_rst_qpos[:n_sub]),
            _ptr(self._bones_rst_bpos[:n_sub]),
            _ptr(self._bones_rst_bquat[:n_sub]),
            _ptr(self._bones_rst_blin[:n_sub]),
            _ptr(self._bones_rst_bang[:n_sub]),
            idx_p, idx_p, _ptr(self._zero_u8[:n_sub]),
            _ptr(self.rst_rew[:n_sub]), _ptr(self.rst_term[:n_sub]),
            _ptr(self.rst_prop[:n_sub]), _ptr(self.rst_anc[:n_sub]), _ptr(self.rst_rerr[:n_sub]),
            ctypes.c_void_p(0), _ptr(mb_sub), st,
        )
        if rc != 0:
            raise RuntimeError(f"reset kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")

        pack_gsac_obs_bf16(
            self.rst_prop[:n_sub], self.rst_anc[:n_sub], self.rst_rerr[:n_sub], fr_s, self.ref_last_i32, self.goal_feat,
            fric_s, eb_s, com_s, None, out_cobs_s,
            goal_steps=self.task.goal_steps, deployable=True, mberr=mb_sub,
            goal_offsets_i32=self.task.goal_offsets_i32 if self.task.has_sparse_goal_offsets else None,
        )
        if not need_aobs:
            return
        _fused_reset_aobs_pack_kernel[(n_sub,)](
            self.rst_prop[:n_sub],
            self.rst_anc[:n_sub],
            self._prop_noise_lim,
            self._anc_a_noise_lim,
            self._v5_rng_counter,
            out_p_s,
            out_a_s,
            out_h_s,
            out_aobs_s,
            w_off,
            H_HIST=self.obs_hist,
            ANC_STRIDE=BM_ANCHOR_DIM,
            AOBS_DIM=self.task.actor_obs_dim,
            OBS_NOISE=1 if self.obs_noise else 0,
            num_warps=4,
        )
        if mid_hist_mask is not None and self.mid_hist_from_ref:
            mm_s = mid_hist_mask[row_slice] if row_slice is not None else mid_hist_mask
            self._fill_mid_hist_from_ref_inplace(fr_s, eb_s, mm_s, out_h_s, out_aobs=out_aobs_s)
        g_off = self._a_gref_off
        if self.task.has_sparse_goal_offsets:
            fill_sparse_goal_inplace(
                fr_s, self.ref_last_i32, self.goal_feat, self.task.goal_offsets_i32,
                aobs_buf=out_aobs_s, a_gref_off=g_off, q0=self.task.q0,
            )
        else:
            out_aobs_s[:, g_off:].copy_(self.task.goal_ref(fr_s.long()).to(torch.bfloat16))
        self._fill_pi_body(out_aobs_s, fr_s)

    @torch.no_grad()
    def reset_all(self) -> None:
        st = self._sample_reset_pool()
        if self.failure_curr is not None:
            self.failure_curr.env_from_start.copy_(self.rst_from_start)
            self.failure_curr.env_rv_target.copy_(self.rst_rv_target)
            self.failure_curr.env_rev_target.copy_(self.rst_rev_target)
            self.failure_curr.env_rev_lead.copy_(self.rst_rev_lead)
            self.max_ep_per_env.copy_(self.rst_max_ep)
        self.q_buf[0].copy_(st["q"])
        self.v_buf[0].copy_(st["v"])
        self.ws_buf[0].zero_()
        self.pa_buf[0].copy_(st["prev_a"])
        self.frame_buf[0].copy_(st["frame"].to(torch.int32))
        self.ep_buf[0].copy_(st["ep"].to(torch.int32))
        self.fresh_buf[0].copy_(st["is_fresh"].to(torch.uint8))
        self.fric_buf[0].copy_(st["friction"])
        self.enc_buf[0].copy_(st["enc_bias"])
        self.com_buf[0].copy_(st["com"])
        self._obs_from_reset(
            self.q_buf[0], self.v_buf[0], self.pa_buf[0], self.frame_buf[0],
            self.fric_buf[0], self.enc_buf[0], self.com_buf[0],
            self.rst_prop_noisy, self.rst_anc_a_noisy, self.hist_buf[0],
            self.aobs_all[0], self.cobs_all[0],
            mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
        )
        if self.oracle_mgr is not None and self.oracle_mgr.trail is not None:
            self.oracle_mgr.trail.reset()
        h = self.h
        self.q_buf[h].copy_(self.q_buf[0])
        self.v_buf[h].copy_(self.v_buf[0])
        self.ws_buf[h].copy_(self.ws_buf[0])
        self.pa_buf[h].copy_(self.pa_buf[0])
        self.frame_buf[h].copy_(self.frame_buf[0])
        self.ep_buf[h].copy_(self.ep_buf[0])
        self.fresh_buf[h].copy_(self.fresh_buf[0])
        self.fric_buf[h].copy_(self.fric_buf[0])
        self.enc_buf[h].copy_(self.enc_buf[0])
        self.com_buf[h].copy_(self.com_buf[0])
        self.hist_buf[h].copy_(self.hist_buf[0])
        self.aobs_all[h].copy_(self.aobs_all[0])
        self.cobs_all[h].copy_(self.cobs_all[0])

    @torch.no_grad()
    def _push_v_ring(self) -> None:
        hw = self.h * self.w
        cobs_src = self.cobs_all[: self.h]
        n_cobs_elems = int(cobs_src.numel())
        _push_v_ring_cobs_kernel[(triton.cdiv(n_cobs_elems, 1024),)](
            cobs_src,
            self.v_ring_cobs,
            self.v_ring_ptr,
            n_cobs_elems,
            n_cobs_elems,
            BLOCK=1024,
            num_warps=4,
        )
        _push_v_ring_meta_kernel[(triton.cdiv(hw, 1024),)](
            self.v_targ_all[: self.h],
            self.v_valid_all[: self.h],
            self.v_ring_targ,
            self.v_ring_valid,
            self.v_ring_ptr,
            self.v_ring_fill,
            hw,
            V_BUF_ITERS=int(self.v_buf_iters),
            BLOCK=1024,
            num_warps=4,
        )
        _advance_v_ring_ptr_kernel[(1,)](
            self.v_ring_ptr,
            self.v_ring_fill,
            V_BUF_ITERS=int(self.v_buf_iters),
            num_warps=1,
        )

    @torch.no_grad()
    def _run_v_updates_from_ring(self) -> None:
        dev = self.device
        hw = self.h * self.w
        cur_n = self.v_ring_fill[0] * hw
        src_cobs = self.v_ring_cobs.view(self._v_ring_n_tot, -1)
        src_targ = self.v_ring_targ.view(self._v_ring_n_tot)
        src_val = self.v_ring_valid.view(self._v_ring_n_tot)
        n_tot_mb = self.v_updates * self.v_batch
        u_idx = torch.rand((n_tot_mb,), dtype=torch.float32, device=dev)
        idx_all = torch.minimum(torch.floor(u_idx * cur_n.to(torch.float32)).to(torch.int64), cur_n - 1)
        torch.index_select(src_cobs, 0, idx_all, out=self.v_cobs_all_mb[: self.v_updates].view(n_tot_mb, -1))
        torch.index_select(src_targ, 0, idx_all, out=self.v_targ_all_mb[: self.v_updates].view(n_tot_mb))
        torch.index_select(src_val, 0, idx_all, out=self.v_valid_all_mb[: self.v_updates].view(n_tot_mb))
        for u in range(self.v_updates):
            self.fast_v.pack.zero_grad()
            self.fast_v.target_val_fwd_bwd(
                self.v_cobs_all_mb[u], None, self.v_targ_all_mb[u],
                self.v_loss_out, self.v_mean_out, self.v_ws_train,
                loss_weight=1.0, valid_mask=self.v_valid_all_mb[u],
            )
            self.found_inf_v[0].copy_((~torch.isfinite(self.v_loss_out[0])).float())
            self.fast_v.pack.step(found_inf=self.found_inf_v, do_renorm=True, do_polyak=True)

    @torch.no_grad()
    def rollout_and_bwd(
        self,
        *,
        eps_override: list[torch.Tensor] | None = None,
        update_norms: bool = True,
        apply_actor_step: bool = True,
        apply_critic_step: bool = True,
        overlap_critic: bool = False,
        run_ema_stream: bool = False,
        refresh_ema_pool: bool = False,
    ) -> None:
        w, h = self.w, self.h
        sim = self.sim
        dev = self.device
        main_stream = torch.cuda.current_stream(dev)
        st = ctypes.c_void_p(main_stream.cuda_stream)
        scfg = sim._make_sim_cfg(w, record_tape=True)
        acfg = sim._make_adj_cfg(w)
        tcfg = sim._make_task_cfg()

        _vmid_split = (
            self._vmid_h_split
            if (self._vmid_h_split > 1 and self._vmid_h_split < h and self.v_ws_mid_a is not None and self.v_ws_mid_b is not None)
            else 0
        )
        v_mid_overlapped = bool(
            overlap_critic
            and apply_critic_step
            and ((_vmid_split > 0) or (h > 1 and self.v_ws_mid is not None))
        )
        aux_async_active = bool(overlap_critic or torch.cuda.is_current_stream_capturing())

        # Dual-stream async Critic hiding: snapshot V_target, update critic_obs_norm, push prev window
        if overlap_critic and apply_critic_step:
            if update_norms:
                for k_n in range(0, h, self.norm_stride):
                    self.critic_obs_norm.update(self.cobs_all[k_n])
            self._push_v_ring()
            self.fast_v.snapshot_target_for_sobolev()
            self.ev_fork.record(main_stream)
            with torch.cuda.stream(self.stream_crit):
                self.stream_crit.wait_event(self.ev_fork)
                self._run_v_updates_from_ring()
                if not v_mid_overlapped:
                    self.ev_crit_done.record(self.stream_crit)

        # 0a. Advance live state [H] -> [0]
        _advance_h_to_0_kernel[(w,)](
            self.q_buf[h], self.q_buf[0],
            self.v_buf[h], self.v_buf[0],
            self.ws_buf[h], self.ws_buf[0],
            self.pa_buf[h], self.pa_buf[0],
            self.frame_buf[h], self.frame_buf[0],
            self.ep_buf[h], self.ep_buf[0],
            self.fresh_buf[h], self.fresh_buf[0],
            self.fric_buf[h], self.fric_buf[0],
            self.enc_buf[h], self.enc_buf[0],
            self.com_buf[h], self.com_buf[0],
            self.hist_buf[h].view(w, -1), self.hist_buf[0].view(w, -1),
            self.aobs_all[h], self.aobs_all[0],
            self.cobs_all[h], self.cobs_all[0],
            HIST_ELEMS=self.obs_hist * self.hist_frame_dim,
            AOBS_DIM=self.task.actor_obs_dim,
            COBS_DIM=self.task.critic_obs_dim,
            BLOCK_G=128,
            num_warps=4,
        )

        # 0a.5 + 0a.6 Merged: OracleBranch Injection + EMAStream Start Mixing
        has_ora = self.oracle_mgr is not None
        has_ema = self.ema_stream is not None
        if has_ora or has_ema:
            br_valid: torch.Tensor | None = None
            ema_over: torch.Tensor | None = None
            if has_ora:
                assert self.oracle_mgr is not None
                br_valid = self.oracle_mgr.inject_branch_starts_inplace(
                    self.q_buf[0], self.v_buf[0], self.ws_buf[0], self.pa_buf[0], self.frame_buf[0],
                    ep_0=self.ep_buf[0], fresh_0=self.fresh_buf[0], hist_0=self.hist_buf[0],
                    fric_0=self.fric_buf[0], enc_0=self.enc_buf[0], com_0=self.com_buf[0],
                )
            if has_ema:
                assert self.ema_stream is not None
                ema_over = self.ema_stream.overwrite_bptt_starts(
                    self.ema_stream_frac, self.q_buf[0], self.v_buf[0], self.frame_buf[0],
                    self.pa_buf[0], self.hist_buf[0], self.fresh_buf[0], horizon=h,
                    rst_ws=self.ws_buf[0], rst_ep=self.ep_buf[0], rst_fric=self.fric_buf[0],
                    rst_enc=self.enc_buf[0], rst_com=self.com_buf[0], rst_aobs=self.aobs_all[0],
                    require_active=True,
                )
            br_start = self.oracle_mgr.branch_start if (has_ora and self.oracle_mgr is not None) else w
            w_br = self.oracle_mgr.w_branch if (has_ora and self.oracle_mgr is not None) else 0
            k_ema_max = min(int(w * self.ema_stream_frac), w) if has_ema else 0
            s_dirty = min(br_start, w - k_ema_max)
            n_dirty = w - s_dirty
            if n_dirty > 0:
                self._obs_from_reset(
                    self.q_buf[0], self.v_buf[0], self.pa_buf[0], self.frame_buf[0],
                    self.fric_buf[0], self.enc_buf[0], self.com_buf[0],
                    self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                    self.rst_aobs, self.rst_cobs, row_slice=slice(s_dirty, w), need_aobs=has_ora,
                )
                _merge_oracle_ema_flags_kernel[(n_dirty,)](
                    br_valid.view(torch.uint8) if (has_ora and br_valid is not None) else self._dummy_u8,
                    ema_over.view(torch.uint8) if (has_ema and ema_over is not None) else self._dummy_u8,
                    self.failure_curr.env_from_start.view(torch.uint8) if self.failure_curr is not None else self._dummy_u8,
                    self.failure_curr.env_rv_target if self.failure_curr is not None else self._dummy_i32,
                    self.failure_curr.env_rev_target if self.failure_curr is not None else self._dummy_i32,
                    self.rst_hist_prop[:n_dirty].view(n_dirty, -1),
                    self.rst_aobs[:n_dirty],
                    self.rst_cobs[:n_dirty],
                    self.hist_buf[0].view(w, -1),
                    self.aobs_all[0],
                    self.cobs_all[0],
                    self._br_only_buf.view(torch.uint8) if (has_ora and self._br_only_buf is not None) else self._dummy_u8,
                    s_dirty, br_start, w_br,
                    HAS_ORACLE=1 if has_ora else 0,
                    HAS_EMA=1 if has_ema else 0,
                    HAS_FC=1 if self.failure_curr is not None else 0,
                    HIST_ELEMS=self.obs_hist * self.hist_frame_dim,
                    AOBS_DIM=self.task.actor_obs_dim,
                    COBS_DIM=self.task.critic_obs_dim,
                    BLOCK_G=128,
                    num_warps=4,
                )
                if has_ora and self.oracle_mgr is not None:
                    self.oracle_mgr.restore_branch_obs_hist_inplace(
                        self.hist_buf[0], self.aobs_all[0], valid_mask_override=self._br_only_buf
                    )
                    if self.use_pi_body:
                        sl_b = self.oracle_mgr.branch_slice
                        self._fill_pi_body(self.aobs_all[0][sl_b], self.frame_buf[0][sl_b])

        # 0b. Pre-sample 1 reset pool per rollout (overlapped on stream_aux with k=0 forward)
        if aux_async_active:
            self.ev_rst_fork.record(main_stream)
            with torch.cuda.stream(self.stream_aux):
                self.stream_aux.wait_event(self.ev_rst_fork)
                rst = self._sample_reset_pool()
                self._obs_from_reset(
                    rst["q"], rst["v"], rst["prev_a"], self.rst_frames,
                    rst["friction"], rst["enc_bias"], rst["com"],
                    self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                    self.rst_aobs, self.rst_cobs,
                    mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
                )
                rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
                rst_ep_i32 = rst["ep"].to(torch.int32)
                rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
                rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]
                self.ev_rst_done.record(self.stream_aux)
        else:
            rst = self._sample_reset_pool()
            self._obs_from_reset(
                rst["q"], rst["v"], rst["prev_a"], self.rst_frames,
                rst["friction"], rst["enc_bias"], rst["com"],
                self.rst_prop_noisy, self.rst_anc_a_noisy, self.rst_hist_prop,
                self.rst_aobs, self.rst_cobs,
                mid_hist_mask=self._mid_hist_mask if self.mid_hist_from_ref else None,
            )
            rst_q, rst_v, rst_pa = rst["q"], rst["v"], rst["prev_a"]
            rst_ep_i32 = rst["ep"].to(torch.int32)
            rst_fresh_u8 = rst["is_fresh"].to(torch.uint8)
            rst_fric, rst_enc, rst_com = rst["friction"], rst["enc_bias"], rst["com"]
            self._v5_rng_counter.add_(1)

        # 1. Forward Differentiable Rollout (k = 0 .. H-1)
        ema_async_active = bool(
            run_ema_stream
            and (self.ema_stream is not None)
            and aux_async_active
        )
        for k in range(h):
            if update_norms and (k % self.norm_stride) == 0:
                self.actor_obs_norm.update(self.aobs_all[k])
                if not overlap_critic:
                    self.critic_obs_norm.update(self.cobs_all[k])

            if eps_override is not None:
                self.eps_buf[k].copy_(eps_override[k])
            else:
                self.eps_buf[k].normal_()

            act_k, logp_k = self.fast_actor.sample_fwd(
                self.aobs_all[k], self.eps_buf[k], self.actor_ws[k], deterministic=False, use_snapshot=False
            )
            self.logp_all[k].copy_(logp_k)
            tape_k = sim._get_tape_buf(w, k, dev)
            rc = sim._lib.g1_launch_bones_step_kin_bm_v5_fwd(
                ctypes.byref(scfg), ctypes.byref(tcfg), 1,
                1, float(self.action_range), int(self.bones_lib.is_fp16),
                _ptr(act_k), _ptr(self.q_buf[k]), _ptr(self.v_buf[k]), _ptr(self.ws_buf[k]),
                _ptr(self.pa_buf[k]), _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]), _ptr(self.enc_buf[k]),
                _ptr(self.bones_lib.ref), _ptr(self.ref_last_i32),
                _ptr(self.frame_buf[k]), _ptr(self.fresh_buf[k]),
                _ptr(self._bones_idx_cur), _ptr(self._bones_idx_prev),
                _ptr(self._bones_qpos[k]), _ptr(self._bones_bpos[k]), _ptr(self._bones_bquat[k]),
                _ptr(self._bones_blin[k]), _ptr(self._bones_bang[k]),
                0, _ptr(tape_k), int(sim.fwd_wpb),
                _ptr(self.a_nm_buf[k]), _ptr(self.ctrl_buf[k]), _ptr(self.frame_post[k]),
                _ptr(self.q_post[k]), _ptr(self.v_post[k]), _ptr(self.ws_post),
                _ptr(self.rew_raw), _ptr(self.term_f),
                _ptr(self.prop_post), _ptr(self.anc_post), _ptr(self.rerr_post), _ptr(self.mberr_post), st,
            )
            if rc != 0:
                raise RuntimeError(f"bones_step_kin_bm_v5_fwd failed ({rc})")

            if aux_async_active and k == 0:
                main_stream.wait_event(self.ev_rst_done)
                self._v5_rng_counter.add_(1)
            pargs = _StepPackMuxArgs(
                num_worlds=w, obs_hist=self.obs_hist, goal_steps=self.task.goal_steps,
                aobs_dim=self.task.actor_obs_dim, cobs_dim=self.task.critic_obs_dim,
                anc_a_dim=self.anc_a_dim, deployable=1, use_mberr=1, obs_noise=int(self.obs_noise),
                step_salt=int(k * 7919 + 17),
                rng_counter=_ptr(self._v5_rng_counter),
                prop_noise_lim=_ptr(self._prop_noise_lim),
                anc_noise_lim=_ptr(self._anc_a_noise_lim),
                q_post=_ptr(self.q_post[k]), v_post=_ptr(self.v_post[k]),
                ws_post=_ptr(self.ws_post), a_nm=_ptr(self.a_nm_buf[k]),
                rew_raw=_ptr(self.rew_raw), term_f=_ptr(self.term_f),
                prop_post=_ptr(self.prop_post), anc_post=_ptr(self.anc_post),
                rerr_post=_ptr(self.rerr_post), mberr_post=_ptr(self.mberr_post),
                frame_post=_ptr(self.frame_post[k]), ep_k=_ptr(self.ep_buf[k]),
                max_ep_per_env=_ptr(self.max_ep_per_env), ref_last=_ptr(self.ref_last_i32),
                goal_feat=_ptr(self.goal_feat), fric_k=_ptr(self.fric_buf[k]),
                enc_k=_ptr(self.enc_buf[k]), com_k=_ptr(self.com_buf[k]),
                hist_k=_ptr(self.hist_buf[k]),
                rst_q=_ptr(rst_q), rst_v=_ptr(rst_v), rst_pa=_ptr(rst_pa),
                rst_frame=_ptr(self.rst_frames), rst_ep=_ptr(rst_ep_i32),
                rst_fresh=_ptr(rst_fresh_u8), rst_fric=_ptr(rst_fric),
                rst_enc=_ptr(rst_enc), rst_com=_ptr(rst_com),
                rst_prop_noisy=ctypes.c_void_p(0), rst_anc_noisy=ctypes.c_void_p(0),
                rst_hist=_ptr(self.rst_hist_prop), rst_aobs=_ptr(self.rst_aobs),
                rst_cobs=_ptr(self.rst_cobs),
                out_rew=_ptr(self.rew_all[k]), out_rew_pure=_ptr(self.rew_pure_all[k]),
                out_term=_ptr(self.term_all[k]), out_done=_ptr(self.done_all[k]),
                out_trunc=_ptr(self.trunc_all[k]), out_bad=_ptr(self.bad_all[k]),
                out_cobs_post=_ptr(self.cobs_H_raw) if k == h - 1 else ctypes.c_void_p(0),
                out_aobs_post=ctypes.c_void_p(0),
                out_prop_noisy_post=ctypes.c_void_p(0), out_anc_noisy_post=ctypes.c_void_p(0),
                next_q=_ptr(self.q_buf[k + 1]), next_v=_ptr(self.v_buf[k + 1]),
                next_ws=_ptr(self.ws_buf[k + 1]), next_pa=_ptr(self.pa_buf[k + 1]),
                next_frame=_ptr(self.frame_buf[k + 1]), next_ep=_ptr(self.ep_buf[k + 1]),
                next_fresh=_ptr(self.fresh_buf[k + 1]), next_fric=_ptr(self.fric_buf[k + 1]),
                next_enc=_ptr(self.enc_buf[k + 1]), next_com=_ptr(self.com_buf[k + 1]),
                next_prop_noisy=ctypes.c_void_p(0), next_anc_noisy=ctypes.c_void_p(0),
                next_hist=_ptr(self.hist_buf[k + 1]), next_aobs=_ptr(self.aobs_all[k + 1]),
                next_cobs=_ptr(self.cobs_all[k + 1]),
                bones_ref=_ptr(self.bones_lib.ref),
                bones_is_fp16=int(self.bones_lib.is_fp16),
                obs_noise_start_env=0,
                goal_offsets_i32=_ptr(self.task.goal_offsets_i32) if self.task.has_sparse_goal_offsets else ctypes.c_void_p(0),
                ref_q_post=ctypes.c_void_p(0),
                out_risk=ctypes.c_void_p(0),
            )
            rc = sim._lib.g1_launch_pack_post_and_mux_v5(ctypes.byref(pargs), st)
            if rc != 0:
                raise RuntimeError(f"pack_post_and_mux_v5 failed ({rc})")

            self._fill_pi_body(
                self.aobs_all[k + 1], self.frame_buf[k + 1], skip_mask_u8=self.done_all[k].view(torch.uint8)
            )

            # Fork Target-V mid Chunk A onto stream_crit once ready
            if v_mid_overlapped and _vmid_split > 0 and k == (_vmid_split - 2):
                assert self.v_ws_mid_a is not None and self.v_mid_pair_buf is not None
                n_a = (_vmid_split - 1) * w
                self.ev_vmid_a_ready.record(main_stream)
                with torch.cuda.stream(self.stream_crit):
                    self.stream_crit.wait_event(self.ev_vmid_a_ready)
                    self.fast_v.forward_values(
                        self.cobs_all[1:_vmid_split].reshape(n_a, -1),
                        None, self.v_ws_mid_a, use_target=True, use_snapshot=True,
                    )
                    self.v_mid_pair_buf[:, :n_a].copy_(self.v_ws_mid_a.v_out)

        if update_norms:
            self.reward_normalizer.update_from_transitions(self.rew_all[:h], self.done_all[:h].view(torch.uint8))

        def _run_curr_and_oracle() -> None:
            if update_norms:
                if self.failure_curr is not None:
                    self.failure_curr.observe_rollout_graph(
                        self.frame_pre_all[:h], self.frame_post_all[:h],
                        self.q_post[:h], self.v_post[:h], self.a_nm_buf[:h],
                        self._bones_qpos[:h], self.rew_pure_all[:h],
                        self.term_all[:h], self.done_all[:h], self.max_ep_per_env,
                        self.rst_from_start, self.rst_rv_target, self.rst_rev_target,
                        self.rst_rev_lead, self.rst_max_ep,
                    )
                else:
                    scores_h = (self.rew_pure_all[:h] / self.task.max_reward) * (~self.term_all[:h]).float()
                    self.sampler.update(self.frame_post_all[:h], scores_h, self.term_all[:h])
            if update_norms and self.oracle_mgr is not None:
                self.oracle_mgr.observe_online_rollout(
                    self.q_buf[:h], self.v_buf[:h], self.pa_buf[:h],
                    self.frame_pre_all[:h], self.term_all[:h], self.done_all[:h],
                    hist_pre_h=self.hist_buf[:h], frame_post_h=self.frame_post_all[:h],
                    q_post_h=self.q_post[:h], v_post_h=self.v_post[:h], pa_post_h=self.a_nm_buf[:h],
                    hist_post_h=self.hist_buf[1 : h + 1], bones_lib=self.bones_lib,
                )

        def _run_sc(sc_stream_ptr: ctypes.c_void_p) -> None:
            if self.sc_cost is not None:
                assert self._sc_cost_all is not None and self._sc_dq_all is not None
                assert self._sc_strided_fn is not None and self._sc_bones_qr_idx is not None
                rc_sc = self._sc_strided_fn(
                    ctypes.c_void_p(self.sc_cost._handle),
                    int(h * w), _ptr(self.q_post_all[:h]), int(G1_NQ), 7,
                    _ptr(self._bones_qpos), int(G1_NQ), 7, _ptr(self._sc_bones_qr_idx[:h]),
                    ctypes.byref(self.sc_cost._cfg),
                    _ptr(self._sc_cost_all[:h]), _ptr(self._sc_dq_all[:h]), sc_stream_ptr,
                )
                if rc_sc != 0:
                    raise RuntimeError(f"capsule_sc_q_strided_fwd_bwd failed ({rc_sc})")

        # Run Capsule SC concurrently with v_H on stream_aux
        if aux_async_active:
            if self.sc_cost is not None:
                self.ev_fwd_done.record(main_stream)
                with torch.cuda.stream(self.stream_aux):
                    self.stream_aux.wait_event(self.ev_fwd_done)
                    _run_sc(ctypes.c_void_p(self.stream_aux.cuda_stream))
                    self.ev_sc_done.record(self.stream_aux)
        else:
            _run_curr_and_oracle()
            _run_sc(st)
            if self.sc_cost is not None:
                assert self._sc_cost_all is not None
                self.sc_cost_mean_out.copy_(self._sc_cost_all[:h].mean() / self.task.max_reward)
            self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
            self.term_rate_out.copy_(self.term_all[:h].float().mean())

        alpha_f = self.alpha_t[0]
        rscale_f = self.reward_normalizer.get_scale() if update_norms else torch.ones((), device=dev)

        # 2. Terminal State Value V_target(s_H) & exact state gradient dV/ds_H
        boot_H = (~self.term_all[h - 1]) & (~self.bad_all[h - 1])
        self.boot_scale.copy_(boot_H.float().mul_(0.5).unsqueeze(0))
        v_H_pair, d_cobs_H, _ = self.fast_v.value_and_grad_input(
            self.cobs_H_raw, None, self.v_ws_H, use_target=True, use_snapshot=overlap_critic, scale=self.boot_scale
        )
        v_H_min = torch.minimum(v_H_pair[0], v_H_pair[1]).clamp(-self.v_bound, self.v_bound)
        dc_sum = d_cobs_H.sum(dim=0)

        if v_mid_overlapped or aux_async_active:
            self.ev_vH_done.record(main_stream)

        if v_mid_overlapped:
            with torch.cuda.stream(self.stream_crit):
                self.stream_crit.wait_event(self.ev_vH_done)
                if _vmid_split > 0:
                    assert self.v_ws_mid_b is not None and self.v_mid_pair_buf is not None
                    n_a = (_vmid_split - 1) * w
                    n_b = (h - _vmid_split) * w
                    self.fast_v.forward_values(
                        self.cobs_all[_vmid_split:h].reshape(n_b, -1),
                        None, self.v_ws_mid_b, use_target=True, use_snapshot=True,
                    )
                    self.v_mid_pair_buf[:, n_a:].copy_(self.v_ws_mid_b.v_out)
                elif h > 1:
                    assert self.v_ws_mid is not None
                    self.fast_v.forward_values(
                        self.cobs_all[1:h].reshape((h - 1) * w, -1),
                        None, self.v_ws_mid, use_target=True, use_snapshot=True,
                    )
                self.ev_crit_done.record(self.stream_crit)

        if aux_async_active:
            with torch.cuda.stream(self.stream_aux):
                self.stream_aux.wait_event(self.ev_vH_done)
                if self.sc_cost is not None:
                    assert self._sc_cost_all is not None
                    self.sc_cost_mean_out.copy_(self._sc_cost_all[:h].mean() / self.task.max_reward)
                self.rew_mean_out.copy_(self.rew_pure_all[:h].mean() / self.task.max_reward)
                self.term_rate_out.copy_(self.term_all[:h].float().mean())
                _run_curr_and_oracle()
                if ema_async_active:
                    assert self.ema_stream is not None
                    self.ema_stream.step_graph_body(
                        self.fast_actor,
                        self.actor_obs_norm,
                        use_ema=True,
                        refresh_reset_pool=bool(refresh_ema_pool),
                    )
                    self.ev_ema_done.record(self.stream_aux)
                self.ev_aux_done.record(self.stream_aux)
            if self.sc_cost is not None:
                main_stream.wait_event(self.ev_sc_done)

        # 3. Direct First-Order Analytic Max-Ent Policy Gradient (Horner-discounted, k = H-1 .. 0)
        gam = self.gamma
        self.fast_actor.pack.zero_grad()
        self.phys_w_sum.zero_()
        self.gq.zero_()
        self.gv.zero_()
        self.gpa_next.zero_()
        self.g_prop.copy_(dc_sum[:, :93]).mul_(gam)
        self.g_anc.copy_(dc_sum[:, 93:102]).mul_(gam)
        self.g_rerr.copy_(dc_sum[:, 102:106]).mul_(gam)
        self.g_mberr.copy_(dc_sum[:, 106 : 106 + BM_MBERR_DIM]).mul_(gam)
        if self.d_hist is not None:
            self.d_hist.zero_()

        gq_tot, gv_tot = sim._get_adj_tot_scratch(w, dev)
        has_sc = self.sc_cost is not None and self._sc_dq_all is not None

        has_fail_pen = self.actor_fail_penalty > 0.0
        has_qtrack = self.w_q_track > 0.0
        q_track_scale = float(self.w_q_track * self.task.max_reward)
        q_track_dz = float(self.q_track_deadzone)
        _inv_tz = (1.0 / float(self.actor_fail_tau_z)) if has_fail_pen else 1.0
        _inv_tg = (1.0 / float(self.actor_fail_tau_g)) if has_fail_pen else 1.0
        _inv_sig_z0 = (1.0 + math.exp(-0.25 * _inv_tz)) if has_fail_pen else 1.0
        _inv_sig_g0 = (1.0 + math.exp(-0.80 * _inv_tg)) if has_fail_pen else 1.0

        for k in range(h - 1, -1, -1):
            _bwd_inject_gr_sc_fail_kernel[(w,)](
                self.bad_all[k].view(torch.uint8),
                rscale_f,
                self._sc_dq_all[k] if (has_sc and self._sc_dq_all is not None) else self._dummy_f32,
                self.q_post[k],
                self._bones_qpos[k, :w],
                self._actor_fail_P_t,
                self.gr_k,
                self.gq,
                0.25,
                0.80,
                _inv_tz,
                _inv_tg,
                _inv_sig_z0,
                _inv_sig_g0,
                q_track_scale,
                q_track_dz,
                HAS_SC=1 if has_sc else 0,
                HAS_FAIL=1 if has_fail_pen else 0,
                HAS_QTRACK=1 if has_qtrack else 0,
                num_warps=2,
            )

            tape_k = sim._get_tape_buf(w, k, dev)
            gmb_ptr = _ptr(self.g_mberr) if k == h - 1 else ctypes.c_void_p(0)
            rq_p = _ptr(self._bones_qpos[k])
            ic_p = _ptr(self._bones_idx_cur)
            rc = sim._lib.g1_launch_step_kin_bm_indexed_v4_bwd(
                ctypes.byref(acfg), ctypes.byref(tcfg), 1,
                _ptr(tape_k), _ptr(self.q_post[k]), _ptr(self.v_post[k]),
                _ptr(self.ctrl_buf[k]), _ptr(self.a_nm_buf[k]), _ptr(self.pa_buf[k]),
                _ptr(self.fric_buf[k]), _ptr(self.com_buf[k]),
                rq_p, _ptr(self._bones_bpos[k]), _ptr(self._bones_bquat[k]),
                _ptr(self._bones_blin[k]), _ptr(self._bones_bang[k]),
                ic_p, _ptr(self._bones_idx_prev), _ptr(self.fresh_buf[k]),
                _ptr(self.gq), _ptr(self.gv), _ptr(self.gr_k),
                _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr), gmb_ptr,
                _ptr(gq_tot), _ptr(gv_tot), _ptr(self.gq_in), _ptr(self.gv_in),
                _ptr(self.gctrl), _ptr(self.ga_bm), _ptr(self.gpa_bm), int(sim.adj_wpb), st,
            )
            if rc != 0:
                raise RuntimeError(f"step_kin_bm_indexed_v4_bwd failed ({rc})")

            bargs = _BwdCtrlRmsArgs(
                num_worlds=w, residual_action=1,
                has_gpa_next=int(k < h - 1), is_last_step=int(k == h - 1),
                do_sob_out=0, do_phys_out=1, write_clip_stats=0,
                action_range=float(self.action_range), kappa=float(self.kappa), gamma=float(gam),
                a_nm=_ptr(self.a_nm_buf[k]), frame_post=ic_p,
                ref_qpos_table=rq_p, gctrl=_ptr(self.gctrl),
                ga_bm=_ptr(self.ga_bm),
                gpa_next=_ptr(self.gpa_next) if (k < h - 1) else ctypes.c_void_p(0),
                term_k=_ptr(self.term_all[k]), done_k=_ptr(self.done_all[k]),
                trunc_k=_ptr(self.trunc_all[k]), bad_k=_ptr(self.bad_all[k]),
                alpha_ptr=_ptr(alpha_f),
                ok_phys=_ptr(self.ok_phys), ok_suffix=ctypes.c_void_p(0),
                ga_out=_ptr(self.ga_k), ga_phys_out=_ptr(self.ga_phys_k),
                sob_ga_out=ctypes.c_void_p(0), sob_valid_out=ctypes.c_void_p(0),
                d_logp_out=_ptr(self.d_logp_k), phys_w_sum=_ptr(self.phys_w_sum),
                clip_stats=ctypes.c_void_p(0),
                row_sq=_ptr(self._v5_row_sq), row_fin_all=_ptr(self._v5_row_fin_all),
                row_fin_phys=_ptr(self._v5_row_fin_phys), accum=_ptr(self._v5_accum),
            )
            rc = sim._lib.g1_launch_bwd_ctrl_rms_v5(ctypes.byref(bargs), st)
            if rc != 0:
                raise RuntimeError(f"bwd_ctrl_rms_v5 failed ({rc})")

            self.fast_actor.sample_bwd(
                self.ga_phys_k, self.d_logp_k, self.eps_buf[k], self.actor_ws[k],
                deterministic=False, do_dw=True, d_obs_out=(self.d_aobs_k if k > 0 else None),
                use_snapshot=False, defer_dw=True, step_idx=k, dw_weight=(gam ** k),
                is_first_deferred=(k == h - 1),
            )

            if k > 0:
                rc = sim._lib.g1_launch_bwd_prop_cotangents_v5(
                    w, self.obs_hist, self.task.actor_obs_dim, 1, 0, float(gam),
                    _ptr(self.done_all[k - 1]),
                    _ptr(self.gq_in), _ptr(self.gv_in), _ptr(self.gpa_bm), _ptr(self.d_aobs_k),
                    _ptr(self.gq), _ptr(self.gv), _ptr(self.gpa_next),
                    _ptr(self.d_hist) if self.d_hist is not None else ctypes.c_void_p(0),
                    _ptr(self.g_prop), _ptr(self.g_anc), _ptr(self.g_rerr),
                    ctypes.c_void_p(0), st,
                )
                if rc != 0:
                    raise RuntimeError(f"bwd_prop_cotangents_v5 failed ({rc})")
                if self.use_pi_body:
                    launch_pi_body_bwd(
                        sim, self.aobs_all[k], self.d_aobs_k, self.g_prop,
                        prop_off=self._pi_prop_off, pi_off=self._pi_body_off,
                        gamma=float(gam), done_prev_u8=self.done_all[k - 1].view(torch.uint8),
                    )

        # Batched H-step Actor dW GEMMs
        self.fast_actor.finalize_batched_dw(horizon=h, deterministic=False)

        # Join concurrent EMA step on stream_aux BEFORE actor Polyak EMA weight update
        if ema_async_active:
            main_stream.wait_event(self.ev_ema_done)
        elif run_ema_stream and self.ema_stream is not None:
            self.ema_stream.step_graph_body(
                self.fast_actor, self.actor_obs_norm, use_ema=True, refresh_reset_pool=bool(refresh_ema_pool)
            )

        w_norm_const = (1.0 - (gam ** h)) / max(1.0 - gam, 1e-8) if gam < 0.999999 else float(h)
        self.phys_valid_out.copy_(self.phys_w_sum / (w_norm_const * float(w)))
        eff_w = (self.phys_w_sum / w_norm_const).clamp_min(1.0)
        # Single-pass norm + combined scale/clip (saves one full 49MB FP32 sweep over g_fp32!)
        gn_raw = torch.linalg.norm(self.fast_actor.pack.g_fp32) / eff_w
        self.phys_gnorm_out.copy_(gn_raw)

        if apply_actor_step:
            bad_a = (~torch.isfinite(gn_raw)) | (self.phys_w_sum < 0.5)
            if self.actor_grad_clip > 0.0:
                clip_s = torch.clamp(self.actor_grad_clip / (gn_raw + 1e-8), max=1.0)
                scale_all = torch.where(bad_a, torch.zeros_like(clip_s), -clip_s / eff_w)
            else:
                scale_all = -1.0 / eff_w
            self.fast_actor.pack.g_fp32.mul_(scale_all)
            self.found_inf_a[0].copy_(bad_a.float())
            self.fast_actor.pack.step(found_inf=self.found_inf_a, do_renorm=True, do_polyak=True)

            self.ent_mean_out[0].copy_(-self.logp_all[:h].mean())
            _temp_decay = int(getattr(self.args, "temp_lr_decay_iters", 0) or 0) or int(self.args.lr_decay_iters)
            _temp_adam_step_kernel[(1,)](
                self.log_temp_t, self.alpha_t, self.ent_mean_out,
                self.temp_m_t, self.temp_v_t, self.temp_step_t,
                self.target_entropy,
                self.args.lr_actor, self.args.lr_actor, self.args.lr_actor_end,
                self.args.lr_warmup_iters, max(_temp_decay, 1),
                num_warps=1,
            )
        else:
            self.fast_actor.pack.g_fp32.mul_(-1.0 / eff_w)

        # 4. Exact Soft-TD(lambda) State-Value Targets & V(s) Updates
        if apply_critic_step:
            if overlap_critic:
                main_stream.wait_event(self.ev_crit_done)

            lam = self.td_lambda
            if h > 1:
                if _vmid_split > 0:
                    assert self.v_ws_mid_a is not None and self.v_ws_mid_b is not None and self.v_mid_pair_buf is not None
                    if not v_mid_overlapped:
                        n_a = (_vmid_split - 1) * w
                        n_b = (h - _vmid_split) * w
                        self.fast_v.forward_values(
                            self.cobs_all[1:_vmid_split].reshape(n_a, -1),
                            None, self.v_ws_mid_a, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, :n_a].copy_(self.v_ws_mid_a.v_out)
                        self.fast_v.forward_values(
                            self.cobs_all[_vmid_split:h].reshape(n_b, -1),
                            None, self.v_ws_mid_b, use_target=True, use_snapshot=overlap_critic,
                        )
                        self.v_mid_pair_buf[:, n_a:].copy_(self.v_ws_mid_b.v_out)
                    vmid_pair_t = self.v_mid_pair_buf
                else:
                    assert self.v_ws_mid is not None
                    if not v_mid_overlapped:
                        self.fast_v.forward_values(
                            self.cobs_all[1:h].reshape((h - 1) * w, -1),
                            None, self.v_ws_mid, use_target=True, use_snapshot=overlap_critic,
                        )
                    vmid_pair_t = self.v_ws_mid.v_out
                fused_td_lambda_scan(
                    self.rew_all[:h], self.term_all[:h].view(torch.uint8),
                    self.done_all[:h].view(torch.uint8), self.trunc_all[:h].view(torch.uint8),
                    self.bad_all[:h].view(torch.uint8),
                    self.v_next_all[:h], self.v_targ_all[:h], self.v_valid_all[:h],
                    rscale=rscale_f, alpha=self.alpha_t, logp_all=self.logp_all[:h],
                    cend_all=None, v_mid_pair=vmid_pair_t, v_H_min=v_H_min,
                    gamma=float(gam), td_lambda=float(lam), v_bound=self.v_bound, write_v_next=True,
                )
            else:
                self.v_next_all[0].copy_(v_H_min)
                fused_td_lambda_scan(
                    self.rew_all[:1], self.term_all[:1].view(torch.uint8),
                    self.done_all[:1].view(torch.uint8), self.trunc_all[:1].view(torch.uint8),
                    self.bad_all[:1].view(torch.uint8),
                    self.v_next_all[:1], self.v_targ_all[:1], self.v_valid_all[:1],
                    rscale=rscale_f, alpha=self.alpha_t, logp_all=self.logp_all[:1],
                    cend_all=None, v_mid_pair=None, v_H_min=None,
                    gamma=float(gam), td_lambda=float(lam), v_bound=self.v_bound, write_v_next=False,
                )

            if not overlap_critic:
                self._push_v_ring()
                self._run_v_updates_from_ring()

        if aux_async_active:
            main_stream.wait_event(self.ev_aux_done)

    def _capture_all_graphs(self, *, warmup_iters: int = 1) -> None:
        """Capture `graph_overlap` main (+ shared-pool EMAStream) CUDA graphs cleanly."""
        dev = self.device
        has_ema = self.ema_stream is not None
        ema_snap = self.ema_stream.snapshot_state() if (has_ema and self.ema_stream is not None) else None

        s_wu = torch.cuda.Stream(device=dev)
        s_wu.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_wu):
            for _ in range(warmup_iters):
                self.rollout_and_bwd(overlap_critic=True, run_ema_stream=False)
            if has_ema:
                self.rollout_and_bwd(overlap_critic=True, run_ema_stream=True, refresh_ema_pool=True)
        torch.cuda.current_stream(dev).wait_stream(s_wu)
        torch.cuda.synchronize(dev)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._cap_stream):
            self.rollout_and_bwd(overlap_critic=True, run_ema_stream=False)
        shared_pool = self._graph.pool()
        if has_ema:
            self._graph_with_ema = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_with_ema, pool=shared_pool, stream=self._cap_stream):
                self.rollout_and_bwd(overlap_critic=True, run_ema_stream=True, refresh_ema_pool=False)
            self._graph_with_ema_ref = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph_with_ema_ref, pool=shared_pool, stream=self._cap_stream):
                self.rollout_and_bwd(overlap_critic=True, run_ema_stream=True, refresh_ema_pool=True)
        else:
            self._graph_with_ema = None
            self._graph_with_ema_ref = None

        torch.cuda.synchronize(dev)
        if ema_snap is not None and self.ema_stream is not None:
            self.ema_stream.restore_state(ema_snap)

    def warmup_and_capture(self) -> float:
        t0 = time.perf_counter()
        for _ in range(2):
            self.rollout_and_bwd(update_norms=True, apply_actor_step=False, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
        torch.cuda.synchronize()
        self._capture_all_graphs(warmup_iters=1)
        return time.perf_counter() - t0

    def switch_stage2_physics(
        self,
        dt: float,
        substeps: int,
        max_iters: int,
        new_horizon: int = 0,
        new_v_updates: int = 0,
    ) -> float:
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        self._graph = None
        self._graph_with_ema = None
        self._graph_with_ema_ref = None
        old_h = self.h
        if new_v_updates > 0 and new_v_updates != self.v_updates:
            assert new_v_updates <= self.v_updates_max, f"new_v_updates={new_v_updates} > v_updates_max={self.v_updates_max}"
            self.v_updates = int(new_v_updates)
        if new_horizon > 0 and new_horizon != old_h:
            new_h = int(new_horizon)
            assert new_h <= self.h_max, f"stage2_horizon={new_h} > h_max={self.h_max}"
            self.q_buf[new_h].copy_(self.q_buf[old_h])
            self.v_buf[new_h].copy_(self.v_buf[old_h])
            self.ws_buf[new_h].copy_(self.ws_buf[old_h])
            self.pa_buf[new_h].copy_(self.pa_buf[old_h])
            self.frame_buf[new_h].copy_(self.frame_buf[old_h])
            self.ep_buf[new_h].copy_(self.ep_buf[old_h])
            self.fresh_buf[new_h].copy_(self.fresh_buf[old_h])
            self.fric_buf[new_h].copy_(self.fric_buf[old_h])
            self.enc_buf[new_h].copy_(self.enc_buf[old_h])
            self.com_buf[new_h].copy_(self.com_buf[old_h])
            self.hist_buf[new_h].copy_(self.hist_buf[old_h])
            self.aobs_all[new_h].copy_(self.aobs_all[old_h])
            self.cobs_all[new_h].copy_(self.cobs_all[old_h])
            self.h = new_h
            self.norm_stride = max(self.h // 4, 1)
            self._init_vmid_workspaces(self.h)
            self._init_v_ring(self.h)

        phys_changed = (
            abs(float(dt) - float(self._task_kw_base["dt"])) > 1e-9
            or int(substeps) != int(self._task_kw_base["substeps"])
            or int(max_iters) != int(self._task_kw_base["max_iterations"])
        )
        if phys_changed:
            kw = dict(self._task_kw_base)
            kw["dt"] = float(dt)
            kw["substeps"] = int(substeps)
            kw["max_iterations"] = int(max_iters)
            self._task_kw_base = dict(kw)
            self.sim = G1TaskEngine(self.w, max_horizon=self.h, **kw)
            self.sim.warmup()
            self.bones_lib.bind_engine(self.sim)
            for k in range(self.h):
                self.sim._get_tape_buf(self.w, k, self.device)
            self.sim._get_adj_tot_scratch(self.w, self.device)
            if self.ema_stream is not None:
                self.ema_stream.switch_physics(dt, substeps, max_iters)
        if new_horizon > 0 and new_horizon != old_h:
            self.rollout_and_bwd(update_norms=True, apply_actor_step=True, apply_critic_step=True, overlap_critic=False)
            self.env_steps += self.w * self.h
            torch.cuda.synchronize()
        self._capture_all_graphs(warmup_iters=1)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def step_iter(self, it_num: int | None = None) -> None:
        ema_active = bool(self.ema_stream is not None and self.ema_stream.active)
        if ema_active and self._graph_with_ema is not None:
            do_ref = (self._ema_ref_cnt % 4) == 0
            self._ema_ref_cnt += 1
            if do_ref and self._graph_with_ema_ref is not None:
                self._graph_with_ema_ref.replay()
            else:
                if do_ref and self.ema_stream is not None:
                    self.ema_stream._refresh_reset_pool()
                self._graph_with_ema.replay()
        else:
            assert self._graph is not None
            self._graph.replay()
        self.env_steps += self.w * self.h
        self.actor_updates += 1
        self.critic_updates += self.v_updates

    def save_checkpoint(
        self,
        path: Path,
        *,
        it_num: int,
        train_wall_s: float,
        compile_s: float,
        compact: bool = False,
        process_start_epoch: float | None = None,
    ) -> tuple[Path, float]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        peak_vram_gb = round(torch.cuda.max_memory_allocated(self.device) / 1e9, 3)
        actor_arch = self.actor_mod.arch_config()
        cfg_meta: dict[str, Any] = {
            "algo": "symsapo",
            "norm_type": "ln",
            "actor_act": "silu",
            "critic_act": "silu",
            "critic_arch": "simba",
            "actor_num_blocks": int(actor_arch["actor_num_blocks"]),
            "critic_num_blocks": int(self.args.critic_blocks),
            "actor_hidden": int(actor_arch["actor_hidden"]),
            "critic_hidden": int(self.args.critic_hidden),
            "actor_hidden_dims": actor_arch["actor_hidden_dims"],
            "goal_dim": int(actor_arch["goal_dim"]),
            "goal_enc_dim": int(actor_arch["goal_enc_dim"]),
            "goal_enc_hidden": actor_arch["goal_enc_hidden"],
            "actor_mean_scale": float(self.args.actor_mean_scale),
            "log_std_min": float(self.args.log_std_min),
            "log_std_max": float(self.args.log_std_max),
            "action_head_beta": float(actor_arch["action_head_beta"]),
            "critic_dist": str(self.critic_dist),
            "goal_offsets": list(self.goal_offsets) if self.goal_offsets is not None else None,
            "root_anchor_mode": str(self.root_anchor_mode),
            "bare_sim": bool(self.bare_sim),
            "use_pi_body": bool(self.use_pi_body),
            "pi_body_dim": int(self.pi_body_dim),
            "actor_arch": actor_arch,
        }
        payload: dict[str, Any] = {
            "iter": int(it_num),
            "updates": int(self.critic_updates),
            "actor_updates": int(self.actor_updates),
            "env_steps": int(self.env_steps),
            "wall_s": float(train_wall_s),
            "train_wall_s": float(train_wall_s),
            "compile_s": float(compile_s),
            "process_to_ckpt_est_s": round(time.time() - process_start_epoch, 3) if process_start_epoch is not None else None,
            "peak_vram_gb": float(peak_vram_gb),
            "actor_arch": actor_arch,
            "cfg": cfg_meta,
            "args": vars(self.args),
            "actor": self.actor_mod.state_dict(),
            "eval_actor": self.eval_actor_mod.state_dict() if self.eval_actor_mod is not None else None,
            "actor_obs_norm": self.actor_obs_norm.state_dict(),
            "log_temp": float(self.log_temp_t.item()),
        }
        critic_bytes = sum(par.numel() * par.element_size() for par in self.v_mod.parameters())
        save_critic = (not compact) or (
            bool(self.save_critic_in_wall_ckpt)
            if self.save_critic_in_wall_ckpt is not None
            else (critic_bytes < 15 * 1024 * 1024)
        )
        if save_critic:
            payload["critic"] = self.v_mod.state_dict()
            payload["critic_obs_norm"] = self.critic_obs_norm.state_dict()
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(p)
        try:
            dir_fd = os.open(str(p.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
        return p, time.time()

    def update_reset_push_scale(self, current_iter: int, act_iter: int) -> float:
        if self.reset_push_ramp_iters <= 0:
            scale = 1.0
        else:
            prog = min(max(float(int(current_iter) - int(act_iter)) / float(self.reset_push_ramp_iters), 0.0), 1.0)
            scale = self.reset_push_init_scale + (1.0 - self.reset_push_init_scale) * prog
        self._reset_push_scale_t.fill_(float(scale))
        return float(scale)

    def read_metrics(self) -> dict[str, float | int]:
        torch.cuda.synchronize()
        return {
            "rew_mean": float(self.rew_mean_out.item()),
            "term_rate": float(self.term_rate_out.item()),
            "v_loss": float(self.v_loss_out[0].item()),
            "v_mean": float(self.v_mean_out[0].item()),
            "entropy": float(self.ent_mean_out[0].item()),
            "alpha": float(self.alpha_t[0].item()),
            "phys_gnorm": float(self.phys_gnorm_out.item()),
            "phys_valid_frac": float(self.phys_valid_out.item()),
            "sc_cost": float(self.sc_cost_mean_out.item()) if self.sc_cost is not None else 0.0,
            "critic_updates_done": int(self.fast_v.pack.step_t[0].item()),
            "lr_actor": float(self.fast_actor.pack.current_lr()),
            "lr_critic": float(self.fast_v.pack.current_lr()),
            "horizon": int(self.h),
            "v_updates": int(self.v_updates),
        }
