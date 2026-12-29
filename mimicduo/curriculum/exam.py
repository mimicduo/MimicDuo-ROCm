"""Real-Physics Full/Incremental Library Exam (`BonesFastExam`) + Sym-Hadamard Fast Exam Actors.

Sweeps BONES-SEED clips in native G1CUDA physics (4x5ms, zero noise, nominal friction, frame 0) using
bucketed shared-pool CUDA Graphs, zero per-step `.nonzero()` syncs, name-based zero-split mirror
sharding (`build_mirror_clip_groups`), exact `swept_this_round` coverage masks, and opt-in SO(3)
root orientation exceedance tracking (`> 57 deg`).
"""
from __future__ import annotations

import ctypes
import time
from typing import Any

import torch

from mimicduo.data.bones_motion import _repeat_interleave_1d

from mimicduo.curriculum.failure_curriculum import (
    CARRY_SLOTS,
    COS_HALF_STRICT_ORI,
    RealPhysicsCarryBank,
    _hash_u32_dev,
    build_mirror_clip_groups,
)
from mimicduo.curriculum.oracle_branch import OracleStatePool
from mimicduo.data.motion import BIN_SIZE
from mimicduo.engine.sim import G1_NQ, G1_NU, G1_NV, _ptr
from mimicduo.engine.task_ops import BM_ANCHOR_DIM, BM_NUM_BODIES, BM_PROPRIO_DIM, BM_ROOT_ERR_DIM, G1TaskEngine
from mimicduo.nn.pi_body import PI_BODY_DIM, launch_pi_body_fwd

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:
    # K3.6: Fused BonesFastExam Kernels (Zero Per-Step .nonzero()!)
    # ========================================================================

    @triton.jit
    def _exam_head_action_to_ctrl_kernel(
        F_CUR_ptr,
        END_CUR_ptr,
        RAW_MM_ptr,      # [W, 29] bf16/fp32 (h @ mean_w^T)
        MEAN_BIAS_ptr,   # [29] fp32
        REF_ptr,         # [N_FRAMES, 71] fp16/fp32
        ALPHA_ptr,       # [29] fp32
        Q0_ptr,          # [29] fp32
        CTRL_LO_ptr,     # [29] fp32
        CTRL_HI_ptr,     # [29] fp32
        PRIOR_C_ptr,     # [29] fp32
        OUT_F_NEXT_ptr,
        OUT_A_NM_ptr,
        OUT_CTRL_ptr,
        MEAN_SCALE,
        HEAD_BETA,
        ACTION_RANGE,
        RESIDUAL_ACTION: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
    ):
        w = tl.program_id(0).to(tl.int64)
        f_cur = tl.load(F_CUR_ptr + w)
        e_cur = tl.load(END_CUR_ptr + w)
        f_next = tl.minimum(f_cur + 1, e_cur)
        tl.store(OUT_F_NEXT_ptr + w, f_next)

        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        raw = tl.load(RAW_MM_ptr + w * 29 + o32, mask=m29, other=0.0).to(tl.float32)
        mb = tl.load(MEAN_BIAS_ptr + o32, mask=m29, other=0.0)
        mean = raw * MEAN_SCALE + mb
        if HEAD_BETA == 1.0:
            a_sq = mean
        else:
            e2 = tl.exp(-2.0 * tl.abs(mean))
            t_abs = (1.0 - e2) / (1.0 + e2)
            th = tl.where(mean >= 0.0, t_abs, -t_abs)
            if HEAD_BETA == 0.0:
                a_sq = th
            else:
                a_sq = (1.0 - HEAD_BETA) * th + HEAD_BETA * mean
        a_nm = a_sq * ACTION_RANGE
        fn64 = f_next.to(tl.int64)
        if HAS_PRIOR:
            ref_qd = tl.load(REF_ptr + fn64 * 71 + 42 + o32, mask=m29, other=0.0).to(tl.float32)
            a_nm = a_nm + ref_qd * tl.load(PRIOR_C_ptr + o32, mask=m29, other=0.0)
        tl.store(OUT_A_NM_ptr + w * 29 + o32, a_nm, mask=m29)

        if RESIDUAL_ACTION:
            base_q = tl.load(REF_ptr + fn64 * 71 + 7 + o32, mask=m29, other=0.0).to(tl.float32)
        else:
            base_q = tl.load(Q0_ptr + o32, mask=m29, other=0.0)
        alpha = tl.load(ALPHA_ptr + o32, mask=m29, other=0.0)
        lo = tl.load(CTRL_LO_ptr + o32, mask=m29, other=-1.0e9)
        hi = tl.load(CTRL_HI_ptr + o32, mask=m29, other=1.0e9)
        ctrl = tl.minimum(tl.maximum(base_q + alpha * a_nm, lo), hi)
        tl.store(OUT_CTRL_ptr + w * 29 + o32, ctrl, mask=m29)

    @triton.jit
    def _exam_step_bookkeeping_kernel(
        # Step counter on GPU [1] int32
        STEP_IDX_ptr,
        # Post-step physics & kinematics
        Q_N_ptr,          # [W, 36] fp32
        V_N_ptr,          # [W, 35] fp32
        WS_N_ptr,         # [W, 35] fp32
        A_NM_ptr,         # [W, 29] fp32
        XPOS_N_ptr,       # [W, 32, 3] fp32
        PROP_N_ptr,       # [W, 93] fp32
        ANC_N_ptr,        # [W, ANC_STRIDE] fp32 (anc6 at offset 3..9)
        GL_N_ptr,         # [W, GOAL_DIM] fp32/bf16
        REF_QP_ptr,       # [W, 36] fp32
        REF_BP_ptr,       # [W, 14, 3] fp32
        BM_LINK_IDS_ptr,  # [14] int32
        # Live slot state (updated in-place)
        F_CUR_ptr,        # [W] int32
        F_NEXT_ptr,       # [W] int32
        END_CUR_ptr,      # [W] int32
        SLOT_CLIP_ptr,    # [W] int32 (clip_id of slot)
        Q_CUR_ptr,        # [W, 36] fp32
        V_CUR_ptr,        # [W, 35] fp32
        WS_CUR_ptr,       # [W, 35] fp32
        PA_CUR_ptr,       # [W, 29] fp32
        AOBS_ptr,         # [W, AOBS_DIM] fp32 or bf16 (first H_HIST*93 IS obs_hist!)
        SPEAK_ptr,        # [W] fp32
        SDANGER_ptr,      # [W] fp32
        SBODY_ptr,        # [W] fp32
        SPF_ptr,          # [W] int64
        SFF_ptr,          # [W] int32
        SORI_ptr,         # [W] int32 (SO(3) root orientation exceedance step counter)
        DONE_ptr,         # [W] uint8
        ACTIVE_ptr,       # [W] uint8
        # BONES geometry + bin_peak
        CLIP_ID_ptr,
        STARTS_ptr,
        CBOFF_ptr,
        BIN_PEAK_I32_ptr, # [N_BINS] int32 view of non-negative fp32 bin_peak!
        # Carry bank coordination
        CAP_BIN_ptr,      # [W] int32 (-1 if inactive)
        CARRY_WIN_ptr,    # [CARRY_SLOTS] int32
        # Checkpoint ring for OracleStatePool
        CK_Q_ptr,         # [W, CK_SLOTS, 36] fp32
        CK_V_ptr,         # [W, CK_SLOTS, 35] fp32
        CK_PA_ptr,        # [W, CK_SLOTS, 29] fp32
        CK_F_ptr,         # [W, CK_SLOTS] int32
        CK_CLIP_ptr,      # [W, CK_SLOTS] int32
        CK_VALID_ptr,     # [W, CK_SLOTS] uint8
        CK_HIST_ptr,      # [W, CK_SLOTS, H_HIST*93] fp16
        # OracleStatePool atomic push outputs
        POOL_EPTR_ptr,
        POOL_EDELTA_ptr,
        POOL_HPTR_ptr,
        POOL_HDELTA_ptr,
        POOL_Q_ptr,
        POOL_V_ptr,
        POOL_PA_ptr,
        POOL_F_ptr,
        POOL_CLIP_ptr,
        POOL_HARD_ptr,
        POOL_HHIST_ptr,
        POOL_HIST_ptr,
        EX_HARD_CNT_ptr,  # [1] int32
        EX_CARRY_CNT_ptr, # [1] int32
        ROUND_SEED_ptr,   # [1] int32
        ORACLE_CARRY_PROB,
        ORACLE_LEAD_MIN,
        ORACLE_LEAD_MAX,
        # Compile-time constants
        H_HIST: tl.constexpr,
        HIST_DIM: tl.constexpr,
        OBS_ORI_HIST: tl.constexpr,
        GOAL_DIM: tl.constexpr,
        AOBS_DIM: tl.constexpr,
        ANC_STRIDE: tl.constexpr,
        BODY_EVERY: tl.constexpr,
        CK_STRIDE: tl.constexpr,
        CK_SLOTS: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        CARRY_MASK: tl.constexpr,
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
        USE_ORACLE_HIST: tl.constexpr,
        COPY_GOAL: tl.constexpr,
        TRACK_ORI_BAD: tl.constexpr,
        COS_HALF_ORI: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        active = tl.load(ACTIVE_ptr + w64) != 0
        done_old = tl.load(DONE_ptr + w64) != 0
        if (not active) | done_old:
            if HAS_CARRY:
                tl.store(CAP_BIN_ptr + w64, tl.full((), -1, tl.int32))
            return

        step = tl.load(STEP_IDX_ptr)

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        qn = tl.load(Q_N_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        vn = tl.load(V_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        wsn = tl.load(WS_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float32)
        anm = tl.load(A_NM_ptr + w64 * 29 + o32, mask=m29, other=0.0).to(tl.float32)

        q_bad = tl.sum(tl.where(m36, (~((qn == qn) & (tl.abs(qn) < 1.0e38))).to(tl.int32), 0), axis=0)
        v_bad = tl.sum(tl.where(m35, (~((vn == vn) & (tl.abs(vn) < 1.0e38))).to(tl.int32), 0), axis=0)
        nonfin = (q_bad + v_bad) != 0

        # Scalar root components for exact termination margin
        qz = tl.load(Q_N_ptr + w64 * 36 + 2)
        qx = tl.load(Q_N_ptr + w64 * 36 + 3)
        qy = tl.load(Q_N_ptr + w64 * 36 + 4)
        rqz = tl.load(REF_QP_ptr + w64 * 36 + 2)
        rqx = tl.load(REF_QP_ptr + w64 * 36 + 3)
        rqy = tl.load(REF_QP_ptr + w64 * 36 + 4)

        dz = tl.abs(rqz - qz)
        rzz_sim = 1.0 - 2.0 * (qx * qx + qy * qy)
        rzz_ref = 1.0 - 2.0 * (rqx * rqx + rqy * rqy)
        dtilt = tl.abs(rzz_ref - rzz_sim)
        m_raw = tl.maximum(dz * 4.0, dtilt * 1.25)
        m = tl.where(nonfin, 1.0, m_raw)
        m_c = tl.minimum(tl.maximum(m, 0.0), 1.0)
        fell_now = (m > 1.0) | nonfin
        m_danger = tl.where(fell_now, tl.maximum(m, 1.0), m)

        f_cur = tl.load(F_CUR_ptr + w64)
        f_next = tl.load(F_NEXT_ptr + w64)
        end_cur = tl.load(END_CUR_ptr + w64)

        sp_old = tl.load(SPEAK_ptr + w64)
        if m_c > sp_old:
            tl.store(SPF_ptr + w64, f_next.to(tl.int64))
            tl.store(SPEAK_ptr + w64, m_c)
        sd_old = tl.load(SDANGER_ptr + w64)
        if m_danger > sd_old:
            tl.store(SDANGER_ptr + w64, m_danger)
        sff_old = tl.load(SFF_ptr + w64)
        if fell_now & (sff_old < 0):
            tl.store(SFF_ptr + w64, f_next)

        if TRACK_ORI_BAD:
            qzz_o = tl.load(Q_N_ptr + w64 * 36 + 5)
            qw_o = tl.load(Q_N_ptr + w64 * 36 + 6)
            rqzz_o = tl.load(REF_QP_ptr + w64 * 36 + 5)
            rqw_o = tl.load(REF_QP_ptr + w64 * 36 + 6)
            q_dot = tl.abs(qx * rqx + qy * rqy + qzz_o * rqzz_o + qw_o * rqw_o)
            nq_o = tl.sqrt(tl.maximum(qx * qx + qy * qy + qzz_o * qzz_o + qw_o * qw_o, 1.0e-12))
            nrq_o = tl.sqrt(tl.maximum(rqx * rqx + rqy * rqy + rqzz_o * rqzz_o + rqw_o * rqw_o, 1.0e-12))
            ori_bad_now = nonfin | ((q_dot / (nq_o * nrq_o)) < COS_HALF_ORI)
            if ori_bad_now:
                tl.store(SORI_ptr + w64, tl.load(SORI_ptr + w64) + 1)

        # Anchored 14-body RMS position error every BODY_EVERY steps (exact in-register!)
        if (step % BODY_EVERY) == 0:
            if nonfin:
                berr = tl.full((), 1.0, tl.float32)
            else:
                px = tl.load(Q_N_ptr + w64 * 36 + 0)
                py = tl.load(Q_N_ptr + w64 * 36 + 1)
                qzz = tl.load(Q_N_ptr + w64 * 36 + 5)
                qw = tl.load(Q_N_ptr + w64 * 36 + 6)
                fx = 1.0 - 2.0 * (qy * qy + qzz * qzz)
                fy = 2.0 * (qx * qy + qw * qzz)
                inv_n1 = 1.0 / tl.sqrt(fx * fx + fy * fy + 1.0e-9)
                c1 = fx * inv_n1
                s1 = fy * inv_n1

                rpx = tl.load(REF_QP_ptr + w64 * 36 + 0)
                rpy = tl.load(REF_QP_ptr + w64 * 36 + 1)
                rqzz = tl.load(REF_QP_ptr + w64 * 36 + 5)
                rqw = tl.load(REF_QP_ptr + w64 * 36 + 6)
                rfx = 1.0 - 2.0 * (rqy * rqy + rqzz * rqzz)
                rfy = 2.0 * (rqx * rqy + rqw * rqzz)
                inv_n2 = 1.0 / tl.sqrt(rfx * rfx + rfy * rfy + 1.0e-9)
                c2 = rfx * inv_n2
                s2 = rfy * inv_n2

                cd = c1 * c2 + s1 * s2
                sd = s1 * c2 - c1 * s2

                o16 = tl.arange(0, 16)
                m14 = o16 < 14
                lids = tl.load(BM_LINK_IDS_ptr + o16, mask=m14, other=0).to(tl.int64)
                xp_base = w64 * 96 + lids * 3
                xp_x = tl.load(XPOS_N_ptr + xp_base + 0, mask=m14, other=0.0)
                xp_y = tl.load(XPOS_N_ptr + xp_base + 1, mask=m14, other=0.0)
                xp_z = tl.load(XPOS_N_ptr + xp_base + 2, mask=m14, other=0.0)

                rb_base = w64 * 42 + o16.to(tl.int64) * 3
                rb_x = tl.load(REF_BP_ptr + rb_base + 0, mask=m14, other=0.0) - rpx
                rb_y = tl.load(REF_BP_ptr + rb_base + 1, mask=m14, other=0.0) - rpy
                rb_z = tl.load(REF_BP_ptr + rb_base + 2, mask=m14, other=0.0)  # rel_z + rp_z = rb_z_orig!
                ex = (cd * rb_x - sd * rb_y + px) - xp_x
                ey = (sd * rb_x + cd * rb_y + py) - xp_y
                ez = rb_z - xp_z
                sq_sum = tl.sum(tl.where(m14, ex * ex + ey * ey + ez * ez, 0.0), axis=0)
                berr = tl.sqrt(sq_sum * (1.0 / 14.0))
            sb_old = tl.load(SBODY_ptr + w64)
            if berr > sb_old:
                tl.store(SBODY_ptr + w64, berr)

        # Bin peak update (exact non-negative FP32 atomic max via int32 bitcast!)
        c_cur = tl.load(CLIP_ID_ptr + f_cur.to(tl.int64)).to(tl.int64)
        c_next = tl.load(CLIP_ID_ptr + f_next.to(tl.int64)).to(tl.int64)
        b_cur = tl.load(CBOFF_ptr + c_cur) + (f_cur - tl.load(STARTS_ptr + c_cur)) // BIN_SIZE_C
        b_next = tl.load(CBOFF_ptr + c_next) + (f_next - tl.load(STARTS_ptr + c_next)) // BIN_SIZE_C
        tl.atomic_max(BIN_PEAK_I32_ptr + b_next.to(tl.int64), m_c.to(tl.int32, bitcast=True))

        end_now = f_next >= end_cur
        cap_bin = (b_next != b_cur) & (~fell_now) & (~end_now)
        if HAS_CARRY:
            tl.store(CAP_BIN_ptr + w64, tl.where(cap_bin, b_next, -1))
            if cap_bin:
                tl.atomic_max(CARRY_WIN_ptr + (b_next & CARRY_MASK).to(tl.int64), w)

        # Zero-sync pre-failure checkpoint push directly into OracleStatePool on fall!
        clip_w = tl.load(SLOT_CLIP_ptr + w64)
        h_off: tl.constexpr = H_HIST * HIST_DIM
        if HAS_ORACLE:
            if fell_now:
                hptr_base = tl.load(POOL_HPTR_ptr)
                has_win = tl.full((), 0, tl.int1)
                best_fb_age = tl.full((), -1, tl.int32)
                best_fb_s = tl.full((), 0, tl.int32)
                for s in tl.static_range(0, CK_SLOTS):
                    ck_idx = w64 * CK_SLOTS + s
                    ck_v = tl.load(CK_VALID_ptr + ck_idx) != 0
                    ck_c = tl.load(CK_CLIP_ptr + ck_idx)
                    ck_f = tl.load(CK_F_ptr + ck_idx)
                    age = f_next - ck_f
                    ok = ck_v & (ck_c == clip_w) & (age >= 1)
                    in_w = ok & (age >= ORACLE_LEAD_MIN) & (age <= ORACLE_LEAD_MAX)
                    has_win = has_win | in_w
                    better_fb = ok & (age > best_fb_age)
                    best_fb_age = tl.where(better_fb, age, best_fb_age)
                    best_fb_s = tl.where(better_fb, s, best_fb_s)

                for s in tl.static_range(0, CK_SLOTS):
                    ck_idx = w64 * CK_SLOTS + s
                    ck_v = tl.load(CK_VALID_ptr + ck_idx) != 0
                    ck_c = tl.load(CK_CLIP_ptr + ck_idx)
                    ck_f = tl.load(CK_F_ptr + ck_idx)
                    age = f_next - ck_f
                    ok = ck_v & (ck_c == clip_w) & (age >= 1)
                    in_w = ok & (age >= ORACLE_LEAD_MIN) & (age <= ORACLE_LEAD_MAX)
                    sel = tl.where(has_win, in_w, (best_fb_age >= 0) & (s == best_fb_s))
                    if sel:
                        ticket = tl.atomic_add(POOL_HDELTA_ptr, 1).to(tl.int64)
                        dst = EASY_CAP + ((hptr_base + ticket) % HARD_CAP)
                        tl.store(POOL_Q_ptr + dst * 36 + o64, tl.load(CK_Q_ptr + ck_idx * 36 + o64, mask=m36, other=0.0), mask=m36)
                        tl.store(POOL_V_ptr + dst * 35 + o64, tl.load(CK_V_ptr + ck_idx * 35 + o64, mask=m35, other=0.0).to(POOL_V_ptr.dtype.element_ty), mask=m35)
                        tl.store(POOL_PA_ptr + dst * 29 + o32, tl.load(CK_PA_ptr + ck_idx * 29 + o32, mask=m29, other=0.0).to(POOL_PA_ptr.dtype.element_ty), mask=m29)
                        tl.store(POOL_F_ptr + dst, ck_f)
                        tl.store(POOL_CLIP_ptr + dst, ck_c)
                        tl.store(POOL_HARD_ptr + dst, tl.full((), 1, tl.uint8))
                        tl.store(POOL_HHIST_ptr + dst, tl.full((), 1 if USE_ORACLE_HIST else 0, tl.uint8))
                        if USE_ORACLE_HIST:
                            src_h = ck_idx * h_off
                            dst_h = dst * h_off
                            for off in tl.static_range(0, h_off, BLOCK_G):
                                idx = off + tl.arange(0, BLOCK_G)
                                mh = idx < h_off
                                tl.store(POOL_HIST_ptr + dst_h + idx, tl.load(CK_HIST_ptr + src_h + idx, mask=mh, other=0.0), mask=mh)
                        tl.atomic_add(EX_HARD_CNT_ptr, 1)

        done_new = fell_now | end_now
        tl.store(DONE_ptr + w64, done_new.to(tl.uint8))

        # Update live state
        rq_vec = tl.load(REF_QP_ptr + w64 * 36 + o64, mask=m36, other=0.0).to(tl.float32)
        q_save = tl.where(nonfin, rq_vec, qn)
        v_save = tl.where(nonfin, 0.0, vn)
        ws_save = tl.where(nonfin, 0.0, wsn)
        tl.store(Q_CUR_ptr + w64 * 36 + o64, q_save, mask=m36)
        tl.store(V_CUR_ptr + w64 * 35 + o64, v_save, mask=m35)
        tl.store(WS_CUR_ptr + w64 * 35 + o64, ws_save, mask=m35)
        tl.store(PA_CUR_ptr + w64 * 29 + o32, anm, mask=m29)
        tl.store(F_CUR_ptr + w64, f_next)

        # In-place shift obs_hist directly inside AOBS_ptr (ZERO 55MB clone, ZERO 61MB copy!)
        o128 = tl.arange(0, 128)
        m93 = o128 < 93
        m_hd = o128 < HIST_DIM
        aobs_base = w64 * AOBS_DIM
        for j in tl.static_range(0, H_HIST - 1):
            h_next = tl.load(AOBS_ptr + aobs_base + (j + 1) * HIST_DIM + o128, mask=m_hd, other=0.0)
            tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, h_next, mask=m_hd)
        p_new = tl.load(PROP_N_ptr + w64 * 93 + o128, mask=m93, other=0.0).to(AOBS_ptr.dtype.element_ty)
        tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + o128, p_new, mask=m93)

        o8 = tl.arange(0, 8)
        m6 = o8 < 6
        anc6 = tl.load(ANC_N_ptr + w64 * ANC_STRIDE + 3 + o8, mask=m6, other=0.0).to(AOBS_ptr.dtype.element_ty)
        if OBS_ORI_HIST:
            tl.store(AOBS_ptr + aobs_base + (H_HIST - 1) * HIST_DIM + 93 + o8, anc6, mask=m6)
        else:
            tl.store(AOBS_ptr + aobs_base + h_off + o8, anc6, mask=m6)
        g_off_rel: tl.constexpr = AOBS_DIM - GOAL_DIM

        if COPY_GOAL:
            g_base = aobs_base + g_off_rel
            for off in tl.static_range(0, GOAL_DIM, BLOCK_G):
                idx = off + tl.arange(0, BLOCK_G)
                mg = idx < GOAL_DIM
                gv = tl.load(GL_N_ptr + w64 * GOAL_DIM + idx, mask=mg, other=0.0).to(AOBS_ptr.dtype.element_ty)
                tl.store(AOBS_ptr + g_base + idx, gv, mask=mg)

        # Zero-sync subsampled carried-state push into OracleStatePool (reads post-step shifted hist!)
        if HAS_ORACLE:
            r_seed = tl.load(ROUND_SEED_ptr).to(tl.int64)
            u = _hash_u32_dev(w64, step.to(tl.int64), r_seed)
            u_f = (u & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            need_carry_push = cap_bin & (u_f < ORACLE_CARRY_PROB)
            need_ckpt_write = (((step + 1) % CK_STRIDE) == 0) & (~done_new)
            if need_carry_push | need_ckpt_write:
                tl.debug_barrier()

            if need_carry_push:
                eptr_base = tl.load(POOL_EPTR_ptr)
                ticket = tl.atomic_add(POOL_EDELTA_ptr, 1).to(tl.int64)
                dst = (eptr_base + ticket) % EASY_CAP
                tl.store(POOL_Q_ptr + dst * 36 + o64, q_save, mask=m36)
                tl.store(POOL_V_ptr + dst * 35 + o64, v_save.to(POOL_V_ptr.dtype.element_ty), mask=m35)
                tl.store(POOL_PA_ptr + dst * 29 + o32, anm.to(POOL_PA_ptr.dtype.element_ty), mask=m29)
                tl.store(POOL_F_ptr + dst, f_next)
                tl.store(POOL_CLIP_ptr + dst, clip_w)
                tl.store(POOL_HARD_ptr + dst, tl.full((), 0, tl.uint8))
                tl.store(POOL_HHIST_ptr + dst, tl.full((), 1 if USE_ORACLE_HIST else 0, tl.uint8))
                if USE_ORACLE_HIST:
                    dst_h = dst * h_off
                    for off in tl.static_range(0, h_off, BLOCK_G):
                        idx = off + tl.arange(0, BLOCK_G)
                        mh = idx < h_off
                        hv = tl.load(AOBS_ptr + aobs_base + idx, mask=mh, other=0.0).to(tl.float32)
                        hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                        tl.store(POOL_HIST_ptr + dst_h + idx, hv, mask=mh)
                tl.atomic_add(EX_CARRY_CNT_ptr, 1)

            if need_ckpt_write:
                ck_s = ((step + 1) // CK_STRIDE) % CK_SLOTS
                ck_idx = w64 * CK_SLOTS + ck_s.to(tl.int64)
                tl.store(CK_Q_ptr + ck_idx * 36 + o64, q_save, mask=m36)
                tl.store(CK_V_ptr + ck_idx * 35 + o64, v_save, mask=m35)
                tl.store(CK_PA_ptr + ck_idx * 29 + o32, anm, mask=m29)
                tl.store(CK_F_ptr + ck_idx, f_next)
                tl.store(CK_CLIP_ptr + ck_idx, clip_w)
                tl.store(CK_VALID_ptr + ck_idx, tl.full((), 1, tl.uint8))
                if USE_ORACLE_HIST:
                    dst_ck = ck_idx * h_off
                    for off in tl.static_range(0, h_off, BLOCK_G):
                        idx = off + tl.arange(0, BLOCK_G)
                        mh = idx < h_off
                        hv = tl.load(AOBS_ptr + aobs_base + idx, mask=mh, other=0.0).to(tl.float32)
                        hv = tl.minimum(tl.maximum(hv, -65000.0), 65000.0).to(tl.float16)
                        tl.store(CK_HIST_ptr + dst_ck + idx, hv, mask=mh)

    @triton.jit
    def _exam_carry_commit_kernel(
        CAP_BIN_ptr,
        CARRY_WIN_ptr,
        Q_N_ptr,
        V_N_ptr,
        A_NM_ptr,
        F_NEXT_ptr,
        CB_P_ptr,
        CB_STATE_ptr,
        CB_F_ptr,
        CB_B_ptr,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        b = tl.load(CAP_BIN_ptr + w64)
        if b < 0:
            return
        slot = (b & CARRY_MASK).to(tl.int64)
        if tl.load(CARRY_WIN_ptr + slot) != w:
            return
        o64 = tl.arange(0, 64)
        m3 = o64 < 3
        m33 = o64 < 33
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        tl.store(CB_P_ptr + slot * 3 + o64, tl.load(Q_N_ptr + w64 * 36 + o64, mask=m3, other=0.0), mask=m3)
        st_base = slot * 97
        tl.store(CB_STATE_ptr + st_base + o64, tl.load(Q_N_ptr + w64 * 36 + 3 + o64, mask=m33, other=0.0).to(tl.float16), mask=m33)
        tl.store(CB_STATE_ptr + st_base + 33 + o64, tl.load(V_N_ptr + w64 * 35 + o64, mask=m35, other=0.0).to(tl.float16), mask=m35)
        tl.store(CB_STATE_ptr + st_base + 68 + o32, tl.load(A_NM_ptr + w64 * 29 + o32, mask=m29, other=0.0).to(tl.float16), mask=m29)
        tl.store(CB_F_ptr + slot, tl.load(F_NEXT_ptr + w64))
        tl.store(CB_B_ptr + slot, b)
        # Reset carry winner slot right after committing so zero full-array clear is needed next step!
        tl.store(CARRY_WIN_ptr + slot, tl.full((), -1, tl.int32))

    @triton.jit
    def _exam_step_commit_kernel(
        STEP_IDX_ptr,
        EASY_DELTA_ptr,
        HARD_DELTA_ptr,
        EASY_PTR_ptr,
        EASY_CNT_ptr,
        EASY_TOT_ptr,
        HARD_PTR_ptr,
        HARD_CNT_ptr,
        HARD_TOT_ptr,
        EASY_CAP: tl.constexpr,
        HARD_CAP: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
    ):
        tl.store(STEP_IDX_ptr, tl.load(STEP_IDX_ptr) + 1)
        if HAS_ORACLE:
            dn_e = tl.load(EASY_DELTA_ptr).to(tl.int64)
            dn_h = tl.load(HARD_DELTA_ptr).to(tl.int64)
            if dn_e > 0:
                tl.store(EASY_PTR_ptr, (tl.load(EASY_PTR_ptr) + dn_e) % EASY_CAP)
                tl.store(EASY_CNT_ptr, tl.minimum(tl.load(EASY_CNT_ptr) + dn_e, EASY_CAP))
                tl.store(EASY_TOT_ptr, tl.load(EASY_TOT_ptr) + dn_e)
                tl.store(EASY_DELTA_ptr, tl.full((), 0, tl.int32))
            if dn_h > 0:
                tl.store(HARD_PTR_ptr, (tl.load(HARD_PTR_ptr) + dn_h) % HARD_CAP)
                tl.store(HARD_CNT_ptr, tl.minimum(tl.load(HARD_CNT_ptr) + dn_h, HARD_CAP))
                tl.store(HARD_TOT_ptr, tl.load(HARD_TOT_ptr) + dn_h)
                tl.store(HARD_DELTA_ptr, tl.full((), 0, tl.int32))

    @triton.jit
    def _exam_collect_fin_kernel(
        FIN_ptr,           # [N_FIN] int64 slot indices
        SLOT_CLIP_ptr,     # [W] int32 clip ids
        SPEAK_ptr,         # [W] fp32 (>= 0)
        SDANGER_ptr,       # [W] fp32 (>= 0)
        SBODY_ptr,         # [W] fp32 (>= 0)
        SFF_ptr,           # [W] int32 (-1 if passed)
        SORI_ptr,          # [W] int32 SO(3) exceedance steps
        CLIP_RISK_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        CLIP_DANG_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        CLIP_BODY_I32_ptr, # [N_CLIPS] int32 view of non-negative fp32
        FF_MIN_ptr,        # [N_CLIPS] int32
        CLIP_ORI_BAD_ptr,  # [N_CLIPS] int32
        N_FIN,
        TRACK_ORI_BAD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_FIN
        idx = tl.load(FIN_ptr + offs, mask=m, other=0).to(tl.int64)
        c = tl.load(SLOT_CLIP_ptr + idx, mask=m, other=0).to(tl.int64)
        sp = tl.maximum(tl.load(SPEAK_ptr + idx, mask=m, other=0.0), 0.0)
        sd = tl.maximum(tl.load(SDANGER_ptr + idx, mask=m, other=0.0), 0.0)
        sb = tl.maximum(tl.load(SBODY_ptr + idx, mask=m, other=0.0), 0.0)
        ff = tl.load(SFF_ptr + idx, mask=m, other=-1)
        tl.atomic_max(CLIP_RISK_I32_ptr + c, sp.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_max(CLIP_DANG_I32_ptr + c, sd.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_max(CLIP_BODY_I32_ptr + c, sb.to(tl.int32, bitcast=True), mask=m)
        tl.atomic_min(FF_MIN_ptr + c, ff, mask=m & (ff >= 0))
        if TRACK_ORI_BAD:
            sori = tl.load(SORI_ptr + idx, mask=m, other=0)
            tl.atomic_add(CLIP_ORI_BAD_ptr + c, sori, mask=m & (sori > 0))

    @triton.jit
    def _exam_peak_frame_fin_kernel(
        FIN_ptr,           # [N_FIN] int64 slot indices
        SLOT_CLIP_ptr,     # [W] int32 clip ids
        SPEAK_ptr,         # [W] fp32
        SPF_ptr,           # [W] int64
        CLIP_RISK_ptr,     # [N_CLIPS] fp32
        PEAK_FRAME_ptr,    # [N_CLIPS] int64
        N_FIN,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N_FIN
        idx = tl.load(FIN_ptr + offs, mask=m, other=0).to(tl.int64)
        c = tl.load(SLOT_CLIP_ptr + idx, mask=m, other=0).to(tl.int64)
        sp = tl.load(SPEAK_ptr + idx, mask=m, other=0.0)
        cr = tl.load(CLIP_RISK_ptr + c, mask=m, other=0.0)
        pf = tl.load(SPF_ptr + idx, mask=m, other=0)
        tl.store(PEAK_FRAME_ptr + c, pf, mask=m & (sp >= cr))

    @triton.jit
    def _exam_refill_scatter_kernel(
        IDS_ptr,          # [TAKE] int64 destination slot ids (unused if DIRECT_SEQ=1)
        F0_ptr,           # [TAKE] int32 start frames
        END0_ptr,         # [TAKE] int32 end frames
        CLIP0_ptr,        # [TAKE] int32 clip ids
        Q0_ptr,           # [TAKE, 36] fp32
        V0_ptr,           # [TAKE, 35] fp32
        PROP0_ptr,        # [TAKE, 93] fp32
        ANC0_ptr,         # [TAKE, ANC_STRIDE] fp32 (anc6 at offset 3..9)
        GL0_ptr,          # [TAKE, GOAL_DIM] fp32/bf16
        # Destination live slot buffers
        F_CUR_ptr,
        END_CUR_ptr,
        SLOT_CLIP_ptr,
        Q_CUR_ptr,
        V_CUR_ptr,
        WS_CUR_ptr,
        PA_CUR_ptr,
        AOBS_ptr,
        SPEAK_ptr,
        SDANGER_ptr,
        SBODY_ptr,
        SPF_ptr,
        SFF_ptr,
        SORI_ptr,
        DONE_ptr,
        # Optional Oracle checkpoint ring buffers
        CK_Q_ptr,
        CK_V_ptr,
        CK_PA_ptr,
        CK_F_ptr,
        CK_CLIP_ptr,
        CK_VALID_ptr,
        CK_HIST_ptr,
        H_HIST: tl.constexpr,
        HIST_DIM: tl.constexpr,
        OBS_ORI_HIST: tl.constexpr,
        GOAL_DIM: tl.constexpr,
        AOBS_DIM: tl.constexpr,
        ANC_STRIDE: tl.constexpr,
        CK_SLOTS: tl.constexpr,
        HAS_ORACLE: tl.constexpr,
        USE_ORACLE_HIST: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        i = tl.program_id(0).to(tl.int64)
        dst = tl.load(IDS_ptr + i).to(tl.int64)

        f0 = tl.load(F0_ptr + i)
        e0 = tl.load(END0_ptr + i)
        c0 = tl.load(CLIP0_ptr + i)
        tl.store(F_CUR_ptr + dst, f0)
        tl.store(END_CUR_ptr + dst, e0)
        tl.store(SLOT_CLIP_ptr + dst, c0)
        tl.store(SPEAK_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SDANGER_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SBODY_ptr + dst, tl.full((), 0.0, tl.float32))
        tl.store(SPF_ptr + dst, f0.to(tl.int64))
        tl.store(SFF_ptr + dst, tl.full((), -1, tl.int32))
        tl.store(SORI_ptr + dst, tl.full((), 0, tl.int32))
        tl.store(DONE_ptr + dst, tl.full((), 0, tl.uint8))

        o64 = tl.arange(0, 64)
        m36 = o64 < 36
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29
        q0 = tl.load(Q0_ptr + i * 36 + o64, mask=m36, other=0.0)
        v0 = tl.load(V0_ptr + i * 35 + o64, mask=m35, other=0.0)
        z35 = tl.zeros((64,), dtype=tl.float32)
        z29 = tl.zeros((32,), dtype=tl.float32)
        tl.store(Q_CUR_ptr + dst * 36 + o64, q0, mask=m36)
        tl.store(V_CUR_ptr + dst * 35 + o64, v0, mask=m35)
        tl.store(WS_CUR_ptr + dst * 35 + o64, z35, mask=m35)
        tl.store(PA_CUR_ptr + dst * 29 + o32, z29, mask=m29)

        # Tile obs history + anc6 + goal directly into AOBS_ptr[dst]
        o128 = tl.arange(0, 128)
        m93 = o128 < 93
        p0 = tl.load(PROP0_ptr + i * 93 + o128, mask=m93, other=0.0)
        o8 = tl.arange(0, 8)
        m6 = o8 < 6
        a6 = tl.load(ANC0_ptr + i * ANC_STRIDE + 3 + o8, mask=m6, other=0.0)

        h_off: tl.constexpr = H_HIST * HIST_DIM
        aobs_base = dst * AOBS_DIM
        p0_out = p0.to(AOBS_ptr.dtype.element_ty)
        a6_out = a6.to(AOBS_ptr.dtype.element_ty)
        for j in range(0, H_HIST):
            tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + o128, p0_out, mask=m93)
            if OBS_ORI_HIST:
                tl.store(AOBS_ptr + aobs_base + j * HIST_DIM + 93 + o8, a6_out, mask=m6)
        if not OBS_ORI_HIST:
            tl.store(AOBS_ptr + aobs_base + h_off + o8, a6_out, mask=m6)
        g_off_rel: tl.constexpr = AOBS_DIM - GOAL_DIM

        g_base = aobs_base + g_off_rel
        for off in range(0, GOAL_DIM, BLOCK_G):
            idx = off + tl.arange(0, BLOCK_G)
            mg = idx < GOAL_DIM
            gv = tl.load(GL0_ptr + i * GOAL_DIM + idx, mask=mg, other=0.0).to(AOBS_ptr.dtype.element_ty)
            tl.store(AOBS_ptr + g_base + idx, gv, mask=mg)

        if HAS_ORACLE:
            for s_idx in range(0, CK_SLOTS):
                tl.store(CK_VALID_ptr + dst * CK_SLOTS + s_idx, tl.where(s_idx == 0, 1, 0).to(tl.uint8))
            ck0 = dst * CK_SLOTS
            tl.store(CK_Q_ptr + ck0 * 36 + o64, q0, mask=m36)
            tl.store(CK_V_ptr + ck0 * 35 + o64, v0, mask=m35)
            tl.store(CK_PA_ptr + ck0 * 29 + o32, z29, mask=m29)
            tl.store(CK_F_ptr + ck0, f0)
            tl.store(CK_CLIP_ptr + ck0, c0)
            if USE_ORACLE_HIST:
                p0_h = tl.minimum(tl.maximum(p0, -65000.0), 65000.0).to(tl.float16)
                a6_h = tl.minimum(tl.maximum(a6, -65000.0), 65000.0).to(tl.float16)
                ck_hbase = ck0 * h_off
                for j in range(0, H_HIST):
                    tl.store(CK_HIST_ptr + ck_hbase + j * HIST_DIM + o128, p0_h, mask=m93)
                    if OBS_ORI_HIST:
                        tl.store(CK_HIST_ptr + ck_hbase + j * HIST_DIM + 93 + o8, a6_h, mask=m6)




class _ExamSymFastActor:
    """Exact 2x Half-Width Sym-Hadamard BF16 Exam Actor.

    Uses `FastActor`'s exact `SymEigenBasis` & `Sym-Hadamard` weight layout to cut Exam neural
    FLOPs 2.0x in BF16 (exact math identity). Fixed-address buffers keep all bucketed Exam CUDA
    graphs valid across rounds.
    """

    @staticmethod
    def can_accelerate(fast_actor: Any | None) -> bool:
        return bool(
            _HAS_TRITON
            and fast_actor is not None
            and getattr(fast_actor, "use_sym_fast_gemm", False)
            and getattr(fast_actor, "is_pyramid", False)
            and getattr(fast_actor, "has_goal_enc", False)
            and getattr(fast_actor, "_trunk_basis", None) is not None
            and getattr(fast_actor, "_goal_basis", None) is not None
            and len(getattr(fast_actor, "_ge_idx", ())) > 0
        )

    @staticmethod
    def arch_signature(fast_actor: Any, W: int) -> tuple[Any, ...]:
        return (
            "sym_exam_bf16",
            int(W),
            int(fast_actor.in_dim),
            int(fast_actor.trunk_in_dim),
            int(fast_actor.goal_dim),
            int(fast_actor.goal_enc_dim),
            tuple(int(d) for d in fast_actor.goal_enc_hidden),
            tuple(int(d) for d in (fast_actor.hidden_dims or ())),
            int(fast_actor.a_dim),
        )

    def __init__(self, fast_actor: Any, W: int, device: torch.device):
        from mimicduo.nn.sym_fast_ops import (
            fused_goal_tanh_emb_rms_sym_fwd,
            fused_obs_norm_split_ge_rms_sym_fwd,
            unit_ln_fwd_sym,
            unit_rms_fwd_sym_to_primal,
        )

        self._fn_split_ge = fused_obs_norm_split_ge_rms_sym_fwd
        self._fn_gt_emb = fused_goal_tanh_emb_rms_sym_fwd
        self._fn_uln = unit_ln_fwd_sym
        self._fn_post_rms = unit_rms_fwd_sym_to_primal

        self.W = int(W)
        self.device = device
        self.sig = self.arch_signature(fast_actor, W)
        self.tb = fast_actor._trunk_basis
        self.gb = fast_actor._goal_basis
        self.prop_dim = int(fast_actor.prop_dim)
        self.direct_dim = int(fast_actor.direct_dim)
        self.goal_dim = int(fast_actor.goal_dim)
        self.goal_enc_dim = int(fast_actor.goal_enc_dim)
        self.trunk_in_dim = int(fast_actor.trunk_in_dim)
        self.hidden_dims = tuple(int(d) for d in fast_actor.hidden_dims)
        self.goal_enc_hidden = tuple(int(d) for d in fast_actor.goal_enc_hidden)
        self.a_dim = int(fast_actor.a_dim)
        self.has_obs_norm = True  # fused directly inside _fn_split_ge!

        # Fixed-address inference buffers (1D-backed slices -> 100% contiguous [2, M, d//2] for EVERY bucket M <= W!)
        self.x_in = torch.empty((W, self.trunk_in_dim), dtype=torch.bfloat16, device=device)
        self.g_x_in = torch.empty((W, self.goal_dim), dtype=torch.bfloat16, device=device)
        self.g_in_p = torch.empty((W, self.gb.d_plus_pad), dtype=torch.bfloat16, device=device)
        self.g_in_m = torch.empty((W, self.gb.d_minus_pad), dtype=torch.bfloat16, device=device)
        self.g_in_r = torch.empty((W,), dtype=torch.float32, device=device)
        self._g_z_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.goal_enc_hidden]
        self._g_a_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.goal_enc_hidden]
        self._z_raw_flat = torch.empty((2 * W * (self.goal_enc_dim // 2),), dtype=torch.bfloat16, device=device)
        self.z_fp32 = torch.empty((W, self.goal_enc_dim), dtype=torch.float32, device=device)

        self.x_p = torch.empty((W, self.tb.d_plus_pad), dtype=torch.bfloat16, device=device)
        self.x_m = torch.empty((W, self.tb.d_minus_pad), dtype=torch.bfloat16, device=device)
        self.emb_r = torch.empty((W,), dtype=torch.float32, device=device)
        self._p_z_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.hidden_dims]
        self._p_a_flat = [torch.empty((2 * W * (d // 2),), dtype=torch.bfloat16, device=device) for d in self.hidden_dims]
        self.h_post = torch.empty((W, self.hidden_dims[-1]), dtype=torch.bfloat16, device=device)
        self.raw_out_buf = torch.empty((W, self.a_dim), dtype=torch.bfloat16, device=device)
        self.mean_w = torch.empty((self.hidden_dims[-1], self.a_dim), dtype=torch.bfloat16, device=device)
        self.mean_bias = torch.empty((self.a_dim,), dtype=torch.float32, device=device)
        self.mean_scale = float(fast_actor.mean_scale)
        self.action_head_beta = float(fast_actor.action_head_beta)

        self._fa = fast_actor
        self._obs_norm: Any | None = None
        self.sync_weights(fast_actor, obs_norm=fast_actor.obs_norm)

    @torch.no_grad()
    def sync_weights(self, fast_actor: Any, obs_norm: Any | None = None) -> None:
        self._fa = fast_actor
        self._obs_norm = obs_norm if obs_norm is not None else fast_actor.obs_norm
        w32 = fast_actor.pack.param_views_fp32
        w16 = fast_actor.pack.param_views_bf16
        self.mean_w.copy_(w16[fast_actor._i_mean_w].t())
        self.mean_bias.copy_(w32[fast_actor._i_mean_b])
        self.mean_scale = float(fast_actor.mean_scale)
        self.action_head_beta = float(fast_actor.action_head_beta)

    @torch.no_grad()
    def forward_raw_mean(self, x_in: torch.Tensor) -> torch.Tensor:
        M = int(x_in.shape[0])
        fa = self._fa
        w32 = fa.pack.param_views_fp32
        self._fn_split_ge(
            x_in,
            self._obs_norm,
            w32[fa._i_ge_in_w],
            self.gb,
            self.x_in[:M],
            self.g_x_in[:M],
            self.g_in_p[:M],
            self.g_in_m[:M],
            self.g_in_r[:M],
            prop_dim=self.prop_dim,
            direct_dim=self.direct_dim,
            goal_dim=self.goal_dim,
            trunk_in_dim=self.trunk_in_dim,
        )
        g_z0 = self._g_z_flat[0][: 2 * M * (self.goal_enc_hidden[0] // 2)].view(2, M, self.goal_enc_hidden[0] // 2)
        g_a_prev = self._g_a_flat[0][: 2 * M * (self.goal_enc_hidden[0] // 2)].view(2, M, self.goal_enc_hidden[0] // 2)
        torch.mm(self.g_in_p[:M], fa._ge0_wp.t(), out=g_z0[0])
        torch.mm(self.g_in_m[:M], fa._ge0_wm.t(), out=g_z0[1])
        ge0 = fa._ge_idx[0]
        self._fn_uln(g_z0, w32[ge0["ln_w"]], w32[ge0["ln_b"]], g_a_prev, None, None, act_silu=True)
        for i in range(1, len(fa._ge_idx)):
            ge = fa._ge_idx[i]
            hd = self.goal_enc_hidden[i] // 2
            g_zi = self._g_z_flat[i][: 2 * M * hd].view(2, M, hd)
            g_ai = self._g_a_flat[i][: 2 * M * hd].view(2, M, hd)
            torch.bmm(g_a_prev, fa._ge_w_pm[i - 1].transpose(1, 2), out=g_zi)
            self._fn_uln(g_zi, w32[ge["ln_w"]], w32[ge["ln_b"]], g_ai, None, None, act_silu=True)
            g_a_prev = g_ai
        z_raw_pm = self._z_raw_flat[: 2 * M * (self.goal_enc_dim // 2)].view(2, M, self.goal_enc_dim // 2)
        torch.bmm(g_a_prev, fa._ge_out_w_pm.transpose(1, 2), out=z_raw_pm)
        self._fn_gt_emb(
            z_raw_pm,
            w32[fa._i_ge_out_b],
            w32[fa._i_emb_ln_w],
            self.tb,
            self.z_fp32[:M],
            self.x_in[:M],
            self.x_p[:M],
            self.x_m[:M],
            self.emb_r[:M],
            prop_dim=self.direct_dim,
            z_dim=self.goal_enc_dim,
            trunk_in_dim=self.trunk_in_dim,
        )

        hd0 = self.hidden_dims[0] // 2
        pz0 = self._p_z_flat[0][: 2 * M * hd0].view(2, M, hd0)
        torch.mm(self.x_p[:M], fa._emb_wp.t(), out=pz0[0])
        torch.mm(self.x_m[:M], fa._emb_wm.t(), out=pz0[1])
        pa_cur = self._p_a_flat[0][: 2 * M * hd0].view(2, M, hd0)
        self._fn_uln(pz0, w32[fa._i_emb_act_ln_w], w32[fa._i_emb_act_ln_b], pa_cur, None, None, act_silu=True)
        for k, pi in enumerate(fa._pyr_idx):
            hd_next = self.hidden_dims[k + 1] // 2
            pz_next = self._p_z_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
            pa_next = self._p_a_flat[k + 1][: 2 * M * hd_next].view(2, M, hd_next)
            torch.bmm(pa_cur, fa._pyr_w_pm[k].transpose(1, 2), out=pz_next)
            self._fn_uln(pz_next, w32[pi["ln_w"]], w32[pi["ln_b"]], pa_next, None, None, act_silu=True)
            pa_cur = pa_next

        self._fn_post_rms(pa_cur, w32[fa._i_post_w], self.h_post[:M], self.emb_r[:M])
        raw = self.raw_out_buf[:M]
        torch.mm(self.h_post[:M], self.mean_w, out=raw)
        return raw


class BonesFastExam:
    """Real-physics full-129,487-clip exam using G1CUDA (4x5ms, zero noise, nominal friction, frame 0)."""

    def __init__(
        self,
        bones_lib: Any,
        task: Any,
        *,
        width: int = 16384,
        dt: float = 0.005,
        substeps: int = 4,
        max_iters: int = 12,
        floor_friction: float = 1.0,
        model_path: str | Any = None,
        residual_action: bool = True,
        action_range: float = 2.0,
        obs_hist: int = 5,
        goal_steps: int = 4,
        refill_every: int = 8,
        body_every: int = 4,
        segment: int = 0,
        runup: int = 0,
        # Incremental margin-filtered real-physics exam (100% backwards-compatible defaults!)
        incremental: bool = False,
        near_thresh: float = 0.35,
        rot_period: int = 8,
        first_frac: float = 1.0,
        reexam_include_mirror: bool = True,
        legacy_idx_shard: bool = False,
        track_ori_bad: bool = False,
        anchor_pelvis: bool | None = None,
    ):
        self.lib = bones_lib
        self.task = task
        self.device = bones_lib.device
        self.width = int(width)
        self.residual_action = bool(residual_action)
        self.action_range = float(action_range)
        self.obs_hist = int(obs_hist)
        self.goal_steps = int(goal_steps)
        self.anchor_pelvis = bool(
            getattr(task, "anchor_pelvis", True) if anchor_pelvis is None else anchor_pelvis
        )
        self.hist_frame_dim = BM_PROPRIO_DIM
        self.goal_frame_dim = 68
        self.use_pi_body = bool(getattr(task, "use_pi_body", False))
        self.pi_body_dim = PI_BODY_DIM if self.use_pi_body else 0
        self.prop_off = (self.obs_hist - 1) * self.hist_frame_dim
        self.pi_off = self.obs_hist * self.hist_frame_dim + 6
        self.refill_every = int(refill_every)
        self.body_every = int(body_every)
        self.segment = int(segment)
        self.runup = int(runup)
        self.incremental = bool(incremental)
        self.near_thresh = float(near_thresh)
        self.rot_period = max(int(rot_period), 1)
        self.first_frac = float(min(max(first_frac, 0.05), 1.0))
        self.first_k_slices = 1 if self.first_frac >= 0.999 else max(2, int(round(1.0 / self.first_frac)))
        self.reexam_include_mirror = bool(reexam_include_mirror)
        self.legacy_idx_shard = bool(legacy_idx_shard)
        self.track_ori_bad = bool(track_ori_bad)
        self.exam_round: int = 0
        self._clip_group_id: torch.Tensor | None = None
        self._clip_twin: torch.Tensor | None = None
        self._n_mirror_groups: int = 0

        sim_kw: dict[str, Any] = dict(
            max_horizon=0,
            substeps=substeps,
            dt=dt,
            max_iterations=max_iters,
            solver_tol=1e-4,
            floor_friction=float(floor_friction),
            use_implicit_stiffness=True,
            warm_start=True,
            clamp_mode=1,
            device=self.device,
            model_path=model_path,
            residual_action=residual_action,
            action_rate_setpoint=True,
            tp_w=0.0,
            anchor_pelvis=self.anchor_pelvis,
        )
        self.sim = G1TaskEngine(self.width, **sim_kw)
        self.sim.warmup()

        dev = self.device
        n_clips = int(bones_lib.n_clips)
        n_bins = int(bones_lib.n_bins)
        self.alpha = task.action_scale.to(dev).float()
        self.q0 = task.q0.to(dev).float()
        self.ctrl_lo = task.ctrl_lo.to(dev).float()
        self.ctrl_hi = task.ctrl_hi.to(dev).float()
        self.bm_link_ids = task.bm_link_ids.to(dev).long()
        self.bm_link_ids_i32 = self.bm_link_ids.to(torch.int32).contiguous()
        self.prior_vel_coeff = torch.zeros_like(self.alpha)  # [29]
        self.aobs_dim = int(task.actor_obs_dim)
        self._use_triton: bool = bool(_HAS_TRITON and dev.type == "cuda")

        # Persistent per-clip running exam state for incremental margin-filtered sweeps (~2 MB VRAM!)
        self.clip_danger_ratio = torch.full((n_clips,), -1.0, dtype=torch.float32, device=dev)
        self.clip_seen = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        self.fail_frame = torch.full((n_clips,), -1, dtype=torch.int32, device=dev)
        self._pers_clip_risk = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        self._pers_clip_body_peak = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
        self._pers_peak_frame = bones_lib.starts_i32.clone().long()
        self._pers_bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
        self._pers_clip_ori_bad = torch.zeros((n_clips,), dtype=torch.int32, device=dev)
        self._ensure_mirror_groups()

        # Lazily allocated fixed-address exam workspace & cached refill_every-step CUDA graph
        self._ws_cache: dict[str, Any] | None = None
        self._default_fast_actor: Any | None = None
        self._sym_fast_actor_cache: _ExamSymFastActor | None = None
        self._exam_graph: torch.cuda.CUDAGraph | None = None
        self._exam_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._exam_buckets: list[int] = []
        self._exam_graph_key: tuple[Any, ...] | None = None
        self._exam_mat_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
        )
        self._ev_fnext: torch.cuda.Event | None = torch.cuda.Event() if dev.type == "cuda" else None
        self._ev_mat_done: torch.cuda.Event | None = torch.cuda.Event() if dev.type == "cuda" else None
        self._carry_winner = torch.full((CARRY_SLOTS,), -1, dtype=torch.int32, device=dev)
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._dummy_f16 = torch.zeros((1,), dtype=torch.float16, device=dev)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

    def _get_exam_workspace(self, W: int, ck_slots: int, use_bf16_actor: bool, has_oracle: bool, use_oracle_hist: bool) -> dict[str, Any]:
        """Lazily allocate fixed-address GPU workspace for width `W` (enables zero-alloc CUDA-Graph Exam!)."""
        dev = self.device
        # Keep aobs_buf & m_goal strictly FP32 so obs_norm & history shifting match eager reference bit-for-bit!
        aobs_dt = torch.float32
        n_bins = int(self.lib.n_bins)
        if (
            self._ws_cache is not None
            and self._ws_cache["W"] == W
            and self._ws_cache["aobs_dt"] == aobs_dt
            and self._ws_cache["ck_slots"] >= ck_slots
            and (not has_oracle or self._ws_cache["ck_q"] is not None)
            and (not use_oracle_hist or self._ws_cache["ck_hist"] is not None)
        ):
            return self._ws_cache

        from mimicduo.engine.sim import G1_NUM_LINKS

        self._exam_graph = None
        self._exam_graphs = {}
        self._exam_buckets = []
        self._exam_graph_key = None
        ws: dict[str, Any] = {
            "W": W,
            "aobs_dt": aobs_dt,
            "ck_slots": ck_slots,
            "q_cur": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "v_cur": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "ws_cur": torch.zeros((W, G1_NV), dtype=torch.float32, device=dev),
            "pa_cur": torch.zeros((W, G1_NU), dtype=torch.float32, device=dev),
            "f_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "f_next": torch.zeros((W,), dtype=torch.int32, device=dev),
            "end_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "slot_clip_cur": torch.zeros((W,), dtype=torch.int32, device=dev),
            "aobs_buf": torch.empty((W, self.aobs_dim), dtype=aobs_dt, device=dev),
            "a_nm_buf": torch.empty((W, G1_NU), dtype=torch.float32, device=dev),
            "ctrl_buf": torch.empty((W, G1_NU), dtype=torch.float32, device=dev),
            # Fixed-address physics step outputs (zero alloc!)
            "q_n": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "v_n": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "ws_n": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "xpos_n": torch.empty((W, G1_NUM_LINKS, 3), dtype=torch.float32, device=dev),
            "xquat_n": torch.empty((W, G1_NUM_LINKS, 4), dtype=torch.float32, device=dev),
            "cvel_n": torch.empty((W, G1_NUM_LINKS, 6), dtype=torch.float32, device=dev),
            # Materialization & kin_bm scratch
            "m_qpos": torch.empty((W, G1_NQ), dtype=torch.float32, device=dev),
            "m_qvel": torch.empty((W, G1_NV), dtype=torch.float32, device=dev),
            "m_bpos": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_bquat": torch.empty((W, BM_NUM_BODIES, 4), dtype=torch.float32, device=dev),
            "m_blin": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_bang": torch.empty((W, BM_NUM_BODIES, 3), dtype=torch.float32, device=dev),
            "m_goal": torch.empty((W, self.goal_steps * self.goal_frame_dim), dtype=aobs_dt, device=dev),
            "zero_eb": torch.zeros((W, G1_NU), dtype=torch.float32, device=dev),
            "zero_u8": torch.zeros((W,), dtype=torch.uint8, device=dev),
            "idx_iota": torch.arange(W, dtype=torch.int32, device=dev),
            "out_rew": torch.empty((W,), dtype=torch.float32, device=dev),
            "out_term": torch.empty((W,), dtype=torch.float32, device=dev),
            "out_prop": torch.empty((W, BM_PROPRIO_DIM), dtype=torch.float32, device=dev),
            "out_anc": torch.empty((W, BM_ANCHOR_DIM), dtype=torch.float32, device=dev),
            "out_rerr": torch.empty((W, BM_ROOT_ERR_DIM), dtype=torch.float32, device=dev),
            # Per-slot tracking
            "speak": torch.zeros((W,), dtype=torch.float32, device=dev),
            "sdanger": torch.zeros((W,), dtype=torch.float32, device=dev),
            "sbody": torch.zeros((W,), dtype=torch.float32, device=dev),
            "spf": torch.zeros((W,), dtype=torch.int64, device=dev),
            "sff": torch.full((W,), -1, dtype=torch.int32, device=dev),
            "sori": torch.zeros((W,), dtype=torch.int32, device=dev),
            "done": torch.zeros((W,), dtype=torch.bool, device=dev),
            "active": torch.zeros((W,), dtype=torch.bool, device=dev),
            "cap_bin": torch.full((W,), -1, dtype=torch.int32, device=dev),
            # Fixed-address bin_peak & GPU counters
            "bin_peak": torch.zeros((n_bins,), dtype=torch.float32, device=dev),
            "step_idx_t": torch.zeros((1,), dtype=torch.int32, device=dev),
            "round_seed_t": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ex_hard_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ex_carry_cnt": torch.zeros((1,), dtype=torch.int32, device=dev),
            "ck_q": torch.empty((W, ck_slots, G1_NQ), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_v": torch.empty((W, ck_slots, G1_NV), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_pa": torch.empty((W, ck_slots, G1_NU), dtype=torch.float32, device=dev) if has_oracle else None,
            "ck_f": torch.zeros((W, ck_slots), dtype=torch.int32, device=dev) if has_oracle else None,
            "ck_clip": torch.full((W, ck_slots), -1, dtype=torch.int32, device=dev) if has_oracle else None,
            "ck_valid": torch.zeros((W, ck_slots), dtype=torch.bool, device=dev) if has_oracle else None,
            "ck_hist": (
                torch.empty((W, ck_slots, self.obs_hist, self.hist_frame_dim), dtype=torch.float16, device=dev)
                if (has_oracle and use_oracle_hist)
                else None
            ),
        }
        # Ensure scom scratch is pre-allocated before any CUDA graph capture
        self.sim._get_scom_scratch(W, dev)
        self._ws_cache = ws
        return ws

    def _ensure_mirror_groups(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build/return cached real name-mapped mirror group IDs and twin indices on GPU."""
        gid = getattr(self, "_clip_group_id", None)
        twin = getattr(self, "_clip_twin", None)
        n_clips = int(self.lib.n_clips)
        if gid is not None and twin is not None and int(gid.numel()) == n_clips:
            return gid, twin
        dev = self.device
        names = getattr(self.lib, "names", None)
        if names is not None and len(names) == n_clips:
            groups, gid_np, twin_np = build_mirror_clip_groups(list(names))
            self._n_mirror_groups = len(groups)
            gid = torch.from_numpy(gid_np).to(dev)
            twin = torch.from_numpy(twin_np).to(dev)
        else:
            # Minimal fallback for synthetic mocks without `.names`
            all_c = torch.arange(n_clips, dtype=torch.int64, device=dev)
            gid = all_c // 2
            twin = (all_c ^ 1).clamp_max(max(n_clips - 1, 0))
            self._n_mirror_groups = int(gid.max().item()) + 1 if n_clips > 0 else 0
        self._clip_group_id = gid
        self._clip_twin = twin
        return gid, twin

    @torch.no_grad()
    def reset_exam_state(self) -> None:
        """Reset persistent running danger ratio, failure frames, SO(3) exceedance counts, and exam round counter."""
        self.exam_round = 0
        self.clip_danger_ratio.fill_(-1.0)
        self.clip_seen.fill_(False)
        self.fail_frame.fill_(-1)
        self._pers_clip_risk.zero_()
        self._pers_clip_body_peak.zero_()
        self._pers_peak_frame.copy_(self.lib.starts_i32.long())
        self._pers_bin_peak.zero_()
        if hasattr(self, "_pers_clip_ori_bad"):
            self._pers_clip_ori_bad.zero_()

    @torch.no_grad()
    def select_clips_for_round(
        self,
        round_idx: int | None = None,
        *,
        incremental: bool | None = None,
        force_full: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Select clip indices to sweep for `round_idx`.

        Uses real `_M` suffix name-based mirror groups (`build_mirror_clip_groups`) so mirror pairs
        are NEVER split across shards (`0` split pairs) and unpaired singletons form their own groups.
        When `reexam_include_mirror=True` (default), re-examining a flagged dangerous clip also includes
        its mirror twin. Set `legacy_idx_shard=True` only to reproduce commit 6290208 bit-for-bit.
        """
        dev = self.device
        n_clips = int(self.lib.n_clips)
        r = self.exam_round if round_idx is None else int(round_idx)
        use_inc = self.incremental if incremental is None else bool(incremental)
        all_clips = torch.arange(n_clips, dtype=torch.int64, device=dev)
        if (not use_inc) or force_full:
            return all_clips, False

        legacy = bool(getattr(self, "legacy_idx_shard", False))
        inc_mirror = bool(getattr(self, "reexam_include_mirror", True))
        if legacy:
            danger_mask = self.clip_danger_ratio >= self.near_thresh
            if self.first_k_slices > 1 and (r == 0 or (not bool(self.clip_seen.all().item()))):
                k_sl = self.first_k_slices
                slice_mask = ((all_clips // 2) % k_sl) == (r % k_sl)
                if r == 0:
                    todo = all_clips[slice_mask]
                    return (todo, False) if todo.numel() > 0 else (all_clips, False)
                todo = all_clips[slice_mask | danger_mask]
                return (todo, True) if todo.numel() > 0 else (all_clips, True)
            if (r == 0) or (not bool(self.clip_seen.all().item())):
                return all_clips, False
            todo_mask = danger_mask | ((all_clips % self.rot_period) == (r % self.rot_period))
            todo = all_clips[todo_mask]
            return (todo, True) if todo.numel() > 0 else (all_clips, False)

        group_id, twin = self._ensure_mirror_groups()
        danger_mask = self.clip_danger_ratio >= self.near_thresh
        if inc_mirror and bool(danger_mask.any().item()):
            danger_mask = danger_mask | danger_mask[twin]

        if self.first_k_slices > 1 and (r == 0 or (not bool(self.clip_seen.all().item()))):
            k_sl = self.first_k_slices
            slice_mask = (group_id % k_sl) == (r % k_sl)
            if r == 0:
                todo = all_clips[slice_mask]
                return (todo, False) if todo.numel() > 0 else (all_clips, False)
            todo = all_clips[slice_mask | danger_mask]
            return (todo, True) if todo.numel() > 0 else (all_clips, True)
        if (r == 0) or (not bool(self.clip_seen.all().item())):
            return all_clips, False
        todo_mask = danger_mask | ((group_id % self.rot_period) == (r % self.rot_period))
        todo = all_clips[todo_mask]
        if todo.numel() == 0:
            return all_clips, False
        return todo, True

    @torch.no_grad()
    def run_exam(
        self,
        actor_mod: Any,
        obs_norm: Any | None,
        *,
        carry_bank: RealPhysicsCarryBank | None = None,
        oracle_pool: OracleStatePool | None = None,
        oracle_lead_min: int = 5,
        oracle_lead_max: int = 25,
        oracle_carry_target: int = 16384,
        use_bf16_actor: bool = True,
        incremental: bool | None = None,
        force_full: bool = False,
        fast_actor: Any | None = None,
    ) -> dict[str, Any]:
        """Run full or incremental margin-filtered real-physics exam in G1CUDA.

        Returns peak risk, body_peak, bin_peak, peak_frame, running `clip_danger_ratio`,
        exact per-clip `fail_frame` (`-1` if passed, else first real failure frame),
        and sweep metadata (`exam_round`, `n_swept_clips`, `incremental`).

        When `oracle_pool` is provided, also harvests:
          1. Exact real-physics pre-failure window states `[t_fail - oracle_lead_max .. t_fail - oracle_lead_min]`
             (with exact multi-frame `obs_hist`) for EVERY failing clip -> `oracle_pool` (`is_hard=True`).
          2. Diverse frame-0-reached carried states across clean 1s bin transitions -> `oracle_pool` (`is_hard=False`).
        """
        t0 = time.perf_counter()
        dev = self.device
        lib = self.lib
        n_clips = int(lib.n_clips)
        n_bins = int(lib.n_bins)

        cur_round = self.exam_round
        todo_clips, is_inc_sweep = self.select_clips_for_round(
            cur_round, incremental=incremental, force_full=force_full
        )
        n_swept = int(todo_clips.numel())

        if self.segment > 0:
            pieces = (lib.lengths_i32[todo_clips].long() + self.segment - 1) // self.segment
            seg_clip = _repeat_interleave_1d(todo_clips, pieces)
            first = torch.cumsum(pieces, dim=0) - pieces
            k_idx = torch.arange(seg_clip.shape[0], dtype=torch.int64, device=dev) - _repeat_interleave_1d(first, pieces, total=int(seg_clip.shape[0]))
            seg_start = torch.clamp(
                lib.starts_i32[seg_clip].long() + k_idx * self.segment - self.runup,
                min=lib.starts_i32[seg_clip].long(),
            ).to(torch.int32)
            seg_end = torch.minimum(
                lib.clip_end_i32[seg_clip].long(),
                lib.starts_i32[seg_clip].long() + (k_idx + 1) * self.segment - 1,
            ).to(torch.int32)
        else:
            seg_clip = todo_clips
            seg_start = lib.starts_i32[todo_clips].clone()
            seg_end = lib.clip_end_i32[todo_clips].clone()

        order = torch.argsort((seg_end - seg_start).long(), descending=True, stable=True)
        total_segs = int(order.shape[0])
        W_live = min(self.width, total_segs)
        # Keep workspace & bucketed CUDA graphs pinned to self.width whenever self.width >= 256 and already allocated (or total_segs >= 256)
        W = self.width if (self._use_triton and self.width >= 256 and (total_segs >= 256 or (self._ws_cache is not None and self._ws_cache["W"] == self.width))) else W_live

        swept_this_round = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        swept_this_round[todo_clips] = True
        unique_swept_this_round = int(swept_this_round.sum().item())

        if is_inc_sweep:
            clip_risk = self._pers_clip_risk.clone()
            clip_body_peak = self._pers_clip_body_peak.clone()
            peak_frame = self._pers_peak_frame.clone()
            bin_peak = self._pers_bin_peak.clone()
            clip_danger = self.clip_danger_ratio.clone()
            clip_ori_bad = self._pers_clip_ori_bad.clone()
            clip_risk[todo_clips] = 0.0
            clip_body_peak[todo_clips] = 0.0
            peak_frame[todo_clips] = lib.starts_i32[todo_clips].long()
            clip_danger[todo_clips] = 0.0
            clip_ori_bad[todo_clips] = 0
            bin_peak.masked_fill_(swept_this_round[lib.bin_clip_i32.long()], 0.0)
        else:
            clip_risk = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            clip_body_peak = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            peak_frame = lib.starts_i32.clone().long()
            bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
            clip_danger = torch.zeros((n_clips,), dtype=torch.float32, device=dev)
            clip_ori_bad = torch.zeros((n_clips,), dtype=torch.int32, device=dev)

        _INF_FRAME = 2_000_000_000
        ff_min_tmp = torch.full((n_clips,), _INF_FRAME, dtype=torch.int32, device=dev)

        use_oracle_hist = (
            oracle_pool is not None
            and oracle_pool.hist_len == self.obs_hist
            and oracle_pool.proprio_dim == self.hist_frame_dim
        )
        ck_stride = 5
        ck_slots = max(2, (int(oracle_lead_max) // ck_stride) + 2)
        oracle_carry_prob = min(1.0, float(max(oracle_carry_target, 0)) / max(float(n_bins), 1.0))

        # Fast Fused Triton + CUDA-Graph-Chunked Path (zero per-step .nonzero() syncs, zero hist_cur clone!)
        if self._use_triton and (oracle_pool is None or oracle_pool.use_triton):
            ws = self._get_exam_workspace(W, ck_slots, use_bf16_actor, oracle_pool is not None, use_oracle_hist)
            ws["bin_peak"].copy_(bin_peak)
            bin_peak_ws = ws["bin_peak"]
            q_cur = ws["q_cur"]
            v_cur = ws["v_cur"]
            ws_cur = ws["ws_cur"]
            pa_cur = ws["pa_cur"]
            f_cur = ws["f_cur"]
            f_next = ws["f_next"]
            end_cur = ws["end_cur"]
            slot_clip_cur = ws["slot_clip_cur"]
            aobs_buf = ws["aobs_buf"]
            a_nm_buf = ws["a_nm_buf"]
            ctrl_buf = ws["ctrl_buf"]
            q_n_buf = ws["q_n"]
            v_n_buf = ws["v_n"]
            ws_n_buf = ws["ws_n"]
            xpos_n_buf = ws["xpos_n"]
            xquat_n_buf = ws["xquat_n"]
            cvel_n_buf = ws["cvel_n"]
            m_qpos = ws["m_qpos"]
            m_qvel = ws["m_qvel"]
            m_bpos = ws["m_bpos"]
            m_bquat = ws["m_bquat"]
            m_blin = ws["m_blin"]
            m_bang = ws["m_bang"]
            m_goal = ws["m_goal"]
            zero_eb = ws["zero_eb"]
            zero_u8 = ws["zero_u8"]
            idx_iota = ws["idx_iota"]
            out_rew = ws["out_rew"]
            out_term = ws["out_term"]
            out_prop = ws["out_prop"]
            out_anc = ws["out_anc"]
            out_rerr = ws["out_rerr"]
            speak = ws["speak"]
            sdanger = ws["sdanger"]
            sbody = ws["sbody"]
            spf = ws["spf"]
            sff = ws["sff"]
            sori = ws["sori"]
            done = ws["done"]
            active = ws["active"]
            cap_bin = ws["cap_bin"]
            step_idx_t = ws["step_idx_t"]
            round_seed_t = ws["round_seed_t"]
            ex_hard_cnt = ws["ex_hard_cnt"]
            ex_carry_cnt = ws["ex_carry_cnt"]
            ck_slots_ws = ws["ck_slots"]
            ck_q = ws["ck_q"]
            ck_v = ws["ck_v"]
            ck_pa = ws["ck_pa"]
            ck_f = ws["ck_f"]
            ck_clip = ws["ck_clip"]
            ck_valid = ws["ck_valid"]
            ck_hist = ws["ck_hist"]

            aobs_dt = ws["aobs_dt"]
            tcfg = self.sim._make_task_cfg()
            h_off = self.obs_hist * self.hist_frame_dim
            goal_dim = self.goal_steps * self.goal_frame_dim
            g_off_aobs = self.aobs_dim - goal_dim
            has_sparse_go = bool(getattr(self.task, "has_sparse_goal_offsets", False))
            has_carry = carry_bank is not None
            has_oracle = oracle_pool is not None
            round_seed = int(((cur_round + 1) * 0x9E3779B1) & 0x7FFFFFFF)
            round_seed_t.fill_(round_seed)
            scom_full = self.sim._get_scom_scratch(W, dev)

            if has_carry:
                self._carry_winner.fill_(-1)
            ex_hard_cnt.zero_()
            ex_carry_cnt.zero_()
            step_idx_t.zero_()

            # Prepare fixed-address exact Sym-Hadamard BF16 Exam Actor (auto-binds default FastActor if omitted)
            src_fast = fast_actor if fast_actor is not None else self._default_fast_actor
            if not (use_bf16_actor and _ExamSymFastActor.can_accelerate(src_fast)):
                raise RuntimeError("BonesFastExam.run_exam requires symmetric BF16 FastActor (`_ExamSymFastActor`).")
            sym_sig = _ExamSymFastActor.arch_signature(src_fast, W)
            if self._sym_fast_actor_cache is None or self._sym_fast_actor_cache.sig != sym_sig:
                self._sym_fast_actor_cache = _ExamSymFastActor(src_fast, W, dev)
                self._exam_graph = None
                self._exam_graphs = {}
                self._exam_buckets = []
                self._exam_graph_key = None
            self._sym_fast_actor_cache.sync_weights(src_fast, obs_norm=obs_norm)
            exam_actor = self._sym_fast_actor_cache

            def _materialize_ref_fast(f_s: torch.Tensor, *, direct_goal_into_aobs: bool = False) -> None:
                n_w_loc = int(f_s.shape[0])
                qp = m_qpos[:n_w_loc]
                bp = m_bpos[:n_w_loc]
                bq = m_bquat[:n_w_loc]
                bl = m_blin[:n_w_loc]
                ba = m_bang[:n_w_loc]
                if has_sparse_go:
                    lib.materialize(
                        f_s, goal_steps=0,
                        out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba,
                        engine=self.sim,
                    )
                    if direct_goal_into_aobs:
                        self.task.actor_goal_ref_into(f_s, aobs_buf[:n_w_loc], out_gref_off=g_off_aobs)
                    else:
                        self.task.actor_goal_ref_into(f_s, m_goal[:n_w_loc])
                else:
                    lib.materialize(
                        f_s, goal_steps=self.goal_steps,
                        out_qpos=qp, out_bpos=bp, out_bquat=bq, out_blin=bl, out_bang=ba, out_goal_f32=m_goal[:n_w_loc],
                        engine=self.sim,
                    )

            def _kin_obs_fast(
                q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, n_w_loc: int, f_s: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                qp = m_qpos[:n_w_loc]
                bp = m_bpos[:n_w_loc]
                bq = m_bquat[:n_w_loc]
                bl = m_blin[:n_w_loc]
                ba = m_bang[:n_w_loc]
                st_cur = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
                rc = self.sim._lib.g1_launch_kin_bm_obs_rew_indexed_v4_fwd(
                    ctypes.byref(tcfg), n_w_loc, 0,
                    _ptr(q_s), _ptr(v_s), _ptr(pa_s), _ptr(pa_s), _ptr(zero_eb[:n_w_loc]),
                    _ptr(qp), _ptr(bp), _ptr(bq), _ptr(bl), _ptr(ba),
                    _ptr(idx_iota[:n_w_loc]), _ptr(idx_iota[:n_w_loc]), _ptr(zero_u8[:n_w_loc]),
                    _ptr(out_rew[:n_w_loc]), _ptr(out_term[:n_w_loc]),
                    _ptr(out_prop[:n_w_loc]), _ptr(out_anc[:n_w_loc]), _ptr(out_rerr[:n_w_loc]),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), st_cur,
                )
                if rc != 0:
                    raise RuntimeError(f"exam kin_bm_obs_rew_indexed_v4_fwd failed ({rc})")
                return out_prop[:n_w_loc], out_anc[:n_w_loc, 3:9], m_goal[:n_w_loc], qp, bp

            def _compute_prop_anc_goal_fast(
                q_s: torch.Tensor, v_s: torch.Tensor, pa_s: torch.Tensor, f_s: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                _materialize_ref_fast(f_s, direct_goal_into_aobs=False)
                return _kin_obs_fast(q_s, v_s, pa_s, int(f_s.shape[0]), f_s=f_s)

            def _fill_slots_fused(sg: torch.Tensor, dst_ids: torch.Tensor | None, n_w_scope: int | None = None) -> None:
                n_w_loc = int(sg.shape[0])
                f0 = seg_start[sg]
                e0 = seg_end[sg]
                c0 = seg_clip[sg].to(torch.int32)
                # Reuse fixed-address q_n_buf / v_n_buf / zero_eb scratch (zero dynamic allocs!)
                q0_s = q_n_buf[:n_w_loc]
                v0_s = v_n_buf[:n_w_loc]
                lib.decode_qpos_qvel(f0, out_qpos=q0_s, out_qvel=v0_s, engine=self.sim)
                _compute_prop_anc_goal_fast(q0_s, v0_s, zero_eb[:n_w_loc], f0)
                _exam_refill_scatter_kernel[(n_w_loc,)](
                    dst_ids if dst_ids is not None else idx_iota[:n_w_loc],
                    f0, e0, c0,
                    q0_s, v0_s,
                    out_prop[:n_w_loc], out_anc[:n_w_loc], m_goal[:n_w_loc],
                    f_cur, end_cur, slot_clip_cur,
                    q_cur, v_cur, ws_cur, pa_cur, aobs_buf,
                    speak, sdanger, sbody, spf, sff, sori, done.view(torch.uint8),
                    ck_q if has_oracle else self._dummy_f32,
                    ck_v if has_oracle else self._dummy_f32,
                    ck_pa if has_oracle else self._dummy_f32,
                    ck_f if has_oracle else self._dummy_i32,
                    ck_clip if has_oracle else self._dummy_i32,
                    ck_valid.view(torch.uint8) if has_oracle else self._dummy_u8,
                    ck_hist.view(W, ck_slots_ws, h_off) if (has_oracle and ck_hist is not None) else self._dummy_f16,
                    H_HIST=self.obs_hist,
                    HIST_DIM=self.hist_frame_dim,
                    OBS_ORI_HIST=0,
                    GOAL_DIM=goal_dim,
                    AOBS_DIM=self.aobs_dim,
                    ANC_STRIDE=BM_ANCHOR_DIM,
                    CK_SLOTS=ck_slots_ws,
                    HAS_ORACLE=1 if has_oracle else 0,
                    USE_ORACLE_HIST=1 if use_oracle_hist else 0,
                    BLOCK_G=128,
                    num_warps=4,
                )
                if self.use_pi_body:
                    m_pi = n_w_loc if dst_ids is None else (int(n_w_scope) if n_w_scope is not None else W)
                    launch_pi_body_fwd(
                        self.sim,
                        aobs_buf[:m_pi],
                        f_cur[:m_pi],
                        lib.last_i32,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        bones_ref=lib.ref,
                        bones_is_fp16=bool(lib.is_fp16),
                        skip_mask_u8=done[:m_pi].view(torch.uint8),
                    )

            mat_stream = self._exam_mat_stream
            ev_fnext = self._ev_fnext
            ev_mat_done = self._ev_mat_done
            use_mat_overlap = (mat_stream is not None) and (ev_fnext is not None) and (ev_mat_done is not None)

            def _exam_one_step(n_w_loc: int) -> None:
                cur_s = torch.cuda.current_stream(dev)
                st_cur = ctypes.c_void_p(cur_s.cuda_stream)
                raw_mm = exam_actor.forward_raw_mean(aobs_buf[:n_w_loc])
                _exam_head_action_to_ctrl_kernel[(n_w_loc,)](
                    f_cur[:n_w_loc],
                    end_cur[:n_w_loc],
                    raw_mm,
                    exam_actor.mean_bias,
                    lib.ref,
                    self.alpha,
                    self.q0,
                    self.ctrl_lo,
                    self.ctrl_hi,
                    self.prior_vel_coeff,
                    f_next[:n_w_loc],
                    a_nm_buf[:n_w_loc],
                    ctrl_buf[:n_w_loc],
                    float(exam_actor.mean_scale),
                    float(exam_actor.action_head_beta),
                    float(self.action_range),
                    RESIDUAL_ACTION=1 if self.residual_action else 0,
                    HAS_PRIOR=0,
                    num_warps=1,
                )

                # Overlap reference materialization + direct goal_ref write on side stream with physics!
                if use_mat_overlap:
                    assert mat_stream is not None and ev_fnext is not None and ev_mat_done is not None
                    ev_fnext.record(cur_s)
                    with torch.cuda.stream(mat_stream):
                        mat_stream.wait_event(ev_fnext)
                        _materialize_ref_fast(f_next[:n_w_loc], direct_goal_into_aobs=has_sparse_go)
                        ev_mat_done.record(mat_stream)

                scfg = self.sim._make_sim_cfg(n_w_loc, record_tape=False)
                wpb_use = int(self.sim.fwd_wpb) if torch.version.hip is not None else (4 if n_w_loc >= 4096 else int(self.sim.fwd_wpb))
                rc = self.sim._lib.g1_launch_step_kin_fwd(
                    ctypes.byref(scfg),
                    _ptr(q_cur[:n_w_loc]),
                    _ptr(v_cur[:n_w_loc]),
                    _ptr(ws_cur[:n_w_loc]),
                    _ptr(ctrl_buf[:n_w_loc]),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    _ptr(q_n_buf[:n_w_loc]),
                    _ptr(v_n_buf[:n_w_loc]),
                    _ptr(ws_n_buf[:n_w_loc]),
                    0,
                    ctypes.c_void_p(0),
                    ctypes.c_void_p(0),
                    wpb_use,
                    _ptr(xpos_n_buf[:n_w_loc]),
                    _ptr(xquat_n_buf[:n_w_loc]),
                    _ptr(cvel_n_buf[:n_w_loc]),
                    _ptr(scom_full[:n_w_loc]),
                    st_cur,
                )
                if rc != 0:
                    raise RuntimeError(f"exam g1_launch_step_kin_fwd failed ({rc})")

                if use_mat_overlap:
                    assert ev_mat_done is not None
                    cur_s.wait_event(ev_mat_done)
                else:
                    _materialize_ref_fast(f_next[:n_w_loc], direct_goal_into_aobs=has_sparse_go)

                prop_n, _, gl_n, ref_qp_n, ref_bp_n = _kin_obs_fast(
                    q_n_buf[:n_w_loc], v_n_buf[:n_w_loc], a_nm_buf[:n_w_loc], n_w_loc, f_s=f_next[:n_w_loc]
                )

                _exam_step_bookkeeping_kernel[(n_w_loc,)](
                    step_idx_t,
                    q_n_buf[:n_w_loc],
                    v_n_buf[:n_w_loc],
                    ws_n_buf[:n_w_loc],
                    a_nm_buf[:n_w_loc],
                    xpos_n_buf[:n_w_loc],
                    prop_n,
                    out_anc[:n_w_loc],
                    gl_n,
                    ref_qp_n,
                    ref_bp_n,
                    self.bm_link_ids_i32,
                    f_cur[:n_w_loc],
                    f_next[:n_w_loc],
                    end_cur[:n_w_loc],
                    slot_clip_cur[:n_w_loc],
                    q_cur[:n_w_loc],
                    v_cur[:n_w_loc],
                    ws_cur[:n_w_loc],
                    pa_cur[:n_w_loc],
                    aobs_buf[:n_w_loc],
                    speak[:n_w_loc],
                    sdanger[:n_w_loc],
                    sbody[:n_w_loc],
                    spf[:n_w_loc],
                    sff[:n_w_loc],
                    sori[:n_w_loc],
                    done[:n_w_loc].view(torch.uint8),
                    active[:n_w_loc].view(torch.uint8),
                    lib.clip_id_i32,
                    lib.starts_i32,
                    lib.clip_bin_offset_i32,
                    bin_peak_ws.view(torch.int32),
                    cap_bin[:n_w_loc],
                    self._carry_winner,
                    ck_q if has_oracle else self._dummy_f32,
                    ck_v if has_oracle else self._dummy_f32,
                    ck_pa if has_oracle else self._dummy_f32,
                    ck_f if has_oracle else self._dummy_i32,
                    ck_clip if has_oracle else self._dummy_i32,
                    ck_valid.view(torch.uint8) if has_oracle else self._dummy_u8,
                    ck_hist.view(W, ck_slots_ws, h_off) if (has_oracle and ck_hist is not None) else self._dummy_f16,
                    oracle_pool.easy_ptr if has_oracle else self._dummy_i64,
                    oracle_pool._easy_delta if has_oracle else self._dummy_i32,
                    oracle_pool.hard_ptr if has_oracle else self._dummy_i64,
                    oracle_pool._hard_delta if has_oracle else self._dummy_i32,
                    oracle_pool._q36_buf if has_oracle else self._dummy_f32,
                    oracle_pool._v35_buf if has_oracle else self._dummy_f32,
                    oracle_pool._a_prev_buf if has_oracle else self._dummy_f32,
                    oracle_pool._frame_idx_buf if has_oracle else self._dummy_i32,
                    oracle_pool._clip_id_buf if has_oracle else self._dummy_i32,
                    oracle_pool._is_hard_buf.view(torch.uint8) if has_oracle else self._dummy_u8,
                    oracle_pool._has_obs_hist_buf.view(torch.uint8) if has_oracle else self._dummy_u8,
                    oracle_pool._obs_hist_buf.view(oracle_pool.capacity + 1, oracle_pool.hist_elems) if has_oracle else self._dummy_f16,
                    ex_hard_cnt,
                    ex_carry_cnt,
                    round_seed_t,
                    float(oracle_carry_prob),
                    int(oracle_lead_min),
                    int(oracle_lead_max),
                    H_HIST=self.obs_hist,
                    HIST_DIM=self.hist_frame_dim,
                    OBS_ORI_HIST=0,
                    GOAL_DIM=goal_dim,
                    AOBS_DIM=self.aobs_dim,
                    ANC_STRIDE=BM_ANCHOR_DIM,
                    BODY_EVERY=self.body_every,
                    CK_STRIDE=ck_stride,
                    CK_SLOTS=ck_slots_ws,
                    BIN_SIZE_C=BIN_SIZE,
                    CARRY_MASK=carry_bank.mask if has_carry else 0,
                    EASY_CAP=oracle_pool.easy_capacity if has_oracle else 1,
                    HARD_CAP=oracle_pool.hard_capacity if has_oracle else 1,
                    HAS_CARRY=1 if has_carry else 0,
                    HAS_ORACLE=1 if has_oracle else 0,
                    USE_ORACLE_HIST=1 if use_oracle_hist else 0,
                    COPY_GOAL=0 if has_sparse_go else 1,
                    TRACK_ORI_BAD=1 if self.track_ori_bad else 0,
                    COS_HALF_ORI=float(COS_HALF_STRICT_ORI),
                    BLOCK_G=128,
                    num_warps=4,
                )

                if self.use_pi_body:
                    launch_pi_body_fwd(
                        self.sim,
                        aobs_buf[:n_w_loc],
                        f_cur[:n_w_loc],
                        lib.last_i32,
                        prop_off=self.prop_off,
                        pi_off=self.pi_off,
                        bones_ref=lib.ref,
                        bones_is_fp16=bool(lib.is_fp16),
                        skip_mask_u8=done[:n_w_loc].view(torch.uint8),
                    )

                if has_carry:
                    assert carry_bank is not None
                    _exam_carry_commit_kernel[(n_w_loc,)](
                        cap_bin[:n_w_loc],
                        self._carry_winner,
                        q_n_buf[:n_w_loc],
                        v_n_buf[:n_w_loc],
                        a_nm_buf[:n_w_loc],
                        f_next[:n_w_loc],
                        carry_bank.p_f32,
                        carry_bank.state_f16,
                        carry_bank.frame_i32,
                        carry_bank.bin_i32,
                        CARRY_MASK=carry_bank.mask,
                        num_warps=4,
                    )

                _exam_step_commit_kernel[(1,)](
                    step_idx_t,
                    oracle_pool._easy_delta if has_oracle else self._dummy_i32,
                    oracle_pool._hard_delta if has_oracle else self._dummy_i32,
                    oracle_pool.easy_ptr if has_oracle else self._dummy_i64,
                    oracle_pool.easy_count if has_oracle else self._dummy_i64,
                    oracle_pool.total_pushed_easy if has_oracle else self._dummy_i64,
                    oracle_pool.hard_ptr if has_oracle else self._dummy_i64,
                    oracle_pool.hard_count if has_oracle else self._dummy_i64,
                    oracle_pool.total_pushed_hard if has_oracle else self._dummy_i64,
                    EASY_CAP=oracle_pool.easy_capacity if has_oracle else 1,
                    HARD_CAP=oracle_pool.hard_capacity if has_oracle else 1,
                    HAS_ORACLE=1 if has_oracle else 0,
                    num_warps=1,
                )

            # Lazily capture shared-pool bucketed CUDA Graphs (W down to 64) BEFORE initializing live state!
            # Eliminates the ~900-step ungraphed eager tail (~1.04s CPU overhead per incremental exam!).
            use_graph_chunk = (W >= 256) and (self.refill_every >= 1)
            if use_graph_chunk:
                actor_key: Any = ("sym_fast", id(exam_actor), exam_actor.sig)
                g_key = (
                    actor_key,
                    id(obs_norm),
                    id(carry_bank),
                    id(oracle_pool),
                    W,
                    self.refill_every,
                    int(oracle_lead_min),
                    int(oracle_lead_max),
                    round(oracle_carry_prob, 8),
                    bool(use_bf16_actor),
                    bool(self.track_ori_bad),
                )
                was_training_cap = actor_mod.training
                actor_mod.eval()
                try:
                    if self._exam_graph is None or self._exam_graph_key != g_key:
                        # Safe zero-initialized inputs + active=False guarantees 0 mutations to persistent state!
                        active.zero_()
                        done.fill_(True)
                        f_cur.zero_()
                        end_cur.zero_()
                        q_cur.zero_()
                        q_cur[:, 2] = 0.78
                        q_cur[:, 6] = 1.0
                        v_cur.zero_()
                        ws_cur.zero_()
                        pa_cur.zero_()
                        aobs_buf.zero_()
                        buckets = [W]
                        for _b in (24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256, 128, 64):
                            if _b < W and _b not in buckets:
                                buckets.append(_b)
                        torch.cuda.synchronize(dev)
                        s_wu = torch.cuda.Stream(device=dev)
                        s_wu.wait_stream(torch.cuda.current_stream(dev))
                        with torch.cuda.stream(s_wu):
                            for _b in buckets:
                                _exam_one_step(_b)
                        torch.cuda.current_stream(dev).wait_stream(s_wu)
                        torch.cuda.synchronize(dev)
                        graphs_map: dict[int, torch.cuda.CUDAGraph] = {}
                        g_full = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_full):
                            for _ in range(self.refill_every):
                                _exam_one_step(W)
                        graphs_map[W] = g_full
                        shared_pool = g_full.pool()
                        for _b in buckets[1:]:
                            g_b = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_b, pool=shared_pool):
                                for _ in range(self.refill_every):
                                    _exam_one_step(_b)
                            graphs_map[_b] = g_b
                        torch.cuda.synchronize(dev)
                        self._exam_graph = g_full
                        self._exam_graphs = graphs_map
                        self._exam_buckets = buckets
                        self._exam_graph_key = g_key
                        step_idx_t.zero_()
                finally:
                    if was_training_cap:
                        actor_mod.train()

            def _pad_inactive_slots(start_i: int, end_i: int) -> None:
                if start_i < end_i:
                    active[start_i:end_i].zero_()
                    done[start_i:end_i].fill_(True)
                    f_cur[start_i:end_i].zero_()
                    end_cur[start_i:end_i].zero_()
                    q_cur[start_i:end_i].zero_()
                    q_cur[start_i:end_i, 2] = 0.78
                    q_cur[start_i:end_i, 6] = 1.0
                    v_cur[start_i:end_i].zero_()
                    ws_cur[start_i:end_i].zero_()
                    pa_cur[start_i:end_i].zero_()
                    aobs_buf[start_i:end_i].zero_()

            def _pick_bucket(n_alive: int) -> int:
                if not use_graph_chunk or not self._exam_buckets:
                    return n_alive
                chosen = self._exam_buckets[0]
                for _b in self._exam_buckets:
                    if _b >= n_alive:
                        chosen = _b
                    else:
                        break
                return chosen

            n_init = min(W, total_segs)
            n_w = _pick_bucket(n_init) if n_init < W else W
            slot_seg = order[:n_init].clone()
            _fill_slots_fused(slot_seg, None)
            active[:n_init].fill_(True)
            _pad_inactive_slots(n_init, n_w)

            nxt = n_init
            steps = 0
            was_training = actor_mod.training
            actor_mod.eval()
            try:
                while True:
                    g_cur = self._exam_graphs.get(n_w) if use_graph_chunk else None
                    if g_cur is not None:
                        # During pure tail draining (nxt >= total_segs), replay small bucket graphs 2x/4x
                        # between .nonzero() syncs (100% bit-exact since done/inactive slots are strict no-ops!)
                        n_rep = (4 if n_w <= 256 else (2 if n_w <= 1024 else 1)) if (nxt >= total_segs) else 1
                        for _ in range(n_rep):
                            g_cur.replay()
                        steps += self.refill_every * n_rep
                    else:
                        for _ in range(self.refill_every):
                            _exam_one_step(n_w)
                            steps += 1

                    fin = (done[:n_w] & active[:n_w]).nonzero(as_tuple=False).flatten()
                    n_fin = int(fin.numel())
                    if n_fin > 0:
                        _grid_fin = (triton.cdiv(n_fin, 256),)
                        _exam_collect_fin_kernel[_grid_fin](
                            fin,
                            slot_clip_cur,
                            speak,
                            sdanger,
                            sbody,
                            sff,
                            sori,
                            clip_risk.view(torch.int32),
                            clip_danger.view(torch.int32),
                            clip_body_peak.view(torch.int32),
                            ff_min_tmp,
                            clip_ori_bad,
                            n_fin,
                            TRACK_ORI_BAD=1 if self.track_ori_bad else 0,
                            BLOCK=256,
                            num_warps=4,
                        )
                        _exam_peak_frame_fin_kernel[_grid_fin](
                            fin,
                            slot_clip_cur,
                            speak,
                            spf,
                            clip_risk,
                            peak_frame,
                            n_fin,
                            BLOCK=256,
                            num_warps=4,
                        )

                        take = min(n_fin, total_segs - nxt)
                        if take > 0:
                            ids = fin[:take]
                            sg = order[nxt : nxt + take]
                            nxt += take
                            slot_seg[ids] = sg
                            _fill_slots_fused(sg, ids, n_w_scope=n_w)
                        if take < n_fin:
                            active[fin[take:]] = False

                    if nxt >= total_segs:
                        alive = active[:n_w].nonzero(as_tuple=False).flatten()
                        n_al = int(alive.numel())
                        if n_al == 0:
                            break
                        next_w = _pick_bucket(n_al)
                        should_compact = (next_w < n_w) if use_graph_chunk else (n_al <= max(n_w // 2, 1))
                        if should_compact:
                            # Compact live slots in-place into [:n_al] and pad [n_al:next_w] for bucketed CUDA Graph!
                            f_cur[:n_al].copy_(f_cur[alive])
                            q_cur[:n_al].copy_(q_cur[alive])
                            v_cur[:n_al].copy_(v_cur[alive])
                            ws_cur[:n_al].copy_(ws_cur[alive])
                            pa_cur[:n_al].copy_(pa_cur[alive])
                            aobs_buf[:n_al].copy_(aobs_buf[alive])
                            end_cur[:n_al].copy_(end_cur[alive])
                            slot_seg = slot_seg[alive]
                            slot_clip_cur[:n_al].copy_(slot_clip_cur[alive])
                            speak[:n_al].copy_(speak[alive])
                            sdanger[:n_al].copy_(sdanger[alive])
                            sbody[:n_al].copy_(sbody[alive])
                            spf[:n_al].copy_(spf[alive])
                            sff[:n_al].copy_(sff[alive])
                            sori[:n_al].copy_(sori[alive])
                            done[:n_al].copy_(done[alive])
                            active[:n_al].copy_(active[alive])
                            if has_oracle:
                                assert ck_q is not None and ck_v is not None and ck_pa is not None
                                assert ck_f is not None and ck_clip is not None and ck_valid is not None
                                ck_q[:n_al].copy_(ck_q[alive])
                                ck_v[:n_al].copy_(ck_v[alive])
                                ck_pa[:n_al].copy_(ck_pa[alive])
                                ck_f[:n_al].copy_(ck_f[alive])
                                ck_clip[:n_al].copy_(ck_clip[alive])
                                ck_valid[:n_al].copy_(ck_valid[alive])
                                if ck_hist is not None:
                                    ck_hist[:n_al].copy_(ck_hist[alive])
                            _pad_inactive_slots(n_al, next_w)
                            n_w = next_w
            finally:
                if was_training:
                    actor_mod.train()

            bin_peak = bin_peak_ws.clone()
            oracle_hard_pushed = int(ex_hard_cnt[0].item())
            oracle_carry_pushed = int(ex_carry_cnt[0].item())

            ff_swept = torch.where(
                ff_min_tmp[todo_clips] < _INF_FRAME,
                ff_min_tmp[todo_clips],
                torch.full((n_swept,), -1, dtype=torch.int32, device=dev),
            )
            self.fail_frame[todo_clips] = ff_swept
            self.clip_danger_ratio.copy_(clip_danger)
            self.clip_seen[todo_clips] = True
            self._pers_clip_risk.copy_(clip_risk)
            self._pers_clip_body_peak.copy_(clip_body_peak)
            self._pers_peak_frame.copy_(peak_frame)
            self._pers_bin_peak.copy_(bin_peak)
            self._pers_clip_ori_bad.copy_(clip_ori_bad)
            cumulative_unique_coverage = int(self.clip_seen.sum().item())
            self.exam_round += 1

            torch.cuda.synchronize(dev)
            exam_s = time.perf_counter() - t0
            return {
                "bin_peak": bin_peak,
                "clip_risk": clip_risk,
                "clip_body_peak": clip_body_peak,
                "peak_frame": peak_frame,
                "clip_danger_ratio": self.clip_danger_ratio.clone(),
                "fail_frame": self.fail_frame.clone(),
                "clip_ori_bad_steps": clip_ori_bad.clone(),
                "swept_this_round": swept_this_round,
                "unique_swept_this_round": unique_swept_this_round,
                "cumulative_unique_coverage": cumulative_unique_coverage,
                "reexam_include_mirror": bool(self.reexam_include_mirror),
                "exam_round": cur_round,
                "n_swept_clips": n_swept,
                "incremental": is_inc_sweep,
                "exam_s": exam_s,
                "steps": steps,
                "oracle_hard_pushed": oracle_hard_pushed,
                "oracle_carry_pushed": oracle_carry_pushed,
            }

        raise RuntimeError("BonesFastExam.run_exam requires CUDA + Triton.")
