"""Failure-Driven BONES Curriculum, Tier-1 Moments/Postures, Reverse Bisection & Carried States.

100% CUDA-Graph-capture-safe reset & evidence curriculum for 129,514-clip whole-body tracking:
  - 1,024-cluster reference-rarity type-balanced base coverage + cached startup (`curr_cache`),
  - Tier-1 risky moments & rare postures CSR sampling with canonical `names_sha256` validation,
  - Beta-Thompson review pool with mirror-twin pooling, `swept_this_round` exit gating,
    and opt-in SO(3) root orientation exceedance tracking,
  - Parallel reverse bisection `[lo, hi]`, Stage-2 Frontier Practice, and hashed real-physics carried states.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mimicduo.curriculum.oracle_branch import _as_hw_view
from mimicduo.data.bones_motion import verify_names_sha256
from mimicduo.data.motion import BIN_SIZE, MAX_REWARD
from mimicduo.engine.sim import G1_NQ, G1_NU, G1_NV
from mimicduo.engine.task_ops import BM_PROPRIO_DIM

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

TERM_HEIGHT = 0.25
STRICT_ORI_RAD = math.radians(57.0)
STRICT_ORI_MAX_BAD_STEPS = 10
COS_HALF_STRICT_ORI = math.cos(STRICT_ORI_RAD * 0.5)
NEAR_MISS_START = 0.50
FALLS_TO_JOIN = 2.0
PREDECESSOR_PROB = 0.50
CARRY_SLOTS = 1 << 17  # 131,072 hashed bin slots (~27 MB VRAM)


if _HAS_TRITON:

    # ========================================================================
    # K3.1: Fused BonesFailureCurriculum.observe_rollout_graph Kernels
    # ========================================================================

    @triton.jit
    def _curr_decay_and_zero_kernel(
        FAILURES_ptr,
        VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        SIM_FAIL_ptr,
        FS_VISITS_ptr,
        FS_FAIL_ptr,
        FELL_CNT_ptr,
        CARRY_WIN_ptr,
        dec_h,
        N_BINS,
        CARRY_SLOTS_C: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mb = offs < N_BINS
        tl.store(FAILURES_ptr + offs, tl.load(FAILURES_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(VISITS_ptr + offs, tl.load(VISITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(DEFICITS_ptr + offs, tl.load(DEFICITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(NEAR_ptr + offs, tl.load(NEAR_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(SIM_FAIL_ptr + offs, tl.load(SIM_FAIL_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(FS_VISITS_ptr + offs, tl.load(FS_VISITS_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        tl.store(FS_FAIL_ptr + offs, tl.load(FS_FAIL_ptr + offs, mask=mb, other=0.0) * dec_h, mask=mb)
        z = tl.zeros((BLOCK,), dtype=tl.float32)
        tl.store(FELL_CNT_ptr + offs, z, mask=mb)
        if HAS_CARRY:
            mc = offs < CARRY_SLOTS_C
            tl.store(CARRY_WIN_ptr + offs, tl.full((BLOCK,), -1, dtype=tl.int32), mask=mc)

    @triton.jit
    def _curr_env_rollout_fused_kernel(
        # Rollout [H, W, ...] inputs
        F_PRE_ptr, FP_SK, FP_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        Q_POST_ptr, Q_SK, Q_SW,
        RQ_ptr, RQ_SK, RQ_SW,
        REW_ptr, REW_SK, REW_SW,
        TERM_ptr, TERM_SK, TERM_SW,
        DONE_ptr, DONE_SK, DONE_SW,
        # Reset pool replacements [W]
        RST_FS_ptr,
        RST_RV_T_ptr,
        RST_REV_T_ptr,
        RST_REV_L_ptr,
        RST_MEP_ptr,
        # Live per-env state [W] (in-place)
        ENV_FS_ptr,
        ENV_RV_T_ptr,
        ENV_REV_T_ptr,
        ENV_REV_L_ptr,
        MAX_EP_ptr,
        # Reverse bisection [N_BINS+1] (in-place)
        LO_ptr,
        HI_ptr,
        # BONES geometry tables
        CLIP_ID_ptr,
        STARTS_ptr,
        CLIP_END_ptr,
        CBOFF_ptr,
        LAST_ptr,
        BIN_CLIP_ptr,
        BIN_START_ptr,
        # Per-bin evidence buffers (atomic_add)
        FAILURES_ptr,
        VISITS_ptr,
        SIM_FAIL_ptr,
        FS_VISITS_ptr,
        FS_FAIL_ptr,
        FLAG_VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        RV_FALLS_ptr,
        RV_SAFE_ptr,
        FELL_CNT_ptr,
        # Carry bank coordination
        CAP_BIN_ptr,
        CARRY_WIN_ptr,
        H_STEPS,
        W_ENVS,
        TOP_LEAD: tl.constexpr,
        CARRY_MASK: tl.constexpr,
        BIN_SIZE_C: tl.constexpr,
        INV_MAX_REW: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_W + tl.arange(0, BLOCK_W)
        mw = offs < W_ENVS
        offs64 = offs.to(tl.int64)

        env_fs = tl.load(ENV_FS_ptr + offs, mask=mw, other=0) != 0
        env_rv_t = tl.load(ENV_RV_T_ptr + offs, mask=mw, other=-1)
        env_rev_t = tl.load(ENV_REV_T_ptr + offs, mask=mw, other=-1)
        env_rev_l = tl.load(ENV_REV_L_ptr + offs, mask=mw, other=0)
        env_mep = tl.load(MAX_EP_ptr + offs, mask=mw, other=500)

        rst_fs = tl.load(RST_FS_ptr + offs, mask=mw, other=0) != 0
        rst_rv_t = tl.load(RST_RV_T_ptr + offs, mask=mw, other=-1)
        rst_rev_t = tl.load(RST_REV_T_ptr + offs, mask=mw, other=-1)
        rst_rev_l = tl.load(RST_REV_L_ptr + offs, mask=mw, other=0)
        rst_mep = tl.load(RST_MEP_ptr + offs, mask=mw, other=500)

        inv_bin = 1.0 / BIN_SIZE_C

        for k in range(0, H_STEPS):
            k64 = k.to(tl.int64)
            fk_pre = tl.load(F_PRE_ptr + k64 * FP_SK + offs64 * FP_SW, mask=mw, other=0)
            fk_post = tl.load(F_POST_ptr + k64 * FPO_SK + offs64 * FPO_SW, mask=mw, other=0)
            tk = tl.load(TERM_ptr + k64 * TERM_SK + offs64 * TERM_SW, mask=mw, other=0) != 0
            dk = tl.load(DONE_ptr + k64 * DONE_SK + offs64 * DONE_SW, mask=mw, other=0) != 0
            rew = tl.load(REW_ptr + k64 * REW_SK + offs64 * REW_SW, mask=mw, other=0.0).to(tl.float32)

            c_pre = tl.load(CLIP_ID_ptr + fk_pre.to(tl.int64), mask=mw, other=0)
            c_post = tl.load(CLIP_ID_ptr + fk_post.to(tl.int64), mask=mw, other=0)
            b_pre = tl.load(CBOFF_ptr + c_pre.to(tl.int64), mask=mw, other=0) + (
                fk_pre - tl.load(STARTS_ptr + c_pre.to(tl.int64), mask=mw, other=0)
            ) // BIN_SIZE_C
            b_post = tl.load(CBOFF_ptr + c_post.to(tl.int64), mask=mw, other=0) + (
                fk_post - tl.load(STARTS_ptr + c_post.to(tl.int64), mask=mw, other=0)
            ) // BIN_SIZE_C

            # 1. Reverse bisection pass/fail update
            rev_act = mw & (env_rev_t >= 0)
            t_c = tl.maximum(env_rev_t, 0)
            t_c64 = t_c.to(tl.int64)
            t_clip = tl.load(BIN_CLIP_ptr + t_c64, mask=rev_act, other=0).to(tl.int64)
            t_bstart = tl.load(BIN_START_ptr + t_c64, mask=rev_act, other=0)
            t_cend = tl.load(CLIP_END_ptr + t_clip, mask=rev_act, other=0)
            t_pass_f = tl.minimum(t_bstart + BIN_SIZE_C, t_cend)
            passed = rev_act & (fk_post >= t_pass_f) & (~tk)
            failed = rev_act & tk & (~passed)
            pf = passed | failed
            lo = tl.load(LO_ptr + t_c64, mask=pf, other=-1)
            hi = tl.minimum(tl.load(HI_ptr + t_c64, mask=pf, other=TOP_LEAD), TOP_LEAD)
            room = t_c - tl.load(CBOFF_ptr + t_clip, mask=passed, other=0)
            lo_p = tl.maximum(lo, env_rev_l)
            hi_p = tl.where(hi <= lo_p, tl.where(env_rev_l >= room, lo_p + 1, TOP_LEAD), hi)
            hi_f = tl.minimum(hi, env_rev_l)
            lo_f = tl.where(lo >= hi_f, hi_f - 1, lo)
            tl.store(LO_ptr + t_c64, lo_p, mask=passed)
            tl.store(HI_ptr + t_c64, hi_p, mask=passed)
            tl.store(LO_ptr + t_c64, lo_f, mask=failed)
            tl.store(HI_ptr + t_c64, hi_f, mask=failed)
            env_rev_t = tl.where(pf, -1, env_rev_t)

            # 2. Carried-state capture candidate (race-free winner election!)
            if HAS_CARRY:
                c_end_p = tl.load(LAST_ptr + fk_post.to(tl.int64), mask=mw, other=0)
                cap = mw & env_fs & (b_post != b_pre) & (~tk) & (~dk) & (fk_post < c_end_p)
                kw_id = k * W_ENVS + offs
                tl.store(CAP_BIN_ptr + kw_id, tl.where(cap, b_post, -1), mask=mw)
                slot = (b_post & CARRY_MASK).to(tl.int64)
                tl.atomic_max(CARRY_WIN_ptr + slot, kw_id, mask=cap)

            # 3. Near-miss margin & per-bin evidence atomic_adds
            q_base = k64 * Q_SK + offs64 * Q_SW
            rq_base = k64 * RQ_SK + offs64 * RQ_SW
            qz = tl.load(Q_POST_ptr + q_base + 2, mask=mw, other=0.0).to(tl.float32)
            qx = tl.load(Q_POST_ptr + q_base + 3, mask=mw, other=0.0).to(tl.float32)
            qy = tl.load(Q_POST_ptr + q_base + 4, mask=mw, other=0.0).to(tl.float32)
            rqz = tl.load(RQ_ptr + rq_base + 2, mask=mw, other=0.0).to(tl.float32)
            rqx = tl.load(RQ_ptr + rq_base + 3, mask=mw, other=0.0).to(tl.float32)
            rqy = tl.load(RQ_ptr + rq_base + 4, mask=mw, other=0.0).to(tl.float32)

            dz = tl.abs(rqz - qz)
            rzz_sim = 1.0 - 2.0 * (qx * qx + qy * qy)
            rzz_ref = 1.0 - 2.0 * (rqx * rqx + rqy * rqy)
            dtilt = tl.abs(rzz_ref - rzz_sim)
            margin = tl.maximum(dz * 4.0, dtilt * 1.25)  # /0.25, /0.80
            near_v = tl.minimum(tl.maximum((margin - 0.5) * 2.0, 0.0), 1.0)

            def_v = tl.minimum(tl.maximum(1.0 - rew * INV_MAX_REW, 0.0), 1.0)

            b64 = b_post.to(tl.int64)
            m_hard = mw & tk
            m_not_hard = mw & (~tk)
            m_fs = mw & env_fs
            m_fs_hard = m_hard & env_fs
            m_near = m_not_hard & (near_v > 0.0)

            ones_f = tl.full((BLOCK_W,), 1.0, dtype=tl.float32)
            tl.atomic_add(VISITS_ptr + b64, ones_f, mask=mw)
            tl.atomic_add(FLAG_VISITS_ptr + b64, ones_f, mask=mw)
            tl.atomic_add(DEFICITS_ptr + b64, def_v, mask=mw)
            tl.atomic_add(RV_SAFE_ptr + b64, tl.full((BLOCK_W,), inv_bin, dtype=tl.float32), mask=m_not_hard)
            tl.atomic_add(FAILURES_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(SIM_FAIL_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(RV_FALLS_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(FELL_CNT_ptr + b64, ones_f, mask=m_hard)
            tl.atomic_add(FS_VISITS_ptr + b64, ones_f, mask=m_fs)
            tl.atomic_add(FS_FAIL_ptr + b64, ones_f, mask=m_fs_hard)
            tl.atomic_add(NEAR_ptr + b64, near_v, mask=m_near)

            # 4. Update per-env state on episode reset
            env_fs = tl.where(dk, rst_fs, env_fs)
            env_rv_t = tl.where(dk, rst_rv_t, env_rv_t)
            env_rev_t = tl.where(dk, rst_rev_t, env_rev_t)
            env_rev_l = tl.where(dk, rst_rev_l, env_rev_l)
            env_mep = tl.where(dk, rst_mep, env_mep)

        tl.store(ENV_FS_ptr + offs, env_fs.to(tl.uint8), mask=mw)
        tl.store(ENV_RV_T_ptr + offs, env_rv_t, mask=mw)
        tl.store(ENV_REV_T_ptr + offs, env_rev_t, mask=mw)
        tl.store(ENV_REV_L_ptr + offs, env_rev_l, mask=mw)
        tl.store(MAX_EP_ptr + offs, env_mep, mask=mw)

    @triton.jit
    def _curr_carry_write_kernel(
        CAP_BIN_ptr,     # [H, W] int32 (-1 if inactive)
        CARRY_WIN_ptr,   # [CARRY_SLOTS] int32 (winning k*W + w)
        Q_POST_ptr, Q_SK, Q_SW,
        V_POST_ptr, V_SK, V_SW,
        PA_POST_ptr, PA_SK, PA_SW,
        F_POST_ptr, FPO_SK, FPO_SW,
        CB_P_ptr,        # [CARRY_SLOTS+1, 3] fp32
        CB_STATE_ptr,    # [CARRY_SLOTS+1, 97] fp16
        CB_F_ptr,        # [CARRY_SLOTS+1] int32
        CB_B_ptr,        # [CARRY_SLOTS+1] int32
        H_STEPS,
        W_ENVS,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0)
        w64 = w.to(tl.int64)
        o64 = tl.arange(0, 64)
        m3 = o64 < 3
        m33 = o64 < 33
        m35 = o64 < 35
        o32 = tl.arange(0, 32)
        m29 = o32 < 29

        for k in range(0, H_STEPS):
            kw = k * W_ENVS + w
            b = tl.load(CAP_BIN_ptr + kw)
            if b >= 0:
                slot = (b & CARRY_MASK).to(tl.int64)
                if tl.load(CARRY_WIN_ptr + slot) == kw:
                    k64 = k.to(tl.int64)
                    q_base = k64 * Q_SK + w64 * Q_SW
                    v_base = k64 * V_SK + w64 * V_SW
                    pa_base = k64 * PA_SK + w64 * PA_SW
                    p3 = tl.load(Q_POST_ptr + q_base + o64, mask=m3, other=0.0).to(tl.float32)
                    q33 = tl.load(Q_POST_ptr + q_base + 3 + o64, mask=m33, other=0.0).to(tl.float16)
                    v35 = tl.load(V_POST_ptr + v_base + o64, mask=m35, other=0.0).to(tl.float16)
                    pa29 = tl.load(PA_POST_ptr + pa_base + o32, mask=m29, other=0.0).to(tl.float16)
                    f_val = tl.load(F_POST_ptr + k64 * FPO_SK + w64 * FPO_SW)

                    tl.store(CB_P_ptr + slot * 3 + o64, p3, mask=m3)
                    st_base = slot * 97
                    tl.store(CB_STATE_ptr + st_base + o64, q33, mask=m33)
                    tl.store(CB_STATE_ptr + st_base + 33 + o64, v35, mask=m35)
                    tl.store(CB_STATE_ptr + st_base + 68 + o32, pa29, mask=m29)
                    tl.store(CB_F_ptr + slot, f_val)
                    tl.store(CB_B_ptr + slot, b)

    @triton.jit
    def _curr_bin_post_update_kernel(
        FELL_CNT_ptr,
        RV_FALLS_ptr,
        RV_SAFE_ptr,
        RV_MEM_ptr,
        RV_LVL_ptr,
        NONEMPTY_ptr,
        MBIN_ptr,
        MHAS_ptr,
        N_BINS,
        FALLS_TO_JOIN_F: tl.constexpr,
        RV_LEVELS_F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid * BLOCK + tl.arange(0, BLOCK)
        mb = b < N_BINS
        b64 = b.to(tl.int64)

        fell = tl.load(FELL_CNT_ptr + b64, mask=mb, other=0.0) > 0.0
        rv_safe = tl.where(fell, 0.0, tl.load(RV_SAFE_ptr + b64, mask=mb, other=0.0))
        rv_mem = tl.load(RV_MEM_ptr + b64, mask=mb, other=0) != 0
        rv_lvl = tl.load(RV_LVL_ptr + b64, mask=mb, other=0.0)
        ne = tl.load(NONEMPTY_ptr + b64, mask=mb, other=0) != 0

        falls = tl.load(RV_FALLS_ptr + b64, mask=mb, other=0.0)
        mbin = tl.load(MBIN_ptr + b64, mask=mb, other=0).to(tl.int64)
        mhas = tl.load(MHAS_ptr + b64, mask=mb, other=0.0) > 0.0
        falls_tw = tl.load(RV_FALLS_ptr + mbin, mask=mb & mhas, other=0.0)

        join = ((falls >= FALLS_TO_JOIN_F) | (mhas & (falls_tw >= FALLS_TO_JOIN_F))) & (~rv_mem) & ne
        new_mem = rv_mem | join
        rv_safe = tl.where(join, 0.0, rv_safe)
        new_lvl = tl.where(join | (fell & new_mem), 1.0, rv_lvl)
        up = new_mem & (rv_safe >= (1.0 - 1.0e-4))
        up_f = tl.where(up, 1.0, 0.0)
        new_lvl = tl.minimum(new_lvl + up_f, RV_LEVELS_F)
        rv_safe = tl.maximum(rv_safe - up_f, 0.0)

        tl.store(RV_MEM_ptr + b64, new_mem.to(tl.uint8), mask=mb)
        tl.store(RV_LVL_ptr + b64, new_lvl, mask=mb)
        tl.store(RV_SAFE_ptr + b64, rv_safe, mask=mb)

    # ========================================================================
    # K3.3: Fused CarryBank lookup_and_apply & sample_reset_pool Kernels
    # ========================================================================

    @triton.jit
    def _carry_bank_lookup_apply_kernel(
        RST_F_ptr,
        RST_B_ptr,
        AT_START_ptr,
        RST_Q_ptr,
        RST_V_ptr,
        RST_PA_ptr,
        OUT_USE_ptr,
        CB_P_ptr,
        CB_STATE_ptr,
        CB_F_ptr,
        CB_B_ptr,
        CARRY_MASK: tl.constexpr,
    ):
        w = tl.program_id(0).to(tl.int64)
        at_s = tl.load(AT_START_ptr + w) != 0
        if at_s:
            tl.store(OUT_USE_ptr + w, tl.full((), 0, tl.uint8))
            return
        rb = tl.load(RST_B_ptr + w)
        rf = tl.load(RST_F_ptr + w)
        slot = (rb & CARRY_MASK).to(tl.int64)
        cb = tl.load(CB_B_ptr + slot)
        cf = tl.load(CB_F_ptr + slot)
        use = (cb == rb) & (cf >= 0) & (cf <= rf)
        tl.store(OUT_USE_ptr + w, tl.where(use, 1, 0).to(tl.uint8))
        if use:
            o64 = tl.arange(0, 64)
            m3 = o64 < 3
            m33 = o64 < 33
            m35 = o64 < 35
            o32 = tl.arange(0, 32)
            m29 = o32 < 29
            st_base = slot * 97
            tl.store(RST_Q_ptr + w * 36 + o64, tl.load(CB_P_ptr + slot * 3 + o64, mask=m3, other=0.0), mask=m3)
            tl.store(RST_Q_ptr + w * 36 + 3 + o64, tl.load(CB_STATE_ptr + st_base + o64, mask=m33, other=0.0).to(tl.float32), mask=m33)
            tl.store(RST_V_ptr + w * 35 + o64, tl.load(CB_STATE_ptr + st_base + 33 + o64, mask=m35, other=0.0).to(tl.float32), mask=m35)
            tl.store(RST_PA_ptr + w * 29 + o32, tl.load(CB_STATE_ptr + st_base + 68 + o32, mask=m29, other=0.0).to(tl.float32), mask=m29)
            tl.store(RST_F_ptr + w, cf)

    @triton.jit
    def _hash_u32_dev(idx64, st64, salt):
        u = (idx64 * 747796405 + st64 * 2891336453 + salt) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = (((u >> 16) ^ u) * 0x45D9F3B) & 0xFFFFFFFF
        u = ((u >> 16) ^ u) & 0xFFFFFFFF
        return u

    @triton.jit
    def _curr_sample_reset_pool_fused_kernel(
        # RNG seed counter [1] int32
        RNG_STEP_ptr,
        # Base clusters
        C_OFF_ptr,       # [N_CLUSTERS] int64
        C_SIZE_ptr,      # [N_CLUSTERS] int64
        C_ORDER_ptr,     # [N_VALID] int32
        # Compact review CDF
        RV_CDF_ptr,      # [RV_CAP] fp64
        RV_BINS_ptr,     # [RV_CAP] int32
        RV_LEN_ptr,      # [1] int32
        RV_ACT_ptr,      # [1] uint8
        # Reverse bisection set
        REV_SET_ptr,     # [REV_TOPK] int32
        REV_LEN_ptr,     # [1] int32
        LO_ptr,          # [N_BINS+1] int32
        HI_ptr,          # [N_BINS+1] int32
        # Frontier CDF
        FR_CDF_ptr,      # [N_BINS] fp64
        FR_LO_F_ptr,     # [N_CLIPS] int32
        FR_ACT_ptr,      # [1] uint8
        # Live GPU shares
        FR_SHARE_ptr,    # [1] fp32
        RV_SHARE_ptr,    # [1] fp32
        RV_P_REV_ptr,    # [1] fp32
        # Tier-1 #1 risky moments & rare postures GPU CSR tables (unused when HAS_TIER1 == 0)
        T1_MOM_OFF_ptr,     # [8] int32
        T1_MOM_CLIP_ptr,    # [N_M] int32
        T1_MOM_FIRST_ptr,   # [N_M] int32
        T1_MOM_LAST_ptr,    # [N_M] int32
        T1_MOM_KINDS_ptr,   # [8] int32
        T1_POST_OFF_ptr,    # [N_P+1] int32
        T1_POST_CLIP_ptr,   # [N_PV] int32
        T1_POST_FIRST_ptr,  # [N_PV] int32
        T1_POST_LAST_ptr,   # [N_PV] int32
        T1_MOM_SHARE_ptr,   # [1] fp32
        T1_POST_SHARE_ptr,  # [1] fp32
        # Bin / clip geometry
        BIN_START_ptr,
        BIN_VLEN_ptr,
        BIN_CLIP_ptr,
        STARTS_ptr,
        CLIP_END_ptr,
        CBOFF_ptr,
        CLIP_ID_ptr,
        # Outputs [W]
        OUT_F_ptr,
        OUT_B_ptr,
        OUT_MEP_ptr,
        OUT_ATS_ptr,
        OUT_RVT_ptr,
        OUT_REVT_ptr,
        OUT_REVL_ptr,
        OUT_HARD_ptr,
        W_ENVS,
        N_CLUSTERS,
        N_BINS,
        MAX_EP_STEPS,
        WINDOW_BINS,
        REV_MAX_LEAD,
        REV_TOPK,
        T1_MOM_NKINDS,
        T1_N_POSTURES,
        T1_LEAD_MIN,
        T1_LEAD_MAX,
        BIN_SIZE_C: tl.constexpr,
        PRED_PROB: tl.constexpr,
        FR_BS_ITERS: tl.constexpr,
        RV_BS_ITERS: tl.constexpr,
        HAS_TIER1: tl.constexpr,
    ):
        w = tl.program_id(0)
        if w >= W_ENVS:
            return
        w64 = w.to(tl.int64)
        step = tl.load(RNG_STEP_ptr).to(tl.int64)

        u0 = _hash_u32_dev(w64, step, 0x13579BDF)
        u1 = _hash_u32_dev(w64, step, 0x2468ACE1)
        u2 = _hash_u32_dev(w64, step, 0x369CF258)
        u3 = _hash_u32_dev(w64, step, 0x48BF36A5)
        u4 = _hash_u32_dev(w64, step, 0x5AD047B6)
        u5 = _hash_u32_dev(w64, step, 0x6BE158C7)

        r_fr = (u0 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        r_mode = (u1 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)

        fr_on = tl.load(FR_ACT_ptr) != 0
        fr_s = tl.load(FR_SHARE_ptr)
        rv_on = tl.load(RV_ACT_ptr) != 0
        rev_len = tl.load(REV_LEN_ptr)
        has_rev = rev_len > 0
        rv_s = tl.load(RV_SHARE_ptr)
        rv_plus_rev = tl.load(RV_P_REV_ptr)

        sel_mom = tl.full((), False, tl.int1)
        sel_post = tl.full((), False, tl.int1)
        u7 = tl.full((), 0, tl.int64)
        if HAS_TIER1:
            u6 = _hash_u32_dev(w64, step, 0x7CF269D8)
            u7 = _hash_u32_dev(w64, step, 0x8D037AE9).to(tl.int64)
            r_t1 = (u6 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            m_s = tl.load(T1_MOM_SHARE_ptr)
            p_s = tl.load(T1_POST_SHARE_ptr)
            sel_mom = (T1_MOM_NKINDS > 0) & (r_t1 < m_s)
            sel_post = (~sel_mom) & (T1_N_POSTURES > 0) & (r_t1 < (m_s + p_s))
        sel_t1 = sel_mom | sel_post
        sel_fr = (~sel_t1) & fr_on & (r_fr < fr_s)
        sel_rv = (~sel_t1) & (~sel_fr) & rv_on & (r_mode < rv_s)
        sel_rev = (~sel_t1) & (~sel_fr) & rv_on & has_rev & (r_mode >= rv_s) & (r_mode < rv_plus_rev)
        is_hard = sel_fr | sel_rv | sel_rev

        frame_out = tl.full((), 0, tl.int32)
        bin_out = tl.full((), 0, tl.int32)
        max_ep_out = tl.full((), MAX_EP_STEPS, tl.int32)
        rv_tgt_out = tl.full((), -1, tl.int32)
        rev_tgt_out = tl.full((), -1, tl.int32)
        rev_lead_out = tl.full((), 0, tl.int32)

        if sel_mom:
            ks = (u2 % tl.maximum(T1_MOM_NKINDS, 1).to(tl.int64)).to(tl.int32)
            kind = tl.load(T1_MOM_KINDS_ptr + ks.to(tl.int64))
            k_lo = tl.load(T1_MOM_OFF_ptr + kind.to(tl.int64))
            k_hi = tl.load(T1_MOM_OFF_ptr + (kind + 1).to(tl.int64))
            k_cnt = tl.maximum(k_hi - k_lo, 1)
            m_idx = (k_lo + (u3 % k_cnt.to(tl.int64)).to(tl.int32)).to(tl.int64)
            mc = tl.load(T1_MOM_CLIP_ptr + m_idx).to(tl.int64)
            m_first = tl.load(T1_MOM_FIRST_ptr + m_idx)
            m_last = tl.load(T1_MOM_LAST_ptr + m_idx)
            # XMimic v6 ON_FLOOR (0-indexed kind 3): 50% late-end bias
            m_first = tl.where((kind == 3) & ((u4 & 1) == 1), tl.maximum(m_first, m_last - 49), m_first)
            m_span = tl.maximum(m_last - m_first + 1, 1)
            m_step = m_first + (u5 % m_span.to(tl.int64)).to(tl.int32)
            lead_span = tl.maximum(T1_LEAD_MAX - T1_LEAD_MIN + 1, 1)
            lead = T1_LEAD_MIN + (u7 % lead_span.to(tl.int64)).to(tl.int32)
            local_f = tl.maximum(m_step - lead, 0)
            c_start_m = tl.load(STARTS_ptr + mc)
            c_end_m = tl.load(CLIP_END_ptr + mc)
            frame_out = tl.minimum(c_start_m + local_f, tl.maximum(c_end_m - 1, c_start_m))
            bin_out = tl.load(CBOFF_ptr + mc) + (frame_out - c_start_m) // BIN_SIZE_C
        elif sel_post:
            p_id = (u2 % tl.maximum(T1_N_POSTURES, 1).to(tl.int64)).to(tl.int32)
            p_lo = tl.load(T1_POST_OFF_ptr + p_id.to(tl.int64))
            p_hi = tl.load(T1_POST_OFF_ptr + (p_id + 1).to(tl.int64))
            p_cnt = tl.maximum(p_hi - p_lo, 1)
            p_idx = (p_lo + (u3 % p_cnt.to(tl.int64)).to(tl.int32)).to(tl.int64)
            pc = tl.load(T1_POST_CLIP_ptr + p_idx).to(tl.int64)
            p_first = tl.load(T1_POST_FIRST_ptr + p_idx)
            p_last = tl.load(T1_POST_LAST_ptr + p_idx)
            p_span = tl.maximum(p_last - p_first + 1, 1)
            p_step = p_first + (u4 % p_span.to(tl.int64)).to(tl.int32)
            lead = (u5 % tl.maximum(T1_LEAD_MAX + 1, 1).to(tl.int64)).to(tl.int32)
            local_f = tl.maximum(p_step - lead, 0)
            c_start_p = tl.load(STARTS_ptr + pc)
            c_end_p = tl.load(CLIP_END_ptr + pc)
            frame_out = tl.minimum(c_start_p + local_f, tl.maximum(c_end_p - 1, c_start_p))
            bin_out = tl.load(CBOFF_ptr + pc) + (frame_out - c_start_p) // BIN_SIZE_C
        elif sel_fr:
            # Binary search over frontier_cdf [0 .. N_BINS - 1]
            u_f64 = ((u2.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)) * (1.0 - 1.0e-12)
            lo_b = tl.full((), 0, tl.int32)
            hi_b = tl.full((), N_BINS - 1, tl.int32)
            for _ in tl.static_range(0, FR_BS_ITERS):
                mid = (lo_b + hi_b) >> 1
                cdf_m = tl.load(FR_CDF_ptr + mid.to(tl.int64))
                lo_b = tl.where(cdf_m <= u_f64, tl.minimum(mid + 1, N_BINS - 1), lo_b)
                hi_b = tl.where(cdf_m <= u_f64, hi_b, mid)
            fr_bin = lo_b
            fr_clip = tl.load(BIN_CLIP_ptr + fr_bin.to(tl.int64)).to(tl.int64)
            b_lo = tl.load(BIN_START_ptr + fr_bin.to(tl.int64))
            vlen = tl.maximum(tl.load(BIN_VLEN_ptr + fr_bin.to(tl.int64)), 1)
            b_hi = b_lo + vlen
            fl_c = tl.load(FR_LO_F_ptr + fr_clip)
            fr_lo = tl.minimum(tl.maximum(b_lo, fl_c), tl.maximum(b_hi - 1, b_lo))
            fr_span = tl.maximum(b_hi - fr_lo, 1)
            foff = (u3 % fr_span.to(tl.int64)).to(tl.int32)
            frame_out = fr_lo + foff
            bin_out = fr_bin
        elif sel_rv:
            # Binary search over compact review_cdf [0 .. rv_len - 1] (L1-resident!)
            rv_len = tl.maximum(tl.load(RV_LEN_ptr), 1)
            u_f64 = ((u2.to(tl.float64) + 0.5) * (1.0 / 4294967296.0)) * (1.0 - 1.0e-12)
            lo_i = tl.full((), 0, tl.int32)
            hi_i = rv_len - 1
            for _ in tl.static_range(0, RV_BS_ITERS):
                mid = (lo_i + hi_i) >> 1
                cdf_m = tl.load(RV_CDF_ptr + mid.to(tl.int64))
                lo_i = tl.where(cdf_m <= u_f64, tl.minimum(mid + 1, rv_len - 1), lo_i)
                hi_i = tl.where(cdf_m <= u_f64, hi_i, mid)
            picked = tl.load(RV_BINS_ptr + lo_i.to(tl.int64))
            rv_clip = tl.load(BIN_CLIP_ptr + picked.to(tl.int64)).to(tl.int64)
            r_head = (u3 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
            rv_head = r_head < 0.5
            if rv_head:
                frame_out = tl.load(STARTS_ptr + rv_clip)
                bin_out = tl.load(CBOFF_ptr + rv_clip)
            else:
                prev_b = tl.maximum(picked - 1, 0)
                same_clip = tl.load(BIN_CLIP_ptr + prev_b.to(tl.int64)) == rv_clip.to(tl.int32)
                prev_vl = tl.load(BIN_VLEN_ptr + prev_b.to(tl.int64))
                r_pred = (u4 & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
                go_back = (r_pred < PRED_PROB) & same_clip & (prev_vl > 0)
                rv_b_mid = tl.where(go_back, prev_b, picked)
                rv_vl = tl.maximum(tl.load(BIN_VLEN_ptr + rv_b_mid.to(tl.int64)), 1)
                foff = (u5 % rv_vl.to(tl.int64)).to(tl.int32)
                f_mid = tl.load(BIN_START_ptr + rv_b_mid.to(tl.int64)) + foff
                tgt_end = tl.minimum(
                    tl.load(BIN_START_ptr + picked.to(tl.int64)) + BIN_SIZE_C * (1 + WINDOW_BINS),
                    tl.load(CLIP_END_ptr + rv_clip),
                )
                mid_ep = tl.minimum(tl.maximum(tgt_end - f_mid, BIN_SIZE_C), MAX_EP_STEPS)
                frame_out = f_mid
                bin_out = rv_b_mid
                max_ep_out = mid_ep
                rv_tgt_out = picked
        elif sel_rev:
            r_idx = tl.minimum((u2 % tl.maximum(rev_len, 1).to(tl.int64)).to(tl.int32), REV_TOPK - 1)
            rev_tgt = tl.load(REV_SET_ptr + r_idx.to(tl.int64))
            rev_clip = tl.load(BIN_CLIP_ptr + rev_tgt.to(tl.int64)).to(tl.int64)
            first_bin = tl.load(CBOFF_ptr + rev_clip)
            top = REV_MAX_LEAD + 1
            lo = tl.load(LO_ptr + rev_tgt.to(tl.int64))
            hi = tl.minimum(tl.load(HI_ptr + rev_tgt.to(tl.int64)), top)
            lead = tl.where((hi - lo) > 1, (lo + hi) >> 1, hi)
            lead = tl.minimum(tl.maximum(lead, 0), REV_MAX_LEAD)
            rev_sb = tl.maximum(rev_tgt - lead, first_bin)
            f_rev = tl.load(BIN_START_ptr + rev_sb.to(tl.int64))
            tgt_end = tl.minimum(
                tl.load(BIN_START_ptr + rev_tgt.to(tl.int64)) + BIN_SIZE_C * (1 + WINDOW_BINS),
                tl.load(CLIP_END_ptr + rev_clip),
            )
            rev_ep = tl.minimum(tl.maximum(tgt_end - f_rev, BIN_SIZE_C), MAX_EP_STEPS)
            frame_out = f_rev
            bin_out = rev_sb
            max_ep_out = rev_ep
            rev_tgt_out = rev_tgt
            rev_lead_out = rev_tgt - rev_sb
        else:
            c_idx = (u2 % N_CLUSTERS).to(tl.int64)
            c_sz = tl.load(C_SIZE_ptr + c_idx)
            c_off = tl.load(C_OFF_ptr + c_idx)
            off = (u3 % tl.maximum(c_sz, 1)).to(tl.int64)
            base_bin = tl.load(C_ORDER_ptr + c_off + off)
            vlen = tl.maximum(tl.load(BIN_VLEN_ptr + base_bin.to(tl.int64)), 1)
            foff = (u4 % vlen.to(tl.int64)).to(tl.int32)
            frame_out = tl.load(BIN_START_ptr + base_bin.to(tl.int64)) + foff
            bin_out = base_bin

        # Clamp strictly non-terminal (< clip_end)
        f_clip = tl.load(CLIP_ID_ptr + frame_out.to(tl.int64)).to(tl.int64)
        c_end = tl.load(CLIP_END_ptr + f_clip)
        c_start = tl.load(STARTS_ptr + f_clip)
        frame_out = tl.minimum(frame_out, tl.maximum(c_end - 1, c_start))
        at_start = frame_out == c_start

        tl.store(OUT_F_ptr + w64, frame_out)
        tl.store(OUT_B_ptr + w64, bin_out)
        tl.store(OUT_MEP_ptr + w64, max_ep_out)
        tl.store(OUT_ATS_ptr + w64, at_start.to(tl.uint8))
        tl.store(OUT_RVT_ptr + w64, rv_tgt_out)
        tl.store(OUT_REVT_ptr + w64, rev_tgt_out)
        tl.store(OUT_REVL_ptr + w64, rev_lead_out)
        tl.store(OUT_HARD_ptr + w64, is_hard.to(tl.uint8))

    # ========================================================================
    # K3.5: Fused Mirror-Pooled Hazard Kernel
    # ========================================================================

    @triton.jit
    def _curr_compute_hazard_kernel(
        FAILURES_ptr,
        VISITS_ptr,
        DEFICITS_ptr,
        NEAR_ptr,
        MBIN_ptr,
        MHAS_ptr,
        NONEMPTY_ptr,
        MEAN_DEF_ptr,   # [1] fp32
        OUT_HAZ_ptr,    # [N_BINS] fp32
        N_BINS,
        DEF_W,
        NM_W,
        SEV_POW,
        SEV_POW_IS_2: tl.constexpr,
        BIN_SIZE_F: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid * BLOCK + tl.arange(0, BLOCK)
        mb = b < N_BINS
        b64 = b.to(tl.int64)

        ne = tl.load(NONEMPTY_ptr + b64, mask=mb, other=0) != 0
        mbin = tl.load(MBIN_ptr + b64, mask=mb, other=0).to(tl.int64)
        mhas = tl.load(MHAS_ptr + b64, mask=mb, other=0.0)
        m_tw = mb & (mhas > 0.0)

        f = tl.load(FAILURES_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(FAILURES_ptr + mbin, mask=m_tw, other=0.0)
        v = tl.load(VISITS_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(VISITS_ptr + mbin, mask=m_tw, other=0.0)
        d = tl.load(DEFICITS_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(DEFICITS_ptr + mbin, mask=m_tw, other=0.0)
        nr = tl.load(NEAR_ptr + b64, mask=mb, other=0.0) + mhas * tl.load(NEAR_ptr + mbin, mask=m_tw, other=0.0)

        mean_def = tl.load(MEAN_DEF_ptr)
        inv_bs = 1.0 / BIN_SIZE_F
        denom = v * inv_bs + 1.0
        h = f / denom
        excess = tl.maximum(d - mean_def * v, 0.0) / (v + BIN_SIZE_F)
        h = h + DEF_W * excess + NM_W * (nr * inv_bs) / denom
        if SEV_POW_IS_2:
            hp = h * h
        else:
            hp = tl.where(h > 0.0, tl.exp(tl.log(tl.maximum(h, 1.0e-38)) * SEV_POW), 0.0)
        h = tl.where(ne, hp, 0.0)
        tl.store(OUT_HAZ_ptr + b64, h, mask=mb)

    # ========================================================================


def _quat_wxyz_to_grav_and_wb(q_wxyz: torch.Tensor, w_world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From unit quat (w, x, y, z) and world angular velocity, return (R[2,:], R^T @ w_world)."""
    qn = q_wxyz / q_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    qw, qx, qy, qz = qn.unbind(-1)
    # Third row of R: R[2, :] = [2(xz - wy), 2(yz + wx), 1 - 2(x^2 + y^2)]
    r20 = 2.0 * (qx * qz - qw * qy)
    r21 = 2.0 * (qy * qz + qw * qx)
    r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
    grav = torch.stack((r20, r21, r22), dim=-1)
    # R^T @ v = rotate v by conjugate(q) = (qw, -qx, -qy, -qz)
    q_xyz = torch.stack((-qx, -qy, -qz), dim=-1)
    t = 2.0 * torch.cross(q_xyz, w_world, dim=-1)
    wb = w_world + qw.unsqueeze(-1) * t + torch.cross(q_xyz, t, dim=-1)
    return grav, wb


@torch.no_grad()
def compute_bones_reference_clusters(
    bones_lib: Any,
    *,
    clusters: int = 1024,
    iters: int = 12,
    seed: int = 0,
    frame_chunk: int = 2_000_000,
    bin_chunk: int = 200_000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU k-means over per-bin reference kinematic features (MimicNow reference_rarity).

    Returns `(cluster_offset [K], cluster_size [K], cluster_order [N_valid_bins])` on GPU.
    """
    dev = bones_lib.device
    n_frames = int(bones_lib.n_frames)
    n_bins = int(bones_lib.n_bins)
    feat_dim = 1 + 3 + 1 + 1 + 3 + 29  # 38D

    sum_x = torch.zeros((n_bins, feat_dim), dtype=torch.float64, device=dev)
    cnt_x = torch.zeros((n_bins,), dtype=torch.float64, device=dev)

    for s in range(0, n_frames, frame_chunk):
        e = min(s + frame_chunk, n_frames)
        f_idx = torch.arange(s, e, dtype=torch.int64, device=dev)
        b_idx = bones_lib.frame_to_bin(f_idx)
        row = bones_lib.ref[s:e].float()
        pz = row[:, 2:3]
        grav, wb = _quat_wxyz_to_grav_and_wb(row[:, 3:7], row[:, 39:42])
        vh = row[:, 36:38].norm(dim=-1, keepdim=True)
        vz = row[:, 38:39]
        q = row[:, 7:36]
        feat = torch.cat((pz, grav, vh, vz, wb, q), dim=-1)
        sum_x.index_add_(0, b_idx, feat.double())
        cnt_x.index_add_(0, b_idx, torch.ones((e - s,), dtype=torch.float64, device=dev))

    valid_bins = (bones_lib.bin_valid_len_i32 > 0).nonzero(as_tuple=False).flatten()
    x = (sum_x[valid_bins] / cnt_x[valid_bins].clamp_min(1.0).unsqueeze(-1)).float()
    del sum_x, cnt_x
    x = (x - x.mean(dim=0)) / x.std(dim=0).clamp_min(1e-6)
    x[:, :9] *= 2.0  # exact MimicNow x2 root feature weight

    nv = int(valid_bins.shape[0])
    k = min(int(clusters), nv)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    init_idx = torch.randperm(nv, generator=gen)[:k].to(dev)
    c = x[init_idx].clone()
    c_acc = torch.empty((k, feat_dim), dtype=torch.float64, device=dev)
    lab = torch.empty((nv,), dtype=torch.long, device=dev)
    for _ in range(iters):
        for i in range(0, nv, bin_chunk):
            j = min(i + bin_chunk, nv)
            lab[i:j] = torch.cdist(x[i:j], c).argmin(dim=1)
        n_c = torch.bincount(lab, minlength=k)
        c_acc.zero_().index_add_(0, lab, x.double())
        c.copy_((c_acc / n_c.to(torch.float64).clamp_min(1.0).unsqueeze(-1)).float())
        empty = n_c == 0
        if bool(empty.any()):
            n_emp = int(empty.sum().item())
            c[empty] = x[torch.randint(nv, (n_emp,), generator=gen).to(dev)]

    order_local = torch.argsort(lab, stable=True)
    size = torch.bincount(lab, minlength=k)
    keep = size > 0
    size_k = size[keep].to(torch.int64).contiguous()
    offset_k = (torch.cumsum(size_k, dim=0) - size_k).contiguous()
    order_bins = valid_bins[order_local].to(torch.int32).contiguous()
    del x, c, lab
    return offset_k, size_k, order_bins


def build_mirror_clip_groups(names: list[str]) -> tuple[list[tuple[int, ...]], np.ndarray, np.ndarray]:
    """Group clips by real `_M` suffix mirror pairs; unpaired singletons form their own 1-clip group.

    Returns:
      - `groups`: list of clip-index tuples (2-tuples for real mirror pairs, 1-tuples for singletons)
      - `group_id`: `int64 [n_clips]` deterministic group index (same for both members of every mirror pair!)
      - `twin`: `int64 [n_clips]` mirror-twin clip index (`twin[s] == s` for singletons)
    """
    n_clips = len(names)
    idx_map = {n: i for i, n in enumerate(names)}
    seen = np.zeros((n_clips,), dtype=bool)
    group_id = np.empty((n_clips,), dtype=np.int64)
    twin = np.arange(n_clips, dtype=np.int64)
    groups: list[tuple[int, ...]] = []
    for i, nm in enumerate(names):
        if seen[i]:
            continue
        j = -1
        cand_m = f"{nm}_M"
        if cand_m in idx_map:
            cand_idx = idx_map[cand_m]
            if cand_idx != i and not seen[cand_idx]:
                j = cand_idx
        elif nm.endswith("_M"):
            base_nm = nm[:-2]
            if base_nm in idx_map:
                cand_idx = idx_map[base_nm]
                if cand_idx != i and not seen[cand_idx]:
                    j = cand_idx
        g_idx = len(groups)
        if j >= 0:
            grp = (i, j) if i < j else (j, i)
            groups.append(grp)
            seen[i] = True
            seen[j] = True
            group_id[i] = g_idx
            group_id[j] = g_idx
            twin[i] = j
            twin[j] = i
        else:
            groups.append((i,))
            seen[i] = True
            group_id[i] = g_idx
            twin[i] = i
    return groups, group_id, twin


@torch.no_grad()
def build_mirror_bin_map(bones_lib: Any) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build mirror-twin bin mapping for `_M` clip pairs (64,722 pairs on BONES-SEED)."""
    dev = bones_lib.device
    names = bones_lib.names
    idx_map = {n: i for i, n in enumerate(names)}
    twin = torch.arange(len(names), dtype=torch.long, device=dev)
    pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    if pairs:
        p_t = torch.tensor(pairs, dtype=torch.long, device=dev)
        twin[p_t[:, 0]] = p_t[:, 1]
        twin[p_t[:, 1]] = p_t[:, 0]

    first_bin = bones_lib.clip_bin_offset_i32.long()
    last_bin = (first_bin + bones_lib.bins_per_clip_i32.long() - 1).clamp_min(0)
    b_clip = bones_lib.bin_clip_i32.long()
    local = torch.arange(bones_lib.n_bins, dtype=torch.long, device=dev) - first_bin[b_clip]
    other = twin[b_clip]
    m_bin = first_bin[other] + torch.minimum(local, last_bin[other] - first_bin[other])
    m_has = (other != b_clip).float()
    return m_bin.contiguous(), m_has.contiguous(), len(pairs)


def save_curriculum_cache(
    bones_lib: Any,
    out_path: str | Path,
    *,
    seed: int = 0,
    clusters: int = 1024,
    iters: int = 12,
) -> Path:
    """Precompute and save exact bit-identical reference clusters & mirror-twin map for instant startup."""
    if hasattr(bones_lib, "wait_ref_ready"):
        bones_lib.wait_ref_ready()
    c_off, c_size, c_ord = compute_bones_reference_clusters(bones_lib, clusters=clusters, iters=iters, seed=seed)
    m_bin, m_has, n_pairs = build_mirror_bin_map(bones_lib)
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "bones_curr_cache_v1",
        "n_clips": int(bones_lib.n_clips),
        "n_bins": int(bones_lib.n_bins),
        "n_frames": int(bones_lib.n_frames),
        "names_sha256": str(getattr(bones_lib, "names_sha256", "")),
        "seed": int(seed),
        "clusters": int(clusters),
        "iters": int(iters),
        "cluster_offset": c_off.cpu(),
        "cluster_size": c_size.cpu(),
        "cluster_order": c_ord.cpu(),
        "mirror_bin": m_bin.cpu(),
        "mirror_has": m_has.cpu(),
        "n_mirror_pairs": int(n_pairs),
    }
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
    return p


class RealPhysicsCarryBank:
    """Compact hashed per-bin real-physics carried-state bank (~27 MB VRAM, 100% CUDA-Graph-safe)."""

    def __init__(self, device: torch.device, slots: int = CARRY_SLOTS):
        assert (slots & (slots - 1)) == 0, "slots must be power of two"
        self.device = device
        self.slots = int(slots)
        self.mask = self.slots - 1
        # Extra spare slot at index `slots` absorbs inactive writes cleanly!
        rows = self.slots + 1
        self.p_f32 = torch.zeros((rows, 3), dtype=torch.float32, device=device)
        # q_rest(33) + v(35) + pa(29) = 97 fp16 values
        self.state_f16 = torch.zeros((rows, 97), dtype=torch.float16, device=device)
        self.frame_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)
        self.bin_i32 = torch.full((rows,), -1, dtype=torch.int32, device=device)

    @torch.no_grad()
    def lookup_and_apply(
        self,
        rst_frames: torch.Tensor,
        rst_bins: torch.Tensor,
        at_start: torch.Tensor,
        rst_q: torch.Tensor,
        rst_v: torch.Tensor,
        rst_pa: torch.Tensor,
    ) -> torch.Tensor:
        """Overwrite mid-clip reset states where a matching real-physics carried state exists."""
        if not (
            _HAS_TRITON
            and self.device.type == "cuda"
            and rst_q.is_contiguous()
            and rst_v.is_contiguous()
            and rst_pa.is_contiguous()
            and rst_frames.dtype == torch.int32
            and rst_bins.dtype == torch.int32
        ):
            raise RuntimeError("RealPhysicsCarryBank.lookup_and_apply requires CUDA + Triton.")
        W = int(rst_frames.shape[0])
        out_use = torch.empty((W,), dtype=torch.bool, device=self.device)
        _carry_bank_lookup_apply_kernel[(W,)](
            rst_frames,
            rst_bins,
            at_start.view(torch.uint8),
            rst_q,
            rst_v,
            rst_pa,
            out_use.view(torch.uint8),
            self.p_f32,
            self.state_f16,
            self.frame_i32,
            self.bin_i32,
            CARRY_MASK=self.mask,
            num_warps=4,
        )
        return out_use


class BonesFailureCurriculum:
    """MimicNow-inspired Failure Review + Reverse Bisection + Type-Balanced Base Curriculum for SymSAPO."""

    def __init__(
        self,
        bones_lib: Any,
        num_envs: int,
        max_episode_steps: int,
        *,
        review_share: float = 0.60,
        reverse_share: float = 0.20,
        start_iters: int = 40,
        review_capacity: int = 1024,
        review_levels: int = 2,
        review_recent: int = 3,
        reverse_max_lead: int = 8,
        reverse_top_k: int = 512,
        window_bins: int = 1,
        decay_per_step: float = 0.9995,
        deficit_weight: float = 0.5,
        near_miss_weight: float = 1.0,
        severity_power: float = 2.0,
        unverified_steps: float = 100.0,
        use_carried_states: bool = True,
        seed: int = 0,
        # 2-stage / linearly annealed curriculum schedule (100% backwards-compatible defaults)
        review_share_end: float | None = None,
        reverse_share_end: float | None = None,
        stage2_start_frac: float = 0.5,
        total_wall_s: float | None = None,
        stage2_ramp_frac: float | None = None,
        exam_every_s: float = 300.0,
        exam_every_s_stage2: float | None = None,
        # Pure real-fall priority mode (laser-focus on actual real-physics exam falls, strip fail_risk noise)
        real_falls_only: bool = False,
        stage2_real_falls_only: bool = True,
        real_fall_top_k: int = 0,
        real_fall_fallback_top_k: int = 64,
        real_fall_mirror_twins: bool = True,
        # Stage-2 Pure Frontier Practice + quantile outlier clamp
        frontier_share: float = 0.0,
        frontier_share_end: float | None = None,
        frontier_win_frames: int = 50,
        hard_floor_q: float = 0.0,
        # Tier-1 #1: Offline 7-class risky moments + rare postures sampling (opt-in, zero change when OFF)
        tier1_tables_pt: str | None = None,
        tier1_moments_share: float = 0.0,
        tier1_moments_late_share: float | None = None,
        tier1_postures_share: float = 0.0,
        tier1_postures_late_share: float | None = None,
        tier1_lead_min: int = 75,
        tier1_lead_max: int = 145,
        tier1_stage2_scale: float = 1.0,
        stage2_start_iter: int = -1,
        stage2_ramp_iters: int = -1,
        curriculum_cache_pt: str | Path | None = None,
    ):
        self.lib = bones_lib
        self.device = bones_lib.device
        dev = self.device
        self.num_envs = int(num_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.n_bins = int(bones_lib.n_bins)
        self.n_clips = int(bones_lib.n_clips)

        # 2-stage / linearly annealed share schedule backed by fixed-address GPU scalars (zero CUDA-graph recapture!)
        self.review_share_init = float(min(max(review_share, 0.0), 1.0))
        self.reverse_share_init = float(min(max(reverse_share, 0.0), max(0.0, 1.0 - self.review_share_init)))
        self.review_share_end = (
            self.review_share_init if review_share_end is None else float(min(max(review_share_end, 0.0), 1.0))
        )
        self.reverse_share_end = (
            self.reverse_share_init
            if reverse_share_end is None
            else float(min(max(reverse_share_end, 0.0), max(0.0, 1.0 - self.review_share_end)))
        )
        self.stage2_start_frac = float(min(max(stage2_start_frac, 0.0), 1.0))
        self.total_wall_s = None if total_wall_s is None else float(total_wall_s)
        self.stage2_ramp_frac = None if stage2_ramp_frac is None else float(max(stage2_ramp_frac, 0.0))
        self.exam_every_s_stage1 = float(exam_every_s)
        self.exam_every_s_stage2 = (
            self.exam_every_s_stage1 if exam_every_s_stage2 is None else float(exam_every_s_stage2)
        )
        self.in_stage2 = False
        self.stage2_alpha = 0.0

        self._review_share = self.review_share_init
        self._reverse_share = self.reverse_share_init
        self.review_share_t = torch.tensor([self._review_share], dtype=torch.float32, device=dev)
        self.reverse_share_t = torch.tensor([self._reverse_share], dtype=torch.float32, device=dev)
        self.review_plus_rev_t = torch.tensor(
            [min(self._review_share + self._reverse_share, 1.0)], dtype=torch.float32, device=dev
        )

        # Stage-2 Frontier Practice + hard_floor_q quantile clamp (100% backwards-compatible defaults!)
        self.frontier_share_init = float(min(max(frontier_share, 0.0), 1.0))
        self.frontier_share_end = (
            self.frontier_share_init if frontier_share_end is None else float(min(max(frontier_share_end, 0.0), 1.0))
        )
        self.frontier_win_frames = max(int(frontier_win_frames), 1)
        self._frontier_share = self.frontier_share_init
        self.frontier_share_t = torch.tensor([self._frontier_share], dtype=torch.float32, device=dev)
        if not (0.0 <= float(hard_floor_q) < 0.5):
            raise ValueError(f"hard_floor_q must be in [0.0, 0.5), got {hard_floor_q}")
        self.hard_floor_q = float(hard_floor_q)

        # Pure real-fall priority configuration
        self.real_falls_only = bool(real_falls_only)
        self.stage2_real_falls_only = bool(stage2_real_falls_only)
        self.real_fall_top_k = int(max(real_fall_top_k, 0))
        self.real_fall_fallback_top_k = int(max(real_fall_fallback_top_k, 0))
        self.real_fall_mirror_twins = bool(real_fall_mirror_twins)
        self.exam_count = 0

        self.start_iters = int(start_iters)
        self.rv_capacity = int(review_capacity)
        self.rv_levels = int(review_levels)
        self.review_recent = int(review_recent)
        self.reverse_max_lead = int(reverse_max_lead)
        self.reverse_top_k = int(reverse_top_k)
        self.window_bins = int(window_bins)
        self.decay_per_step = float(decay_per_step)
        self.deficit_weight = float(deficit_weight)
        self.near_miss_weight = float(near_miss_weight)
        self.severity_power = float(severity_power)
        self.unverified_steps = float(unverified_steps)
        self.use_carried_states = bool(use_carried_states)

        # Bin geometry shortcuts
        self.bin_start = bones_lib.bin_start_i32
        self.bin_valid_len = bones_lib.bin_valid_len_i32
        self.bin_clip = bones_lib.bin_clip_i32
        self.nonempty = self.bin_valid_len > 0

        # 1 & 2. Type-balanced 1024-cluster base coverage + Mirror-twin pooling (fast cached load with strict validation!)
        t0 = time.perf_counter()
        cache_p: Path | None = None
        if curriculum_cache_pt:
            cand = Path(curriculum_cache_pt)
            if not cand.is_file():
                raise FileNotFoundError(f"Explicit curriculum_cache_pt not found: {cand}")
            cache_p = cand
        elif getattr(bones_lib, "source_dir", None) is not None:
            cand = Path(bones_lib.source_dir) / f"curr_cache_seed{int(seed)}.pt"
            if cand.is_file():
                cache_p = cand

        loaded_cache = False
        if cache_p is not None:
            cc = torch.load(cache_p, map_location="cpu", weights_only=False)
            if not isinstance(cc, dict) or cc.get("format") != "bones_curr_cache_v1":
                raise ValueError(f"Stale or unsupported curriculum cache format in {cache_p}: {cc.get('format') if isinstance(cc, dict) else type(cc)}")
            if int(cc.get("n_clips", -1)) != self.n_clips:
                raise ValueError(f"Curriculum cache n_clips={cc.get('n_clips')} != catalog n_clips={self.n_clips} ({cache_p})")
            if int(cc.get("n_bins", -1)) != self.n_bins:
                raise ValueError(f"Curriculum cache n_bins={cc.get('n_bins')} != catalog n_bins={self.n_bins} ({cache_p})")
            if cc.get("n_frames") is not None and int(cc["n_frames"]) != int(bones_lib.n_frames):
                raise ValueError(f"Curriculum cache n_frames={cc.get('n_frames')} != catalog n_frames={bones_lib.n_frames} ({cache_p})")
            if int(cc.get("seed", -1)) != int(seed):
                raise ValueError(f"Curriculum cache seed={cc.get('seed')} != requested seed={seed} ({cache_p})")
            if int(cc.get("clusters", -1)) != 1024 or int(cc.get("iters", -1)) != 12:
                raise ValueError(
                    f"Curriculum cache clusters/iters=({cc.get('clusters')},{cc.get('iters')}) != (1024,12) ({cache_p})"
                )
            verify_names_sha256(
                cc.get("names_sha256"),
                bones_lib.names,
                label=str(cache_p),
                expected_sha=getattr(bones_lib, "names_sha256", None),
            )
            self.cluster_offset = cc["cluster_offset"].to(dev).contiguous()
            self.cluster_size = cc["cluster_size"].to(dev).contiguous()
            self.cluster_order = cc["cluster_order"].to(dev).contiguous()
            self.n_clusters = int(self.cluster_size.shape[0])
            self.mirror_bin = cc["mirror_bin"].to(dev).contiguous()
            self.mirror_has = cc["mirror_has"].to(dev).contiguous()
            self.n_mirror_pairs = int(cc["n_mirror_pairs"])
            loaded_cache = True
            print(
                f"[BonesFailureCurriculum] loaded cached {self.n_clusters} clusters & {self.n_mirror_pairs} mirror pairs "
                f"across {self.n_bins:,} bins in {time.perf_counter() - t0:.3f}s ({cache_p.name})",
                flush=True,
            )

        if not loaded_cache:
            if hasattr(bones_lib, "wait_ref_ready"):
                bones_lib.wait_ref_ready()
            self.cluster_offset, self.cluster_size, self.cluster_order = compute_bones_reference_clusters(
                bones_lib, clusters=1024, iters=12, seed=seed
            )
            self.n_clusters = int(self.cluster_size.shape[0])
            self.mirror_bin, self.mirror_has, self.n_mirror_pairs = build_mirror_bin_map(bones_lib)
            print(
                f"[BonesFailureCurriculum] built {self.n_clusters} reference clusters & {self.n_mirror_pairs} mirror pairs "
                f"across {self.n_bins:,} bins in {time.perf_counter() - t0:.2f}s",
                flush=True,
            )

        # 3. Decayed per-bin evidence tensors (~55 MB VRAM)
        nb = self.n_bins
        self.failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.deficits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.near = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.sim_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_visits = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.fs_failures = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.flag_visits = torch.full((nb,), float("inf"), dtype=torch.float32, device=dev)
        self.last_hazard = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Exam flags & review graduation levels
        self.ucb_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_real_fall_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_real_fall_severity = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.exam_worst_margin_flag = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.exam_worst_margin_severity = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.recent_flags: list[torch.Tensor] = []
        self.rv_member = torch.zeros((nb,), dtype=torch.bool, device=dev)
        self.rv_level = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_falls = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.rv_safe = torch.zeros((nb,), dtype=torch.float32, device=dev)

        # Reverse bisection [lo, hi] per bin (spare slot at nb absorbs inactive writes!)
        self.lo = torch.full((nb + 1,), -1, dtype=torch.int32, device=dev)
        self.hi = torch.full((nb + 1,), self.reverse_max_lead + 1, dtype=torch.int32, device=dev)

        # Fixed-address caches refreshed OUTSIDE the CUDA graph every 10 iters!
        self.review_cdf_compact = torch.zeros((self.rv_capacity,), dtype=torch.float64, device=dev)
        self.review_bins_compact = torch.zeros((self.rv_capacity,), dtype=torch.int32, device=dev)
        self.review_len = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.review_active = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.reverse_set = torch.zeros((self.reverse_top_k,), dtype=torch.int32, device=dev)
        self.reverse_len = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._reverse_len_host: int = 0

        # Stage-2 Frontier Practice fixed-address GPU caches
        self.clip_fail_frame = torch.full((self.n_clips,), -1, dtype=torch.int32, device=dev)
        self.frontier_lo_frame = bones_lib.starts_i32.clone()
        self.frontier_masses = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self.frontier_cdf = torch.zeros((nb,), dtype=torch.float64, device=dev)
        self.frontier_active = torch.zeros((1,), dtype=torch.bool, device=dev)
        self.n_frontier_clips: int = 0
        self._fell_cnt_buf = torch.zeros((nb,), dtype=torch.float32, device=dev)
        self._mean_def_buf = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._sample_rng_step = torch.zeros((1,), dtype=torch.int32, device=dev)
        self._carry_winner = torch.full((CARRY_SLOTS,), -1, dtype=torch.int32, device=dev)
        self._cap_bin_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._exam_real_fall_idx: torch.Tensor = torch.empty((0,), dtype=torch.int64, device=dev)
        self._exam_worst_margin_idx: torch.Tensor = torch.empty((0,), dtype=torch.int64, device=dev)
        self._exam_idx_cached: bool = False
        self._use_triton: bool = bool(_HAS_TRITON and dev.type == "cuda")
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)

        # Per-env live state tracking (fixed-shape [W] for CUDA graph!)
        W = self.num_envs
        self.env_from_start = torch.ones((W,), dtype=torch.bool, device=dev)
        self.env_rv_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_target = torch.full((W,), -1, dtype=torch.int32, device=dev)
        self.env_rev_lead = torch.zeros((W,), dtype=torch.int32, device=dev)
        self.last_rst_is_hard = torch.zeros((W,), dtype=torch.bool, device=dev)

        # Carried-state bank (hashed per-bin)
        self.carry_bank: RealPhysicsCarryBank | None = RealPhysicsCarryBank(dev) if self.use_carried_states else None
        self.iter_count = 0

        # Tier-1 #1: Offline 7-class risky moments + rare postures CSR tables on GPU
        self.tier1_moments_share_init = float(min(max(tier1_moments_share, 0.0), 1.0))
        self.tier1_moments_share_end = (
            self.tier1_moments_share_init
            if (tier1_moments_late_share is None or float(tier1_moments_late_share) < 0.0)
            else float(min(max(tier1_moments_late_share, 0.0), 1.0))
        )
        self.tier1_postures_share_init = float(min(max(tier1_postures_share, 0.0), 1.0))
        self.tier1_postures_share_end = (
            self.tier1_postures_share_init
            if (tier1_postures_late_share is None or float(tier1_postures_late_share) < 0.0)
            else float(min(max(tier1_postures_late_share, 0.0), 1.0))
        )
        self._tier1_mom_share = self.tier1_moments_share_init
        self._tier1_post_share = self.tier1_postures_share_init
        self.tier1_mom_share_t = torch.tensor([self._tier1_mom_share], dtype=torch.float32, device=dev)
        self.tier1_post_share_t = torch.tensor([self._tier1_post_share], dtype=torch.float32, device=dev)
        self.tier1_lead_min = max(int(tier1_lead_min), 0)
        self.tier1_lead_max = max(int(tier1_lead_max), self.tier1_lead_min)
        self.tier1_stage2_scale = float(min(max(tier1_stage2_scale, 0.0), 1.0))
        self.stage2_start_iter = int(stage2_start_iter)
        self.stage2_ramp_iters = int(stage2_ramp_iters)
        self.has_tier1 = False
        self.t1_mom_nkinds = 0
        self.t1_n_postures = 0
        self.t1_mom_off = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.t1_mom_clip = self._dummy_i32
        self.t1_mom_first = self._dummy_i32
        self.t1_mom_last = self._dummy_i32
        self.t1_mom_kinds = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.t1_post_off = torch.zeros((2,), dtype=torch.int32, device=dev)
        self.t1_post_clip = self._dummy_i32
        self.t1_post_first = self._dummy_i32
        self.t1_post_last = self._dummy_i32
        need_tier1 = (
            self.tier1_moments_share_init > 0.0
            or self.tier1_moments_share_end > 0.0
            or self.tier1_postures_share_init > 0.0
            or self.tier1_postures_share_end > 0.0
        )
        if need_tier1 and not tier1_tables_pt:
            raise ValueError(
                "Tier-1 moments/postures shares are > 0, but tier1_tables_pt was not provided! "
                "Pass --tier1-tables <path> or zero out --tier1-*-share for a no-Tier-1 ablation."
            )
        if tier1_tables_pt and need_tier1:
            t1_path = Path(str(tier1_tables_pt))
            if not t1_path.is_file():
                raise FileNotFoundError(f"Tier-1 tables file not found: {t1_path}")
            t1 = torch.load(str(t1_path), map_location="cpu", weights_only=False)
            t1_n_clips = int(t1.get("n_clips", -1))
            if t1_n_clips != self.n_clips:
                raise ValueError(f"tier1_tables n_clips={t1_n_clips} != bones_lib.n_clips={self.n_clips} ({t1_path})")
            verify_names_sha256(
                t1.get("names_sha256") or t1.get("motion_names_sha256"),
                bones_lib.names,
                label=str(t1_path),
                expected_sha=getattr(bones_lib, "names_sha256", None),
            )
            self.tier1_tables_path = str(t1_path.resolve())
            self.t1_mom_off = torch.as_tensor(t1["mom_off"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_clip = torch.as_tensor(t1["mom_clip"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_first = torch.as_tensor(t1["mom_first"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_last = torch.as_tensor(t1["mom_last"], dtype=torch.int32, device=dev).contiguous()
            active_k = torch.as_tensor(t1["mom_active_kinds"], dtype=torch.int32, device=dev).contiguous()
            self.t1_mom_nkinds = int(active_k.numel())
            self.t1_mom_kinds = torch.zeros((8,), dtype=torch.int32, device=dev)
            if self.t1_mom_nkinds > 0:
                self.t1_mom_kinds[: self.t1_mom_nkinds].copy_(active_k[:8])
            if self.t1_mom_clip.numel() == 0:
                self.t1_mom_clip = self._dummy_i32
                self.t1_mom_first = self._dummy_i32
                self.t1_mom_last = self._dummy_i32
            self.t1_post_off = torch.as_tensor(t1["post_off"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_clip = torch.as_tensor(t1["post_clip"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_first = torch.as_tensor(t1["post_first"], dtype=torch.int32, device=dev).contiguous()
            self.t1_post_last = torch.as_tensor(t1["post_last"], dtype=torch.int32, device=dev).contiguous()
            self.t1_n_postures = max(int(self.t1_post_off.numel()) - 1, 0)
            if self.t1_post_clip.numel() == 0:
                self.t1_post_clip = self._dummy_i32
                self.t1_post_first = self._dummy_i32
                self.t1_post_last = self._dummy_i32
                self.t1_n_postures = 0
            self.has_tier1 = (self.t1_mom_nkinds > 0) or (self.t1_n_postures > 0)
            print(
                f"[BonesFailureCurriculum] Tier-1 #1 tables loaded: moments={int(self.t1_mom_clip.numel()):,} "
                f"({self.t1_mom_nkinds} kinds, share={self.tier1_moments_share_init:.2f}->{self.tier1_moments_share_end:.2f}), "
                f"postures={self.t1_n_postures} classes / {int(self.t1_post_clip.numel()):,} visits "
                f"(share={self.tier1_postures_share_init:.2f}->{self.tier1_postures_share_end:.2f})",
                flush=True,
            )

    @property
    def review_share(self) -> float:
        return self._review_share

    @review_share.setter
    def review_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), 1.0))
        self._review_share = v
        self.review_share_t.fill_(v)
        self.review_plus_rev_t.fill_(min(self._review_share + self._reverse_share, 1.0))

    @property
    def reverse_share(self) -> float:
        return self._reverse_share

    @reverse_share.setter
    def reverse_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), max(0.0, 1.0 - self._review_share)))
        self._reverse_share = v
        self.reverse_share_t.fill_(v)
        self.review_plus_rev_t.fill_(min(self._review_share + self._reverse_share, 1.0))

    @property
    def frontier_share(self) -> float:
        return self._frontier_share

    @frontier_share.setter
    def frontier_share(self, val: float) -> None:
        v = float(min(max(val, 0.0), 1.0))
        self._frontier_share = v
        self.frontier_share_t.fill_(v)

    @property
    def is_real_falls_only_active(self) -> bool:
        """True when Pure Real-Fall Priority Mode is enabled explicitly or via Stage-2 transition."""
        return bool(self.real_falls_only or (self.in_stage2 and self.stage2_real_falls_only))

    def trigger_stage2_now(self, current_iter: int) -> bool:
        """Online Anytime convergence trigger: start Stage-2 immediately at `current_iter`."""
        it_i = int(current_iter)
        if self.stage2_start_iter >= 0 and self.stage2_start_iter <= it_i:
            return False
        self.stage2_start_iter = it_i
        if self.stage2_ramp_iters <= 0:
            self.stage2_ramp_iters = 2500
        return True

    def _eval_stage2(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> tuple[bool, float]:
        if current_iter is not None and self.stage2_start_iter >= 0:
            if int(current_iter) < self.stage2_start_iter:
                return False, 0.0
            ramp_i = self.stage2_ramp_iters if self.stage2_ramp_iters > 0 else max(int((total_iters or 1) * (self.stage2_ramp_frac or 0.1)), 1)
            alpha = 1.0 if ramp_i <= 0 else min(max(float(int(current_iter) - self.stage2_start_iter) / float(ramp_i), 0.0), 1.0)
            return True, alpha

        p: float | None = None
        if progress is not None:
            p = float(progress)
        elif wall_s is not None and self.total_wall_s is not None and self.total_wall_s > 0.0:
            p = float(wall_s) / self.total_wall_s
        elif current_iter is not None and total_iters is not None and total_iters > 0:
            p = float(current_iter) / float(total_iters)

        if p is None:
            return self.in_stage2, self.stage2_alpha

        in_s2 = p >= self.stage2_start_frac
        if not in_s2:
            return False, 0.0
        ramp_f = self.stage2_ramp_frac if self.stage2_ramp_frac is not None else max(1.0 - self.stage2_start_frac, 0.0)
        alpha = 1.0 if ramp_f <= 0.0 else min(max((p - self.stage2_start_frac) / ramp_f, 0.0), 1.0)
        return True, alpha

    def current_exam_every_s(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> float:
        """Return dynamic exam cadence in seconds (`exam_every_s` in Stage 1 -> `exam_every_s_stage2` in Stage 2)."""
        in_s2, _ = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        return self.exam_every_s_stage2 if in_s2 else self.exam_every_s_stage1

    @torch.no_grad()
    def update_schedule(
        self,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        current_iter: int | None = None,
        total_iters: int | None = None,
    ) -> dict[str, float | bool]:
        """Update 2-stage / linearly annealed shares in-place on GPU (ZERO CUDA-graph recapture required!)."""
        in_s2, alpha = self._eval_stage2(
            wall_s=wall_s, progress=progress, current_iter=current_iter, total_iters=total_iters
        )
        self.in_stage2 = bool(in_s2)
        self.stage2_alpha = float(alpha)

        cur_rv = self.review_share_init + alpha * (self.review_share_end - self.review_share_init)
        cur_rev = self.reverse_share_init + alpha * (self.reverse_share_end - self.reverse_share_init)
        cur_fr = self.frontier_share_init + alpha * (self.frontier_share_end - self.frontier_share_init)
        cur_rv = float(min(max(cur_rv, 0.0), 1.0))
        cur_rev = float(min(max(cur_rev, 0.0), max(0.0, 1.0 - cur_rv)))
        cur_fr = float(min(max(cur_fr, 0.0), 1.0))

        self._review_share = cur_rv
        self._reverse_share = cur_rev
        self._frontier_share = cur_fr
        self.review_share_t.fill_(cur_rv)
        self.reverse_share_t.fill_(cur_rev)
        self.review_plus_rev_t.fill_(min(cur_rv + cur_rev, 1.0))
        self.frontier_share_t.fill_(cur_fr)

        t1_s2_mult = 1.0 + alpha * (self.tier1_stage2_scale - 1.0)
        cur_t1_m = float(
            min(max((self.tier1_moments_share_init + alpha * (self.tier1_moments_share_end - self.tier1_moments_share_init)) * t1_s2_mult, 0.0), 1.0)
        )
        cur_t1_p = float(
            min(max((self.tier1_postures_share_init + alpha * (self.tier1_postures_share_end - self.tier1_postures_share_init)) * t1_s2_mult, 0.0), max(0.0, 1.0 - cur_t1_m))
        )
        self._tier1_mom_share = cur_t1_m
        self._tier1_post_share = cur_t1_p
        self.tier1_mom_share_t.fill_(cur_t1_m)
        self.tier1_post_share_t.fill_(cur_t1_p)

        return {
            "in_stage2": self.in_stage2,
            "stage2_alpha": self.stage2_alpha,
            "review_share": self._review_share,
            "reverse_share": self._reverse_share,
            "frontier_share": self._frontier_share,
            "tier1_moments_share": self._tier1_mom_share,
            "tier1_postures_share": self._tier1_post_share,
            "exam_every_s": self.exam_every_s_stage2 if self.in_stage2 else self.exam_every_s_stage1,
            "real_falls_only_active": self.is_real_falls_only_active,
        }

    @staticmethod
    @torch.no_grad()
    def _gpu_quantile(vals: torch.Tensor, q: float, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Exact linear-interpolated masked quantile on GPU (~0.13 ms on 1M bins via tail topk)."""
        v = vals.reshape(-1)
        vv = v[mask.reshape(-1)] if mask is not None else v
        nn = int(vv.numel())
        if nn <= 0:
            return torch.zeros((), dtype=vals.dtype, device=vals.device)
        if nn == 1:
            return vv[0]
        qf = float(min(max(q, 0.0), 1.0))
        pos = qf * float(nn - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        k_top = nn - lo
        if k_top <= 8192:
            top = torch.topk(vv, k_top, largest=True, sorted=True).values
            v_lo = top[-1]
            v_hi = top[-2] if hi > lo else v_lo
        elif hi + 1 <= 8192:
            bot = torch.topk(vv, hi + 1, largest=False, sorted=True).values
            v_lo = bot[lo]
            v_hi = bot[hi]
        else:
            v_lo = torch.kthvalue(vv, lo + 1).values
            v_hi = torch.kthvalue(vv, hi + 1).values if hi > lo else v_lo
        return (v_lo + (pos - float(lo)) * (v_hi - v_lo)).to(vals.dtype)

    @torch.no_grad()
    def rebuild_frontier_cdf(self) -> int:
        """Vectorized GPU Frontier Practice bin masses: equal total mass per failing clip (`fail_frame >= 0`),
        spread uniformly over valid frames in `[max(clip_start, fail_frame - frontier_win_frames), clip_end)`."""
        ff = self.clip_fail_frame
        is_fail_c = ff >= 0
        n_fail = int(is_fail_c.sum().item())
        self.n_frontier_clips = n_fail
        if n_fail == 0:
            self.frontier_masses.zero_()
            self.frontier_cdf.zero_()
            self.frontier_lo_frame.copy_(self.lib.starts_i32)
            self.frontier_active.fill_(False)
            return 0

        c_start = self.lib.starts_i32
        c_end = self.lib.clip_end_i32
        lo_c = torch.maximum(c_start, ff - self.frontier_win_frames)
        # Ensure lo_c <= clip_end - 1 so every failing clip covers at least 1 valid non-terminal frame
        lo_c = torch.minimum(lo_c, (c_end - 1).clamp_min(c_start))
        hi_c = torch.maximum(c_end, lo_c + 1)
        span_c = (hi_c - lo_c).to(torch.float64).clamp_min(1.0)
        self.frontier_lo_frame.copy_(torch.where(is_fail_c, lo_c, c_start))

        b_clip = self.bin_clip.long()
        b_fail = is_fail_c[b_clip] & self.nonempty
        b_lo = self.bin_start
        b_hi = self.bin_start + self.bin_valid_len
        ov_lo = torch.maximum(b_lo, lo_c[b_clip])
        ov_hi = torch.minimum(b_hi, hi_c[b_clip])
        overlap = (ov_hi - ov_lo).clamp_min(0).to(torch.float64)
        mass_b = torch.where(b_fail, overlap / span_c[b_clip], torch.zeros_like(overlap))

        tot = mass_b.sum()
        if float(tot.item()) <= 0.0:
            self.frontier_masses.zero_()
            self.frontier_cdf.zero_()
            self.frontier_active.fill_(False)
            self.n_frontier_clips = 0
            return 0

        norm_m = mass_b / tot
        self.frontier_masses.copy_(norm_m.to(torch.float32))
        torch.cumsum(norm_m, dim=0, out=self.frontier_cdf)
        self.frontier_cdf.div_(self.frontier_cdf[-1].clamp_min(1e-30))
        self.frontier_cdf[-1].fill_(1.0)
        self.frontier_active.fill_(True)
        return n_fail

    def _with_twins(self, mask: torch.Tensor) -> torch.Tensor:
        return mask | (mask[self.mirror_bin] & (self.mirror_has > 0.0))

    @torch.no_grad()
    def sample_reset_pool(
        self,
        out_frames: torch.Tensor,
        out_bins: torch.Tensor,
        out_max_ep: torch.Tensor,
        out_at_start: torch.Tensor,
        out_rv_target: torch.Tensor,
        out_rev_target: torch.Tensor,
        out_rev_lead: torch.Tensor,
    ) -> None:
        """100% CUDA-Graph-safe branchless reset pool generator (base + review + reverse bisection + frontier)."""
        dev = self.device
        W = int(out_frames.shape[0])

        if (
            self._use_triton
            and out_frames.dtype == torch.int32
            and out_bins.dtype == torch.int32
            and out_max_ep.dtype == torch.int32
            and out_at_start.dtype == torch.bool
            and W == self.num_envs
        ):
            torch.randint(0, 0x7FFFFFFF, (1,), dtype=torch.int32, device=dev, out=self._sample_rng_step)
            fr_bs = max(1, int(self.n_bins).bit_length())
            rv_bs = max(1, int(self.rv_capacity).bit_length())
            _curr_sample_reset_pool_fused_kernel[(W,)](
                self._sample_rng_step,
                self.cluster_offset,
                self.cluster_size,
                self.cluster_order,
                self.review_cdf_compact,
                self.review_bins_compact,
                self.review_len,
                self.review_active.view(torch.uint8),
                self.reverse_set,
                self.reverse_len,
                self.lo,
                self.hi,
                self.frontier_cdf,
                self.frontier_lo_frame,
                self.frontier_active.view(torch.uint8),
                self.frontier_share_t,
                self.review_share_t,
                self.review_plus_rev_t,
                self.t1_mom_off,
                self.t1_mom_clip,
                self.t1_mom_first,
                self.t1_mom_last,
                self.t1_mom_kinds,
                self.t1_post_off,
                self.t1_post_clip,
                self.t1_post_first,
                self.t1_post_last,
                self.tier1_mom_share_t,
                self.tier1_post_share_t,
                self.bin_start,
                self.bin_valid_len,
                self.bin_clip,
                self.lib.starts_i32,
                self.lib.clip_end_i32,
                self.lib.clip_bin_offset_i32,
                self.lib.clip_id_i32,
                out_frames,
                out_bins,
                out_max_ep,
                out_at_start.view(torch.uint8),
                out_rv_target,
                out_rev_target,
                out_rev_lead,
                self.last_rst_is_hard.view(torch.uint8),
                W,
                self.n_clusters,
                self.n_bins,
                self.max_episode_steps,
                self.window_bins,
                self.reverse_max_lead,
                self.reverse_top_k,
                self.t1_mom_nkinds,
                self.t1_n_postures,
                self.tier1_lead_min,
                self.tier1_lead_max,
                BIN_SIZE_C=BIN_SIZE,
                PRED_PROB=PREDECESSOR_PROB,
                FR_BS_ITERS=fr_bs,
                RV_BS_ITERS=rv_bs,
                HAS_TIER1=1 if self.has_tier1 else 0,
                num_warps=1,
            )
            return

        raise RuntimeError("BonesFailureCurriculum.sample_reset_pool requires CUDA + Triton with matching num_envs.")

    def observe_rollout_graph(
        self,
        frames_pre_h: torch.Tensor,     # [H, W] int32
        frames_post_h: torch.Tensor,    # [H, W] int32
        q_post_h: list[torch.Tensor],   # list of H tensors [W, 36]
        v_post_h: list[torch.Tensor],   # list of H tensors [W, 35]
        pa_post_h: list[torch.Tensor],  # list of H tensors [W, 29]
        ref_qpos_h: torch.Tensor,       # [H, 2*W, 36] (index 0..W is f_post!)
        rew_pure_h: torch.Tensor,       # [H, W] f32
        term_h: torch.Tensor,           # [H, W] bool
        done_h: torch.Tensor,           # [H, W] bool
        max_ep_per_env: torch.Tensor,   # [W] int32 (updated in-place on done!)
        rst_from_start: torch.Tensor,   # [W] bool (at_start | used_carry)
        rst_rv_target: torch.Tensor,    # [W] int32
        rst_rev_target: torch.Tensor,   # [W] int32
        rst_rev_lead: torch.Tensor,     # [W] int32
        rst_max_ep: torch.Tensor,       # [W] int32
    ) -> None:
        """Update all per-bin failure/near-miss/deficit/bisection/carry stats inside the CUDA graph."""
        if not self._use_triton:
            raise RuntimeError("BonesFailureCurriculum.observe_rollout_graph requires CUDA + Triton.")
        H, W = int(frames_post_h.shape[0]), int(frames_post_h.shape[1])
        dev = self.device
        q_po_t = _as_hw_view(q_post_h, dev)
        v_po_t = _as_hw_view(v_post_h, dev)
        pa_po_t = _as_hw_view(pa_post_h, dev)
        assert q_po_t is not None and v_po_t is not None and pa_po_t is not None
        f_pre_t = frames_pre_h if frames_pre_h.dtype == torch.int32 else frames_pre_h.to(torch.int32)
        f_po_t = frames_post_h if frames_post_h.dtype == torch.int32 else frames_post_h.to(torch.int32)
        term_t = term_h if term_h.dtype == torch.bool else term_h.to(torch.bool)
        done_t = done_h if done_h.dtype == torch.bool else done_h.to(torch.bool)
        rew_t = rew_pure_h if rew_pure_h.dtype == torch.float32 else rew_pure_h.float()
        rq_t = ref_qpos_h

        has_carry = self.carry_bank is not None
        cap_bin_buf = self._cap_bin_cache.get((H, W))
        if has_carry and cap_bin_buf is None:
            cap_bin_buf = torch.empty((H, W), dtype=torch.int32, device=dev)
            self._cap_bin_cache[(H, W)] = cap_bin_buf

        dec_h = self.decay_per_step ** H
        n_max_dz = max(self.n_bins, CARRY_SLOTS if has_carry else 0)
        block_dz = 1024
        _curr_decay_and_zero_kernel[(triton.cdiv(n_max_dz, block_dz),)](
            self.failures,
            self.visits,
            self.deficits,
            self.near,
            self.sim_failures,
            self.fs_visits,
            self.fs_failures,
            self._fell_cnt_buf,
            self._carry_winner,
            float(dec_h),
            self.n_bins,
            CARRY_SLOTS_C=CARRY_SLOTS,
            HAS_CARRY=1 if has_carry else 0,
            BLOCK=block_dz,
            num_warps=4,
        )

        block_w = 4
        _curr_env_rollout_fused_kernel[(triton.cdiv(W, block_w),)](
            f_pre_t, int(f_pre_t.stride(0)), int(f_pre_t.stride(1)),
            f_po_t, int(f_po_t.stride(0)), int(f_po_t.stride(1)),
            q_po_t, int(q_po_t.stride(0)), int(q_po_t.stride(1)),
            rq_t, int(rq_t.stride(0)), int(rq_t.stride(1)),
            rew_t, int(rew_t.stride(0)), int(rew_t.stride(1)),
            term_t.view(torch.uint8), int(term_t.stride(0)), int(term_t.stride(1)),
            done_t.view(torch.uint8), int(done_t.stride(0)), int(done_t.stride(1)),
            rst_from_start.view(torch.uint8),
            rst_rv_target,
            rst_rev_target,
            rst_rev_lead,
            rst_max_ep,
            self.env_from_start.view(torch.uint8),
            self.env_rv_target,
            self.env_rev_target,
            self.env_rev_lead,
            max_ep_per_env,
            self.lo,
            self.hi,
            self.lib.clip_id_i32,
            self.lib.starts_i32,
            self.lib.clip_end_i32,
            self.lib.clip_bin_offset_i32,
            self.lib.last_i32,
            self.bin_clip,
            self.bin_start,
            self.failures,
            self.visits,
            self.sim_failures,
            self.fs_visits,
            self.fs_failures,
            self.flag_visits,
            self.deficits,
            self.near,
            self.rv_falls,
            self.rv_safe,
            self._fell_cnt_buf,
            cap_bin_buf if has_carry else self._dummy_i32,
            self._carry_winner,
            H,
            W,
            TOP_LEAD=self.reverse_max_lead + 1,
            CARRY_MASK=self.carry_bank.mask if has_carry else 0,
            BIN_SIZE_C=BIN_SIZE,
            INV_MAX_REW=1.0 / float(MAX_REWARD),
            HAS_CARRY=1 if has_carry else 0,
            BLOCK_W=block_w,
            num_warps=1,
        )

        if has_carry:
            assert self.carry_bank is not None and cap_bin_buf is not None
            _curr_carry_write_kernel[(W,)](
                cap_bin_buf,
                self._carry_winner,
                q_po_t, int(q_po_t.stride(0)), int(q_po_t.stride(1)),
                v_po_t, int(v_po_t.stride(0)), int(v_po_t.stride(1)),
                pa_po_t, int(pa_po_t.stride(0)), int(pa_po_t.stride(1)),
                f_po_t, int(f_po_t.stride(0)), int(f_po_t.stride(1)),
                self.carry_bank.p_f32,
                self.carry_bank.state_f16,
                self.carry_bank.frame_i32,
                self.carry_bank.bin_i32,
                H,
                W,
                CARRY_MASK=self.carry_bank.mask,
                num_warps=4,
            )

        _curr_bin_post_update_kernel[(triton.cdiv(self.n_bins, 1024),)](
            self._fell_cnt_buf,
            self.rv_falls,
            self.rv_safe,
            self.rv_member.view(torch.uint8),
            self.rv_level,
            self.nonempty.view(torch.uint8),
            self.mirror_bin,
            self.mirror_has,
            self.n_bins,
            FALLS_TO_JOIN_F=float(FALLS_TO_JOIN),
            RV_LEVELS_F=float(self.rv_levels),
            BLOCK=1024,
            num_warps=4,
        )

    def refresh_caches(
        self,
        current_iter: int,
        *,
        wall_s: float | None = None,
        progress: float | None = None,
        total_iters: int | None = None,
    ) -> None:
        """Called OUTSIDE CUDA graph every 10 iterations: updates schedule, hazard, Beta-Thompson CDF & reverse set."""
        self.iter_count = int(current_iter)
        if wall_s is not None or progress is not None or total_iters is not None:
            self.update_schedule(
                wall_s=wall_s,
                progress=progress,
                current_iter=current_iter,
                total_iters=total_iters,
            )

        if current_iter < self.start_iters:
            self.review_active.fill_(False)
            return

        # 1. Per-bin failure hazard (mirror-pooled, fused 1-kernel Triton + bit-exact 0.06ms radix quantile!)
        if self._use_triton:
            self._mean_def_buf[0].copy_(self.deficits.sum() / self.visits.sum().clamp_min(1e-30))
            _curr_compute_hazard_kernel[(triton.cdiv(self.n_bins, 1024),)](
                self.failures,
                self.visits,
                self.deficits,
                self.near,
                self.mirror_bin,
                self.mirror_has,
                self.nonempty.view(torch.uint8),
                self._mean_def_buf,
                self.last_hazard,
                self.n_bins,
                float(self.deficit_weight),
                float(self.near_miss_weight),
                float(self.severity_power),
                SEV_POW_IS_2=(abs(self.severity_power - 2.0) < 1e-9),
                BIN_SIZE_F=float(BIN_SIZE),
                BLOCK=1024,
                num_warps=4,
            )
            hazard = self.last_hazard
            if self.hard_floor_q > 0.0:
                cap_h = self._gpu_quantile(hazard, 1.0 - self.hard_floor_q, mask=self.nonempty)
                torch.minimum(hazard, cap_h, out=hazard)
        else:
            raise RuntimeError("BonesFailureCurriculum.refresh_caches requires CUDA + Triton.")

        rf_mode = self.is_real_falls_only_active
        sf = self.sim_failures

        # Helper to write compact [<=rv_capacity] review CDF (zero 1M-bin fp64 cumsum!)
        def _commit_review_cdf(top_idx: torch.Tensor, weights_f64: torch.Tensor) -> None:
            k = int(top_idx.numel())
            self.review_bins_compact[:k].copy_(top_idx.to(torch.int32))
            if k < self.rv_capacity:
                self.review_bins_compact[k:].copy_(top_idx[0].to(torch.int32))
            cdf_k = torch.cumsum(weights_f64, dim=0)
            cdf_k.div_(cdf_k[-1].clamp_min(1e-30))
            cdf_k[-1].fill_(1.0)
            self.review_cdf_compact[:k].copy_(cdf_k)
            if k < self.rv_capacity:
                self.review_cdf_compact[k:].fill_(1.0)
            self.review_len.fill_(k)
            self.review_active.fill_(True)

        # 2. Beta-Thompson sampling over review candidates
        rf_idx_cached: torch.Tensor | None = None
        rf_sev_cached: torch.Tensor | None = None
        rf_cand_mask: torch.Tensor | None = None
        if rf_mode:
            # Pure Real-Fall Priority Mode: use exam-cached indices (zero 1M-bin .nonzero() every 10 iters!)
            if self._exam_idx_cached and self._exam_real_fall_idx.numel() > 0:
                idx = self._exam_real_fall_idx
                sev_vec = self.exam_real_fall_severity
                rf_cand_mask = self.exam_real_fall_flag
            elif self._exam_idx_cached and self.exam_count > 0 and self._exam_worst_margin_idx.numel() > 0:
                idx = self._exam_worst_margin_idx
                sev_vec = self.exam_worst_margin_severity
                rf_cand_mask = self.exam_worst_margin_flag
            elif (not self._exam_idx_cached) and bool(self.exam_real_fall_flag.any()):
                cand = self.exam_real_fall_flag & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = self.exam_real_fall_severity
                rf_cand_mask = cand
            elif (not self._exam_idx_cached) and self.exam_count > 0 and bool(self.exam_worst_margin_flag.any()):
                cand = self.exam_worst_margin_flag & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = self.exam_worst_margin_severity
                rf_cand_mask = cand
            else:
                cand = (sf >= 1.0) & self.nonempty
                idx = cand.nonzero(as_tuple=False).flatten()
                sev_vec = sf
                rf_cand_mask = cand
            rf_idx_cached = idx
            rf_sev_cached = sev_vec

            if idx.numel() > 0:
                f = sf[idx] + 1.0  # +1 real-physics exam fall prior
                n = self.fs_visits[idx] / float(BIN_SIZE) + (sf[idx] - self.fs_failures[idx]).clamp_min(0.0) + 1.0
                m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1.0 - 1e-4)
                a = (f + m).clamp_min(1e-3)
                b = ((n + 1.0 - f).clamp_min(0.0) + (1.0 - m)).clamp_min(1e-3)
                draw = torch.distributions.Beta(a, b, validate_args=False).sample()
                k = min(self.rv_capacity, int(idx.numel()))
                top_vals, top_pos = torch.topk(draw, k)
                top_idx = idx[top_pos]
                sev_mult = 1.0 + 0.25 * sev_vec[top_idx].clamp(0.0, 4.0)
                _commit_review_cdf(top_idx, (top_vals.clamp_min(0.05) * sev_mult).to(torch.float64))
            else:
                self.review_active.fill_(False)
        else:
            cand = (self.ucb_flag | (sf >= 0.5)) & self.nonempty
            idx = cand.nonzero(as_tuple=False).flatten()
            if idx.numel() > 0:
                f = sf[idx]
                n = self.fs_visits[idx] / float(BIN_SIZE) + (f - self.fs_failures[idx]).clamp_min(0.0)
                m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1.0 - 1e-4)
                a = (f + m).clamp_min(1e-3)
                b = ((n + 1.0 - f).clamp_min(0.0) + (1.0 - m)).clamp_min(1e-3)
                draw = torch.distributions.Beta(a, b, validate_args=False).sample()
                k = min(self.rv_capacity, int(idx.numel()))
                top_idx = idx[torch.topk(draw, k).indices]
                _commit_review_cdf(top_idx, torch.ones((k,), dtype=torch.float64, device=self.device))
            else:
                self.review_active.fill_(False)

        # 3. Reverse-bisection target set (sparse topk over active candidates instead of 1M-bin topk!)
        k_rev = min(self.reverse_top_k, self.n_bins)
        if rf_mode:
            assert rf_idx_cached is not None and rf_sev_cached is not None
            n_cand = int(rf_idx_cached.numel())
            k_eff = min(k_rev, n_cand)
            if k_eff <= 0:
                self.reverse_len.fill_(0)
                self._reverse_len_host = 0
                return
            cur_len = self._reverse_len_host
            if cur_len > 0:
                prev = self.reverse_set[:cur_len].long()
                top = self.reverse_max_lead + 1
                lo_p, hi_p = self.lo[prev], self.hi[prev].clamp_max(top)
                started = (lo_p >= 0) | (hi_p < top)
                keep_mask = started & ((hi_p - lo_p) > 1)
                if rf_cand_mask is not None:
                    keep_mask = keep_mask & rf_cand_mask[prev]
                keep = prev[keep_mask][: max(k_eff // 2, 1)]
            else:
                keep = torch.zeros((0,), dtype=torch.long, device=self.device)
            n_need = k_eff - int(keep.numel())
            sc_cand = (
                (rf_sev_cached[rf_idx_cached] + 0.1 * sf[rf_idx_cached] + 1e-6)
                if rf_sev_cached is not sf
                else (sf[rf_idx_cached] + 1e-6)
            )
            k_pick = min(k_eff + int(keep.numel()), n_cand)
            cand_r = rf_idx_cached[torch.topk(sc_cand, k_pick, sorted=True).indices]
            if keep.numel() > 0:
                cand_r = cand_r[~torch.isin(cand_r, keep)]
            chosen = torch.cat((keep, cand_r[:n_need]))
            n_ch = int(chosen.numel())
            if n_ch > 0:
                self.reverse_set[:n_ch].copy_(chosen.to(torch.int32))
                if n_ch < self.reverse_top_k:
                    self.reverse_set[n_ch:].copy_(chosen[0].to(torch.int32))
            self.reverse_len.fill_(n_ch)
            self._reverse_len_host = n_ch
            return

        sim = self.sim_failures
        if bool((sim >= 1.0).any()):
            unver = (self.flag_visits < self.unverified_steps) & (sim < 1.0) & self.nonempty
            h_rev = torch.where(
                sim >= 1.0,
                sim + hazard.max() + 1.0,
                torch.where(unver, hazard.clamp_min(1e-12), torch.zeros_like(hazard)),
            )
            n_elig = int(((sim >= 1.0) | unver).sum().item())
            k_eff = min(k_rev, max(n_elig, 0))
        else:
            h_rev = hazard
            k_eff = min(k_rev, int((hazard > 0.0).sum().item()))

        if k_eff <= 0:
            self.reverse_len.fill_(0)
            self._reverse_len_host = 0
            return

        cur_len = self._reverse_len_host
        if cur_len > 0:
            prev = self.reverse_set[:cur_len].long()
            top = self.reverse_max_lead + 1
            lo_p, hi_p = self.lo[prev], self.hi[prev].clamp_max(top)
            started = (lo_p >= 0) | (hi_p < top)
            keep_mask = started & ((hi_p - lo_p) > 1)
            keep = prev[keep_mask][: max(k_eff // 2, 1)]
        else:
            keep = torch.zeros((0,), dtype=torch.long, device=self.device)

        n_need = k_eff - int(keep.numel())
        cand_r = torch.topk(h_rev, min(k_eff + int(keep.numel()), self.n_bins), sorted=True).indices
        if keep.numel() > 0:
            cand_r = cand_r[~torch.isin(cand_r, keep)]
        chosen = torch.cat((keep, cand_r[:n_need]))
        n_ch = int(chosen.numel())
        if n_ch > 0:
            self.reverse_set[:n_ch].copy_(chosen.to(torch.int32))
            if n_ch < self.reverse_top_k:
                self.reverse_set[n_ch:].copy_(chosen[0].to(torch.int32))
        self.reverse_len.fill_(n_ch)
        self._reverse_len_host = n_ch

    @torch.no_grad()
    def observe_exam(
        self,
        bin_peak: torch.Tensor,
        clip_risk: torch.Tensor,
        clip_body_peak: torch.Tensor,
        peak_frame: torch.Tensor,
        *,
        fail_frame: torch.Tensor | None = None,
        swept_this_round: torch.Tensor | None = None,
        clip_ori_bad_steps: torch.Tensor | None = None,
        ori_bad_thresh: int = STRICT_ORI_MAX_BAD_STEPS,
        track_ori_bad: bool = False,
        risk_thresh: float = 0.60,
        fall_boost: float = 0.0,
        real_falls_only: bool | None = None,
        top_k_worst: int | None = None,
    ) -> dict[str, int | bool]:
        """Integrate a G1CUDA full-library real-physics exam into failure review & reverse bisection.

        When `swept_this_round` is provided (incremental sweeps), ONLY clips verified clean in THIS round
        (swept_this_round & ~real_falls [& ~ori_fail_clips]) can graduate out of the review pool; unswept
        clips retain historical risk for ranking only and are never prematurely cleared. Unselected real
        falls outside `top_k_worst` also never exit the review pool.
        """
        self.exam_count += 1
        dev = self.device

        if swept_this_round is None:
            swept_mask = torch.ones((self.n_clips,), dtype=torch.bool, device=dev)
        else:
            swept_mask = swept_this_round.to(device=dev, dtype=torch.bool)

        # Opt-in independent SO(3) root-orientation exceedance signal (> 57 deg for > ori_bad_thresh steps)
        if track_ori_bad and clip_ori_bad_steps is not None:
            ori_steps = clip_ori_bad_steps.to(device=dev, dtype=torch.int32)
            ori_fail_clips = ori_steps > int(ori_bad_thresh)
            ori_sev = (ori_steps.float() / float(max(int(ori_bad_thresh), 1))).clamp_min(1.0)
        else:
            ori_fail_clips = torch.zeros((self.n_clips,), dtype=torch.bool, device=dev)
            ori_sev = torch.zeros((self.n_clips,), dtype=torch.float32, device=dev)
        n_ori_bad = int(ori_fail_clips.sum().item())

        # Compute exam scores & real falls unconditionally (stored even in Stage 1 so Stage 2 switches seamlessly!)
        score = clip_risk + clip_body_peak / TERM_HEIGHT
        real_falls = clip_risk >= 1.0
        fail_clips = (score > float(risk_thresh)) | real_falls | ori_fail_clips
        n_real = int(real_falls.sum().item())

        eff_top_k = self.real_fall_top_k if top_k_worst is None else int(max(top_k_worst, 0))
        if eff_top_k > 0 and n_real > eff_top_k:
            rf_scores = torch.where(real_falls, score, torch.full_like(score, -1.0))
            top_c = torch.topk(rf_scores, eff_top_k).indices
            rf_clips = torch.zeros_like(real_falls)
            rf_clips[top_c] = True
        else:
            rf_clips = real_falls

        # Pure real-fall (+ opt-in independent SO(3) exceedance) bin map + severity
        rf_issue_clips = rf_clips | ori_fail_clips
        rf_issue_score = torch.where(ori_fail_clips, torch.maximum(score, ori_sev), score)
        rf_flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
        rf_sev = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        if bool(rf_issue_clips.any()):
            rf_pf = peak_frame[rf_issue_clips]
            rf_fb = self.lib.frame_to_bin(rf_pf)
            rf_flag[rf_fb] = True
            rf_sev.scatter_reduce_(0, rf_fb, rf_issue_score[rf_issue_clips].float(), reduce="amax", include_self=True)
        if self.real_fall_mirror_twins:
            rf_flag = self._with_twins(rf_flag)
            rf_sev = torch.maximum(rf_sev, self.mirror_has * rf_sev[self.mirror_bin])
        rf_flag = rf_flag & self.nonempty
        self.exam_real_fall_flag.copy_(rf_flag)
        self.exam_real_fall_severity.copy_(torch.where(rf_flag, rf_sev, torch.zeros_like(rf_sev)))
        self._exam_real_fall_idx = rf_flag.nonzero(as_tuple=False).flatten()

        # Worst-margin top-K fallback (used ONLY if 0 clips fell in Pure Real-Fall mode so review never starves!)
        k_fb = eff_top_k if eff_top_k > 0 else self.real_fall_fallback_top_k
        wm_flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
        wm_sev = torch.zeros((self.n_bins,), dtype=torch.float32, device=dev)
        if k_fb > 0 and self.n_clips > 0:
            n_pos = int((score > 0.0).sum().item())
            k_sel = min(k_fb, n_pos)
            if k_sel > 0:
                top_wm = torch.topk(score, k_sel).indices
                wm_fb = self.lib.frame_to_bin(peak_frame[top_wm])
                wm_flag[wm_fb] = True
                wm_sev.scatter_reduce_(0, wm_fb, score[top_wm].float(), reduce="amax", include_self=True)
                if self.real_fall_mirror_twins:
                    wm_flag = self._with_twins(wm_flag)
                    wm_sev = torch.maximum(wm_sev, self.mirror_has * wm_sev[self.mirror_bin])
                wm_flag = wm_flag & self.nonempty
        self.exam_worst_margin_flag.copy_(wm_flag)
        self.exam_worst_margin_severity.copy_(torch.where(wm_flag, wm_sev, torch.zeros_like(wm_sev)))
        self._exam_worst_margin_idx = wm_flag.nonzero(as_tuple=False).flatten()
        self._exam_idx_cached = True

        rf_mode = self.is_real_falls_only_active if real_falls_only is None else bool(real_falls_only)

        if rf_mode:
            # Pure Real-Fall Priority Mode (+ opt-in SO(3) exceedance): laser-focus strictly on actual exam issues
            active_flag = rf_flag if bool(rf_flag.any()) else wm_flag
            self.ucb_flag.copy_(active_flag)
            self._burst_join(active_flag)
            eff_boost = float(fall_boost) if float(fall_boost) > 0.0 else 2.0
            if bool(active_flag.any()):
                boost_t = torch.full_like(self.sim_failures, eff_boost)
                self.sim_failures.copy_(torch.where(active_flag, torch.maximum(self.sim_failures, boost_t), self.sim_failures))
                self.fs_visits.copy_(torch.where(active_flag, self.fs_visits * 0.25, self.fs_visits))

            # Strictly require swept_this_round AND clean on ALL real_falls (even outside top-k) & SO(3)!
            verified_clean_clips = swept_mask & (~real_falls) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip.long()]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            self.rv_member.logical_and_(~leave)
            self.rv_falls.masked_fill_(leave, 0.0)
            self.rv_level.masked_fill_(leave, 0.0)
            self.rv_safe.masked_fill_(leave, 0.0)
        else:
            # Stage-1 / legacy behavior: fractional near-miss + risk_thresh flags + multi-exam union
            near = ((bin_peak - NEAR_MISS_START) / (1.0 - NEAR_MISS_START)).clamp(0.0, 1.0)
            self.failures.add_(near)
            near_bins = self._with_twins(bin_peak > NEAR_MISS_START) & self.nonempty
            self._burst_join(near_bins)

            flag = torch.zeros((self.n_bins,), dtype=torch.bool, device=dev)
            if bool(fail_clips.any()):
                pf = peak_frame[fail_clips]
                fb = self.lib.frame_to_bin(pf)
                flag[fb] = True
            flag = self._with_twins(flag) & self.nonempty

            if float(fall_boost) > 0.0 and bool(rf_issue_clips.any()):
                boost_t = torch.full_like(self.sim_failures, float(fall_boost))
                self.sim_failures.copy_(torch.where(rf_flag, torch.maximum(self.sim_failures, boost_t), self.sim_failures))
                self.fs_visits.copy_(torch.where(rf_flag, self.fs_visits * 0.25, self.fs_visits))

            self.recent_flags.append(flag.clone())
            if len(self.recent_flags) > self.review_recent:
                del self.recent_flags[:-self.review_recent]
            union_flag = flag.clone()
            for prev_f in self.recent_flags[:-1]:
                union_flag.logical_or_(prev_f)
            self.ucb_flag.copy_(union_flag)
            self._burst_join(flag)

            verified_clean_clips = swept_mask & (~fail_clips) & (~ori_fail_clips)
            clean_bins = verified_clean_clips[self.bin_clip.long()]
            leave = self.rv_member & clean_bins & (self.rv_level >= float(self.rv_levels))
            self.rv_member.logical_and_(~leave)
            self.rv_falls.masked_fill_(leave, 0.0)
            self.rv_level.masked_fill_(leave, 0.0)
            self.rv_safe.masked_fill_(leave, 0.0)

        # Update per-clip real failure frames (preserving historical frames for unswept clips) and rebuild Frontier CDF
        if fail_frame is not None:
            ff_in = fail_frame.to(device=dev, dtype=torch.int32)
            self.clip_fail_frame.copy_(torch.where(swept_mask, ff_in, self.clip_fail_frame))
        else:
            neg1_c = torch.full((self.n_clips,), -1, dtype=torch.int32, device=dev)
            ff_in = torch.where(real_falls, peak_frame.to(torch.int32), neg1_c)
            self.clip_fail_frame.copy_(torch.where(swept_mask, ff_in, self.clip_fail_frame))
        self.rebuild_frontier_cdf()

        return {
            "n_fail_risk": int(fail_clips.sum().item()),
            "n_real_falls": n_real,
            "n_ori_bad_clips": n_ori_bad,
            "n_swept_clips": int(swept_mask.sum().item()),
            "n_real_fall_bins": int(rf_flag.sum().item()),
            "n_cand_bins": int(self.ucb_flag.sum().item()),
            "n_review_bins": int(self.rv_member.sum().item()),
            "n_graduated": int(leave.sum().item()),
            "n_frontier_clips": int(self.n_frontier_clips),
            "real_falls_only_active": bool(rf_mode),
        }

    def _burst_join(self, j: torch.Tensor) -> None:
        self.flag_visits.masked_fill_(j, 0.0)
        new_j = j & (~self.rv_member)
        self.rv_member.logical_or_(new_j)
        self.rv_safe.masked_fill_(new_j, 0.0)
        self.rv_level.masked_fill_(new_j, 1.0)


