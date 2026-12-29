"""Hardware-roofline Sym-Hadamard BF16 Tensor-Core FastActor & FastDoubleCritic for MimicDuo.

Zero-autograd, CUDA-Graph-safe forward/backward executors backed by FlatGSACPack:
  - FastActor: exact sagittal-equivariant Goal-Bottleneck + Pyramid MLP + Packed Policy Head
    with deferred H-step batched dW, hoisted GoalEncoder backward, and Split-Whitened NorMuon.
  - FastDoubleCritic: exact sagittal-equivariant SimBa Double Critic with 32-atom HL-Gauss
    distributional head and Sym-Hadamard even-subspace projection.
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Any

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _libdevice
except ImportError:  # pragma: no cover - fallback for older Triton
    _libdevice = tl.extra.hip.libdevice if torch.version.hip is not None else tl.extra.cuda.libdevice

from mimicduo.nn.rocm_nn_build import cur_hip_stream, get_rocm_nn_lib, maybe_init_rocm_tunableop

_IS_ROCM: bool = torch.version.hip is not None


def _rocm_gemm_opt_enabled() -> bool:
    if not _IS_ROCM:
        return False
    return os.environ.get("MIMICDUO_ROCM_GEMM_OPT", "1").strip().lower() not in ("0", "false", "no", "off")


def _rocm_tunable_enabled() -> bool:
    if not _IS_ROCM:
        return False
    try:
        return bool(torch.cuda.tunable.is_enabled())
    except Exception:
        return os.environ.get("PYTORCH_TUNABLEOP_ENABLED", "0").strip() == "1"

from mimicduo.nn.fast_kernels import (
    FastRunningNorm,
    FlatGSACPack,
    _get_sm_count,
    c51_val_and_dlogits,
    hlg_target_val_loss_and_dlogits,
    reduce_partial_dw_db,
)
from mimicduo.nn.layers import EnsembleCategoricalValue, RowRenormalizer
from mimicduo.nn.networks import FlashSACActor, FlashSACDoubleCritic
from mimicduo.nn.sym import (
    FlatSymProjector,
    SymMap,
    build_actor_sym_specs,
    build_critic_sym_specs,
    cat_maps,
    split_sym_map,
    swap_map,
)
from mimicduo.nn.sym_fast_ops import (
    SymEigenBasis,
    actor_emb_rms_bwd_sym_hoist,
    add_sym_dw_even_half,
    add_sym_dw_gen,
    add_sym_dw_gen_splitk,
    add_sym_dw_swap,
    add_sym_dw_swap_splitk,
    fused_goal_tanh_emb_rms_sym_fwd,
    fused_logits_bias_to_val,
    fused_obs_norm_ens_rms_sym_fwd,
    fused_obs_norm_split_ge_rms_sym_fwd,
    fused_post_rms_sym_even_bwd,
    fused_post_rms_sym_even_fwd,
    goal_tanh_bwd_sym_batched,
    pack_sym_weight_even_half,
    pack_sym_weight_gen,
    pack_sym_weight_swap,
    reduce_partial_dw_db_sym,
    unit_ln_bwd_sym,
    unit_ln_fwd_sym,
    unit_rms_bwd_primal_to_sym,
    unit_rms_bwd_sym_gen,
    unit_rms_fwd_sym_to_primal,
)

_LOG_2PI = tl.constexpr(math.log(2.0 * math.pi))
_LOG_2 = tl.constexpr(math.log(2.0))


# ============================================================================
# Fused Triton Packed Policy Head (Aligned 32/64, Tanh/Linear/Hybrid, Partial Bwd)
# ============================================================================


@triton.jit
def _packed_policy_head_fwd_kernel(
    MSRAW_PAD_ptr,  # [B, 2 * A_PAD] BF16 = h_post @ [mean_w_pad; std_w_pad]^T
    MB_ptr,         # [A_dim] FP32
    SB_ptr,         # [A_dim] FP32
    EPS_ptr,        # [B, A_dim] FP32
    ACT_ptr,        # [B, A_dim] FP32 out
    LOGP_ptr,       # [B] FP32 out
    RAW_ptr,        # [B, A_dim] FP32 saved
    LSTD_ptr,       # [B, A_dim] FP32 saved
    TH_ptr,         # [B, A_dim] FP32 saved
    B_rows,
    A_dim,
    A_PAD: tl.constexpr,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
    HEAD_MODE: tl.constexpr,     # 0=tanh (beta=0), 1=linear (beta=1), 2=hybrid
    DETERMINISTIC: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = pid * TILE_R + tl.arange(0, TILE_R)
    offs_a = tl.arange(0, BLOCK_A)
    mask_r = offs_r < B_rows
    mask_a = offs_a < A_dim
    mask = mask_r[:, None] & mask_a[None, :]
    pad_base = offs_r[:, None] * (2 * A_PAD)
    off = offs_r[:, None] * A_dim + offs_a[None, :]

    mraw = tl.load(MSRAW_PAD_ptr + pad_base + offs_a[None, :], mask=mask, other=0.0).to(tl.float32)
    sraw = tl.load(MSRAW_PAD_ptr + pad_base + A_PAD + offs_a[None, :], mask=mask, other=0.0).to(tl.float32)
    mb = tl.load(MB_ptr + offs_a, mask=mask_a, other=0.0).to(tl.float32)
    sb = tl.load(SB_ptr + offs_a, mask=mask_a, other=0.0).to(tl.float32)

    mean = mean_scale * mraw + mb[None, :]
    raw_ls = std_scale * sraw + sb[None, :]
    th = _libdevice.tanh(raw_ls)
    half_span = 0.5 * (log_std_max - log_std_min)
    log_std = log_std_min + half_span * (1.0 + th)
    std = tl.exp(log_std)

    if DETERMINISTIC:
        if HEAD_MODE == 1:
            act = mean
        elif HEAD_MODE == 0:
            act = _libdevice.tanh(mean)
        else:
            act = (1.0 - beta) * _libdevice.tanh(mean) + beta * mean
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, mean, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + offs_r, tl.zeros((TILE_R,), dtype=tl.float32), mask=mask_r)
    else:
        eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
        raw_a = mean + std * eps
        if HEAD_MODE == 1:
            act = raw_a
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std, 0.0)
        elif HEAD_MODE == 0:
            act = _libdevice.tanh(raw_a)
            neg2x = -2.0 * raw_a
            sp = tl.where(neg2x > 20.0, neg2x, tl.log(1.0 + tl.exp(tl.minimum(neg2x, 20.0))))
            ldj = 2.0 * (_LOG_2 - raw_a - sp)
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        else:
            one_m_b = 1.0 - beta
            t = _libdevice.tanh(raw_a)
            act = one_m_b * t + beta * raw_a
            e = tl.exp(-2.0 * tl.abs(raw_a))
            sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
            ldj = tl.log(tl.maximum(one_m_b * sech2 + beta, 1e-30))
            lp_elem = tl.where(mask, -0.5 * (eps * eps + _LOG_2PI) - log_std - ldj, 0.0)
        tl.store(ACT_ptr + off, act, mask=mask)
        tl.store(RAW_ptr + off, raw_a, mask=mask)
        tl.store(LSTD_ptr + off, log_std, mask=mask)
        tl.store(TH_ptr + off, th, mask=mask)
        tl.store(LOGP_ptr + offs_r, tl.sum(lp_elem, axis=1), mask=mask_r)


@triton.jit
def _packed_policy_head_bwd_kernel(
    DACT_ptr,        # [B, A_dim] FP32
    DLOGP_ptr,       # [B] FP32
    EPS_ptr,         # [B, A_dim] FP32
    ACT_ptr,         # [B, A_dim] FP32 (= tanh(raw_a) for mode 0)
    RAW_ptr,         # [B, A_dim] FP32 (= raw_a for mode 2)
    LSTD_ptr,        # [B, A_dim] FP32
    TH_ptr,          # [B, A_dim] FP32
    DMSRAW_PAD_ptr,  # [B, 2 * A_PAD] BF16 out (zeroes padding cols!)
    DMB_ptr,         # [A_dim] FP32 (MODE=1 atomic)
    DSB_ptr,         # [A_dim] FP32 (MODE=1 atomic)
    PDMB_ptr,        # [GRID_G, A_dim] FP32 (MODE=2/3 partial)
    PDSB_ptr,        # [GRID_G, A_dim] FP32 (MODE=2/3 partial)
    B_rows,
    A_dim,
    A_PAD: tl.constexpr,
    mean_scale,
    std_scale,
    log_std_min,
    log_std_max,
    beta,
    grad_scale,
    HEAD_MODE: tl.constexpr,     # 0=tanh, 1=linear, 2=hybrid
    HAS_DLOGP: tl.constexpr,
    DETERMINISTIC: tl.constexpr,
    HAS_GSCALE: tl.constexpr,
    MODE: tl.constexpr,          # 0=no_db, 1=atomic, 2=partial_init, 3=partial_accum
    GRID_G: tl.constexpr,
    BLOCK_A: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_A)
    mask = offs < A_dim
    mask_pad = offs < A_PAD
    half_span = 0.5 * (log_std_max - log_std_min)

    if MODE > 0:
        dmb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)
        dsb_acc = tl.zeros((BLOCK_A,), dtype=tl.float32)

    r = pid
    while r < B_rows:
        off = r * A_dim + offs
        da = tl.load(DACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_GSCALE:
            da = da * grad_scale

        if HEAD_MODE == 1:
            if DETERMINISTIC:
                d_mean = da
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_mean = da
                d_lstd = da * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))
        elif HEAD_MODE == 0:
            act = tl.load(ACT_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if DETERMINISTIC:
                d_mean = da * (1.0 - act * act)
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_raw = da * (1.0 - act * act) + dlp * (2.0 * act)
                d_mean = d_raw
                d_lstd = d_raw * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))
        else:
            one_m_b = 1.0 - beta
            raw_a = tl.load(RAW_ptr + off, mask=mask, other=0.0).to(tl.float32)
            t = _libdevice.tanh(raw_a)
            e = tl.exp(-2.0 * tl.abs(raw_a))
            sech2 = 4.0 * e / ((1.0 + e) * (1.0 + e))
            f_prime = one_m_b * sech2 + beta
            if DETERMINISTIC:
                d_mean = da * f_prime
                d_raw_ls = tl.zeros((BLOCK_A,), dtype=tl.float32)
            else:
                dlp = tl.load(DLOGP_ptr + r).to(tl.float32) if HAS_DLOGP else 0.0
                if HAS_GSCALE:
                    dlp = dlp * grad_scale
                eps = tl.load(EPS_ptr + off, mask=mask, other=0.0).to(tl.float32)
                lstd = tl.load(LSTD_ptr + off, mask=mask, other=0.0).to(tl.float32)
                th = tl.load(TH_ptr + off, mask=mask, other=0.0).to(tl.float32)
                std = tl.exp(lstd)
                d_neg_ldj = (2.0 * one_m_b * t * sech2) / tl.maximum(f_prime, 1e-30)
                d_raw = da * f_prime + dlp * d_neg_ldj
                d_mean = d_raw
                d_lstd = d_raw * (std * eps) - dlp
                d_raw_ls = d_lstd * (half_span * (1.0 - th * th))

        if MODE > 0:
            dmb_acc += tl.where(mask, d_mean, 0.0)
            dsb_acc += tl.where(mask, d_raw_ls, 0.0)

        pad_base = r * (2 * A_PAD)
        dm_out = tl.where(mask, d_mean * mean_scale, 0.0).to(tl.bfloat16)
        ds_out = tl.where(mask, d_raw_ls * std_scale, 0.0).to(tl.bfloat16)
        tl.store(DMSRAW_PAD_ptr + pad_base + offs, dm_out, mask=mask_pad)
        tl.store(DMSRAW_PAD_ptr + pad_base + A_PAD + offs, ds_out, mask=mask_pad)
        r += GRID_G

    if MODE == 1:
        tl.atomic_add(DMB_ptr + offs, dmb_acc, mask=mask)
        tl.atomic_add(DSB_ptr + offs, dsb_acc, mask=mask)
    elif MODE == 2:
        poff = pid * A_dim + offs
        tl.store(PDMB_ptr + poff, dmb_acc, mask=mask)
        tl.store(PDSB_ptr + poff, dsb_acc, mask=mask)
    elif MODE == 3:
        poff = pid * A_dim + offs
        dmb_acc += tl.load(PDMB_ptr + poff, mask=mask, other=0.0)
        dsb_acc += tl.load(PDSB_ptr + poff, mask=mask, other=0.0)
        tl.store(PDMB_ptr + poff, dmb_acc, mask=mask)
        tl.store(PDSB_ptr + poff, dsb_acc, mask=mask)



# ============================================================================
# FastActor (Sym-Hadamard BF16 Tensor Core, Zero-Autograd, CUDA-Graph-Safe)
# ============================================================================


class _ActorWorkspace:
    def __init__(
        self,
        batch: int,
        in_dim: int,
        a_dim: int,
        dev: torch.device,
        *,
        goal_dim: int,
        goal_enc_dim: int,
        goal_enc_hidden: tuple[int, ...],
        goal_skip_dim: int,
        hidden_dims: tuple[int, ...],
        sym_trunk_basis: SymEigenBasis,
        sym_goal_basis: SymEigenBasis,
        _skip_alloc: bool = False,
    ):
        self.batch = batch
        self.has_goal_enc = True
        self.is_pyramid = True
        self.use_sym_fast = True
        self.a_dim_pad = ((a_dim + 7) // 8) * 8
        self._defer_slab: _ActorDeferredSlab | None = None
        self._defer_step_idx: int = -1
        if _skip_alloc:
            return
        prop_dim = in_dim - goal_dim
        direct_dim = prop_dim + int(goal_skip_dim)
        trunk_in_dim = direct_dim + goal_enc_dim
        out_h_dim = int(hidden_dims[-1])

        self.g_x_in = torch.empty((batch, goal_dim), dtype=torch.bfloat16, device=dev)
        self.g_in_r = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.g_m = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in goal_enc_hidden]
        self.g_r = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in goal_enc_hidden]
        self.z_fp32 = torch.empty((batch, goal_enc_dim), dtype=torch.float32, device=dev)
        self.x_in = torch.empty((batch, trunk_in_dim), dtype=torch.bfloat16, device=dev)
        self.dg_x_in = torch.empty((batch, goal_dim), dtype=torch.float32, device=dev)
        self.emb_r = torch.empty((batch,), dtype=torch.float32, device=dev)

        self.p_m = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in hidden_dims]
        self.p_r = [torch.empty((batch,), dtype=torch.float32, device=dev) for _ in hidden_dims]
        self.h_post = torch.empty((batch, out_h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r = torch.empty((batch,), dtype=torch.float32, device=dev)
        self.msraw_pad = torch.empty((batch, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)

        self.raw_a = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.lstd = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.th = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.act = torch.empty((batch, a_dim), dtype=torch.float32, device=dev)
        self.logp = torch.empty((batch,), dtype=torch.float32, device=dev)

        self.dmsraw_pad = torch.empty((batch, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        self.gh = torch.empty((batch, out_h_dim), dtype=torch.bfloat16, device=dev)

        self.x_p = torch.empty((batch, sym_trunk_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.x_m = torch.empty((batch, sym_trunk_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.gx_p = torch.empty((batch, sym_trunk_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.gx_m = torch.empty((batch, sym_trunk_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.gh_pm = torch.empty((2, batch, out_h_dim // 2), dtype=torch.bfloat16, device=dev)
        self.gh_tmp_pm = torch.empty((2, batch, out_h_dim // 2), dtype=torch.bfloat16, device=dev)

        self.g_in_p = torch.empty((batch, sym_goal_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.g_in_m = torch.empty((batch, sym_goal_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.dg_in_p = torch.empty((batch, sym_goal_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.dg_in_m = torch.empty((batch, sym_goal_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.g_z_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
        self.g_a_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
        self.dg_a_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
        self.dg_z_pm = [torch.empty((2, batch, eh // 2), dtype=torch.bfloat16, device=dev) for eh in goal_enc_hidden]
        self.z_raw_pm = torch.empty((2, batch, goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
        self.dz_pre_pm = torch.empty((2, batch, goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
        self.gz_post = torch.empty((batch, goal_enc_dim), dtype=torch.float32, device=dev)

        self.p_z_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
        self.p_a_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
        self.gp_a_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
        self.gp_z_pm = [torch.empty((2, batch, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]



@triton.jit
def _rocm_chol_panel_kernel(
    A_ptr,
    L_ptr,
    INFO_ptr,
    stride_b,
    stride_r,
    stride_c,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Register-resident KxK (K <= 32) Cholesky panel kernel (hipGraph-capturable, gfx1100-exact)."""
    b = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK)
    offs_c = tl.arange(0, BLOCK)
    m_in = (offs_r[:, None] < K) & (offs_c[None, :] < K)
    base_a = A_ptr + b * stride_b
    M = tl.load(base_a + offs_r[:, None] * stride_r + offs_c[None, :] * stride_c, mask=m_in, other=0.0).to(tl.float32)
    M = tl.where(m_in, M, tl.where(offs_r[:, None] == offs_c[None, :], 1.0, 0.0))
    ok = tl.full((), 1, dtype=tl.int32)

    for j in range(K):
        col_j = tl.sum(tl.where(offs_c[None, :] == j, M, 0.0), axis=1)
        diag = tl.sum(tl.where(offs_r == j, col_j, 0.0), axis=0)
        is_pos = (diag > 0.0) & ((diag * 0.0) == 0.0)
        ok = tl.where(is_pos, ok, 0)
        sqrt_d = tl.where(is_pos, tl.sqrt(tl.where(is_pos, diag, 1.0)), 1.0)
        inv_d = tl.where(is_pos, 1.0 / sqrt_d, 0.0)
        l_col = tl.where(offs_r > j, col_j * inv_d, tl.where(offs_r == j, sqrt_d, 0.0))
        is_col_j = offs_c[None, :] == j
        is_trail = (offs_c[None, :] > j) & (offs_r[:, None] >= offs_c[None, :])
        M = tl.where(is_col_j, l_col[:, None], tl.where(is_trail, M - l_col[:, None] * l_col[None, :], M))

    M = tl.where((offs_r[:, None] >= offs_c[None, :]) & m_in, M, 0.0)
    base_l = L_ptr + b * stride_b
    tl.store(base_l + offs_r[:, None] * stride_r + offs_c[None, :] * stride_c, M, mask=m_in)
    tl.atomic_or(INFO_ptr + b, tl.where(ok != 0, 0, 1))


def _rocm_blocked_cholesky_ex(mat: torch.Tensor, blk: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """hipGraph-capturable & gfx1100-exact blocked Cholesky (avoids rocSOLVER capture/NaN bugs on ROCm 6.4)."""
    is_2d = mat.ndim == 2
    a = mat.unsqueeze(0).clone() if is_2d else mat.clone()
    B, N, _ = a.shape
    L = torch.zeros_like(a)
    info = torch.zeros((B,), dtype=torch.int32, device=a.device)
    sb, sr, sc = a.stride()
    for k0 in range(0, N, blk):
        k1 = min(k0 + blk, N)
        k = k1 - k0
        pb = max(16, int(triton.next_power_of_2(k)))
        _rocm_chol_panel_kernel[(B,)](
            a[:, k0:k1, k0:k1], L[:, k0:k1, k0:k1], info, sb, sr, sc, K=k, BLOCK=pb, num_warps=4
        )
        if k1 < N:
            l11 = L[:, k0:k1, k0:k1]
            a21 = a[:, k1:N, k0:k1]
            l21_t = torch.linalg.solve_triangular(l11, a21.transpose(-1, -2), upper=False)
            l21 = l21_t.transpose(-1, -2)
            L[:, k1:N, k0:k1].copy_(l21)
            a[:, k1:N, k1:N].baddbmm_(l21, l21_t, beta=1.0, alpha=-1.0)
    if is_2d:
        return L[0], info[0]
    return L, info


class _ActorDeferredSlab:
    """Contiguous [H, B, dim] activation & grad slab for zero-copy batched H-step dW + zero-atomic LN/RMS."""

    def __init__(self, actor: "FastActor", batch: int, horizon: int):
        dev = actor.device
        h, b = int(horizon), int(batch)
        self.batch = b
        self.horizon = h
        self.a_dim_pad = actor.a_dim_pad
        self.use_sym_fast = True
        tb = actor._trunk_basis
        gb = actor._goal_basis
        hidden_dims = actor.hidden_dims

        shared_msraw_pad = torch.empty((b, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        shared_gh = torch.empty((b, actor.out_h_dim), dtype=torch.bfloat16, device=dev)
        shared_gx_p = torch.empty((b, tb.d_plus_pad), dtype=torch.bfloat16, device=dev)
        shared_gx_m = torch.empty((b, tb.d_minus_pad), dtype=torch.bfloat16, device=dev)
        shared_gh_pm = torch.empty((2, b, actor.out_h_dim // 2), dtype=torch.bfloat16, device=dev)
        shared_gh_tmp_pm = torch.empty((2, b, actor.out_h_dim // 2), dtype=torch.bfloat16, device=dev)
        shared_z_raw_pm = torch.empty((2, b, actor.goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
        shared_dg_a_pm = [torch.empty((2, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
        shared_dg_in_p = torch.empty((b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
        shared_dg_in_m = torch.empty((b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)
        shared_dg_x_in = torch.empty((b, actor.goal_dim), dtype=torch.float32, device=dev)
        shared_gp_a_pm = [torch.empty((2, b, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]

        self.h_post_all = torch.empty((h, b, actor.out_h_dim), dtype=torch.bfloat16, device=dev)
        self.post_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)
        self.dmsraw_pad_all = torch.empty((h, b, 2 * self.a_dim_pad), dtype=torch.bfloat16, device=dev)
        self.raw_a_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.lstd_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.th_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.act_all = torch.empty((h, b, actor.a_dim), dtype=torch.float32, device=dev)
        self.logp_all = torch.empty((h, b), dtype=torch.float32, device=dev)
        self.emb_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)

        self.x_in_all = torch.empty((h, b, actor.trunk_in_dim), dtype=torch.bfloat16, device=dev)
        self.x_p_all = torch.empty((h, b, tb.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.x_m_all = torch.empty((h, b, tb.d_minus_pad), dtype=torch.bfloat16, device=dev)

        self.g_x_in_all = torch.empty((h, b, actor.goal_dim), dtype=torch.bfloat16, device=dev)
        self.g_in_p_all = torch.empty((h, b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.g_in_m_all = torch.empty((h, b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.g_in_r_all = torch.empty((h, b), dtype=torch.float32, device=dev)
        self.g_z_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
        self.g_a_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
        self.g_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
        self.g_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in actor.goal_enc_hidden]
        self.z_fp32_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.float32, device=dev)
        self.gz_post_all = torch.empty((h, b, actor.goal_enc_dim), dtype=torch.float32, device=dev)
        self.dz_pre_pm_all = torch.empty((2, h, b, actor.goal_enc_dim // 2), dtype=torch.bfloat16, device=dev)
        self.dg_z_pm_all = [torch.empty((2, h, b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
        self.dg_a_pm_batched = [torch.empty((2, h * b, eh // 2), dtype=torch.bfloat16, device=dev) for eh in actor.goal_enc_hidden]
        self.dg_in_p_batched = torch.empty((h * b, gb.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.dg_in_m_batched = torch.empty((h * b, gb.d_minus_pad), dtype=torch.bfloat16, device=dev)

        self.p_z_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
        self.p_a_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]
        self.p_m_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in hidden_dims]
        self.p_r_all = [torch.empty((h, b), dtype=torch.float32, device=dev) for _ in hidden_dims]
        self.gp_z_pm_all = [torch.empty((2, h, b, d // 2), dtype=torch.bfloat16, device=dev) for d in hidden_dims]

        sm_c = _get_sm_count(dev)
        self.g_head = min(256, max(1, triton.cdiv(b, 8)))
        self.pdmb = torch.empty((self.g_head, actor.a_dim), dtype=torch.float32, device=dev)
        self.pdsb = torch.empty((self.g_head, actor.a_dim), dtype=torch.float32, device=dev)
        self.partial_dw: dict[int, torch.Tensor] = {}
        self.partial_db: dict[int, torch.Tensor] = {}
        self.partial_grid: dict[int, int] = {}

        def _alloc_norm_p(idx_w: int, idx_b: int, d: int, *, sym_half: bool) -> None:
            g = (min(b, 512) if idx_b >= 0 else min(b, 2 * sm_c)) if sym_half else min(b, 2 * sm_c)
            w_d = (d // 2) if sym_half else d
            self.partial_dw[idx_w] = torch.empty((g, w_d), dtype=torch.float32, device=dev)
            self.partial_grid[idx_w] = g
            if idx_b >= 0:
                self.partial_db[idx_b] = torch.empty((g, w_d), dtype=torch.float32, device=dev)

        _alloc_norm_p(actor._i_post_w, -1, actor.out_h_dim, sym_half=True)
        _alloc_norm_p(actor._i_emb_ln_w, -1, actor.trunk_in_dim, sym_half=False)
        _alloc_norm_p(actor._i_emb_act_ln_w, actor._i_emb_act_ln_b, hidden_dims[0], sym_half=True)
        for k, pi in enumerate(actor._pyr_idx):
            _alloc_norm_p(pi["ln_w"], pi["ln_b"], hidden_dims[k + 1], sym_half=True)
        _alloc_norm_p(actor._i_ge_in_w, -1, actor.goal_dim, sym_half=False)
        for i, ge in enumerate(actor._ge_idx):
            _alloc_norm_p(ge["ln_w"], ge["ln_b"], actor.goal_enc_hidden[i], sym_half=True)

        self.step_ws: list[_ActorWorkspace] = []
        for k in range(h):
            ws = _ActorWorkspace(
                b, actor.in_dim, actor.a_dim, dev,
                goal_dim=actor.goal_dim, goal_enc_dim=actor.goal_enc_dim,
                goal_enc_hidden=actor.goal_enc_hidden, goal_skip_dim=actor.goal_skip_dim,
                hidden_dims=hidden_dims, sym_trunk_basis=tb, sym_goal_basis=gb, _skip_alloc=True,
            )
            ws._defer_slab = self
            ws._defer_step_idx = k
            ws.x_in = self.x_in_all[k]
            ws.emb_r = self.emb_r_all[k]
            ws.x_p = self.x_p_all[k]
            ws.x_m = self.x_m_all[k]
            ws.gx_p = shared_gx_p
            ws.gx_m = shared_gx_m
            ws.gh_pm = shared_gh_pm
            ws.gh_tmp_pm = shared_gh_tmp_pm
            ws.g_x_in = self.g_x_in_all[k]
            ws.g_in_p = self.g_in_p_all[k]
            ws.g_in_m = self.g_in_m_all[k]
            ws.g_in_r = self.g_in_r_all[k]
            ws.g_z_pm = [t[:, k] for t in self.g_z_pm_all]
            ws.g_a_pm = [t[:, k] for t in self.g_a_pm_all]
            ws.g_m = [t[k] for t in self.g_m_all]
            ws.g_r = [t[k] for t in self.g_r_all]
            ws.z_raw_pm = shared_z_raw_pm
            ws.z_fp32 = self.z_fp32_all[k]
            ws.gz_post = self.gz_post_all[k]
            ws.dz_pre_pm = self.dz_pre_pm_all[:, k]
            ws.dg_z_pm = [t[:, k] for t in self.dg_z_pm_all]
            ws.dg_a_pm = shared_dg_a_pm
            ws.dg_in_p = shared_dg_in_p
            ws.dg_in_m = shared_dg_in_m
            ws.dg_x_in = shared_dg_x_in
            ws.p_z_pm = [t[:, k] for t in self.p_z_pm_all]
            ws.p_a_pm = [t[:, k] for t in self.p_a_pm_all]
            ws.p_m = [t[k] for t in self.p_m_all]
            ws.p_r = [t[k] for t in self.p_r_all]
            ws.gp_a_pm = shared_gp_a_pm
            ws.gp_z_pm = [t[:, k] for t in self.gp_z_pm_all]
            ws.h_post = self.h_post_all[k]
            ws.post_r = self.post_r_all[k]
            ws.msraw_pad = shared_msraw_pad
            ws.raw_a = self.raw_a_all[k]
            ws.lstd = self.lstd_all[k]
            ws.th = self.th_all[k]
            ws.act = self.act_all[k]
            ws.logp = self.logp_all[k]
            ws.dmsraw_pad = self.dmsraw_pad_all[k]
            ws.gh = shared_gh
            self.step_ws.append(ws)


class FastActor:
    """Hardware-roofline Sym-Hadamard BF16 Tensor-Core executor bound to a pyramid FlashSACActor."""

    def __init__(
        self,
        actor: FlashSACActor,
        *,
        eval_actor: FlashSACActor | None = None,
        lr_init: float = 3e-4,
        lr_peak: float = 3e-4,
        lr_end: float = 2e-5,
        warmup_steps: int = 0,
        decay_steps: int = 200000,
        max_norm: float = 0.0,
        ema_tau: float = 0.005,
        ema_tau_start: float | None = None,
        ema_ramp_steps: int = 0,
        ema_tau_mid: float = 0.0,
        ema_mid_steps: int = 0,
        ema_end_steps: int = 0,
        opt_type: str = "normuon",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        pi_muon_in: bool = False,
        pi_white: float = 0.0,
        pi_white_mem: float = 0.95,
        pi_white_every: int = 10,
        pi_white_in_only: bool = False,
        actor_wd: float = 0.0,
        actor_wd_head: bool = True,
        obs_norm: FastRunningNorm | None = None,
        sym_in_map: SymMap | None = None,
        accumulate_dw_deferred: bool = False,
        use_sym_fast_gemm: bool = True,
        hoist_goal_bwd: bool = False,
    ):
        assert actor.norm_type == "ln" and actor.act == "silu" and actor.emb_norm_type == "rms", (
            f"FastActor requires norm_type='ln', act='silu', emb_norm_type='rms'; got "
            f"{actor.norm_type}/{actor.act}/{actor.emb_norm_type}"
        )
        assert actor.is_pyramid and actor.hidden_dims is not None, "FastActor requires pyramid hidden_dims"
        assert actor.goal_enc is not None and len(actor.goal_enc_hidden) > 0, (
            "FastActor requires GoalBottleneckEncoder with >= 1 hidden layer"
        )
        assert sym_in_map is not None, "FastActor requires sagittal sym_in_map"
        del use_sym_fast_gemm

        self.module = actor
        self.eval_module = eval_actor
        self.device = next(actor.parameters()).device
        maybe_init_rocm_tunableop(self.device.index or 0)
        self.in_dim = int(actor.input_dim)
        self.h_dim = int(actor.hidden_dim)
        self.out_h_dim = int(actor.out_hidden_dim)
        self.a_dim = int(actor.action_dim)
        self.a_dim_pad = ((self.a_dim + 7) // 8) * 8
        self.n_blocks = 0
        self.emb_is_rms = True
        self.goal_dim = int(actor.goal_dim)
        self.goal_enc_dim = int(actor.goal_enc_dim)
        self.goal_enc_hidden = tuple(actor.goal_enc_hidden)
        self.goal_skip_dim = int(getattr(actor, "goal_skip_dim", 0))
        self.prop_dim = int(actor.prop_dim)
        self.direct_dim = int(getattr(actor, "direct_dim", self.prop_dim))
        self.trunk_in_dim = int(actor.trunk_in_dim)
        self.has_goal_enc = True
        self.is_pyramid = True
        self.hidden_dims: tuple[int, ...] = actor.hidden_dims
        self.obs_norm = obs_norm
        self.accumulate_dw_deferred = bool(accumulate_dw_deferred)
        self.use_sym_fast_gemm = True
        self.hoist_goal_bwd = bool(hoist_goal_bwd)

        _, goal_map = split_sym_map(sym_in_map, self.prop_dim)
        direct_map = split_sym_map(sym_in_map, self.direct_dim)[0] if self.direct_dim < self.in_dim else sym_in_map
        self._goal_basis = SymEigenBasis(goal_map, self.device, pad_align=32)
        trunk_in_map = cat_maps(direct_map, swap_map(self.goal_enc_dim))
        self._trunk_basis = SymEigenBasis(trunk_in_map, self.device, pad_align=32)

        self.mean_scale = float(actor.predictor.mean_scale)
        self.std_scale = float(actor.predictor.std_scale)
        self.log_std_min = float(actor.predictor.log_std_min)
        self.log_std_max = float(actor.predictor.log_std_max)
        self.action_head_beta = float(getattr(actor, "action_head_beta", 0.0))
        self._head_mode = 0 if self.action_head_beta == 0.0 else (1 if self.action_head_beta == 1.0 else 2)

        params: list[torch.nn.Parameter] = []
        tparams: list[torch.nn.Parameter] | None = [] if eval_actor is not None else None

        def _reg(m_src: torch.nn.Parameter, m_tgt: torch.nn.Parameter | None) -> int:
            idx = len(params)
            params.append(m_src)
            if tparams is not None:
                assert m_tgt is not None
                tparams.append(m_tgt)
            return idx

        ea = eval_actor
        muon_indices: list[int] = []
        muon_sym_indices: set[int] = set()
        self.pi_white = float(pi_white)
        self.pi_white_mem = float(pi_white_mem)
        self.pi_white_every = max(int(pi_white_every), 1)
        self.pi_white_in_only = bool(pi_white_in_only)
        self.pi_muon_in = bool(pi_muon_in or (self.pi_white > 0.0))
        self.actor_wd = float(actor_wd)
        self.actor_wd_head = bool(actor_wd_head)
        self._sym_in_map = sym_in_map

        # 1. GoalBottleneckEncoder (exact order matching build_actor_sym_specs)
        ge = actor.goal_enc
        get = ea.goal_enc if ea else None
        self._ge_idx: list[dict[str, int]] = []
        self._i_ge_in_w = _reg(ge.in_norm.weight, get.in_norm.weight if get else None)
        self._i_ge_in_b = -1
        for i in range(len(self.goal_enc_hidden)):
            i_w = _reg(ge.layers[i].w.weight, get.layers[i].w.weight if get else None)
            i_ln_w = _reg(ge.norms[i].weight, get.norms[i].weight if get else None)
            i_ln_b = _reg(ge.norms[i].bias, get.norms[i].bias if get else None)
            if i >= 1:
                muon_indices.append(i_w)
                muon_sym_indices.add(i_w)
            elif self.pi_muon_in:
                muon_indices.append(i_w)
            self._ge_idx.append({"w": i_w, "ln_w": i_ln_w, "ln_b": i_ln_b})
        self._i_ge_out_w = _reg(ge.out_w.w.weight, get.out_w.w.weight if get else None)
        self._i_ge_out_b = _reg(ge.out_bias, get.out_bias if get else None)
        if self.pi_muon_in:
            muon_indices.append(self._i_ge_out_w)
            muon_sym_indices.add(self._i_ge_out_w)

        # 2. Trunk Embedder + Asymmetric Pyramid MLP
        self._i_emb_ln_w = _reg(actor.embedder.norm.weight, ea.embedder.norm.weight if ea else None)
        self._i_emb_ln_b = -1
        self._i_emb_w = _reg(actor.embedder.w.w.weight, ea.embedder.w.w.weight if ea else None)
        if self.pi_muon_in:
            muon_indices.append(self._i_emb_w)

        assert actor.emb_act_norm is not None and actor.pyramid is not None
        self._i_emb_act_ln_w = _reg(actor.emb_act_norm.weight, ea.emb_act_norm.weight if ea else None)
        self._i_emb_act_ln_b = _reg(actor.emb_act_norm.bias, ea.emb_act_norm.bias if ea else None)
        self._pyr_idx: list[dict[str, int]] = []
        for k in range(len(actor.pyramid)):
            pl = actor.pyramid[k]
            plt = ea.pyramid[k] if ea else None
            i_w = _reg(pl.w.w.weight, plt.w.w.weight if plt else None)
            i_ln_w = _reg(pl.norm.weight, plt.norm.weight if plt else None)
            i_ln_b = _reg(pl.norm.bias, plt.norm.bias if plt else None)
            muon_indices.append(i_w)
            muon_sym_indices.add(i_w)
            self._pyr_idx.append({"w": i_w, "ln_w": i_ln_w, "ln_b": i_ln_b})

        # 3. Post RMSNorm & Policy Heads
        self._i_post_w = _reg(actor.post_norm.weight, ea.post_norm.weight if ea else None)
        self._i_mean_w = _reg(actor.predictor.mean_w.w.weight, ea.predictor.mean_w.w.weight if ea else None)
        self._i_mean_b = _reg(actor.predictor.mean_bias, ea.predictor.mean_bias if ea else None)
        self._i_std_w = _reg(actor.predictor.std_w.w.weight, ea.predictor.std_w.w.weight if ea else None)
        self._i_std_b = _reg(actor.predictor.std_bias, ea.predictor.std_bias if ea else None)

        if self.pi_white > 0.0 and opt_type == "normuon":
            white_indices: list[int] | None = (
                [self._i_emb_w, self._ge_idx[0]["w"]] if self.pi_white_in_only else list(muon_indices)
            )
        else:
            white_indices = None

        wd_excl = None if self.actor_wd_head else {self._i_mean_w, self._i_std_w}
        muon_gen_bases: dict[int, Any] = {}
        if opt_type == "normuon":
            muon_set_local = set(muon_indices)
            if self._i_emb_w in muon_set_local:
                muon_gen_bases[self._i_emb_w] = self._trunk_basis
            if self._ge_idx[0]["w"] in muon_set_local:
                muon_gen_bases[self._ge_idx[0]["w"]] = self._goal_basis

        self.pack = FlatGSACPack(
            params,
            target_params=tparams,
            renorm_fn=None,
            lr_init=lr_init,
            lr_peak=lr_peak,
            lr_end=lr_end,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            max_norm=max_norm,
            tau=ema_tau,
            tau_start=ema_tau_start,
            ema_ramp_steps=ema_ramp_steps,
            tau_mid=ema_tau_mid,
            ema_mid_steps=ema_mid_steps,
            ema_end_steps=ema_end_steps,
            opt_type=opt_type,
            muon_indices=muon_indices,
            muon_sym_indices=muon_sym_indices,
            muon_gen_bases=(muon_gen_bases if muon_gen_bases else None),
            white_indices=white_indices,
            weight_decay=self.actor_wd,
            wd_exclude_indices=wd_excl,
            muon_lr_mult=muon_lr_mult,
            muon_steps=muon_steps,
            muon_sym_block=True,
            sym_proj=None,
        )
        self._white_cov: dict[int, Any] = {}
        self._white_refresh_count: int = 0
        if white_indices:
            self._init_whitening_state(white_indices)

        specs = build_actor_sym_specs(
            sym_in_map,
            self.h_dim,
            0,
            emb_is_rms=True,
            goal_dim=self.goal_dim,
            goal_enc_dim=self.goal_enc_dim,
            goal_enc_hidden=self.goal_enc_hidden,
            goal_skip_dim=self.goal_skip_dim,
            hidden_dims=self.hidden_dims,
        )
        self.sym_proj = FlatSymProjector(self.pack.total, self.pack.offsets, specs, self.device)
        self.pack.sym_proj = self.sym_proj
        self.sym_proj.project_init(self.pack.w_fp32)
        self.renorm = RowRenormalizer(actor)
        self.pack.renorm_fn = self.renorm
        self.renorm()
        if self.pack.has_target:
            self.pack.tgt_fp32.copy_(self.pack.w_fp32)
        self.pack.sync_bf16_shadows()

        # Packed 8-aligned BF16 policy head shadow + Sym-Hadamard 2x-reduced BF16 weight shadows
        self._head_w_pad_bf16 = torch.zeros((2 * self.a_dim_pad, self.out_h_dim), dtype=torch.bfloat16, device=self.device)
        self._tgt_head_w_pad_bf16 = torch.zeros_like(self._head_w_pad_bf16) if self.pack.has_target else self._head_w_pad_bf16
        self._dw_head_pad_bf16 = torch.empty((2 * self.a_dim_pad, self.out_h_dim), dtype=torch.bfloat16, device=self.device)

        tb, gb = self._trunk_basis, self._goal_basis
        emb_m = int(self.pack.param_views_bf16[self._i_emb_w].shape[0]) // 2
        self._emb_wp = torch.zeros((emb_m, tb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
        self._emb_wm = torch.zeros((emb_m, tb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
        self._dw_emb_wp = torch.empty_like(self._emb_wp)
        self._dw_emb_wm = torch.empty_like(self._emb_wm)
        self._pyr_w_pm = [
            torch.empty((2, self.hidden_dims[k + 1] // 2, self.hidden_dims[k] // 2), dtype=torch.bfloat16, device=self.device)
            for k in range(len(self._pyr_idx))
        ]
        self._dw_pyr_w_pm = [torch.empty_like(t) for t in self._pyr_w_pm]

        ge0_m = self.goal_enc_hidden[0] // 2
        self._ge0_wp = torch.zeros((ge0_m, gb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
        self._ge0_wm = torch.zeros((ge0_m, gb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
        self._dw_ge0_wp = torch.empty_like(self._ge0_wp)
        self._dw_ge0_wm = torch.empty_like(self._ge0_wm)
        self._ge_w_pm = [
            torch.empty((2, self.goal_enc_hidden[i] // 2, self.goal_enc_hidden[i - 1] // 2), dtype=torch.bfloat16, device=self.device)
            for i in range(1, len(self._ge_idx))
        ]
        self._dw_ge_w_pm = [torch.empty_like(t) for t in self._ge_w_pm]
        self._ge_out_w_pm = torch.empty(
            (2, self.goal_enc_dim // 2, self.goal_enc_hidden[-1] // 2), dtype=torch.bfloat16, device=self.device
        )
        self._dw_ge_out_w_pm = torch.empty_like(self._ge_out_w_pm)
        self._rocm_sk_max = 12 if _IS_ROCM else 0
        if self._rocm_sk_max > 0:
            skm = self._rocm_sk_max
            self._dw_emb_wp_sk = torch.empty((skm, emb_m, tb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
            self._dw_emb_wm_sk = torch.empty((skm, emb_m, tb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
            self._dw_pyr_w_pm_sk = [
                torch.empty((2 * skm, self.hidden_dims[k + 1] // 2, self.hidden_dims[k] // 2), dtype=torch.bfloat16, device=self.device)
                for k in range(len(self._pyr_idx))
            ]
            self._dw_ge0_wp_sk = torch.empty((skm, ge0_m, gb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
            self._dw_ge0_wm_sk = torch.empty((skm, ge0_m, gb.d_minus_pad), dtype=torch.bfloat16, device=self.device)

        if self.pack.has_target:
            self._tgt_emb_wp = torch.zeros_like(self._emb_wp)
            self._tgt_emb_wm = torch.zeros_like(self._emb_wm)
            self._tgt_pyr_w_pm = [torch.empty_like(t) for t in self._pyr_w_pm]
            self._tgt_ge0_wp = torch.zeros_like(self._ge0_wp)
            self._tgt_ge0_wm = torch.zeros_like(self._ge0_wm)
            self._tgt_ge_w_pm = [torch.empty_like(t) for t in self._ge_w_pm]
            self._tgt_ge_out_w_pm = torch.empty_like(self._ge_out_w_pm)

        self.pack.register_post_sync_fn(self._sync_padded_shadows)

        self._ws_cache: dict[tuple[int, int], _ActorWorkspace] = {}
        self._defer_slab_cache: dict[tuple[int, int, int], _ActorDeferredSlab] = {}
        self._active_defer_slab: _ActorDeferredSlab | None = None
        self._block_a = max(32, int(triton.next_power_of_2(self.a_dim_pad)))

    @staticmethod
    def _build_basis_u_mats(basis: SymEigenBasis) -> tuple[torch.Tensor, torch.Tensor]:
        """Build orthonormal U_+ [d_plus, D] and U_- [d_minus, D] matrices matching SymEigenBasis."""
        dev = basis.device
        d = basis.dim
        u_p = torch.zeros((basis.d_plus, d), dtype=torch.float32, device=dev)
        rows_p = torch.arange(basis.d_plus, device=dev)
        u_p[rows_p, basis.plus_a.long()] += basis.x_plus_ca
        u_p[rows_p, basis.plus_b.long()] += basis.x_plus_cb
        u_m = torch.zeros((basis.d_minus, d), dtype=torch.float32, device=dev)
        rows_m = torch.arange(basis.d_minus, device=dev)
        u_m[rows_m, basis.minus_a.long()] += basis.x_minus_ca
        u_m[rows_m, basis.minus_b.long()] += basis.x_minus_cb
        return u_p, u_m

    def _init_whitening_state(self, white_indices: list[int]) -> None:
        dev = self.device
        self._white_keep_t = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._white_graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._white_warmed: set[tuple[int, int, int]] = set()
        self._white_eye_batch_cache: dict[tuple[int, int], torch.Tensor] = {}
        if dev.type == "cuda":
            self._white_streams: list[torch.cuda.Stream] = [torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)]
            self._white_cap_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=dev)
        else:
            self._white_streams = []
            self._white_cap_stream = None
        for idx_p in white_indices:
            n_d = int(self.pack.param_views_fp32[idx_p].shape[-1])
            if idx_p in self.pack._white_C_pm:
                h = n_d // 2
                self._white_cov[idx_p] = torch.zeros((2, h, h), dtype=torch.float32, device=dev)
            else:
                basis = self.pack._muon_gen_bases[idx_p]
                self._white_cov[idx_p] = (
                    torch.zeros((basis.d_plus, basis.d_plus), dtype=torch.float32, device=dev),
                    torch.zeros((basis.d_minus, basis.d_minus), dtype=torch.float32, device=dev),
                )

    @staticmethod
    def _chol_inv_lower(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        if torch.version.hip is not None and mat.is_cuda:
            l_mat, info = _rocm_blocked_cholesky_ex(mat)
        else:
            l_mat, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        w = torch.linalg.solve_triangular(l_mat, eye, upper=False)
        ok = (info == 0) & torch.isfinite(w).all()
        return torch.where(ok, w, eye)

    @staticmethod
    def _chol_inv_lower_batched(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
        if torch.version.hip is not None and mat.is_cuda:
            l_mat, info = _rocm_blocked_cholesky_ex(mat)
        else:
            l_mat, info = torch.linalg.cholesky_ex(mat, check_errors=False)
        w = torch.linalg.solve_triangular(l_mat, eye, upper=False)
        ok = ((info == 0) & torch.isfinite(w).amin(dim=(-2, -1))).view(-1, 1, 1)
        return torch.where(ok, w, eye)

    def _get_white_eye(self, n: int) -> torch.Tensor:
        if not hasattr(self, "_white_eye_cache"):
            self._white_eye_cache: dict[int, torch.Tensor] = {}
        e = self._white_eye_cache.get(n)
        if e is None:
            e = torch.eye(n, dtype=torch.float32, device=self.device)
            self._white_eye_cache[n] = e
        return e

    def _get_white_eye_batched(self, b: int, n: int) -> torch.Tensor:
        e = self._white_eye_batch_cache.get((b, n))
        if e is None:
            e = torch.eye(n, dtype=torch.float32, device=self.device).unsqueeze(0).expand(b, -1, -1).contiguous()
            self._white_eye_batch_cache[(b, n)] = e
        return e

    @torch.no_grad()
    def _run_refresh_whitening_sym_body(self, sl: _ActorDeferredSlab, h: int, stride: int) -> None:
        """Graph-capturable multi-stream Z_2 eigenblock whitening refresh."""
        keep = self._white_keep_t[0]
        one_m_keep = 1.0 - keep
        damp = self.pi_white

        def _do_swap_pm(idx_p: int, act_pm: torch.Tensor) -> None:
            hd = int(act_pm.shape[-1])
            a2 = act_pm[:, :h, ::stride].reshape(2, -1, hd)
            inv_n = 1.0 / float(max(a2.shape[1], 1))
            s_now = torch.bmm(a2.transpose(1, 2), a2).float().mul_(inv_n)
            ok_g = torch.isfinite(s_now).all()
            cov = self._white_cov[idx_p]
            torch.where(ok_g, cov * keep + s_now * one_m_keep, cov, out=cov)
            tr_mean = cov.diagonal(dim1=-2, dim2=-1).sum() * (1.0 / float(2 * hd))
            ridge = damp * tr_mean + 1e-8
            eye2 = self._get_white_eye_batched(2, hd)
            s_reg = 0.5 * (cov + cov.transpose(-1, -2)) + ridge * eye2
            uv = self._chol_inv_lower_batched(s_reg, eye2)
            ok_c = torch.isfinite(uv).all()
            dst = self.pack._white_C_pm[idx_p]
            torch.where(ok_c, uv, dst, out=dst)
            self.pack._white_C_pm_bf16[idx_p].copy_(dst)

        def _do_basis_gen(idx_p: int, xp_all: torch.Tensor, xm_all: torch.Tensor, dp: int, dm: int) -> None:
            ap = xp_all[:h, ::stride, :dp].reshape(-1, dp)
            am = xm_all[:h, ::stride, :dm].reshape(-1, dm)
            inv_n = 1.0 / float(max(ap.shape[0], 1))
            sp_now = torch.mm(ap.t(), ap).float().mul_(inv_n)
            sm_now = torch.mm(am.t(), am).float().mul_(inv_n)
            ok_g = torch.isfinite(sp_now).all() & torch.isfinite(sm_now).all()
            cov_p, cov_m = self._white_cov[idx_p]
            torch.where(ok_g, cov_p * keep + sp_now * one_m_keep, cov_p, out=cov_p)
            torch.where(ok_g, cov_m * keep + sm_now * one_m_keep, cov_m, out=cov_m)
            tr_mean = (cov_p.diagonal().sum() + cov_m.diagonal().sum()) * (1.0 / float(dp + dm))
            ridge = damp * tr_mean + 1e-8
            if dp == dm:
                eye2 = self._get_white_eye_batched(2, dp)
                s2 = torch.stack((0.5 * (cov_p + cov_p.t()), 0.5 * (cov_m + cov_m.t())), dim=0) + ridge * eye2
                w2 = self._chol_inv_lower_batched(s2, eye2)
                wp, wm = w2[0], w2[1]
            else:
                ep, em = self._get_white_eye(dp), self._get_white_eye(dm)
                wp = self._chol_inv_lower(0.5 * (cov_p + cov_p.t()) + ridge * ep, ep)
                wm = self._chol_inv_lower(0.5 * (cov_m + cov_m.t()) + ridge * em, em)
            ok_c = torch.isfinite(wp).all() & torch.isfinite(wm).all()
            dst_full = self.pack._white_C_gen[idx_p]
            dst_p, dst_m = dst_full[0, :dp, :dp], dst_full[1, :dm, :dm]
            torch.where(ok_c, wp, dst_p, out=dst_p)
            torch.where(ok_c, wm, dst_m, out=dst_m)
            self.pack._white_C_gen_bf16[idx_p].copy_(dst_full)

        tasks: list[tuple[int, Any]] = []
        if self._i_emb_w in self.pack._white_C_gen:
            tb = self._trunk_basis
            tasks.append((max(tb.d_plus, tb.d_minus), lambda tb=tb: _do_basis_gen(self._i_emb_w, sl.x_p_all, sl.x_m_all, tb.d_plus, tb.d_minus)))
        for k, pi in enumerate(self._pyr_idx):
            if pi["w"] in self.pack._white_C_pm:
                hd = int(sl.p_a_pm_all[k].shape[-1])
                tasks.append((hd, lambda idx=pi["w"], act=sl.p_a_pm_all[k]: _do_swap_pm(idx, act)))
        gb = self._goal_basis
        if self._ge_idx[0]["w"] in self.pack._white_C_gen:
            tasks.append((max(gb.d_plus, gb.d_minus), lambda idx=self._ge_idx[0]["w"], gb=gb: _do_basis_gen(idx, sl.g_in_p_all, sl.g_in_m_all, gb.d_plus, gb.d_minus)))
        for i in range(1, len(self._ge_idx)):
            if self._ge_idx[i]["w"] in self.pack._white_C_pm:
                hd = int(sl.g_a_pm_all[i - 1].shape[-1])
                tasks.append((hd, lambda idx=self._ge_idx[i]["w"], act=sl.g_a_pm_all[i - 1]: _do_swap_pm(idx, act)))
        if self._i_ge_out_w in self.pack._white_C_pm:
            hd = int(sl.g_a_pm_all[-1].shape[-1])
            tasks.append((hd, lambda idx=self._i_ge_out_w, act=sl.g_a_pm_all[-1]: _do_swap_pm(idx, act)))

        if not tasks:
            return
        if len(tasks) == 1 or (not self._white_streams):
            for _, fn in tasks:
                fn()
            return

        tasks.sort(key=lambda x: -x[0])
        buckets: list[list[Any]] = [[], [], []]
        loads = [0.0, 0.0, 0.0]
        for sz, fn in tasks:
            bi_min = min(range(3), key=lambda i: loads[i])
            buckets[bi_min].append(fn)
            loads[bi_min] += float(sz) ** 3

        cur_s = torch.cuda.current_stream(self.device)
        ev_fork = torch.cuda.Event()
        ev_fork.record(cur_s)
        ev_done: list[torch.cuda.Event] = []
        for s_idx in (0, 1):
            if buckets[s_idx + 1]:
                aux_s = self._white_streams[s_idx]
                with torch.cuda.stream(aux_s):
                    aux_s.wait_event(ev_fork)
                    for fn in buckets[s_idx + 1]:
                        fn()
                    ev = torch.cuda.Event()
                    ev.record(aux_s)
                    ev_done.append(ev)
        for fn in buckets[0]:
            fn()
        for ev in ev_done:
            cur_s.wait_event(ev)

    @torch.no_grad()
    def refresh_whitening(self, it_num: int, *, horizon: int | None = None, stride: int = 8) -> None:
        """Refresh Split-Whitened NorMuon inverse factors via multi-stream CUDA-Graph replay."""
        if self.pi_white <= 0.0 or (not self.pack._white_C):
            return
        sl = self._active_defer_slab
        if sl is None:
            return
        h = sl.horizon if horizon is None else int(horizon)
        t = self._white_refresh_count
        keep = (min(self.pi_white_mem, float(t) / float(t + 1)) if t > 0 else 0.0) if it_num <= 20 else (
            self.pi_white_mem ** float(self.pi_white_every)
        )
        self._white_keep_t.fill_(float(keep))
        g_key = (id(sl), h, int(stride))
        in_cap = self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if (not in_cap) and (self._white_cap_stream is not None):
            g = self._white_graphs.get(g_key)
            if g is not None:
                g.replay()
            elif g_key in self._white_warmed:
                cur_s = torch.cuda.current_stream(self.device)
                cap_s = self._white_cap_stream
                cap_s.wait_stream(cur_s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_s):
                    self._run_refresh_whitening_sym_body(sl, h, int(stride))
                cur_s.wait_stream(cap_s)
                self._white_graphs[g_key] = g
                g.replay()
            else:
                self._run_refresh_whitening_sym_body(sl, h, int(stride))
                self._white_warmed.add(g_key)
        else:
            self._run_refresh_whitening_sym_body(sl, h, int(stride))
        self._white_refresh_count += 1

    @torch.no_grad()
    def _sync_padded_shadows(self) -> None:
        w32, w16 = self.pack.param_views_fp32, self.pack.param_views_bf16
        self._head_w_pad_bf16[: self.a_dim].copy_(w16[self._i_mean_w])
        self._head_w_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim].copy_(w16[self._i_std_w])
        pack_sym_weight_gen(w32[self._i_emb_w], self._trunk_basis, self._emb_wp, self._emb_wm)
        for k, pi in enumerate(self._pyr_idx):
            pack_sym_weight_swap(w32[pi["w"]], self._pyr_w_pm[k])
        pack_sym_weight_gen(w32[self._ge_idx[0]["w"]], self._goal_basis, self._ge0_wp, self._ge0_wm)
        for i in range(1, len(self._ge_idx)):
            pack_sym_weight_swap(w32[self._ge_idx[i]["w"]], self._ge_w_pm[i - 1])
        pack_sym_weight_swap(w32[self._i_ge_out_w], self._ge_out_w_pm)

        if self.pack.has_target:
            t32, t16 = self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
            self._tgt_head_w_pad_bf16[: self.a_dim].copy_(t16[self._i_mean_w])
            self._tgt_head_w_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim].copy_(t16[self._i_std_w])
            pack_sym_weight_gen(t32[self._i_emb_w], self._trunk_basis, self._tgt_emb_wp, self._tgt_emb_wm)
            for k, pi in enumerate(self._pyr_idx):
                pack_sym_weight_swap(t32[pi["w"]], self._tgt_pyr_w_pm[k])
            pack_sym_weight_gen(t32[self._ge_idx[0]["w"]], self._goal_basis, self._tgt_ge0_wp, self._tgt_ge0_wm)
            for i in range(1, len(self._ge_idx)):
                pack_sym_weight_swap(t32[self._ge_idx[i]["w"]], self._tgt_ge_w_pm[i - 1])
            pack_sym_weight_swap(t32[self._i_ge_out_w], self._tgt_ge_out_w_pm)

    def get_workspace(self, batch: int, slot: int = 0) -> _ActorWorkspace:
        key = (int(batch), int(slot))
        ws = self._ws_cache.get(key)
        if ws is None:
            ws = _ActorWorkspace(
                int(batch),
                self.in_dim,
                self.a_dim,
                self.device,
                goal_dim=self.goal_dim,
                goal_enc_dim=self.goal_enc_dim,
                goal_enc_hidden=self.goal_enc_hidden,
                goal_skip_dim=self.goal_skip_dim,
                hidden_dims=self.hidden_dims,
                sym_trunk_basis=self._trunk_basis,
                sym_goal_basis=self._goal_basis,
            )
            self._ws_cache[key] = ws
        return ws

    def get_deferred_workspaces(
        self, batch: int, horizon: int, *, slot_base: int = 40
    ) -> list[_ActorWorkspace]:
        """Allocate zero-copy contiguous [H, B, dim] workspaces for batched H-step dW & zero-atomic LN/RMS."""
        key = (int(batch), int(horizon), int(slot_base))
        slab = self._defer_slab_cache.get(key)
        if slab is None:
            slab = _ActorDeferredSlab(self, int(batch), int(horizon))
            self._defer_slab_cache[key] = slab
        self._active_defer_slab = slab
        return slab.step_ws

    def _views(self, *, use_target: bool = False) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_target and self.pack.has_target:
            return self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

    def _head_w_pad(self, *, use_target: bool = False) -> torch.Tensor:
        return self._tgt_head_w_pad_bf16 if (use_target and self.pack.has_target) else self._head_w_pad_bf16

    @torch.no_grad()
    def _trunk_fwd_sym(
        self,
        obs: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        use_target: bool = False,
        obs_norm_override: FastRunningNorm | None = None,
    ) -> None:
        """Exact Involution Eigenspace (Sym-Hadamard) Actor forward (2.00x fewer GEMM FLOPs)."""
        use_t = bool(use_target and self.pack.has_target)
        w32, _ = self._views(use_target=use_t)
        on = obs_norm_override if obs_norm_override is not None else self.obs_norm

        fused_obs_norm_split_ge_rms_sym_fwd(
            obs,
            on,
            w32[self._i_ge_in_w],
            self._goal_basis,
            ws.x_in,
            ws.g_x_in,
            ws.g_in_p,
            ws.g_in_m,
            ws.g_in_r,
            prop_dim=self.prop_dim,
            direct_dim=self.direct_dim,
            goal_dim=self.goal_dim,
            trunk_in_dim=self.trunk_in_dim,
        )
        ge0_wp = self._tgt_ge0_wp if use_t else self._ge0_wp
        ge0_wm = self._tgt_ge0_wm if use_t else self._ge0_wm
        ge_w_pm = self._tgt_ge_w_pm if use_t else self._ge_w_pm
        ge_out_w_pm = self._tgt_ge_out_w_pm if use_t else self._ge_out_w_pm

        torch.mm(ws.g_in_p, ge0_wp.t(), out=ws.g_z_pm[0][0])
        torch.mm(ws.g_in_m, ge0_wm.t(), out=ws.g_z_pm[0][1])
        ge0 = self._ge_idx[0]
        unit_ln_fwd_sym(
            ws.g_z_pm[0], w32[ge0["ln_w"]], w32[ge0["ln_b"]],
            ws.g_a_pm[0], ws.g_m[0], ws.g_r[0], act_silu=True,
        )
        for i in range(1, len(self._ge_idx)):
            ge = self._ge_idx[i]
            torch.bmm(ws.g_a_pm[i - 1], ge_w_pm[i - 1].transpose(1, 2), out=ws.g_z_pm[i])
            unit_ln_fwd_sym(
                ws.g_z_pm[i], w32[ge["ln_w"]], w32[ge["ln_b"]],
                ws.g_a_pm[i], ws.g_m[i], ws.g_r[i], act_silu=True,
            )
        torch.bmm(ws.g_a_pm[-1], ge_out_w_pm.transpose(1, 2), out=ws.z_raw_pm)

        fused_goal_tanh_emb_rms_sym_fwd(
            ws.z_raw_pm,
            w32[self._i_ge_out_b],
            w32[self._i_emb_ln_w],
            self._trunk_basis,
            ws.z_fp32,
            ws.x_in,
            ws.x_p,
            ws.x_m,
            ws.emb_r,
            prop_dim=self.direct_dim,
            z_dim=self.goal_enc_dim,
            trunk_in_dim=self.trunk_in_dim,
        )

        emb_wp = self._tgt_emb_wp if use_t else self._emb_wp
        emb_wm = self._tgt_emb_wm if use_t else self._emb_wm
        pyr_w_pm = self._tgt_pyr_w_pm if use_t else self._pyr_w_pm
        torch.mm(ws.x_p, emb_wp.t(), out=ws.p_z_pm[0][0])
        torch.mm(ws.x_m, emb_wm.t(), out=ws.p_z_pm[0][1])
        unit_ln_fwd_sym(
            ws.p_z_pm[0], w32[self._i_emb_act_ln_w], w32[self._i_emb_act_ln_b],
            ws.p_a_pm[0], ws.p_m[0], ws.p_r[0], act_silu=True,
        )
        rocm_opt = _rocm_gemm_opt_enabled()
        rocm_tun = _rocm_tunable_enabled() if rocm_opt else False
        for k, pi in enumerate(self._pyr_idx):
            if rocm_opt:
                use_mm_pyr = (not rocm_tun) and (self.hidden_dims[k] >= 2048 and self.hidden_dims[k + 1] >= 1024)
            else:
                use_mm_pyr = (self.hidden_dims[k] == 1024 and self.hidden_dims[k + 1] == 512)
            if use_mm_pyr:
                torch.mm(ws.p_a_pm[k][0], pyr_w_pm[k][0].t(), out=ws.p_z_pm[k + 1][0])
                torch.mm(ws.p_a_pm[k][1], pyr_w_pm[k][1].t(), out=ws.p_z_pm[k + 1][1])
            else:
                torch.bmm(ws.p_a_pm[k], pyr_w_pm[k].transpose(1, 2), out=ws.p_z_pm[k + 1])
            unit_ln_fwd_sym(
                ws.p_z_pm[k + 1], w32[pi["ln_w"]], w32[pi["ln_b"]],
                ws.p_a_pm[k + 1], ws.p_m[k + 1], ws.p_r[k + 1], act_silu=True,
            )

        unit_rms_fwd_sym_to_primal(ws.p_a_pm[-1], w32[self._i_post_w], ws.h_post, ws.post_r)
        torch.mm(ws.h_post, self._head_w_pad(use_target=use_t).t(), out=ws.msraw_pad)

    @torch.no_grad()
    def eval_det_in_place(
        self,
        obs: torch.Tensor,
        out_action: torch.Tensor,
        *,
        use_ema: bool = True,
        obs_norm_override: FastRunningNorm | None = None,
        slot: int = 101,
    ) -> torch.Tensor:
        """Zero-alloc deterministic eval (EMA or online) using Sym-Eigenspace."""
        b = int(obs.shape[0])
        ws = self.get_workspace(b, slot=slot)
        use_t = bool(use_ema and self.pack.has_target)
        self._trunk_fwd_sym(obs, ws, use_target=use_t, obs_norm_override=obs_norm_override)
        w32, _ = self._views(use_target=use_t)
        _packed_policy_head_fwd_kernel[(triton.cdiv(b, 8),)](
            ws.msraw_pad,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            out_action,
            out_action,
            ws.logp,
            ws.raw_a,
            ws.lstd,
            ws.th,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            HEAD_MODE=self._head_mode,
            DETERMINISTIC=True,
            TILE_R=8,
            BLOCK_A=self._block_a,
            num_warps=4,
        )
        return out_action

    @torch.no_grad()
    def sample_fwd(
        self,
        obs: torch.Tensor,
        eps: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        deterministic: bool = False,
        use_snapshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not use_snapshot, "FastActor does not use snapshot weights"
        b = int(obs.shape[0])
        self._trunk_fwd_sym(obs, ws)
        w32 = self.pack.param_views_fp32
        _packed_policy_head_fwd_kernel[(triton.cdiv(b, 8),)](
            ws.msraw_pad,
            w32[self._i_mean_b],
            w32[self._i_std_b],
            eps,
            ws.act,
            ws.logp,
            ws.raw_a,
            ws.lstd,
            ws.th,
            b,
            self.a_dim,
            self.a_dim_pad,
            self.mean_scale,
            self.std_scale,
            self.log_std_min,
            self.log_std_max,
            self.action_head_beta,
            HEAD_MODE=self._head_mode,
            DETERMINISTIC=deterministic,
            TILE_R=8,
            BLOCK_A=self._block_a,
            num_warps=4,
        )
        return ws.act, ws.logp

    @torch.no_grad()
    def sample_bwd(
        self,
        d_act: torch.Tensor,
        d_logp: torch.Tensor | None,
        eps: torch.Tensor,
        ws: _ActorWorkspace,
        *,
        deterministic: bool = False,
        do_dw: bool = True,
        d_obs_out: torch.Tensor | None = None,
        use_snapshot: bool = False,
        grad_views: list[torch.Tensor] | None = None,
        defer_dw: bool | None = None,
        step_idx: int = 0,
        dw_weight: float = 1.0,
        is_first_deferred: bool = False,
    ) -> None:
        """Exact Involution Eigenspace Actor backward (+ hoisted batched GoalEncoder backward)."""
        assert not use_snapshot, "FastActor does not use snapshot weights"
        b = ws.batch
        w32 = self.pack.param_views_fp32
        head_w_pad = self._head_w_pad()
        use_defer = bool(do_dw and (self.accumulate_dw_deferred if defer_dw is None else defer_dw))

        slab: _ActorDeferredSlab | None = None
        if use_defer:
            slab = ws._defer_slab if ws._defer_slab is not None else self._active_defer_slab
            assert slab is not None and slab.batch == b
            self._active_defer_slab = slab
            s_idx = ws._defer_step_idx if ws._defer_step_idx >= 0 else int(step_idx)
            p_accum = not bool(is_first_deferred)
            g32 = None
            g_scale = float(dw_weight)
            inv_g_scale = (1.0 / g_scale) if g_scale != 1.0 else 1.0
            immediate_dw = False
        else:
            s_idx = 0
            p_accum = False
            g32 = (grad_views if grad_views is not None else self.pack.grad_views_fp32) if do_dw else None
            g_scale = 1.0
            inv_g_scale = 1.0
            immediate_dw = bool(do_dw)

        if use_defer:
            assert slab is not None
            head_mode_b = 3 if p_accum else 2
            head_grid = slab.g_head
            pdmb_t, pdsb_t = slab.pdmb, slab.pdsb
        elif immediate_dw:
            head_mode_b = 1
            head_grid = min(triton.cdiv(b, 8), 256)
            pdmb_t, pdsb_t = w32[self._i_mean_b], w32[self._i_std_b]
        else:
            head_mode_b = 0
            head_grid = triton.cdiv(b, 4)
            pdmb_t, pdsb_t = w32[self._i_mean_b], w32[self._i_std_b]

        dmsraw_dst = slab.dmsraw_pad_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dmsraw_pad
        _phb_ran = False
        lib = get_rocm_nn_lib()
        if (
            lib is not None
            and d_act.dtype == torch.float32
            and dmsraw_dst.dtype == torch.bfloat16
            and (d_logp is None or d_logp.dtype == torch.float32)
        ):
            rc = lib.g1nn_packed_policy_head_bwd(
                ctypes.c_void_p(d_act.data_ptr()),
                ctypes.c_void_p(d_logp.data_ptr() if d_logp is not None else 0),
                ctypes.c_void_p(eps.data_ptr()),
                ctypes.c_void_p(ws.act.data_ptr()),
                ctypes.c_void_p(ws.raw_a.data_ptr()),
                ctypes.c_void_p(ws.lstd.data_ptr()),
                ctypes.c_void_p(ws.th.data_ptr()),
                ctypes.c_void_p(dmsraw_dst.data_ptr()),
                ctypes.c_void_p(g32[self._i_mean_b].data_ptr() if g32 is not None else 0),
                ctypes.c_void_p(g32[self._i_std_b].data_ptr() if g32 is not None else 0),
                ctypes.c_void_p(pdmb_t.data_ptr()),
                ctypes.c_void_p(pdsb_t.data_ptr()),
                int(b), int(self.a_dim), int(self.a_dim_pad),
                float(self.mean_scale), float(self.std_scale),
                float(self.log_std_min), float(self.log_std_max),
                float(self.action_head_beta), float(g_scale),
                int(self._head_mode), int(d_logp is not None), int(deterministic),
                int(g_scale != 1.0), int(head_mode_b), int(head_grid),
                cur_hip_stream(d_act.device),
            )
            _phb_ran = (rc == 0)
        if not _phb_ran:
            _packed_policy_head_bwd_kernel[(head_grid,)](
                d_act,
                d_logp if d_logp is not None else ws.logp,
                eps,
                ws.act,
                ws.raw_a,
                ws.lstd,
                ws.th,
                dmsraw_dst,
                g32[self._i_mean_b] if g32 is not None else w32[self._i_mean_b],
                g32[self._i_std_b] if g32 is not None else w32[self._i_std_b],
                pdmb_t,
                pdsb_t,
                b,
                self.a_dim,
                self.a_dim_pad,
                self.mean_scale,
                self.std_scale,
                self.log_std_min,
                self.log_std_max,
                self.action_head_beta,
                g_scale,
                HEAD_MODE=self._head_mode,
                HAS_DLOGP=(d_logp is not None),
                DETERMINISTIC=deterministic,
                HAS_GSCALE=(g_scale != 1.0),
                MODE=head_mode_b,
                GRID_G=head_grid,
                BLOCK_A=self._block_a,
                num_warps=2,
            )

        torch.mm(dmsraw_dst, head_w_pad, out=ws.gh)
        if immediate_dw:
            assert g32 is not None
            torch.mm(dmsraw_dst.t(), ws.h_post, out=self._dw_head_pad_bf16)
            g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
            if not deterministic:
                g32[self._i_std_w].add_(self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim])
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.h_post_all[s_idx].copy_(ws.h_post)

        unit_rms_bwd_primal_to_sym(
            ws.gh,
            ws.p_a_pm[-1],
            w32[self._i_post_w],
            ws.post_r,
            ws.gh_tmp_pm,
            g32[self._i_post_w] if g32 is not None else None,
            partial_dw=(slab.partial_dw[self._i_post_w] if (use_defer and slab is not None) else None),
            partial_accum=p_accum,
            partial_grid=(slab.partial_grid[self._i_post_w] if (use_defer and slab is not None) else 0),
        )

        gh_p = ws.gh_tmp_pm
        for k in range(len(self._pyr_idx) - 1, -1, -1):
            pi = self._pyr_idx[k]
            gp_z_dst = slab.gp_z_pm_all[k + 1][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z_pm[k + 1]
            unit_ln_bwd_sym(
                gh_p,
                ws.p_z_pm[k + 1],
                w32[pi["ln_w"]],
                w32[pi["ln_b"]],
                ws.p_m[k + 1],
                ws.p_r[k + 1],
                gp_z_dst,
                g32[pi["ln_w"]] if g32 is not None else None,
                g32[pi["ln_b"]] if g32 is not None else None,
                act_silu=True,
                partial_dw=(slab.partial_dw[pi["ln_w"]] if (use_defer and slab is not None) else None),
                partial_db=(slab.partial_db[pi["ln_b"]] if (use_defer and slab is not None) else None),
                partial_accum=p_accum,
                partial_grid=(slab.partial_grid[pi["ln_w"]] if (use_defer and slab is not None) else 0),
            )
            if (not _rocm_gemm_opt_enabled()) and self.hidden_dims[k + 1] >= 512:
                torch.mm(gp_z_dst[0], self._pyr_w_pm[k][0], out=ws.gp_a_pm[k][0])
                torch.mm(gp_z_dst[1], self._pyr_w_pm[k][1], out=ws.gp_a_pm[k][1])
            else:
                torch.bmm(gp_z_dst, self._pyr_w_pm[k], out=ws.gp_a_pm[k])
            if immediate_dw:
                assert g32 is not None
                dw_pm = self._dw_pyr_w_pm[k]
                torch.mm(gp_z_dst[0].t(), ws.p_a_pm[k][0], out=dw_pm[0])
                torch.mm(gp_z_dst[1].t(), ws.p_a_pm[k][1], out=dw_pm[1])
                add_sym_dw_swap(dw_pm, g32[pi["w"]])
            elif use_defer and slab is not None and ws._defer_slab is None:
                slab.p_a_pm_all[k][:, s_idx].copy_(ws.p_a_pm[k])
            gh_p = ws.gp_a_pm[k]

        gp_z0_dst = slab.gp_z_pm_all[0][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gp_z_pm[0]
        unit_ln_bwd_sym(
            gh_p,
            ws.p_z_pm[0],
            w32[self._i_emb_act_ln_w],
            w32[self._i_emb_act_ln_b],
            ws.p_m[0],
            ws.p_r[0],
            gp_z0_dst,
            g32[self._i_emb_act_ln_w] if g32 is not None else None,
            g32[self._i_emb_act_ln_b] if g32 is not None else None,
            act_silu=True,
            partial_dw=(slab.partial_dw[self._i_emb_act_ln_w] if (use_defer and slab is not None) else None),
            partial_db=(slab.partial_db[self._i_emb_act_ln_b] if (use_defer and slab is not None) else None),
            partial_accum=p_accum,
            partial_grid=(slab.partial_grid[self._i_emb_act_ln_w] if (use_defer and slab is not None) else 0),
        )

        tb = self._trunk_basis
        if immediate_dw:
            assert g32 is not None
            torch.mm(gp_z0_dst[0].t(), ws.x_p, out=self._dw_emb_wp)
            torch.mm(gp_z0_dst[1].t(), ws.x_m, out=self._dw_emb_wm)
            add_sym_dw_gen(self._dw_emb_wp, self._dw_emb_wm, tb, g32[self._i_emb_w])
        elif use_defer and slab is not None and ws._defer_slab is None:
            slab.x_p_all[s_idx].copy_(ws.x_p)
            slab.x_m_all[s_idx].copy_(ws.x_m)

        if do_dw or d_obs_out is not None:
            torch.mm(gp_z0_dst[0], self._emb_wp, out=ws.gx_p)
            torch.mm(gp_z0_dst[1], self._emb_wm, out=ws.gx_m)
            gz_dst = slab.gz_post_all[s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.gz_post
            actor_emb_rms_bwd_sym_hoist(
                ws.gx_p,
                ws.gx_m,
                ws.x_in,
                w32[self._i_emb_ln_w],
                ws.emb_r,
                tb,
                gz_dst,
                prop_dim=self.prop_dim,
                direct_dim=self.direct_dim,
                z_dim=self.goal_enc_dim,
                d_obs_out=d_obs_out,
                obs_norm=self.obs_norm,
                inv_g_scale=inv_g_scale,
                dw_out=(g32[self._i_emb_ln_w] if g32 is not None else None),
                partial_dw=(slab.partial_dw[self._i_emb_ln_w] if (use_defer and slab is not None) else None),
                partial_accum=p_accum,
                partial_grid=(slab.partial_grid[self._i_emb_ln_w] if (use_defer and slab is not None) else 0),
            )
            if not (self.hoist_goal_bwd and use_defer):
                gb = self._goal_basis
                dz_pre_dst = slab.dz_pre_pm_all[:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dz_pre_pm
                goal_tanh_bwd_sym_batched(
                    gz_dst, ws.z_fp32, dz_pre_dst, g32[self._i_ge_out_b] if g32 is not None else None
                )
                n_ge = len(self._ge_idx)
                if immediate_dw:
                    assert g32 is not None
                    torch.bmm(dz_pre_dst.transpose(1, 2), ws.g_a_pm[-1], out=self._dw_ge_out_w_pm)
                    add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])
                torch.bmm(dz_pre_dst, self._ge_out_w_pm, out=ws.dg_a_pm[-1])
                dg_cur = ws.dg_a_pm[-1]
                for i in range(n_ge - 1, -1, -1):
                    ge = self._ge_idx[i]
                    dg_z_dst = slab.dg_z_pm_all[i][:, s_idx] if (use_defer and slab is not None and ws._defer_slab is None) else ws.dg_z_pm[i]
                    unit_ln_bwd_sym(
                        dg_cur,
                        ws.g_z_pm[i],
                        w32[ge["ln_w"]],
                        w32[ge["ln_b"]],
                        ws.g_m[i],
                        ws.g_r[i],
                        dg_z_dst,
                        g32[ge["ln_w"]] if g32 is not None else None,
                        g32[ge["ln_b"]] if g32 is not None else None,
                        act_silu=True,
                        partial_dw=(slab.partial_dw[ge["ln_w"]] if (use_defer and slab is not None) else None),
                        partial_db=(slab.partial_db[ge["ln_b"]] if (use_defer and slab is not None) else None),
                        partial_accum=p_accum,
                        partial_grid=(slab.partial_grid[ge["ln_w"]] if (use_defer and slab is not None) else 0),
                    )
                    if i > 0:
                        if immediate_dw:
                            assert g32 is not None
                            torch.bmm(dg_z_dst.transpose(1, 2), ws.g_a_pm[i - 1], out=self._dw_ge_w_pm[i - 1])
                            add_sym_dw_swap(self._dw_ge_w_pm[i - 1], g32[ge["w"]])
                        torch.bmm(dg_z_dst, self._ge_w_pm[i - 1], out=ws.dg_a_pm[i - 1])
                        dg_cur = ws.dg_a_pm[i - 1]
                    else:
                        if immediate_dw:
                            assert g32 is not None
                            torch.mm(dg_z_dst[0].t(), ws.g_in_p, out=self._dw_ge0_wp)
                            torch.mm(dg_z_dst[1].t(), ws.g_in_m, out=self._dw_ge0_wm)
                            add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])
                        torch.mm(dg_z_dst[0], self._ge0_wp, out=ws.dg_in_p)
                        torch.mm(dg_z_dst[1], self._ge0_wm, out=ws.dg_in_m)

                dg_x_dst = ws.dg_x_in if d_obs_out is not None else None
                unit_rms_bwd_sym_gen(
                    ws.dg_in_p,
                    ws.dg_in_m,
                    ws.g_x_in,
                    w32[self._i_ge_in_w],
                    ws.g_in_r,
                    gb,
                    dg_x_dst,
                    dw_out=(g32[self._i_ge_in_w] if g32 is not None else None),
                    partial_dw=(slab.partial_dw[self._i_ge_in_w] if (use_defer and slab is not None) else None),
                    partial_accum=p_accum,
                    partial_grid=(slab.partial_grid[self._i_ge_in_w] if (use_defer and slab is not None) else 0),
                )
                if d_obs_out is not None:
                    if self.obs_norm is not None:
                        clip_lim = self.obs_norm.clip - 1e-3
                        istd_g = self.obs_norm.inv_std[self.prop_dim :]
                        gx_g = torch.where(
                            ws.g_x_in.float().abs() < clip_lim,
                            ws.dg_x_in * istd_g,
                            torch.zeros_like(ws.dg_x_in),
                        )
                        if inv_g_scale != 1.0:
                            gx_g.mul_(inv_g_scale)
                        d_obs_out[:, self.prop_dim :].copy_(gx_g)
                    elif inv_g_scale != 1.0:
                        torch.mul(ws.dg_x_in, inv_g_scale, out=d_obs_out[:, self.prop_dim :])
                    else:
                        d_obs_out[:, self.prop_dim :].copy_(ws.dg_x_in)

    @torch.no_grad()
    def finalize_batched_dw(
        self,
        horizon: int | None = None,
        *,
        slab: _ActorDeferredSlab | None = None,
        grad_views: list[torch.Tensor] | None = None,
        deterministic: bool = False,
    ) -> None:
        """Exact Sym-Eigenspace batched H-step dW GEMMs + hoisted 1-shot GoalEncoder backward."""
        sl = slab if slab is not None else self._active_defer_slab
        assert sl is not None, "finalize_batched_dw called without active deferred slab"
        h = int(horizon) if horizon is not None else sl.horizon
        g32 = grad_views if grad_views is not None else self.pack.grad_views_fp32
        m = h * sl.batch
        w32 = self.pack.param_views_fp32
        tb, gb = self._trunk_basis, self._goal_basis

        torch.mm(
            sl.dmsraw_pad_all[:h].view(m, 2 * self.a_dim_pad).t(),
            sl.h_post_all[:h].view(m, self.out_h_dim),
            out=self._dw_head_pad_bf16,
        )
        g32[self._i_mean_w].add_(self._dw_head_pad_bf16[: self.a_dim])
        if not deterministic:
            g32[self._i_std_w].add_(self._dw_head_pad_bf16[self.a_dim_pad : self.a_dim_pad + self.a_dim])

        rocm_opt = _rocm_gemm_opt_enabled()
        rocm_tun = _rocm_tunable_enabled() if rocm_opt else False
        rocm_sk = 0
        if rocm_opt and self._rocm_sk_max >= 12 and m >= 24576:
            if h % 12 == 0:
                rocm_sk = 12
            elif h % 6 == 0:
                rocm_sk = 6
        elif rocm_opt and self._rocm_sk_max >= 6 and m >= 12288 and (h % 6 == 0):
            rocm_sk = 6

        for k, pi in enumerate(self._pyr_idx):
            gp_raw = sl.gp_z_pm_all[k + 1][:, :h]
            pa_raw = sl.p_a_pm_all[k][:, :h]
            m_out = self.hidden_dims[k + 1] // 2
            m_in = self.hidden_dims[k] // 2
            if rocm_sk > 1 and k <= 1 and gp_raw.is_contiguous() and pa_raw.is_contiguous():
                sk_buf = self._dw_pyr_w_pm_sk[k][: 2 * rocm_sk]
                torch.bmm(
                    gp_raw.view(2 * rocm_sk, m // rocm_sk, m_out).transpose(1, 2),
                    pa_raw.view(2 * rocm_sk, m // rocm_sk, m_in),
                    out=sk_buf,
                )
                add_sym_dw_swap_splitk(sk_buf.view(2, rocm_sk, m_out, m_in), g32[pi["w"]])
            else:
                gp = gp_raw.view(2, m, m_out)
                pa = pa_raw.view(2, m, m_in)
                dw_pm = self._dw_pyr_w_pm[k]
                if rocm_opt and (rocm_tun or k != 1):
                    torch.bmm(gp.transpose(1, 2), pa, out=dw_pm)
                else:
                    torch.mm(gp[0].t(), pa[0], out=dw_pm[0])
                    torch.mm(gp[1].t(), pa[1], out=dw_pm[1])
                add_sym_dw_swap(dw_pm, g32[pi["w"]])

        gh_emb_raw = sl.gp_z_pm_all[0][:, :h]
        emb_m_out = self.hidden_dims[0] // 2
        if rocm_sk > 1 and gh_emb_raw.is_contiguous():
            gh_emb = gh_emb_raw.view(2, rocm_sk, m // rocm_sk, emb_m_out)
            sk_ep = self._dw_emb_wp_sk[:rocm_sk]
            sk_em = self._dw_emb_wm_sk[:rocm_sk]
            torch.bmm(gh_emb[0].transpose(1, 2), sl.x_p_all[:h].view(rocm_sk, m // rocm_sk, tb.d_plus_pad), out=sk_ep)
            torch.bmm(gh_emb[1].transpose(1, 2), sl.x_m_all[:h].view(rocm_sk, m // rocm_sk, tb.d_minus_pad), out=sk_em)
            add_sym_dw_gen_splitk(sk_ep, sk_em, tb, g32[self._i_emb_w])
        else:
            gh_emb = gh_emb_raw.view(2, m, emb_m_out)
            torch.mm(gh_emb[0].t(), sl.x_p_all[:h].view(m, tb.d_plus_pad), out=self._dw_emb_wp)
            torch.mm(gh_emb[1].t(), sl.x_m_all[:h].view(m, tb.d_minus_pad), out=self._dw_emb_wm)
            add_sym_dw_gen(self._dw_emb_wp, self._dw_emb_wm, tb, g32[self._i_emb_w])

        z_half = self.goal_enc_dim // 2
        n_ge = len(self._ge_idx)
        dz_pm = sl.dz_pre_pm_all[:, :h].view(2, m, z_half)
        if self.hoist_goal_bwd:
            goal_tanh_bwd_sym_batched(
                sl.gz_post_all[:h].view(m, self.goal_enc_dim),
                sl.z_fp32_all[:h].view(m, self.goal_enc_dim),
                dz_pm,
                g32[self._i_ge_out_b],
            )
            h_ge_last = sl.g_a_pm_all[-1][:, :h].view(2, m, self.goal_enc_hidden[-1] // 2)
            if rocm_opt:
                torch.bmm(dz_pm.transpose(1, 2), h_ge_last, out=self._dw_ge_out_w_pm)
            else:
                torch.mm(dz_pm[0].t(), h_ge_last[0], out=self._dw_ge_out_w_pm[0])
                torch.mm(dz_pm[1].t(), h_ge_last[1], out=self._dw_ge_out_w_pm[1])
            add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])

            dg_cur = sl.dg_a_pm_batched[-1][:, :m]
            if rocm_opt:
                torch.bmm(dz_pm, self._ge_out_w_pm, out=dg_cur)
            else:
                torch.mm(dz_pm[0], self._ge_out_w_pm[0], out=dg_cur[0])
                torch.mm(dz_pm[1], self._ge_out_w_pm[1], out=dg_cur[1])
            for i in range(n_ge - 1, -1, -1):
                ge = self._ge_idx[i]
                eh_h = self.goal_enc_hidden[i] // 2
                dg_z = sl.dg_z_pm_all[i][:, :h].view(2, m, eh_h)
                unit_ln_bwd_sym(
                    dg_cur,
                    sl.g_z_pm_all[i][:, :h].view(2, m, eh_h),
                    w32[ge["ln_w"]],
                    w32[ge["ln_b"]],
                    sl.g_m_all[i][:h].view(m),
                    sl.g_r_all[i][:h].view(m),
                    dg_z,
                    g32[ge["ln_w"]],
                    g32[ge["ln_b"]],
                    act_silu=True,
                )
                if i > 0:
                    h_prev = sl.g_a_pm_all[i - 1][:, :h].view(2, m, self.goal_enc_hidden[i - 1] // 2)
                    dw_g = self._dw_ge_w_pm[i - 1]
                    if rocm_opt:
                        torch.bmm(dg_z.transpose(1, 2), h_prev, out=dw_g)
                    else:
                        torch.mm(dg_z[0].t(), h_prev[0], out=dw_g[0])
                        torch.mm(dg_z[1].t(), h_prev[1], out=dw_g[1])
                    add_sym_dw_swap(dw_g, g32[ge["w"]])
                    dg_next = sl.dg_a_pm_batched[i - 1][:, :m]
                    if rocm_opt and rocm_tun:
                        torch.bmm(dg_z, self._ge_w_pm[i - 1], out=dg_next)
                    else:
                        torch.mm(dg_z[0], self._ge_w_pm[i - 1][0], out=dg_next[0])
                        torch.mm(dg_z[1], self._ge_w_pm[i - 1][1], out=dg_next[1])
                    dg_cur = dg_next
                else:
                    if rocm_sk > 1 and dg_z.is_contiguous():
                        dg_sk = dg_z.view(2, rocm_sk, m // rocm_sk, eh_h)
                        sk_gp = self._dw_ge0_wp_sk[:rocm_sk]
                        sk_gm = self._dw_ge0_wm_sk[:rocm_sk]
                        torch.bmm(dg_sk[0].transpose(1, 2), sl.g_in_p_all[:h].view(rocm_sk, m // rocm_sk, gb.d_plus_pad), out=sk_gp)
                        torch.bmm(dg_sk[1].transpose(1, 2), sl.g_in_m_all[:h].view(rocm_sk, m // rocm_sk, gb.d_minus_pad), out=sk_gm)
                        add_sym_dw_gen_splitk(sk_gp, sk_gm, gb, g32[ge["w"]])
                    else:
                        torch.mm(dg_z[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge0_wp)
                        torch.mm(dg_z[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge0_wm)
                        add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])
                    dg_in_p, dg_in_m = sl.dg_in_p_batched[:m], sl.dg_in_m_batched[:m]
                    torch.mm(dg_z[0], self._ge0_wp, out=dg_in_p)
                    torch.mm(dg_z[1], self._ge0_wm, out=dg_in_m)
                    unit_rms_bwd_sym_gen(
                        dg_in_p, dg_in_m,
                        sl.g_x_in_all[:h].view(m, self.goal_dim),
                        w32[self._i_ge_in_w],
                        sl.g_in_r_all[:h].view(m),
                        gb, None, g32[self._i_ge_in_w],
                    )
        else:
            h_ge_last = sl.g_a_pm_all[-1][:, :h].view(2, m, self.goal_enc_hidden[-1] // 2)
            torch.mm(dz_pm[0].t(), h_ge_last[0], out=self._dw_ge_out_w_pm[0])
            torch.mm(dz_pm[1].t(), h_ge_last[1], out=self._dw_ge_out_w_pm[1])
            add_sym_dw_swap(self._dw_ge_out_w_pm, g32[self._i_ge_out_w])
            for i, ge in enumerate(self._ge_idx):
                dg_z = sl.dg_z_pm_all[i][:, :h].view(2, m, self.goal_enc_hidden[i] // 2)
                if i > 0:
                    h_prev = sl.g_a_pm_all[i - 1][:, :h].view(2, m, self.goal_enc_hidden[i - 1] // 2)
                    dw_g = self._dw_ge_w_pm[i - 1]
                    torch.mm(dg_z[0].t(), h_prev[0], out=dw_g[0])
                    torch.mm(dg_z[1].t(), h_prev[1], out=dw_g[1])
                    add_sym_dw_swap(dw_g, g32[ge["w"]])
                else:
                    torch.mm(dg_z[0].t(), sl.g_in_p_all[:h].view(m, gb.d_plus_pad), out=self._dw_ge0_wp)
                    torch.mm(dg_z[1].t(), sl.g_in_m_all[:h].view(m, gb.d_minus_pad), out=self._dw_ge0_wm)
                    add_sym_dw_gen(self._dw_ge0_wp, self._dw_ge0_wm, gb, g32[ge["w"]])

        reduce_partial_dw_db(
            sl.pdmb,
            None if deterministic else sl.pdsb,
            g32[self._i_mean_b],
            None if deterministic else g32[self._i_std_b],
            e_num=1,
            g_per_e=sl.g_head,
        )
        reduce_partial_dw_db_sym(
            sl.partial_dw[self._i_post_w], None, g32[self._i_post_w], None,
            e_num=1, g_per_e=sl.partial_grid[self._i_post_w],
        )
        reduce_partial_dw_db(
            sl.partial_dw[self._i_emb_ln_w], None, g32[self._i_emb_ln_w], None,
            e_num=1, g_per_e=sl.partial_grid[self._i_emb_ln_w],
        )
        reduce_partial_dw_db_sym(
            sl.partial_dw[self._i_emb_act_ln_w],
            sl.partial_db[self._i_emb_act_ln_b],
            g32[self._i_emb_act_ln_w],
            g32[self._i_emb_act_ln_b],
            e_num=1,
            g_per_e=sl.partial_grid[self._i_emb_act_ln_w],
        )
        for pi in self._pyr_idx:
            reduce_partial_dw_db_sym(
                sl.partial_dw[pi["ln_w"]],
                sl.partial_db[pi["ln_b"]],
                g32[pi["ln_w"]],
                g32[pi["ln_b"]],
                e_num=1,
                g_per_e=sl.partial_grid[pi["ln_w"]],
            )
        if not self.hoist_goal_bwd:
            reduce_partial_dw_db(
                sl.partial_dw[self._i_ge_in_w], None, g32[self._i_ge_in_w], None,
                e_num=1, g_per_e=sl.partial_grid[self._i_ge_in_w],
            )
            for ge in self._ge_idx:
                reduce_partial_dw_db_sym(
                    sl.partial_dw[ge["ln_w"]],
                    sl.partial_db[ge["ln_b"]],
                    g32[ge["ln_w"]],
                    g32[ge["ln_b"]],
                    e_num=1,
                    g_per_e=sl.partial_grid[ge["ln_w"]],
                )


# ============================================================================
# FastDoubleCritic (Sym-Hadamard BF16 Tensor Core, HL-Gauss Distributional Critic)
# ============================================================================


class _CriticWorkspace:
    def __init__(
        self,
        e_num: int,
        batch: int,
        cobs_dim: int,
        h_dim: int,
        num_bins: int,
        n_blocks: int,
        dev: torch.device,
        *,
        sym_cobs_basis: SymEigenBasis,
    ):
        self.e_num = e_num
        self.batch = batch
        self.cobs_dim = cobs_dim
        self.a_dim = 0
        self.in_dim = cobs_dim
        self.use_sym_fast = True
        mh = h_dim // 2

        self.cobs_norm = torch.empty((batch, cobs_dim), dtype=torch.bfloat16, device=dev)
        self.emb_r = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.h_in_pm = [torch.empty((e_num, 2, batch, mh), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks + 1)]
        self.z1_pm = [torch.empty((e_num, 2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.a1_pm = [torch.empty((e_num, 2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m1 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r1 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.z2_pm = [torch.empty((e_num, 2, batch, mh), dtype=torch.bfloat16, device=dev) for _ in range(n_blocks)]
        self.m2 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]
        self.r2 = [torch.empty((e_num, batch), dtype=torch.float32, device=dev) for _ in range(n_blocks)]

        self.post_r = torch.empty((e_num, batch), dtype=torch.float32, device=dev)
        self.logits = torch.empty((e_num, batch, num_bins), dtype=torch.bfloat16, device=dev)
        self.dlogits = torch.empty((e_num, batch, num_bins), dtype=torch.bfloat16, device=dev)

        self.gh_pm = torch.empty((e_num, 2, batch, mh), dtype=torch.bfloat16, device=dev)
        self.gh_tmp_pm = torch.empty((e_num, 2, batch, mh), dtype=torch.bfloat16, device=dev)
        self.gz2_pm = torch.empty((e_num, 2, batch, mh), dtype=torch.bfloat16, device=dev)
        self.ga1_pm = torch.empty((e_num, 2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gz1_pm = torch.empty((e_num, 2, batch, 2 * h_dim), dtype=torch.bfloat16, device=dev)
        self.gx_in = torch.empty((e_num, batch, cobs_dim), dtype=torch.float32, device=dev)
        self.v_out = torch.empty((e_num, batch), dtype=torch.float32, device=dev)

        self.xp = torch.empty((e_num, batch, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.xm = torch.empty((e_num, batch, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.gxp = torch.empty((e_num, batch, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.gxm = torch.empty((e_num, batch, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.dw_emb_p = torch.empty((e_num, mh, sym_cobs_basis.d_plus_pad), dtype=torch.bfloat16, device=dev)
        self.dw_emb_m = torch.empty((e_num, mh, sym_cobs_basis.d_minus_pad), dtype=torch.bfloat16, device=dev)
        self.dw_w1_pm = torch.empty((e_num, 2, 2 * h_dim, mh), dtype=torch.bfloat16, device=dev)
        self.dw_w2_pm = torch.empty((e_num, 2, mh, 2 * h_dim), dtype=torch.bfloat16, device=dev)
        self.h_post_p = torch.empty((e_num, batch, mh), dtype=torch.bfloat16, device=dev)
        self.gh_post_p = torch.empty((e_num, batch, mh), dtype=torch.bfloat16, device=dev)
        self.dw_logit_half = torch.empty((e_num, num_bins, mh), dtype=torch.bfloat16, device=dev)


class FastDoubleCritic:
    """Hardware-roofline Sym-Hadamard BF16 Tensor-Core HL-Gauss Double Critic."""

    def __init__(
        self,
        critic: FlashSACDoubleCritic,
        target_critic: FlashSACDoubleCritic,
        *,
        lr_init: float = 3e-4,
        lr_peak: float = 3e-4,
        lr_end: float = 2e-5,
        warmup_steps: int = 0,
        decay_steps: int = 200000,
        max_norm: float = 10.0,
        tau: float = 0.05,
        cobs_dim: int,
        action_dim: int = 0,
        critic_dist: str = "hlg",
        hlg_sigma_ratio: float = 0.75,
        opt_type: str = "normuon",
        muon_lr_mult: float = 1.0,
        muon_steps: int = 3,
        obs_norm: FastRunningNorm | None = None,
        sym_cobs_map: SymMap | None = None,
        use_sym_fast_gemm: bool = True,
    ):
        assert critic.norm_type == "ln" and critic.act == "silu" and critic.emb_norm_type == "rms"
        assert critic_dist == "hlg" and int(action_dim) == 0, (
            f"FastDoubleCritic requires critic_dist='hlg' and action_dim=0, got {critic_dist!r}/{action_dim}"
        )
        assert isinstance(critic.predictor, EnsembleCategoricalValue) and isinstance(
            target_critic.predictor, EnsembleCategoricalValue
        )
        assert sym_cobs_map is not None, "FastDoubleCritic requires sagittal sym_cobs_map"
        del use_sym_fast_gemm

        self.module = critic
        self.target_module = target_critic
        self.device = next(critic.parameters()).device
        maybe_init_rocm_tunableop(self.device.index or 0)
        self.e_num = int(critic.num_qs)
        self.cobs_dim = int(cobs_dim)
        self.a_dim = 0
        self.in_dim = self.cobs_dim
        self.h_dim = int(critic.hidden_dim)
        self.n_blocks = len(critic.encoder)
        self.emb_is_rms = True
        self.critic_dist = "hlg"
        self.is_scalar = False
        self.hlg_sigma_ratio = float(hlg_sigma_ratio)
        self.obs_norm = obs_norm
        self.use_sym_fast_gemm = True
        self._cobs_basis = SymEigenBasis(sym_cobs_map, self.device, pad_align=32)

        self.support = critic.predictor.support.float().contiguous()
        self.num_bins = int(self.support.numel())
        self.v_min = float(critic.predictor.min_v) if hasattr(critic.predictor, "min_v") else float(self.support[0].item())
        self.v_max = float(critic.predictor.max_v) if hasattr(critic.predictor, "max_v") else float(self.support[-1].item())

        params: list[torch.nn.Parameter] = []
        tparams: list[torch.nn.Parameter] = []

        def _reg(ms: torch.nn.Parameter, mt: torch.nn.Parameter) -> int:
            idx = len(params)
            params.append(ms)
            tparams.append(mt)
            return idx

        self._i_emb_ln_w = _reg(critic.embedder.norm.weight, target_critic.embedder.norm.weight)
        self._i_emb_ln_b = -1
        self._i_emb_w = _reg(critic.embedder.w.weight, target_critic.embedder.w.weight)
        self._blk_idx: list[dict[str, int]] = []
        muon_indices: list[int] = []
        for k in range(self.n_blocks):
            b, bt = critic.encoder[k], target_critic.encoder[k]
            i_w1 = _reg(b.w1.weight, bt.w1.weight)
            i_ln1_w = _reg(b.norm1.weight, bt.norm1.weight)
            i_ln1_b = _reg(b.norm1.bias, bt.norm1.bias)
            i_w2 = _reg(b.w2.weight, bt.w2.weight)
            i_ln2_w = _reg(b.norm2.weight, bt.norm2.weight)
            i_ln2_b = _reg(b.norm2.bias, bt.norm2.bias)
            muon_indices.extend([i_w1, i_w2])
            self._blk_idx.append(
                {"w1": i_w1, "ln1_w": i_ln1_w, "ln1_b": i_ln1_b, "w2": i_w2, "ln2_w": i_ln2_w, "ln2_b": i_ln2_b}
            )
        self._i_post_w = _reg(critic.post_norm.weight, target_critic.post_norm.weight)
        self._i_logit_w = _reg(critic.predictor.logit_w.weight, target_critic.predictor.logit_w.weight)
        self._i_logit_b = _reg(critic.predictor.logit_bias, target_critic.predictor.logit_bias)

        self.pack = FlatGSACPack(
            params,
            target_params=tparams,
            renorm_fn=None,
            lr_init=lr_init,
            lr_peak=lr_peak,
            lr_end=lr_end,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            max_norm=max_norm,
            tau=tau,
            opt_type=opt_type,
            muon_indices=muon_indices,
            muon_lr_mult=muon_lr_mult,
            muon_steps=muon_steps,
            muon_sym_block=True,
            sym_proj=None,
        )
        specs = build_critic_sym_specs(
            sym_cobs_map, self.h_dim, self.n_blocks, self.num_bins, emb_is_rms=True, has_action=False
        )
        self.sym_proj = FlatSymProjector(self.pack.total, self.pack.offsets, specs, self.device)
        self.pack.sym_proj = self.sym_proj
        self.sym_proj.project_init(self.pack.w_fp32)
        self.renorm = RowRenormalizer(critic)
        self.pack.renorm_fn = self.renorm
        self.renorm()
        self.pack.tgt_fp32.copy_(self.pack.w_fp32)
        self.pack.sync_bf16_shadows()

        cb = self._cobs_basis
        mh = self.h_dim // 2
        self._emb_wp = torch.zeros((self.e_num, mh, cb.d_plus_pad), dtype=torch.bfloat16, device=self.device)
        self._emb_wm = torch.zeros((self.e_num, mh, cb.d_minus_pad), dtype=torch.bfloat16, device=self.device)
        self._tgt_emb_wp = torch.zeros_like(self._emb_wp)
        self._tgt_emb_wm = torch.zeros_like(self._emb_wm)
        self._tgt_snap_emb_wp = torch.zeros_like(self._emb_wp)
        self._tgt_snap_emb_wm = torch.zeros_like(self._emb_wm)
        self._w1_pm = [torch.empty((self.e_num, 2, 2 * self.h_dim, mh), dtype=torch.bfloat16, device=self.device) for _ in range(self.n_blocks)]
        self._w2_pm = [torch.empty((self.e_num, 2, mh, 2 * self.h_dim), dtype=torch.bfloat16, device=self.device) for _ in range(self.n_blocks)]
        self._tgt_w1_pm = [torch.empty_like(t) for t in self._w1_pm]
        self._tgt_w2_pm = [torch.empty_like(t) for t in self._w2_pm]
        self._tgt_snap_w1_pm = [torch.empty_like(t) for t in self._w1_pm]
        self._tgt_snap_w2_pm = [torch.empty_like(t) for t in self._w2_pm]
        self._logit_w_half = torch.empty((self.e_num, self.num_bins, mh), dtype=torch.bfloat16, device=self.device)
        self._tgt_logit_w_half = torch.empty_like(self._logit_w_half)
        self._tgt_snap_logit_w_half = torch.empty_like(self._logit_w_half)

        self.pack.register_post_sync_fn(self._sync_emb_w_pad)

        self.tgt_snap_fp32 = self.pack.tgt_fp32.clone()
        self.tgt_snap_bf16 = self.pack.tgt_bf16.clone()
        self._tgt_snap_views_fp32 = [self.tgt_snap_fp32[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._tgt_snap_views_bf16 = [self.tgt_snap_bf16[s:e].view(shp) for s, e, shp in self.pack.offsets]
        self._copy_tgt_sym_to_snap()
        self._ws_cache: dict[tuple[int, int], _CriticWorkspace] = {}

    @torch.no_grad()
    def _copy_tgt_sym_to_snap(self) -> None:
        self._tgt_snap_emb_wp.copy_(self._tgt_emb_wp)
        self._tgt_snap_emb_wm.copy_(self._tgt_emb_wm)
        for s, d in zip(self._tgt_w1_pm, self._tgt_snap_w1_pm, strict=True):
            d.copy_(s)
        for s, d in zip(self._tgt_w2_pm, self._tgt_snap_w2_pm, strict=True):
            d.copy_(s)
        self._tgt_snap_logit_w_half.copy_(self._tgt_logit_w_half)

    @torch.no_grad()
    def _sync_emb_w_pad(self) -> None:
        w32, t32 = self.pack.param_views_fp32, self.pack.tgt_views_fp32
        cb = self._cobs_basis
        pack_sym_weight_gen(w32[self._i_emb_w], cb, self._emb_wp, self._emb_wm)
        pack_sym_weight_gen(t32[self._i_emb_w], cb, self._tgt_emb_wp, self._tgt_emb_wm)
        for k, bi in enumerate(self._blk_idx):
            pack_sym_weight_swap(w32[bi["w1"]], self._w1_pm[k])
            pack_sym_weight_swap(w32[bi["w2"]], self._w2_pm[k])
            pack_sym_weight_swap(t32[bi["w1"]], self._tgt_w1_pm[k])
            pack_sym_weight_swap(t32[bi["w2"]], self._tgt_w2_pm[k])
        pack_sym_weight_even_half(w32[self._i_logit_w], self._logit_w_half)
        pack_sym_weight_even_half(t32[self._i_logit_w], self._tgt_logit_w_half)

    def get_workspace(self, batch: int, slot: int = 0) -> _CriticWorkspace:
        key = (int(batch), int(slot))
        ws = self._ws_cache.get(key)
        if ws is None:
            ws = _CriticWorkspace(
                self.e_num, int(batch), self.cobs_dim, self.h_dim, self.num_bins, self.n_blocks,
                self.device, sym_cobs_basis=self._cobs_basis,
            )
            self._ws_cache[key] = ws
        return ws

    @torch.no_grad()
    def snapshot_target_for_sobolev(self) -> None:
        self.tgt_snap_fp32.copy_(self.pack.tgt_fp32)
        self.tgt_snap_bf16.copy_(self.pack.tgt_bf16)
        self._copy_tgt_sym_to_snap()

    def _views(self, use_target: bool, use_snapshot: bool) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if use_target and use_snapshot:
            return self._tgt_snap_views_fp32, self._tgt_snap_views_bf16
        if use_target:
            return self.pack.tgt_views_fp32, self.pack.tgt_views_bf16
        return self.pack.param_views_fp32, self.pack.param_views_bf16

    def _sym_weights(
        self, use_target: bool, use_snapshot: bool
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        if use_target and use_snapshot:
            return self._tgt_snap_emb_wp, self._tgt_snap_emb_wm, self._tgt_snap_w1_pm, self._tgt_snap_w2_pm
        if use_target:
            return self._tgt_emb_wp, self._tgt_emb_wm, self._tgt_w1_pm, self._tgt_w2_pm
        return self._emb_wp, self._emb_wm, self._w1_pm, self._w2_pm

    def _sym_logit_w_half(self, use_target: bool, use_snapshot: bool) -> torch.Tensor:
        if use_target and use_snapshot:
            return self._tgt_snap_logit_w_half
        if use_target:
            return self._tgt_logit_w_half
        return self._logit_w_half

    @torch.no_grad()
    def _forward_trunk_sym(
        self,
        cobs: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        save_for_bwd: bool = True,
    ) -> list[torch.Tensor]:
        """Exact Sym-Eigenspace Critic SimBa forward (2.00x fewer GEMM FLOPs)."""
        w32, _ = self._views(use_target, use_snapshot)
        emb_wp, emb_wm, w1_pm, w2_pm = self._sym_weights(use_target, use_snapshot)

        fused_obs_norm_ens_rms_sym_fwd(
            cobs,
            self.obs_norm,
            w32[self._i_emb_ln_w],
            self._cobs_basis,
            ws.xp,
            ws.xm,
            cobs_norm_out=(ws.cobs_norm if save_for_bwd else None),
            rstd_out=(ws.emb_r if save_for_bwd else None),
            eps=1e-6,
        )
        if _rocm_gemm_opt_enabled():
            torch.bmm(ws.xp, emb_wp.transpose(1, 2), out=ws.h_in_pm[0][:, 0])
            torch.bmm(ws.xm, emb_wm.transpose(1, 2), out=ws.h_in_pm[0][:, 1])
        else:
            for e in range(self.e_num):
                torch.mm(ws.xp[e], emb_wp[e].t(), out=ws.h_in_pm[0][e, 0])
                torch.mm(ws.xm[e], emb_wm[e].t(), out=ws.h_in_pm[0][e, 1])

        b = ws.batch
        e2 = 2 * self.e_num
        mh = self.h_dim // 2
        m4h = 2 * self.h_dim
        if _rocm_gemm_opt_enabled():
            use_4bmm_w1 = (b > 2048) or _rocm_tunable_enabled()
            use_4bmm_w2 = True
        else:
            use_4bmm_w1 = b <= 2048
            use_4bmm_w2 = b <= 4096
        for k in range(self.n_blocks):
            bi = self._blk_idx[k]
            if use_4bmm_w1:
                torch.bmm(
                    ws.h_in_pm[k].view(e2, b, mh),
                    w1_pm[k].view(e2, m4h, mh).transpose(1, 2),
                    out=ws.z1_pm[k].view(e2, b, m4h),
                )
            else:
                for e in range(self.e_num):
                    torch.mm(ws.h_in_pm[k][e, 0], w1_pm[k][e, 0].t(), out=ws.z1_pm[k][e, 0])
                    torch.mm(ws.h_in_pm[k][e, 1], w1_pm[k][e, 1].t(), out=ws.z1_pm[k][e, 1])
            unit_ln_fwd_sym(
                ws.z1_pm[k],
                w32[bi["ln1_w"]],
                w32[bi["ln1_b"]],
                ws.a1_pm[k],
                ws.m1[k] if save_for_bwd else None,
                ws.r1[k] if save_for_bwd else None,
                act_silu=True,
            )
            if use_4bmm_w2:
                torch.bmm(
                    ws.a1_pm[k].view(e2, b, m4h),
                    w2_pm[k].view(e2, mh, m4h).transpose(1, 2),
                    out=ws.z2_pm[k].view(e2, b, mh),
                )
            else:
                for e in range(self.e_num):
                    torch.mm(ws.a1_pm[k][e, 0], w2_pm[k][e, 0].t(), out=ws.z2_pm[k][e, 0])
                    torch.mm(ws.a1_pm[k][e, 1], w2_pm[k][e, 1].t(), out=ws.z2_pm[k][e, 1])
            unit_ln_fwd_sym(
                ws.z2_pm[k],
                w32[bi["ln2_w"]],
                w32[bi["ln2_b"]],
                ws.h_in_pm[k + 1],
                ws.m2[k] if save_for_bwd else None,
                ws.r2[k] if save_for_bwd else None,
                act_silu=True,
                res_pm=ws.h_in_pm[k],
            )
        return w32

    @torch.no_grad()
    def _backward_from_gh_sym(
        self,
        ws: _CriticWorkspace,
        w32: list[torch.Tensor],
        g32: list[torch.Tensor] | None,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        do_dw: bool = True,
        do_dx: bool = False,
    ) -> None:
        """Exact Sym-Eigenspace Critic SimBa backward starting from ws.gh_tmp_pm."""
        emb_wp, emb_wm, w1_pm, w2_pm = self._sym_weights(use_target, use_snapshot)
        cb = self._cobs_basis
        b = ws.batch
        e2 = 2 * self.e_num
        mh = self.h_dim // 2
        m4h = 2 * self.h_dim
        use_4bmm = b <= 4096

        gh_cur, gh_other = ws.gh_tmp_pm, ws.gh_pm
        for k in range(self.n_blocks - 1, -1, -1):
            bi = self._blk_idx[k]
            unit_ln_bwd_sym(
                gh_cur, ws.z2_pm[k], w32[bi["ln2_w"]], w32[bi["ln2_b"]], ws.m2[k], ws.r2[k], ws.gz2_pm,
                g32[bi["ln2_w"]] if g32 is not None else None,
                g32[bi["ln2_b"]] if g32 is not None else None,
                act_silu=True,
            )
            if _rocm_gemm_opt_enabled():
                torch.bmm(
                    ws.gz2_pm.view(e2, b, mh),
                    w2_pm[k].view(e2, mh, m4h),
                    out=ws.ga1_pm.view(e2, b, m4h),
                )
            else:
                for e in range(self.e_num):
                    torch.mm(ws.gz2_pm[e, 0], w2_pm[k][e, 0], out=ws.ga1_pm[e, 0])
                    torch.mm(ws.gz2_pm[e, 1], w2_pm[k][e, 1], out=ws.ga1_pm[e, 1])
            if do_dw:
                assert g32 is not None
                if _rocm_gemm_opt_enabled():
                    torch.bmm(
                        ws.gz2_pm.view(e2, b, mh).transpose(1, 2),
                        ws.a1_pm[k].view(e2, b, m4h),
                        out=ws.dw_w2_pm.view(e2, mh, m4h),
                    )
                else:
                    for e in range(self.e_num):
                        torch.mm(ws.gz2_pm[e, 0].t(), ws.a1_pm[k][e, 0], out=ws.dw_w2_pm[e, 0])
                        torch.mm(ws.gz2_pm[e, 1].t(), ws.a1_pm[k][e, 1], out=ws.dw_w2_pm[e, 1])
                add_sym_dw_swap(ws.dw_w2_pm, g32[bi["w2"]])

            unit_ln_bwd_sym(
                ws.ga1_pm, ws.z1_pm[k], w32[bi["ln1_w"]], w32[bi["ln1_b"]], ws.m1[k], ws.r1[k], ws.gz1_pm,
                g32[bi["ln1_w"]] if g32 is not None else None,
                g32[bi["ln1_b"]] if g32 is not None else None,
                act_silu=True,
            )
            if use_4bmm:
                torch.baddbmm(
                    gh_cur.view(e2, b, mh),
                    ws.gz1_pm.view(e2, b, m4h),
                    w1_pm[k].view(e2, m4h, mh),
                    out=gh_other.view(e2, b, mh),
                )
            else:
                for e in range(self.e_num):
                    torch.addmm(gh_cur[e, 0], ws.gz1_pm[e, 0], w1_pm[k][e, 0], out=gh_other[e, 0])
                    torch.addmm(gh_cur[e, 1], ws.gz1_pm[e, 1], w1_pm[k][e, 1], out=gh_other[e, 1])
            if do_dw:
                assert g32 is not None
                if _rocm_gemm_opt_enabled():
                    torch.bmm(
                        ws.gz1_pm.view(e2, b, m4h).transpose(1, 2),
                        ws.h_in_pm[k].view(e2, b, mh),
                        out=ws.dw_w1_pm.view(e2, m4h, mh),
                    )
                else:
                    for e in range(self.e_num):
                        torch.mm(ws.gz1_pm[e, 0].t(), ws.h_in_pm[k][e, 0], out=ws.dw_w1_pm[e, 0])
                        torch.mm(ws.gz1_pm[e, 1].t(), ws.h_in_pm[k][e, 1], out=ws.dw_w1_pm[e, 1])
                add_sym_dw_swap(ws.dw_w1_pm, g32[bi["w1"]])
            gh_cur, gh_other = gh_other, gh_cur

        if do_dw:
            assert g32 is not None
            if _rocm_gemm_opt_enabled():
                torch.bmm(gh_cur[:, 0].transpose(1, 2), ws.xp, out=ws.dw_emb_p)
                torch.bmm(gh_cur[:, 1].transpose(1, 2), ws.xm, out=ws.dw_emb_m)
            else:
                for e in range(self.e_num):
                    torch.mm(gh_cur[e, 0].t(), ws.xp[e], out=ws.dw_emb_p[e])
                    torch.mm(gh_cur[e, 1].t(), ws.xm[e], out=ws.dw_emb_m[e])
            add_sym_dw_gen(ws.dw_emb_p, ws.dw_emb_m, cb, g32[self._i_emb_w])
        if do_dw or do_dx:
            if _rocm_gemm_opt_enabled():
                torch.bmm(gh_cur[:, 0], emb_wp, out=ws.gxp)
                torch.bmm(gh_cur[:, 1], emb_wm, out=ws.gxm)
            else:
                for e in range(self.e_num):
                    torch.mm(gh_cur[e, 0], emb_wp[e], out=ws.gxp[e])
                    torch.mm(gh_cur[e, 1], emb_wm[e], out=ws.gxm[e])
            unit_rms_bwd_sym_gen(
                ws.gxp,
                ws.gxm,
                ws.cobs_norm,
                w32[self._i_emb_ln_w],
                ws.emb_r,
                cb,
                ws.gx_in if do_dx else None,
                g32[self._i_emb_ln_w] if g32 is not None else None,
                obs_norm=(self.obs_norm if do_dx else None),
                shared_x=True,
            )

    @torch.no_grad()
    def forward_logits(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        del act
        w32 = self._forward_trunk_sym(cobs, ws, use_target=use_target, use_snapshot=use_snapshot, save_for_bwd=True)
        _, w16 = self._views(use_target, use_snapshot)
        fused_post_rms_sym_even_fwd(ws.h_in_pm[self.n_blocks], w32[self._i_post_w], ws.h_post_p, rrms_out=ws.post_r, eps=1e-6)
        wh = self._sym_logit_w_half(use_target, use_snapshot)
        torch.bmm(ws.h_post_p, wh.transpose(1, 2), out=ws.logits)
        ws.logits.add_(w16[self._i_logit_b].unsqueeze(1))
        return ws.logits

    @torch.no_grad()
    def _backward_from_dlogits(
        self,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        do_dw: bool = True,
        do_dx: bool = False,
    ) -> None:
        w32, _ = self._views(use_target, use_snapshot)
        g32 = self.pack.grad_views_fp32 if do_dw else None
        wh = self._sym_logit_w_half(use_target, use_snapshot)
        torch.bmm(ws.dlogits, wh, out=ws.gh_post_p)
        if do_dw:
            assert g32 is not None
            torch.bmm(ws.dlogits.transpose(1, 2), ws.h_post_p, out=ws.dw_logit_half)
            add_sym_dw_even_half(ws.dw_logit_half, g32[self._i_logit_w])
            g32[self._i_logit_b].add_(ws.dlogits.float().sum(dim=1))
        fused_post_rms_sym_even_bwd(
            ws.gh_post_p, ws.h_in_pm[self.n_blocks], w32[self._i_post_w], ws.post_r, ws.gh_tmp_pm,
            g32[self._i_post_w] if g32 is not None else None,
        )
        self._backward_from_gh_sym(
            ws, w32, g32, use_target=use_target, use_snapshot=use_snapshot, do_dw=do_dw, do_dx=do_dx
        )

    @torch.no_grad()
    def forward_values(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = True,
        use_snapshot: bool = False,
    ) -> torch.Tensor:
        """Fast expected value E[V(cobs)] -> [E, B] FP32 without backward pass."""
        del act
        w32 = self._forward_trunk_sym(cobs, ws, use_target=use_target, use_snapshot=use_snapshot, save_for_bwd=False)
        fused_post_rms_sym_even_fwd(ws.h_in_pm[self.n_blocks], w32[self._i_post_w], ws.h_post_p, rrms_out=None, eps=1e-6)
        wh = self._sym_logit_w_half(use_target, use_snapshot)
        torch.bmm(ws.h_post_p, wh.transpose(1, 2), out=ws.logits)
        fused_logits_bias_to_val(ws.logits, w32[self._i_logit_b], self.support, ws.v_out)
        return ws.v_out

    @torch.no_grad()
    def target_val_fwd_bwd(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        target_vals: torch.Tensor,
        loss_out: torch.Tensor,
        qmean_out: torch.Tensor,
        ws: _CriticWorkspace,
        *,
        loss_weight: float = 1.0,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Direct multi-step scalar Soft-TD(lambda) target fwd+bwd accumulating into pack.g_fp32."""
        self.forward_logits(cobs, act, ws, use_target=False)
        hlg_target_val_loss_and_dlogits(
            ws.logits,
            target_vals,
            self.support,
            ws.dlogits,
            loss_out,
            qmean_out,
            v_min=self.v_min,
            v_max=self.v_max,
            sigma_ratio=self.hlg_sigma_ratio,
            loss_weight=loss_weight,
            valid_mask=valid_mask,
        )
        self._backward_from_dlogits(ws, use_target=False, do_dw=True, do_dx=False)

    @torch.no_grad()
    def value_and_grad_input(
        self,
        cobs: torch.Tensor,
        act: torch.Tensor | None,
        ws: _CriticWorkspace,
        *,
        use_target: bool = False,
        use_snapshot: bool = False,
        scale: torch.Tensor | None = None,
        const_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (v_out [E, B], d_cobs [E, B, C], empty [E, B, 0]) without touching dW."""
        self.forward_logits(cobs, act, ws, use_target=use_target, use_snapshot=use_snapshot)
        c51_val_and_dlogits(
            ws.logits, self.support, ws.v_out, ws.dlogits, scale=scale, const_scale=const_scale
        )
        self._backward_from_dlogits(
            ws, use_target=use_target, use_snapshot=use_snapshot, do_dw=False, do_dx=True
        )
        return ws.v_out, ws.gx_in, ws.gx_in[:, :, self.cobs_dim :]
