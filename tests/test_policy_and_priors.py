"""Unit tests for MimicDuo policy architecture, direct target skip, whitened NorMuon, HL-Gauss, EMA/LR schedules & offline priors."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mimicduo.curriculum.exam import _ExamSymFastActor
from mimicduo.curriculum.failure_curriculum import BonesFailureCurriculum
from mimicduo.engine.task_ops import G1TaskEngine
from mimicduo.nn.fast_kernels import (
    FastRunningNorm,
    FlatGSACPack,
    _polar_ns_batched,
    _polar_ns_sym,
    compute_lr_gscale,
    eval_ema_tau_scalar,
    eval_lr_schedule_scalar,
)
from mimicduo.nn.fast_nets import FastActor, FastDoubleCritic
from mimicduo.nn.networks import FlashSACActor, FlashSACDoubleCritic
from mimicduo.nn.pi_body import G1LocalPiBodyTorch, PI_BODY_DIM, launch_pi_body_bwd, launch_pi_body_fwd
from mimicduo.nn.sym import G1_JOINT_PERM, G1_JOINT_SIGN, PI_BODY_MAP, PROPRIO_MAP, apply_sym_map, build_aobs_map, build_cobs_map
from mimicduo.train.config import apply_bare_sim_overrides, build_argparser
from mimicduo.train.runner import MimicDuoTrainer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def _restore_tf32_flags():
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _ordered_actor_params(actor: FlashSACActor) -> list[torch.nn.Parameter]:
    ps: list[torch.nn.Parameter] = []
    if actor.goal_enc is not None:
        ge = actor.goal_enc
        ps.append(ge.in_norm.weight)
        if getattr(ge.in_norm, "bias", None) is not None:
            ps.append(ge.in_norm.bias)
        for lin, nrm in zip(ge.layers, ge.norms, strict=True):
            ps.extend([lin.w.weight, nrm.weight, nrm.bias])
        ps.extend([ge.out_w.w.weight, ge.out_bias])
    ps.append(actor.embedder.norm.weight)
    if getattr(actor.embedder.norm, "bias", None) is not None:
        ps.append(actor.embedder.norm.bias)
    ps.append(actor.embedder.w.w.weight)
    if actor.is_pyramid:
        ps.extend([actor.emb_act_norm.weight, actor.emb_act_norm.bias])
        for pl in actor.pyramid:
            ps.extend([pl.w.w.weight, pl.norm.weight, pl.norm.bias])
    else:
        for b in actor.encoder:
            ps.extend([b.w1.w.weight, b.norm1.weight, b.norm1.bias, b.w2.w.weight, b.norm2.weight, b.norm2.bias])
    ps.extend([
        actor.post_norm.weight,
        actor.predictor.mean_w.w.weight, actor.predictor.mean_bias,
        actor.predictor.std_w.w.weight, actor.predictor.std_bias,
    ])
    return ps


def test_pi_body_cuda_parity_symmetry_and_vjp() -> None:
    dev = torch.device("cuda:0")
    W = 64
    sim = G1TaskEngine(W, max_horizon=0, substeps=4, dt=0.005, max_iterations=12, device=dev)
    sim.warmup()
    pb_pt = G1LocalPiBodyTorch(device=dev)

    torch.manual_seed(42)
    F_tot = 128
    bones_ref_f32 = torch.zeros((F_tot, 71), dtype=torch.float32, device=dev)
    bones_ref_f32[:, 2] = 0.78
    q_r = torch.randn((F_tot, 4), device=dev)
    q_r = q_r / q_r.norm(dim=-1, keepdim=True)
    bones_ref_f32[:, 3:7] = q_r
    bones_ref_f32[:, 7:36] = 0.3 * torch.randn((F_tot, 29), device=dev)
    bones_ref_f32[:, 39:42] = 0.5 * torch.randn((F_tot, 3), device=dev)
    bones_ref_f32[:, 42:71] = 0.8 * torch.randn((F_tot, 29), device=dev)
    ref_last = torch.full((F_tot,), F_tot - 1, dtype=torch.int32, device=dev)
    frames = torch.randint(0, F_tot - 2, (W,), dtype=torch.int32, device=dev)

    prop_off = 9 * 93
    pi_off = 10 * 93 + 6
    aobs_dim = pi_off + PI_BODY_DIM + 8 * 68
    aobs = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    prop = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    prop[:, 0:29] = 0.25 * torch.randn((W, 29), device=dev)
    prop[:, 29:58] = 0.3 * torch.randn((W, 29), device=dev)
    prop[:, 58:61] = 0.4 * torch.randn((W, 3), device=dev)
    grav = torch.randn((W, 3), device=dev)
    grav[:, 2] -= 2.0
    grav = grav / grav.norm(dim=-1, keepdim=True)
    prop[:, 61:64] = grav
    aobs[:, prop_off : prop_off + 93] = prop

    # 1a. Forward CUDA vs PyTorch parity
    launch_pi_body_fwd(
        sim, aobs, frames, ref_last, prop_off=prop_off, pi_off=pi_off,
        bones_ref=bones_ref_f32, bones_is_fp16=False,
    )
    out_cu = aobs[:, pi_off : pi_off + PI_BODY_DIM].clone()

    q0 = sim.q0.to(dev).float()
    q_rob = prop[:, 0:29] + q0
    qd_rob = prop[:, 29:58] * 5.0
    w_rob = prop[:, 58:61] * 2.0
    up_rob = -prop[:, 61:64]

    f1 = torch.minimum(frames + 1, ref_last[frames.long()]).long()
    row = bones_ref_f32[f1]
    qw, qx, qy, qz = row[:, 3], row[:, 4], row[:, 5], row[:, 6]
    qc = torch.stack((-qx, -qy, -qz), dim=-1)
    ww = row[:, 39:42]
    t = 2.0 * torch.cross(qc, ww, dim=-1)
    w_ref = ww + qw.unsqueeze(-1) * t + torch.cross(qc, t, dim=-1)
    up_ref = torch.stack((2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)), dim=-1)
    out_pt = pb_pt.compute(q_rob, qd_rob, w_rob, up_rob, row[:, 7:36], row[:, 42:71], w_ref, up_ref)
    assert float((out_cu - out_pt).abs().max().item()) < 1e-4

    # 1b. Exact Z_2 sagittal equivariance
    prop_m = apply_sym_map(prop, PROPRIO_MAP)
    ref_p_dummy = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    ref_p_dummy[:, 0:29] = row[:, 7:36] - q0
    ref_p_dummy[:, 29:58] = row[:, 42:71] * 0.2
    ref_p_dummy[:, 58:61] = w_ref * 0.5
    ref_p_dummy[:, 61:64] = -up_ref
    ref_p_m = apply_sym_map(ref_p_dummy, PROPRIO_MAP)
    out_m = pb_pt.compute(
        prop_m[:, 0:29] + q0, prop_m[:, 29:58] * 5.0, prop_m[:, 58:61] * 2.0, -prop_m[:, 61:64],
        ref_p_m[:, 0:29] + q0, ref_p_m[:, 29:58] * 5.0, ref_p_m[:, 58:61] * 2.0, -ref_p_m[:, 61:64],
    )
    out_pt_mirrored = apply_sym_map(out_pt, PI_BODY_MAP)
    assert float((out_m - out_pt_mirrored).abs().max().item()) < 5e-4

    # 1c. Exact analytical VJP backward vs PyTorch autograd (with gamma & done_prev masking!)
    d_aobs = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    d_pi = torch.randn((W, PI_BODY_DIM), dtype=torch.float32, device=dev)
    d_aobs[:, pi_off : pi_off + PI_BODY_DIM] = d_pi
    done_prev = (torch.arange(W, device=dev) % 7 == 0).to(torch.uint8)
    gam = 0.98

    g_prop_cu = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    launch_pi_body_bwd(
        sim, aobs, d_aobs, g_prop_cu,
        prop_off=prop_off, pi_off=pi_off, gamma=gam, done_prev_u8=done_prev,
    )

    prop_req = prop.clone().detach().requires_grad_(True)
    out_ag = pb_pt.compute(
        prop_req[:, 0:29] + q0, prop_req[:, 29:58] * 5.0, prop_req[:, 58:61] * 2.0, -prop_req[:, 61:64],
        row[:, 7:36], row[:, 42:71], w_ref, up_ref,
    )
    (out_ag * d_pi).sum().backward()
    assert prop_req.grad is not None
    g_prop_ag = prop_req.grad * gam * (1.0 - done_prev.float()).unsqueeze(-1)

    max_bwd_err = float((g_prop_cu - g_prop_ag).abs().max().item())
    rel_bwd_err = max_bwd_err / max(float(g_prop_ag.abs().max().item()), 1e-6)
    assert rel_bwd_err < 1e-4
    assert float(g_prop_cu[done_prev != 0].abs().max().item()) == 0.0
    sim.close()


def test_split_whitened_normuon_symmetry() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    aobs_sym = build_aobs_map("deployable", 10, 8, use_pi_body=True)
    in_dim = len(aobs_sym[0])
    actor_mod = FlashSACActor(
        num_blocks=2, input_dim=in_dim, hidden_dim=512, action_dim=29,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=8 * 68, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        hidden_dims=(512, 256), action_head_beta=1.0, device=dev,
    ).to(dev)
    fa = FastActor(
        actor_mod, lr_init=5e-4, lr_peak=5e-4, lr_end=3e-5, warmup_steps=0, decay_steps=1000,
        opt_type="normuon", muon_steps=3, sym_in_map=aobs_sym,
        use_sym_fast_gemm=True, hoist_goal_bwd=True,
        pi_muon_in=True, pi_white=0.2, pi_white_every=1, actor_wd=0.01,
    )
    B, H = 64, 4
    ws_list = fa.get_deferred_workspaces(B, H)
    ACTION_MAP = (np.asarray(G1_JOINT_PERM, dtype=np.int64), np.asarray(G1_JOINT_SIGN, dtype=np.float32))

    for it in range(1, 4):
        fa.pack.zero_grad()
        obs_all = torch.randn((H, B, in_dim), dtype=torch.bfloat16, device=dev)
        eps_all = torch.randn((H, B, 29), dtype=torch.float32, device=dev)
        for k in range(H):
            fa.sample_fwd(obs_all[k], eps_all[k], ws_list[k], deterministic=False)
        for k in range(H - 1, -1, -1):
            ga = torch.randn((B, 29), dtype=torch.float32, device=dev)
            dlp = torch.zeros((B,), dtype=torch.float32, device=dev)
            fa.sample_bwd(
                ga, dlp, eps_all[k], ws_list[k],
                deterministic=False, do_dw=True, defer_dw=True, step_idx=k,
                dw_weight=0.98 ** k, is_first_deferred=(k == H - 1),
            )
        fa.finalize_batched_dw(horizon=H, deterministic=False)
        fa.pack.step(do_renorm=True, do_polyak=False)
        if hasattr(fa, "sync_sym_weights"):
            fa.sync_sym_weights()
        fa.refresh_whitening(it, horizon=H, stride=1)

    assert len(fa.pack._white_C) > 0
    for idx, C in fa.pack._white_C.items():
        assert torch.isfinite(C).all()
        assert float((C - torch.eye(C.shape[0], device=dev)).abs().max().item()) > 1e-3

    x = torch.randn((32, in_dim), dtype=torch.bfloat16, device=dev)
    xm = apply_sym_map(x.float(), aobs_sym).to(torch.bfloat16)
    a1 = torch.empty((32, 29), dtype=torch.float32, device=dev)
    a2 = torch.empty((32, 29), dtype=torch.float32, device=dev)
    fa.eval_det_in_place(x, a1, use_ema=False)
    fa.eval_det_in_place(xm, a2, use_ema=False)
    a1_m = apply_sym_map(a1, ACTION_MAP)
    assert float((a2 - a1_m).abs().max().item()) < 5e-3


def test_bare_sim_reset_push_override() -> None:
    args_s2r = build_argparser().parse_args(["--out", "/tmp/t_s2r", "--reset-push", "0.25", "--reset-push-size", "1.6"])
    apply_bare_sim_overrides(args_s2r)
    assert args_s2r.reset_push == 0.25
    args_bare = build_argparser().parse_args(["--out", "/tmp/t_bare", "--bare-sim", "--reset-push", "0.25"])
    apply_bare_sim_overrides(args_bare)
    assert args_bare.reset_push == 0.0


def test_fast_running_norm_freeze_slice() -> None:
    dev = torch.device("cuda:0")
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    dim = len(aobs_map[0])
    lo, hi = 936, 936 + 224

    rn = FastRunningNorm(dim, device=dev, eps=1e-2, sym_map=aobs_map, freeze_slice=(lo, hi))
    torch.manual_seed(0)
    for _ in range(5):
        rn.update(torch.randn((256, dim), device=dev) * 5.0 + 3.0)

    assert torch.allclose(rn.mean[lo:hi], torch.zeros(hi - lo, device=dev), atol=0.0)
    assert torch.allclose(rn.var[lo:hi], torch.ones(hi - lo, device=dev), atol=0.0)
    assert torch.allclose(rn.inv_std[lo:hi], torch.ones(hi - lo, device=dev), atol=0.0)
    assert rn.mean[:lo].abs().mean().item() > 1.0
    assert rn.mean[hi:].abs().mean().item() > 1.0

    x_test = torch.randn((32, dim), device=dev) * 2.0
    y = rn.apply_fwd_copy(x_test)
    assert (y[:, lo:hi] - x_test[:, lo:hi]).abs().max().item() < 1e-6

    rn_eval = FastRunningNorm(dim, device=dev, eps=1e-2)
    rn_eval.load_state_dict(rn.state_dict())
    assert (rn_eval.apply_fwd_copy(x_test) - y).abs().max().item() < 1e-6


def test_fused_normuon_sym_wd_and_head_exempt() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_dim = 8 * 68

    def _make(wd_head: bool, white_in_only: bool):
        torch.manual_seed(42)
        mod = FlashSACActor(
            num_blocks=0, input_dim=in_dim, hidden_dim=512, action_dim=29,
            norm_type="ln", emb_norm_type="rms", act="silu",
            goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
            hidden_dims=(2048, 1024, 512, 256), action_head_beta=1.0, device=dev,
        )
        fa = FastActor(
            mod, lr_init=5e-4, lr_peak=5e-4, lr_end=5e-4, opt_type="normuon",
            pi_muon_in=True, pi_white=(0.2 if white_in_only else 0.0),
            pi_white_in_only=white_in_only, actor_wd=0.01, actor_wd_head=wd_head,
            sym_in_map=aobs_map, use_sym_fast_gemm=True, hoist_goal_bwd=True,
        )
        return mod, fa

    _, fa_nohd = _make(wd_head=False, white_in_only=False)
    _, fa_whin = _make(wd_head=False, white_in_only=True)

    assert set(fa_whin.pack._white_C.keys()) == {fa_whin._i_emb_w, fa_whin._ge_idx[0]["w"]}
    assert fa_nohd._i_mean_w not in fa_nohd.pack._adam_wd_indices
    assert fa_nohd._i_std_w not in fa_nohd.pack._adam_wd_indices

    w_pyr0_before = fa_nohd.pack.param_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()
    g_raw = torch.randn_like(w_pyr0_before)
    fa_nohd.pack.g_fp32.zero_()
    fa_nohd.pack.grad_views_fp32[fa_nohd._pyr_idx[0]["w"]].copy_(g_raw)
    fa_nohd.sym_proj.project_grad(fa_nohd.pack.g_fp32)
    g_sym = fa_nohd.pack.grad_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()

    fa_nohd.pack.step(do_renorm=False, do_polyak=False)
    w_pyr0_after = fa_nohd.pack.param_views_fp32[fa_nohd._pyr_idx[0]["w"]].clone()

    mom = fa_nohd.pack.muon_momentum
    m_new = (1.0 - mom) * g_sym
    nest = g_sym + mom * (m_new - g_sym)
    upd = _polar_ns_sym(nest.unsqueeze(0), steps=3)[0]
    rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
    rms_all = torch.sqrt(upd.square().mean() + 1e-12)
    upd = upd * (rms_all / rms_row)
    ratio = 0.2 * (max(w_pyr0_before.shape) ** 0.5)
    lr = 5e-4
    w_ref = w_pyr0_before * (1.0 - lr * 0.01) - (lr * ratio) * upd
    assert (w_pyr0_after - w_ref).abs().max().item() < 2e-4
    assert hasattr(fa_nohd.pack, "_muon_sym_cache") and len(fa_nohd.pack._muon_sym_cache) > 0


def test_pi_skip_parity_symmetry_and_exam() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(7)
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_dim = 8 * 68
    goal_skip_dim = 3 * 68

    mod = FlashSACActor(
        num_blocks=0, input_dim=in_dim, hidden_dim=512, action_dim=29,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        goal_skip_dim=goal_skip_dim, hidden_dims=(1024, 512, 256),
        action_head_beta=1.0, device=dev,
    )
    rn = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_map, freeze_slice=(936, 936 + 224))
    rn.update(torch.randn((128, in_dim), device=dev))
    fa = FastActor(
        mod, opt_type="normuon", obs_norm=rn, sym_in_map=aobs_map,
        use_sym_fast_gemm=True, hoist_goal_bwd=True,
    )

    sd = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    mod_rt = FlashSACActor.from_checkpoint(sd, cfg=mod.arch_config(), device=dev)
    assert mod_rt.goal_skip_dim == goal_skip_dim
    assert mod_rt.direct_dim == mod.prop_dim + goal_skip_dim

    B = 64
    obs = torch.randn((B, in_dim), device=dev)
    obs_normed = rn.apply_fwd_copy(obs)
    ref_mean, _ = mod_rt.get_mean_and_std(obs_normed, training=False)

    fast_out = torch.empty((B, 29), device=dev)
    fa.eval_det_in_place(obs, fast_out, use_ema=False)
    assert (fast_out - ref_mean).abs().max().item() < 2e-2

    ex_fa = _ExamSymFastActor(fa, W=B, device=dev)
    ex_fa.sync_weights(fa)
    ex_raw = ex_fa.forward_raw_mean(obs).float()
    ex_mean = ex_raw * mod_rt.predictor.mean_scale + mod_rt.predictor.mean_bias
    assert (ex_mean - ref_mean).abs().max().item() < 2e-2

    perm_in = torch.as_tensor(aobs_map[0], dtype=torch.long, device=dev)
    sign_in = torch.as_tensor(aobs_map[1], dtype=torch.float32, device=dev)
    perm_a = torch.as_tensor(G1_JOINT_PERM, dtype=torch.long, device=dev)
    sign_a = torch.as_tensor(G1_JOINT_SIGN, dtype=torch.float32, device=dev)

    obs_m = obs.index_select(1, perm_in) * sign_in
    out_orig = mod_rt.get_mean_and_std(rn.apply_fwd_copy(obs), training=False)[0]
    out_mirr = mod_rt.get_mean_and_std(rn.apply_fwd_copy(obs_m), training=False)[0]
    assert (out_mirr - out_orig.index_select(1, perm_a) * sign_a).abs().max().item() < 1e-5

    mod_ref = copy.deepcopy(mod_rt).to(dev)
    obs_req = obs.clone().detach().requires_grad_(True)
    x_n = torch.clamp((obs_req - rn.mean) * rn.inv_std, -rn.clip, rn.clip)
    eps_t = torch.randn((B, 29), device=dev)
    mean_r, std_r = mod_ref.get_mean_and_std(x_n, training=True)
    act_r = mean_r + std_r * eps_t
    d_act = torch.randn_like(act_r)
    (act_r * d_act).sum().backward()

    ws_list = fa.get_deferred_workspaces(B, horizon=2, slot_base=60)
    fa.pack.zero_grad()
    fa.sample_fwd(obs, eps_t, ws_list[0], deterministic=False, use_snapshot=False)
    d_obs_f = torch.zeros_like(obs)
    fa.sample_bwd(
        d_act, None, eps_t, ws_list[0],
        d_obs_out=d_obs_f, deterministic=False,
        defer_dw=True, step_idx=0, is_first_deferred=True,
    )
    fa.finalize_batched_dw(horizon=1, deterministic=False)

    prop_dim = mod.prop_dim
    assert torch.nn.functional.cosine_similarity(
        d_obs_f[:, :prop_dim].flatten(), obs_req.grad[:, :prop_dim].flatten(), dim=0
    ).item() > 0.999

    ref_flat_g = torch.zeros_like(fa.pack.g_fp32)
    for (s, e, _), p_ref in zip(fa.pack.offsets, _ordered_actor_params(mod_ref), strict=True):
        if p_ref.grad is not None:
            ref_flat_g[s:e].copy_(p_ref.grad.flatten())
    fa.sym_proj.project_grad(ref_flat_g)
    ref_g_views = [ref_flat_g[s:e].view(shp) for s, e, shp in fa.pack.offsets]
    fa.sym_proj.project_grad(fa.pack.g_fp32)

    assert torch.nn.functional.cosine_similarity(
        fa.pack.grad_views_fp32[fa._i_ge_out_w].flatten(),
        ref_g_views[fa._i_ge_out_w].flatten(),
        dim=0,
    ).item() > 0.999
    assert torch.nn.functional.cosine_similarity(
        fa.pack.grad_views_fp32[fa._i_emb_w].flatten(),
        ref_g_views[fa._i_emb_w].flatten(),
        dim=0,
    ).item() > 0.999


def test_pi_body_torch_compiled_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    B = 512
    q_r = torch.randn((B, 29), device=dev) * 0.3
    qd_r = torch.randn((B, 29), device=dev) * 1.0
    w_r = torch.randn((B, 3), device=dev) * 0.5
    up_r = torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(B, 3).contiguous()
    q_f = torch.randn((B, 29), device=dev) * 0.3
    qd_f = torch.randn((B, 29), device=dev) * 1.0
    w_f = torch.randn((B, 3), device=dev) * 0.5
    up_f = up_r.clone()

    pb_eager = G1LocalPiBodyTorch(device=dev, compile_inference=False)
    pb_comp = G1LocalPiBodyTorch(device=dev, compile_inference=True)
    with torch.inference_mode():
        y0 = pb_eager.compute(q_r, qd_r, w_r, up_r, q_f, qd_f, w_f, up_f)
        y1 = pb_comp.compute(q_r, qd_r, w_r, up_r, q_f, qd_f, w_f, up_f)
    assert (y0 - y1).abs().max().item() < 1e-5


def test_anytime_two_phase_lr_schedule() -> None:
    dev = torch.device("cuda:0")
    step_t = torch.zeros((1,), dtype=torch.int32, device=dev)
    gn_t = torch.zeros((1,), dtype=torch.float32, device=dev)
    mult_t = torch.ones((1,), dtype=torch.float32, device=dev)
    lr_out = torch.zeros((1,), dtype=torch.float32, device=dev)
    gs_out = torch.zeros((1,), dtype=torch.float32, device=dev)

    for s in (0, 1000, 3500, 7000, 15000, 36000):
        step_t.fill_(s)
        compute_lr_gscale(
            step_t, gn_t, mult_t, lr_out, gs_out,
            lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5,
            warmup_steps=0, decay_steps=36000,
            lr_mid=1.5e-4, lr_mid_step=7000,
        )
        ref = eval_lr_schedule_scalar(
            s, lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5,
            warmup_steps=0, decay_steps=36000,
            lr_mid=1.5e-4, lr_mid_step=7000,
        )
        assert abs(float(lr_out.item()) - ref) < 1e-7
    assert abs(eval_lr_schedule_scalar(7000, lr_init=8e-4, lr_peak=8e-4, lr_end=2e-5, decay_steps=36000, lr_mid=1.5e-4, lr_mid_step=7000) - 1.5e-4) < 1e-9


def test_two_phase_ema_legacy_and_cuda_graph() -> None:
    dev = torch.device("cuda:0")

    def _measure_tau(pack: FlatGSACPack, step_before_inc: int, *, use_graph: bool = False) -> float:
        pack.w_fp32.fill_(1.0)
        pack.tgt_fp32.zero_()
        pack.g_fp32.zero_()
        pack.step_t.fill_(step_before_inc)
        if use_graph:
            pack.step(do_renorm=False, do_polyak=True)
            pack.w_fp32.fill_(1.0)
            pack.tgt_fp32.zero_()
            pack.step_t.fill_(step_before_inc)
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.graph(g, stream=s):
                pack.step(do_renorm=False, do_polyak=True)
            torch.cuda.current_stream(dev).wait_stream(s)
            pack.w_fp32.fill_(1.0)
            pack.tgt_fp32.zero_()
            pack.step_t.fill_(step_before_inc)
            g.replay()
            torch.cuda.synchronize(dev)
        else:
            pack.step(do_renorm=False, do_polyak=True)
        return float(pack.tgt_fp32[0].item())

    p_leg = [torch.nn.Parameter(torch.ones(64, device=dev))]
    t_leg = [torch.nn.Parameter(torch.zeros(64, device=dev))]
    pack_leg = FlatGSACPack(
        p_leg, target_params=t_leg, lr_init=0.0, lr_peak=0.0, lr_end=0.0,
        tau=0.005, tau_start=0.12, ema_ramp_steps=2200,
    )
    for st in (1, 500, 1100, 2200, 5000):
        got = _measure_tau(pack_leg, st - 1)
        ref = eval_ema_tau_scalar(st, tau=0.005, tau_start=0.12, ema_ramp_steps=2200)
        assert abs(got - ref) < 1e-6

    p_2p = [torch.nn.Parameter(torch.ones(64, device=dev))]
    t_2p = [torch.nn.Parameter(torch.zeros(64, device=dev))]
    pack_2p = FlatGSACPack(
        p_2p, target_params=t_2p, lr_init=0.0, lr_peak=0.0, lr_end=0.0,
        tau=0.004, tau_start=0.15, ema_ramp_steps=0,
        tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000,
    )
    assert pack_2p.anneal_ema is True
    for st in (1, 1000, 2250, 4500, 8750, 13000, 25000):
        got = _measure_tau(pack_2p, st - 1, use_graph=(st in (4500, 8750)))
        ref = eval_ema_tau_scalar(
            st, tau=0.004, tau_start=0.15, ema_ramp_steps=0,
            tau_mid=0.012, ema_mid_steps=4500, ema_end_steps=13000,
        )
        assert abs(got - ref) < 1e-6


def test_reset_push_soft_ramp_and_cli_defaults() -> None:
    dev = torch.device("cuda:0")
    args = build_argparser().parse_args(["--out", "/tmp/test_w3_dummy"])
    assert args.real_fall_fallback_top_k == 2048
    assert args.ema_tau_mid == 0.0
    assert args.ema_mid_steps == 0
    assert args.ema_end_steps == 0
    assert args.reset_push_ramp_iters == 2500
    assert args.reset_push_init_scale == 0.25

    dummy = SimpleNamespace(
        reset_push_ramp_iters=2500,
        reset_push_init_scale=0.25,
        _reset_push_scale_t=torch.tensor([0.0], dtype=torch.float32, device=dev),
    )
    out_buf = torch.empty((1,), dtype=torch.float32, device=dev)
    lim_t = torch.tensor([1.6], dtype=torch.float32, device=dev)
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.graph(g, stream=s):
        torch.mul(lim_t, dummy._reset_push_scale_t, out=out_buf)
    torch.cuda.current_stream(dev).wait_stream(s)

    for it, exp in ((2000, 0.25), (3250, 0.625), (4500, 1.0), (9000, 1.0)):
        got = MimicDuoTrainer.update_reset_push_scale(dummy, it, 2000)
        assert abs(got - exp) < 1e-6
        g.replay()
        torch.cuda.synchronize(dev)
        assert abs(float(out_buf.item()) - 1.6 * exp) < 1e-5

    dummy.reset_push_ramp_iters = 0
    assert MimicDuoTrainer.update_reset_push_scale(dummy, 2000, 2000) == 1.0


def test_real_fall_fallback_top_k_zero_fall_expansion() -> None:
    dev = torch.device("cuda:0")
    n_clips = 2500
    n_bins = 5000
    bin_clip = torch.arange(n_bins, dtype=torch.int32, device=dev) // 2
    curr = object.__new__(BonesFailureCurriculum)
    curr.device = dev
    curr.n_clips = n_clips
    curr.n_bins = n_bins
    curr.exam_count = 0
    curr.real_falls_only = True
    curr.stage2_real_falls_only = True
    curr.in_stage2 = True
    curr.real_fall_top_k = 0
    curr.real_fall_fallback_top_k = 2048
    curr.real_fall_mirror_twins = False
    curr.rv_levels = 2
    curr.nonempty = torch.ones((n_bins,), dtype=torch.bool, device=dev)
    curr.bin_clip = bin_clip
    curr.bin_start = torch.arange(n_bins, dtype=torch.int32, device=dev) * 50
    curr.bin_valid_len = torch.full((n_bins,), 50, dtype=torch.int32, device=dev)
    curr.mirror_bin = torch.arange(n_bins, dtype=torch.int64, device=dev)
    curr.mirror_has = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.exam_real_fall_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.exam_real_fall_severity = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.exam_worst_margin_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.exam_worst_margin_severity = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.ucb_flag = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.sim_failures = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.fs_visits = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.flag_visits = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_member = torch.zeros((n_bins,), dtype=torch.bool, device=dev)
    curr.rv_level = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_falls = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.rv_safe = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.clip_fail_frame = torch.full((n_clips,), -1, dtype=torch.int32, device=dev)
    curr.frontier_lo_frame = torch.zeros((n_clips,), dtype=torch.int32, device=dev)
    curr.frontier_masses = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    curr.frontier_cdf = torch.zeros((n_bins,), dtype=torch.float64, device=dev)
    curr.frontier_active = torch.zeros((1,), dtype=torch.bool, device=dev)
    curr.frontier_win_frames = 50
    curr.n_frontier_clips = 0
    curr.lib = SimpleNamespace(
        starts_i32=torch.arange(n_clips, dtype=torch.int32, device=dev) * 100,
        clip_end_i32=(torch.arange(n_clips, dtype=torch.int32, device=dev) + 1) * 100,
        frame_to_bin=lambda f: (f // 50).long().clamp(0, n_bins - 1),
    )

    bin_peak = torch.full((n_bins,), 0.2, device=dev)
    clip_risk = torch.linspace(0.05, 0.90, n_clips, device=dev)
    clip_body_peak = torch.linspace(0.01, 0.15, n_clips, device=dev)
    peak_frame = curr.lib.starts_i32 + 10
    st = curr.observe_exam(bin_peak, clip_risk, clip_body_peak, peak_frame)
    assert st["n_real_falls"] == 0
    assert st["real_falls_only_active"] is True
    assert st["n_cand_bins"] == 2048

    clip_risk_fall = clip_risk.clone()
    clip_risk_fall[:3] = 1.0
    st2 = curr.observe_exam(bin_peak, clip_risk_fall, clip_body_peak, peak_frame)
    assert st2["n_real_falls"] == 3
    assert st2["n_cand_bins"] == 3


def test_hlg_sym_hadamard_critic_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(123)
    cobs_map = build_cobs_map(goal_steps=8, use_mberr=True)
    cobs_dim = len(cobs_map[0])

    c_sym = FlashSACDoubleCritic(
        num_qs=2, num_blocks=2, input_dim=cobs_dim, hidden_dim=384,
        num_bins=32, min_v=-5.0, max_v=5.0, norm_type="ln", emb_norm_type="rms",
        act="silu", critic_type="c51", zero_init_head=False, device=dev,
    )
    t_sym = copy.deepcopy(c_sym)
    rn = FastRunningNorm(cobs_dim, device=dev, eps=1e-2, sym_map=cobs_map)
    rn.update(torch.randn((256, cobs_dim), device=dev))

    fc_sym = FastDoubleCritic(
        c_sym, t_sym, cobs_dim=cobs_dim, action_dim=0, critic_dist="hlg",
        obs_norm=rn, sym_cobs_map=cobs_map, opt_type="normuon",
    )
    assert fc_sym.use_sym_fast_gemm
    fc_sym.pack.sync_bf16_shadows()
    fc_sym.snapshot_target_for_sobolev()

    # Exact PyTorch FP32 references sharing identical Z2-symmetrized weights
    c_ref = copy.deepcopy(c_sym).to(dev)
    t_ref = copy.deepcopy(t_sym).to(dev)
    for p in c_ref.parameters():
        p.requires_grad_(True)
    for p in t_ref.parameters():
        p.requires_grad_(True)

    B = 512
    cobs = torch.randn((B, cobs_dim), dtype=torch.bfloat16, device=dev)
    ws_s = fc_sym.get_workspace(B, slot=0)
    empty_a = torch.empty((B, 0), device=dev)

    with torch.no_grad():
        c_n = ((cobs.float() - rn.mean) * rn.inv_std).clamp(-rn.clip, rn.clip)
        lg_r = c_ref.predictor.forward_logits(c_ref.post_norm(c_ref._encode_trunk(c_n, empty_a, training=False)))
        v_r = t_ref.forward_values(c_n, empty_a)
    lg_s = fc_sym.forward_logits(cobs, None, ws_s, use_target=False)
    assert torch.nn.functional.cosine_similarity(lg_r.float().flatten(), lg_s.float().flatten(), dim=0).item() > 0.9999
    v_s = fc_sym.forward_values(cobs, None, ws_s, use_target=True, use_snapshot=True)
    assert (v_r - v_s).abs().mean().item() < 5e-3

    sc = torch.rand((2, B), device=dev)
    vh_s, dx_s, _ = fc_sym.value_and_grad_input(cobs, None, ws_s, use_target=True, use_snapshot=True, scale=sc)
    c_req = cobs.float().detach().requires_grad_(True)
    c_req_n = ((c_req - rn.mean) * rn.inv_std).clamp(-rn.clip, rn.clip)
    vh_r = t_ref.forward_values(c_req_n, empty_a)
    (vh_r * sc).sum().backward()
    assert c_req.grad is not None
    assert (vh_r - vh_s).abs().mean().item() < 5e-3
    assert torch.nn.functional.cosine_similarity(c_req.grad.flatten(), dx_s.sum(dim=0).flatten(), dim=0).item() > 0.9998

    targ = torch.randn((B,), device=dev) * 2.0
    valid = (torch.rand((B,), device=dev) > 0.1).float()
    ls_out, qs_out = torch.zeros((1,), device=dev), torch.zeros((1,), device=dev)
    fc_sym.pack.zero_grad()
    fc_sym.target_val_fwd_bwd(cobs, None, targ, ls_out, qs_out, ws_s, valid_mask=valid)

    c_n_tr = ((cobs.float() - rn.mean) * rn.inv_std).clamp(-rn.clip, rn.clip)
    _, info_r = c_ref(c_n_tr, empty_a)
    K = 32
    bin_w = (5.0 - (-5.0)) / float(K)
    inv_s2 = 1.0 / (math.sqrt(2.0) * 0.75 * bin_w)
    y_c = targ.float().clamp(-5.0, 5.0).unsqueeze(-1)
    e_lo = -5.0 + torch.arange(K, device=dev, dtype=torch.float32) * bin_w
    tp = (0.5 * (torch.erf((e_lo + bin_w - y_c) * inv_s2) - torch.erf((e_lo - y_c) * inv_s2))).clamp_min(0.0)
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    lr_ref = (-(tp.unsqueeze(0) * info_r["log_prob"]).sum(dim=-1) * valid.unsqueeze(0)).mean()
    lr_ref.backward()

    ptr_to_off = {
        vp.data_ptr(): off
        for vp, off in zip(fc_sym.pack.param_views_fp32, fc_sym.pack.offsets, strict=True)
    }
    ref_g_flat = torch.zeros_like(fc_sym.pack.g_fp32)
    for pm, pr in zip(c_sym.parameters(), c_ref.parameters(), strict=True):
        if pr.grad is not None and pm.data_ptr() in ptr_to_off:
            s, e, _ = ptr_to_off[pm.data_ptr()]
            ref_g_flat[s:e].copy_(pr.grad.detach().reshape(-1))
    assert fc_sym.sym_proj is not None
    fc_sym.sym_proj.project_grad(ref_g_flat)
    fc_sym.sym_proj.project_grad(fc_sym.pack.g_fp32)
    assert abs(lr_ref.item() - ls_out.item()) < 5e-4
    assert torch.nn.functional.cosine_similarity(ref_g_flat, fc_sym.pack.g_fp32, dim=0).item() > 0.9999


def test_fused_eigenblock_whitened_normuon_and_graph_refresh_parity() -> None:
    dev = torch.device("cuda:0")
    aobs_map = build_aobs_map("deployable", obs_hist=10, goal_steps=8, use_pi_body=True)
    in_dim = len(aobs_map[0])
    goal_dim = 8 * 68
    goal_skip_dim = 3 * 68

    for pi_white in (0.0, 0.2):
        torch.manual_seed(42)
        mod = FlashSACActor(
            num_blocks=0, input_dim=in_dim, hidden_dim=512, action_dim=29,
            norm_type="ln", emb_norm_type="rms", act="silu",
            goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
            goal_skip_dim=goal_skip_dim, hidden_dims=(2048, 1024, 512, 256),
            action_head_beta=1.0, device=dev,
        )
        rn = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_map)
        rn.update(torch.randn((256, in_dim), device=dev))
        fa = FastActor(
            mod, lr_init=1e-3, lr_peak=1e-3, lr_end=1e-3, opt_type="normuon",
            muon_steps=3, obs_norm=rn, sym_in_map=aobs_map,
            use_sym_fast_gemm=True, hoist_goal_bwd=True,
            pi_muon_in=True, pi_white=pi_white, pi_white_every=1,
            actor_wd=0.005, actor_wd_head=False,
        )
        assert not fa.pack._has_nonsym_muon
        assert not fa.pack._has_primal_white

        B, H = 64, 4
        ws_list = fa.get_deferred_workspaces(B, H, slot_base=60)
        if pi_white > 0.0:
            for it in range(1, 5):
                obs = torch.randn((H, B, in_dim), dtype=torch.bfloat16, device=dev)
                eps = torch.randn((H, B, 29), device=dev)
                for k in range(H):
                    fa.sample_fwd(obs[k], eps[k], ws_list[k], deterministic=False)
                fa.refresh_whitening(it, horizon=H, stride=1)
            assert len(fa._white_graphs) == 1

        C_full = {}
        if pi_white > 0.0:
            for idx_p, c_pm in fa.pack._white_C_pm.items():
                u, v = c_pm[0], c_pm[1]
                a, b = 0.5 * (u + v), 0.5 * (u - v)
                C_full[idx_p] = torch.cat((torch.cat((a, b), dim=1), torch.cat((b, a), dim=1)), dim=0)
            for idx_p, c_gen in fa.pack._white_C_gen.items():
                basis = fa.pack._muon_gen_bases[idx_p]
                u_p, u_m = FastActor._build_basis_u_mats(basis)
                wp = c_gen[0, : basis.d_plus, : basis.d_plus]
                wm = c_gen[1, : basis.d_minus, : basis.d_minus]
                C_full[idx_p] = (u_p.t() @ (wp @ u_p)) + (u_m.t() @ (wm @ u_m))

        w_ref = [v.clone() for v in fa.pack.param_views_fp32]
        m_ref = [v.clone() for v in fa.pack.mom_views_fp32]
        mom = fa.pack.muon_momentum
        lr = 1e-3
        wd = 0.005
        muon_all = [idx for _, il in fa.pack._muon_groups for idx in il]
        fa.pack.max_norm = 0.0

        for _ in range(2):
            g_raw = torch.randn_like(fa.pack.g_fp32) * 0.1
            fa.pack.g_fp32.copy_(g_raw)
            fa.sym_proj.project_grad(fa.pack.g_fp32)
            g_proj = [v.clone() for v in fa.pack.grad_views_fp32]
            w_got_prev = [v.clone() for v in fa.pack.param_views_fp32]

            fa.pack.g_fp32.copy_(g_raw)
            fa.pack.step(do_renorm=False, do_polyak=False)

            for idx_p in muon_all:
                g = g_proj[idx_p]
                m_new = mom * m_ref[idx_p] + (1.0 - mom) * g
                nest = g + mom * (m_new - g)
                m_ref[idx_p].copy_(m_new)
                if idx_p in C_full:
                    c16 = C_full[idx_p].to(torch.bfloat16)
                    nest = torch.mm(nest.to(torch.bfloat16), c16.t()).float()
                u_k = _polar_ns_batched(nest.unsqueeze(0), steps=3)[0].float()
                if idx_p in C_full:
                    c16 = C_full[idx_p].to(torch.bfloat16)
                    b_k = torch.mm(u_k.to(torch.bfloat16), c16).float()
                    u_n = torch.sqrt(u_k.square().sum() + 1e-30)
                    b_n = torch.sqrt(b_k.square().sum() + 1e-30)
                    upd = b_k * (u_n / b_n)
                else:
                    upd = u_k
                rms_row = torch.sqrt(upd.square().mean(dim=-1, keepdim=True) + 1e-12)
                rms_all = torch.sqrt(upd.square().mean() + 1e-12)
                upd = upd * (rms_all / rms_row)
                ratio = 0.2 * math.sqrt(float(max(g.shape)))
                w_prev = w_ref[idx_p].clone()
                w_ref[idx_p] = w_prev * (1.0 - lr * wd) - (lr * ratio) * upd

                dw_got = fa.pack.param_views_fp32[idx_p] - w_got_prev[idx_p]
                dw_exp = w_ref[idx_p] - w_prev
                assert (dw_got - dw_exp).abs().max().item() < 1e-4
                assert torch.nn.functional.cosine_similarity(dw_got.flatten(), dw_exp.flatten(), dim=0).item() > 0.999

            w_proj = fa.pack.w_fp32.clone()
            fa.sym_proj.project_grad(w_proj)
            assert (fa.pack.w_fp32 - w_proj).abs().max().item() < 1e-6
