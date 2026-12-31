"""Clean, grouped CLI configuration & path-precedence validators for MimicDuo training."""
from __future__ import annotations

import argparse
from pathlib import Path

from mimicduo.engine.capsule_sc import DEFAULT_CAPSULE_BIN as DEFAULT_SC_BIN
from mimicduo.nn.networks import DEFAULT_BAKED_NABLA

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_float_list(vals: list[str] | None) -> list[float]:
    if not vals:
        return []
    out: list[float] = []
    for item in vals:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(float(tok))
    return out


def parse_int_tuple(val: str | None) -> tuple[int, ...]:
    if not val:
        return ()
    return tuple(int(tok.strip()) for tok in str(val).split(",") if tok.strip() and int(tok.strip()) > 0)


def fmt_wall_tag(sec: float, *, is_mins: bool) -> str:
    if is_mins:
        m = sec / 60.0
        if abs(m - round(m)) < 1e-6:
            return f"wall_{int(round(m))}m"
        return f"wall_{m:g}m"
    return f"wall_{int(round(sec))}s"


def apply_bare_sim_overrides(args: argparse.Namespace) -> None:
    """Apply clean 2x2 fairness overrides for `--bare-sim` (disables noise/DR/SC/reset_push)."""
    if not getattr(args, "bare_sim", False):
        return
    args.dr = False
    args.obs_noise = False
    args.reset_noise = False
    args.train_floor_friction = 1.0
    args.sc_leg_weight = 0.0
    args.sc_body_weight = 0.0
    args.w_q_track = 0.0
    args.reset_push = 0.0


def resolve_tier1_tables_path(
    explicit_arg: str | Path | None,
    source_dir: str | Path | None,
    *,
    shares_active: bool,
) -> str | None:
    """Resolve Tier-1 tables path with strict explicit-path precedence and fail-fast checks.

    1. If `explicit_arg` is provided, ALWAYS use it (NEVER overwrite with a cached copy in `source_dir`),
       and fail fast with FileNotFoundError if it does not exist.
    2. Only if `explicit_arg` is omitted AND `shares_active` is True, auto-resolve `source_dir/tier1_tables.pt`
       when present; otherwise fail fast with ValueError when `shares_active` is True.
    """
    if explicit_arg is not None and str(explicit_arg).strip():
        p = Path(str(explicit_arg))
        if not p.is_file():
            raise FileNotFoundError(f"Explicit --tier1-tables not found: {p}")
        return str(p)
    if shares_active:
        if source_dir is not None:
            local_t1 = Path(source_dir) / "tier1_tables.pt"
            if local_t1.is_file():
                return str(local_t1)
        raise ValueError(
            "Tier-1 moments/postures shares are > 0, but --tier1-tables was not provided "
            "and no cached tier1_tables.pt exists in --bones-mmap-dir! "
            "Pass --tier1-tables <path> or zero out --tier1-*-share for a no-Tier-1 ablation."
        )
    return None


def build_argparser() -> argparse.ArgumentParser:
    """Build production MimicDuo CLI argument parser (organized into logical groups)."""
    ap = argparse.ArgumentParser(
        prog="mimicduo-train",
        description="MimicDuo: Differentiable First-Order Max-Ent Whole-Body Humanoid Motion Tracking on CUDA",
    )

    # Canonical frozen architectural & protocol invariants kept on Namespace for checkpoint/eval schema parity
    ap.set_defaults(
        mode="graph_overlap",
        opt="normuon",
        actor_obs_mode="deployable",
        ori_mode="full6d",
        root_anchor_mode="pelvis",
        critic_dist="hlg",
        sym=True,
        obs_norm=True,
        obs_norm_eps=1e-2,
        residual_action=True,
        use_mberr=True,
        use_carried_states=True,
        v_bound=True,
        action_range=2.0,
        actor_mean_scale=0.25,
        log_std_min=-5.0,
        log_std_max=0.5,
        std_bias_init=0.0,
        actor_blocks=2,
        actor_hidden=512,
        goal_steps=8,
        dr=True,
        obs_noise=True,
        reset_noise=True,
        short_long_ep=True,
        sob_clip="rms",
        sob_kappa=2.0,
        term_penalty=(2.0, 0.08, 0.10),
    )

    # 1. Run, Data & Checkpointing
    g_run = ap.add_argument_group("Run, Data & Checkpointing")
    g_run.add_argument("--out", required=True, help="Output directory for logs, config.json, and ckpt/")
    g_run.add_argument("--seed", type=int, default=0)
    g_run.add_argument("--device", default="cuda:0")
    g_run.add_argument("--bones-pt", default=None, help="Path to compact fp16 BONES-SEED .pt library")
    g_run.add_argument("--bones-mmap-dir", default=None, help="Zero-copy raw mmap directory (`ref.bin` + `meta.pt` + optional `curr_cache_seed*.pt`)")
    g_run.add_argument("--curriculum-cache", default="", help="Optional precomputed cluster+mirror cache .pt path")
    g_run.add_argument("--clips", nargs="+", default=["all"])
    g_run.add_argument("--iters", type=int, default=36500)
    g_run.add_argument("--max-wall-s", type=float, default=0.0, help="Wall-clock training limit in seconds (0 = disabled)")
    g_run.add_argument("--max-wall-mins", type=float, default=None, help="Optional wall-clock training limit in minutes")
    g_run.add_argument("--max-e2e-mins", type=float, default=0.0, help="Optional process-start-to-exit wall-clock limit in minutes")
    g_run.add_argument("--log-every", type=int, default=200)
    g_run.add_argument("--ckpt-every", type=int, default=0)
    g_run.add_argument("--ckpt-iters", type=str, default="", help="Comma-separated iteration milestones to save checkpoints")
    g_run.add_argument("--ckpt-wall-mins", nargs="*", default=[], help="Wall-clock minute milestones to save checkpoints")
    g_run.add_argument("--save-critic-in-wall-ckpt", dest="save_critic_in_wall_ckpt", action="store_true", default=True)
    g_run.add_argument("--no-save-critic-in-wall-ckpt", dest="save_critic_in_wall_ckpt", action="store_false")

    # 2. Physics, Horizon Schedule & Self-Collision
    g_phys = ap.add_argument_group("Physics, Horizon Schedule & Self-Collision")
    g_phys.add_argument("--g1-model", default=str(DEFAULT_BAKED_NABLA), help="Baked Unitree G1 physics binary")
    g_phys.add_argument("--g1-dt", type=float, default=0.005)
    g_phys.add_argument("--g1-substeps", type=int, default=4)
    g_phys.add_argument("--g1-max-iters", type=int, default=12)
    g_phys.add_argument("--train-floor-friction", type=float, default=0.3)
    g_phys.add_argument("--num-envs", type=int, default=2048)
    g_phys.add_argument("--horizon", type=int, default=12, help="Initial rollout BPTT horizon (steps)")
    g_phys.add_argument("--mid-horizon", type=int, default=0, help="Optional intermediate horizon for 3-stage ladder (0 = disabled)")
    g_phys.add_argument("--mid-switch-iter", type=int, default=0, help="Iteration for mid-stage horizon/vU switch (0 = disabled)")
    g_phys.add_argument("--stage2-horizon", type=int, default=24, help="Stage-2 rollout BPTT horizon (0 = keep initial)")
    g_phys.add_argument("--stage2-switch-iter", type=int, default=2300, help="Iteration to switch to stage2-horizon (0 = disabled)")
    g_phys.add_argument("--stage2-wall-s", type=float, default=0.0, help="Wall-clock seconds to switch to stage2-horizon (0 = disabled)")
    g_phys.add_argument("--max-episode-steps", type=int, default=500)
    g_phys.add_argument("--bare-sim", action="store_true", default=False, help="Disable noise/DR/SC/reset_push (bare simulation control)")
    g_phys.add_argument("--sc-bin", type=str, default=str(DEFAULT_SC_BIN), help="Baked native capsule self-collision binary")
    g_phys.add_argument("--sc-leg-weight", type=float, default=0.78)
    g_phys.add_argument("--sc-body-weight", type=float, default=0.102)
    g_phys.add_argument("--sc-leg-margin", type=float, default=0.024)
    g_phys.add_argument("--sc-body-margin", type=float, default=0.008)
    g_phys.add_argument("--sc-body-floor", type=float, default=0.0015)
    g_phys.add_argument("--sc-project-soft-limits", dest="sc_project_soft_limits", action="store_true", default=True)
    g_phys.add_argument("--no-sc-project-soft-limits", dest="sc_project_soft_limits", action="store_false")
    g_phys.add_argument("--sc-soft-limit-ratio", type=float, default=0.90)
    g_phys.add_argument(
        "--w-q-track",
        type=float,
        default=0.20,
        help="Actor-only conflict-gated deadzone-Huber joint-angle tracking barrier weight (scaled by max_step_reward)",
    )
    g_phys.add_argument(
        "--q-track-deadzone",
        type=float,
        default=0.18,
        help="Joint-angle deviation deadzone [rad] below which --w-q-track is inactive",
    )
    g_phys.add_argument("--w-action-rate", type=float, default=-0.10)
    g_phys.add_argument("--reset-push", type=float, default=0.25, help="Initial velocity perturbation probability on uncarried resets")
    g_phys.add_argument("--reset-push-size", type=float, default=1.6, help="Initial velocity perturbation magnitude multiplier")
    g_phys.add_argument("--reset-push-no-start", action="store_true", default=False, help="Skip reset_push on frame-0 clip starts")
    g_phys.add_argument("--reset-push-start-iter", type=int, default=2000, help="Iteration to activate reset_push (<=0 activates at iter 1)")
    g_phys.add_argument("--reset-push-start-frac", type=float, default=0.0, help="Fallback budget fraction to activate reset_push")
    g_phys.add_argument("--reset-push-init-scale", type=float, default=0.25)
    g_phys.add_argument("--reset-push-ramp-iters", type=int, default=2500)

    # 3. Policy & Critic Architecture
    g_arch = ap.add_argument_group("Policy & Critic Architecture")
    g_arch.add_argument("--obs-hist", type=int, default=10)
    g_arch.add_argument("--goal-offsets", type=str, default="0,1,2,3,8,16,28,44")
    g_arch.add_argument("--goal-enc-dim", type=int, default=64)
    g_arch.add_argument("--goal-enc-hidden", type=str, default="512,256")
    g_arch.add_argument("--actor-hidden-dims", type=str, default="2048,1024,512,256")
    g_arch.add_argument("--actor-pi-body", dest="actor_pi_body", action="store_true", default=True)
    g_arch.add_argument("--no-actor-pi-body", dest="actor_pi_body", action="store_false")
    g_arch.add_argument("--pi-skip", type=int, default=3, help="Number of nearest goal keyframes skip-connected past goal encoder")
    g_arch.add_argument("--action-head-beta", type=float, default=1.0)
    g_arch.add_argument("--critic-hidden", type=int, default=384)
    g_arch.add_argument("--critic-blocks", type=int, default=2)
    g_arch.add_argument("--num-atoms", type=int, default=32)
    g_arch.add_argument("--critic-min-v", type=float, default=-5.0)
    g_arch.add_argument("--critic-max-v", type=float, default=5.0)
    g_arch.add_argument("--hlg-sigma-ratio", type=float, default=0.75)
    g_arch.add_argument("--zero-init-critic-head", dest="zero_init_critic_head", action="store_true", default=True)
    g_arch.add_argument("--no-zero-init-critic-head", dest="zero_init_critic_head", action="store_false")

    # 4. Optimizer, LR & EMA Schedules
    g_opt = ap.add_argument_group("Optimizer, LR & EMA Schedules")
    g_opt.add_argument("--muon-steps", type=int, default=3)
    g_opt.add_argument("--muon-lr-mult", type=float, default=1.0)
    g_opt.add_argument("--pi-muon-in", dest="pi_muon_in", action="store_true", default=True)
    g_opt.add_argument("--no-pi-muon-in", dest="pi_muon_in", action="store_false")
    g_opt.add_argument("--pi-white", type=float, default=0.2)
    g_opt.add_argument("--pi-white-every", type=int, default=10)
    g_opt.add_argument("--pi-white-in-only", dest="pi_white_in_only", action="store_true", default=True)
    g_opt.add_argument("--no-pi-white-in-only", dest="pi_white_in_only", action="store_false")
    g_opt.add_argument("--actor-wd", type=float, default=0.0)
    g_opt.add_argument("--no-actor-wd-head", dest="actor_wd_head", action="store_false", default=True)
    g_opt.add_argument("--v-updates", type=int, default=3)
    g_opt.add_argument("--early-v-updates", type=int, default=0, help="Optional initial critic updates/iter switching to --v-updates at stage2")
    g_opt.add_argument("--mid-v-updates", type=int, default=0, help="Optional intermediate critic updates/iter at --mid-switch-iter")
    g_opt.add_argument("--v-batch-size", type=int, default=4096)
    g_opt.add_argument("--v-buf-iters", type=int, default=2)
    g_opt.add_argument("--tau", type=float, default=0.05)
    g_opt.add_argument("--gamma", type=float, default=0.98)
    g_opt.add_argument("--td-lambda", type=float, default=0.95)
    g_opt.add_argument("--lr-actor", type=float, default=1.25e-3)
    g_opt.add_argument("--lr-actor-mid", type=float, default=0.0)
    g_opt.add_argument("--lr-actor-end", type=float, default=2.0e-5)
    g_opt.add_argument("--lr-critic", type=float, default=1.3e-3)
    g_opt.add_argument("--lr-critic-mid", type=float, default=0.0)
    g_opt.add_argument("--lr-critic-end", type=float, default=3.0e-5)
    g_opt.add_argument("--lr-mid-iters", type=int, default=0)
    g_opt.add_argument("--lr-decay-start", type=int, default=0)
    g_opt.add_argument("--lr-decay-iters", type=int, default=35000)
    g_opt.add_argument("--lr-warmup-iters", type=int, default=0)
    g_opt.add_argument("--temp-lr-decay-iters", type=int, default=0, help="Decoupled entropy-temperature Adam LR decay horizon (0 -> lr-decay-iters)")
    g_opt.add_argument("--temp-init", type=float, default=0.005)
    g_opt.add_argument("--target-sigma", type=float, default=0.15)
    g_opt.add_argument("--actor-ema-tau", type=float, default=0.004)
    g_opt.add_argument("--ema-tau-start", type=float, default=None)
    g_opt.add_argument("--ema-tau-mid", type=float, default=0.0)
    g_opt.add_argument("--ema-mid-steps", type=int, default=0)
    g_opt.add_argument("--ema-end-steps", type=int, default=0)
    g_opt.add_argument("--ema-ramp-steps", type=int, default=5500)
    g_opt.add_argument("--actor-grad-clip", type=float, default=10.0)
    g_opt.add_argument("--critic-grad-clip", type=float, default=10.0)
    g_opt.add_argument("--actor-fail-penalty", type=float, default=0.75)
    g_opt.add_argument("--actor-fail-tau-z", type=float, default=0.015)
    g_opt.add_argument("--actor-fail-tau-g", type=float, default=0.03)
    g_opt.add_argument("--actor-fail-start-iter", type=int, default=2000)
    g_opt.add_argument("--actor-fail-start-frac", type=float, default=0.50)

    # 5. Failure Curriculum, Tier-1 Tables & Real-Physics Exam
    g_curr = ap.add_argument_group("Failure Curriculum, Tier-1 & Exam")
    g_curr.add_argument("--tier1-tables", type=str, default="", help="Path to Tier-1 risky moments + rare postures CSR .pt table")
    g_curr.add_argument("--tier1-moments-share", type=float, default=0.0)
    g_curr.add_argument("--tier1-moments-late-share", type=float, default=-1.0)
    g_curr.add_argument("--tier1-postures-share", type=float, default=0.0)
    g_curr.add_argument("--tier1-postures-late-share", type=float, default=-1.0)
    g_curr.add_argument("--tier1-stage2-scale", type=float, default=1.0)
    g_curr.add_argument("--reset-sampling", default="failure_curriculum", choices=["failure_curriculum", "uniform", "deficit"])
    g_curr.add_argument("--fail-reset", type=float, default=0.25)
    g_curr.add_argument("--def-share", type=float, default=0.75)
    g_curr.add_argument("--review-share", type=float, default=0.15)
    g_curr.add_argument("--review-share-end", type=float, default=0.30)
    g_curr.add_argument("--reverse-share", type=float, default=0.05)
    g_curr.add_argument("--reverse-share-end", type=float, default=0.10)
    g_curr.add_argument("--review-capacity", type=int, default=4096)
    g_curr.add_argument("--review-start-iters", type=int, default=40)
    g_curr.add_argument("--review-levels", type=int, default=2)
    g_curr.add_argument("--review-recent", type=int, default=3)
    g_curr.add_argument("--reverse-max-lead", type=int, default=8)
    g_curr.add_argument("--reverse-top-k", type=int, default=512)
    g_curr.add_argument("--frontier-share", type=float, default=0.25)
    g_curr.add_argument("--frontier-share-end", type=float, default=0.45)
    g_curr.add_argument("--frontier-win-frames", type=int, default=50)
    g_curr.add_argument("--hard-floor-q", type=float, default=0.001)
    g_curr.add_argument("--stage2-start-iter", type=int, default=-1)
    g_curr.add_argument("--stage2-ramp-iters", type=int, default=-1)
    g_curr.add_argument("--stage2-start-frac", type=float, default=0.55)
    g_curr.add_argument("--stage2-ramp-frac", type=float, default=0.20)
    g_curr.add_argument("--stage2-real-falls-only", dest="stage2_real_falls_only", action="store_true", default=True)
    g_curr.add_argument("--no-stage2-real-falls-only", dest="stage2_real_falls_only", action="store_false")
    g_curr.add_argument("--stage2-real-falls-thresh", type=int, default=-1)
    g_curr.add_argument("--real-falls-only", action="store_true", default=False)
    g_curr.add_argument("--real-fall-top-k", type=int, default=0)
    g_curr.add_argument("--real-fall-fallback-top-k", type=int, default=2048)
    g_curr.add_argument("--fresh-mode", default="at_start_unaliased", choices=["off", "at_start_unaliased", "carried_only"])
    g_curr.add_argument("--frame0-align-frac", type=float, default=0.35)
    g_curr.add_argument("--mid-pa-jitter", type=float, default=0.35)
    g_curr.add_argument("--mid-hist-from-ref", dest="mid_hist_from_ref", action="store_true", default=True)
    g_curr.add_argument("--no-mid-hist-from-ref", dest="mid_hist_from_ref", action="store_false")
    g_curr.add_argument("--exam-width", type=int, default=16384)
    g_curr.add_argument("--exam-segment", type=int, default=1000)
    g_curr.add_argument("--exam-runup", type=int, default=50)
    g_curr.add_argument("--exam-incremental", dest="exam_incremental", action="store_true", default=True)
    g_curr.add_argument("--no-exam-incremental", dest="exam_incremental", action="store_false")
    g_curr.add_argument("--exam-near-thresh", type=float, default=0.35)
    g_curr.add_argument("--exam-rot-period", type=int, default=8)
    g_curr.add_argument("--exam-first-frac", type=float, default=1.0, help="Stratified first-exam clip fraction (0.25 covers 100%% in 4 rounds)")
    g_curr.add_argument("--exam-start-iter", type=int, default=-1, help="Iteration-driven exam start (>=0 disables wall-s cadence)")
    g_curr.add_argument("--exam-every-iters", type=int, default=0, help="Iteration-driven exam period in Stage 1")
    g_curr.add_argument("--exam-every-iters-stage2", type=int, default=0, help="Iteration-driven exam period in Stage 2")
    g_curr.add_argument("--exam-every-s", type=float, default=180.0)
    g_curr.add_argument("--exam-start-s", type=float, default=150.0)
    g_curr.add_argument("--exam-every-s-stage2", type=float, default=60.0)
    g_curr.add_argument("--exam-risk-thresh", type=float, default=0.60)
    g_curr.add_argument("--exam-fall-boost", type=float, default=0.0)
    g_curr.add_argument("--no-exam-reexam-mirror", dest="exam_reexam_mirror", action="store_false", default=True)
    g_curr.add_argument("--exam-legacy-shard", "--exam-legacy-idx-shard", dest="exam_legacy_shard", action="store_true", default=False, help="Legacy (clip_id // 2) %% k sharding matching v3.1 commit 6290208")
    g_curr.add_argument("--exam-track-ori-bad", action="store_true", default=False, help="Opt-in SO(3) root orientation exceedance (>57 deg) tracking in exam")
    g_curr.add_argument("--exam-ori-bad-thresh", type=int, default=10, help="Max allowed SO(3) root orientation exceedance steps (>57 deg)")

    # 6. EMA Deployment Stream & Oracle Branch
    g_aux = ap.add_argument_group("EMA Stream & Oracle Branch")
    g_aux.add_argument("--ema-stream-frac", type=float, default=0.25)
    g_aux.add_argument("--ema-stream-width", type=int, default=2048)
    g_aux.add_argument("--ema-stream-steps", type=int, default=2)
    g_aux.add_argument("--ema-stream-burn-in", type=int, default=150)
    g_aux.add_argument("--ema-stream-start-iter", type=int, default=1800)
    g_aux.add_argument("--ema-stream-start-frac", type=float, default=0.35)
    g_aux.add_argument("--ema-stream-priority-mix", type=float, default=0.0)
    g_aux.add_argument("--oracle-branch-frac", type=float, default=0.35)
    g_aux.add_argument("--oracle-hard-frac", type=float, default=0.50)
    g_aux.add_argument("--oracle-hard-frac-end", type=float, default=0.65)

    return ap
