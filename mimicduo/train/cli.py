#!/usr/bin/env python3
"""MimicDuo training CLI entrypoint (`uv run mimicduo/train/cli.py` / `mimicduo-train`)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_MODULE_START_EPOCH: float = time.time()

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from mimicduo.train.config import (
    apply_bare_sim_overrides,
    build_argparser,
    fmt_wall_tag,
    parse_float_list,
    parse_int_tuple,
)
from mimicduo.train.runner import MimicDuoTrainer


def main(argv: list[str] | None = None) -> None:
    env_start = os.environ.get("MIMICDUO_PROCESS_START_EPOCH")
    process_start_epoch = float(env_start) if env_start else _MODULE_START_EPOCH
    args = build_argparser().parse_args(argv)
    apply_bare_sim_overrides(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out).resolve()
    (out_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "wallclock_events.jsonl"

    def _log_wc_event(event: str, **extra: Any) -> None:
        now_ep = float(extra.pop("epoch_s", time.time()))
        rec = {
            "event": event,
            "epoch_s": round(now_ep, 6),
            "process_to_event_s": round(now_ep - process_start_epoch, 3),
            **extra,
        }
        with events_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(rec) + "\n")

    _log_wc_event("process_start", epoch_s=process_start_epoch, seed=int(args.seed))

    tr = MimicDuoTrainer(args)
    cap_s = tr.warmup_and_capture()
    cap_done_epoch = time.time()
    _log_wc_event("capture_done", epoch_s=cap_done_epoch, capture_s=round(cap_s, 3))
    peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)

    run_cfg: dict[str, Any] = {
        "args": vars(args),
        "actor_arch": tr.actor_mod.arch_config(),
        "actor_obs_dim": tr.task.actor_obs_dim,
        "critic_obs_dim": tr.task.critic_obs_dim,
        "action_dim": tr.task.action_dim,
        "n_clips": tr.task.n_clips,
        "n_frames": tr.task.n_frames,
        "process_start_epoch": round(process_start_epoch, 6),
        "setup_and_capture_s": round(cap_done_epoch - process_start_epoch, 3),
        "capture_s": round(cap_s, 3),
        "compile_s": round(cap_s, 3),
        "peak_vram_gb": peak_vram_gb,
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")

    print(
        f"[MimicDuo] aobs={tr.task.actor_obs_dim} cobs={tr.task.critic_obs_dim} "
        f"dt={args.g1_dt}x{args.g1_substeps} W={args.num_envs} H={args.horizon}->{args.stage2_horizon or args.horizon} "
        f"vU={tr.v_updates}->{args.v_updates}x{args.v_batch_size} lrA={args.lr_actor} "
        f"clips={tr.task.n_clips} capture={cap_s:.2f}s peak_vram={peak_vram_gb:.2f}GB",
        flush=True,
    )

    log_f = (out_dir / "log.jsonl").open("a", buffering=1)
    max_wall_lim = (
        float(args.max_wall_mins) * 60.0
        if args.max_wall_mins is not None
        else (float(args.max_wall_s) if (args.max_wall_s is not None and float(args.max_wall_s) > 0.0) else None)
    )
    ckpt_iter_set = set(parse_int_tuple(getattr(args, "ckpt_iters", "")))
    use_iter_exam = (int(getattr(args, "exam_start_iter", -1)) >= 0) or (int(getattr(args, "exam_every_iters", 0)) > 0)
    last_exam_iter: int | None = None
    pi_white_on = float(getattr(args, "pi_white", 0.0)) > 0.0
    pi_white_every = max(int(getattr(args, "pi_white_every", 10)), 1)
    ckpt_sched: list[tuple[float, str]] = [
        (m * 60.0, fmt_wall_tag(m * 60.0, is_mins=True)) for m in parse_float_list(args.ckpt_wall_mins)
    ]
    ckpt_sched.sort(key=lambda x: x[0])
    next_ck_idx = 0
    mid_switched = False
    stage2_switched = False
    ema_stream_activated = False
    actor_fail_activated = False
    reset_push_activated = not (tr.reset_push > 0.0 and (tr.reset_push_start_iter > 0 or tr.reset_push_start_frac > 0.0))
    reset_push_act_iter: int | None = 1 if reset_push_activated else None
    last_exam_wall_s: float | None = None
    exam_round = 0
    train_wall_s = 0.0
    total_start = time.perf_counter()
    last_t = total_start
    last_it = 0
    final_it = 0

    def _budget_progress(it_cur: int, wall_cur: float) -> float:
        iter_p = float(it_cur) / float(max(args.iters, 1))
        if max_wall_lim is not None and float(max_wall_lim) > 0.0:
            return max(float(wall_cur) / float(max_wall_lim), iter_p)
        return iter_p

    for it in range(1, args.iters + 1):
        # Zero-recapture activations: EMAStream burn-in, Actor-only fail barrier, reset_push
        if tr.ema_stream is not None and (not ema_stream_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            ema_trigger = (
                (int(args.ema_stream_start_iter) >= 0 and it >= int(args.ema_stream_start_iter))
                or (int(args.ema_stream_start_iter) < 0 and _budget_progress(it, est_wall) >= float(args.ema_stream_start_frac))
            )
            if ema_trigger:
                torch.cuda.synchronize(tr.device)
                now_em = time.perf_counter()
                train_wall_s += now_em - last_t
                burn_s = tr.ema_stream.burn_in(
                    tr.fast_actor, tr.actor_obs_norm, steps=int(args.ema_stream_burn_in), use_ema=True
                )
                train_wall_s += burn_s
                ema_stream_activated = True
                print(
                    f"[MimicDuo] Activated RealPhysicsEMAStream @ it={it} wall={train_wall_s:.1f}s "
                    f"(burn_in={args.ema_stream_burn_in} in {burn_s:.2f}s, vram={tr.ema_stream.memory_bytes()/1e6:.1f}MB)",
                    flush=True,
                )
                last_t = time.perf_counter()
                last_it = it - 1

        if tr.actor_fail_penalty > 0.0 and (not actor_fail_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            fail_trigger = (
                (int(args.actor_fail_start_iter) >= 0 and it >= int(args.actor_fail_start_iter))
                or (int(args.actor_fail_start_iter) < 0 and _budget_progress(it, est_wall) >= float(args.actor_fail_start_frac))
            )
            if fail_trigger:
                tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
                actor_fail_activated = True
                print(
                    f"[MimicDuo] Activated Actor-Only Fail Barrier P={tr.actor_fail_penalty:g} "
                    f"@ it={it} wall={est_wall:.1f}s",
                    flush=True,
                )

        if tr.reset_push > 0.0 and (not reset_push_activated):
            est_wall = train_wall_s + (time.perf_counter() - last_t)
            rp_trigger = (
                (tr.reset_push_start_iter > 0 and it >= tr.reset_push_start_iter)
                or (tr.reset_push_start_iter <= 0 and _budget_progress(it, est_wall) >= float(tr.reset_push_start_frac))
            )
            if rp_trigger:
                reset_push_activated = True
                reset_push_act_iter = it
                rp_s = tr.update_reset_push_scale(it, reset_push_act_iter)
                rp_info = f" (ramp {rp_s:g}->1.0/{tr.reset_push_ramp_iters})" if tr.reset_push_ramp_iters > 0 else ""
                print(
                    f"[MimicDuo] Activated reset_push={tr.reset_push:g}x{tr.reset_push_size:g} "
                    f"@ it={it} wall={est_wall:.1f}s{rp_info}",
                    flush=True,
                )

        tr.step_iter(it)
        final_it = it

        if pi_white_on and (it <= 20 or (it % pi_white_every == 0)):
            tr.fast_actor.refresh_whitening(it, horizon=tr.h)

        hit_ck_iter = it in ckpt_iter_set
        hit_mid_iter = (
            (not mid_switched)
            and (int(getattr(args, "mid_switch_iter", 0)) > 0)
            and (int(getattr(args, "mid_horizon", 0)) > 0 or int(getattr(args, "mid_v_updates", 0)) > 0)
            and (it >= int(args.mid_switch_iter))
        )
        hit_s2_iter = (not stage2_switched) and (int(args.stage2_switch_iter) > 0) and (it >= int(args.stage2_switch_iter))
        iter_exam_due = False
        if use_iter_exam and int(args.exam_every_iters) > 0:
            ex_s0 = max(int(args.exam_start_iter), 1)
            in_s2_now = bool(tr.failure_curr.in_stage2) if tr.failure_curr is not None else (it / max(args.iters, 1) >= float(args.stage2_start_frac))
            cur_ex_it = (
                int(args.exam_every_iters_stage2)
                if (in_s2_now and int(args.exam_every_iters_stage2) > 0)
                else int(args.exam_every_iters)
            )
            iter_exam_due = (
                (last_exam_iter is None and it >= ex_s0)
                or (last_exam_iter is not None and it >= (last_exam_iter + cur_ex_it))
            )

        if (it % 10 != 0) and (it != 1) and (it != args.iters) and (not hit_ck_iter) and (not iter_exam_due) and (not hit_mid_iter) and (not hit_s2_iter):
            continue
        torch.cuda.synchronize()
        now = time.perf_counter()
        dt_blk = now - last_t
        train_wall_s += dt_blk
        ms_it = 1000.0 * dt_blk / max(it - last_it, 1)
        last_t = now
        last_it = it

        if tr.reset_push > 0.0 and reset_push_activated and tr.reset_push_ramp_iters > 0 and reset_push_act_iter is not None:
            if it <= reset_push_act_iter + tr.reset_push_ramp_iters + 10:
                tr.update_reset_push_scale(it, reset_push_act_iter)

        if tr.failure_curr is not None:
            tr.failure_curr.update_schedule(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
            tr.failure_curr.refresh_caches(it)
        if tr.oracle_mgr is not None:
            tr.oracle_mgr.update_schedule(
                wall_s=train_wall_s,
                current_iter=it,
                total_iters=args.iters,
                stage2_start_frac=float(args.stage2_start_frac),
                stage2_start_iter=(tr.failure_curr.stage2_start_iter if tr.failure_curr is not None else int(getattr(args, "stage2_start_iter", -1))),
                stage2_ramp_iters=(tr.failure_curr.stage2_ramp_iters if tr.failure_curr is not None else int(getattr(args, "stage2_ramp_iters", -1))),
                total_wall_s=tr.total_wall_s,
            )

        # Periodic Real-Physics Incremental Exam
        if use_iter_exam:
            exam_enabled = int(args.exam_every_iters) > 0
            exam_due = iter_exam_due and (it < args.iters)
        else:
            exam_enabled = float(args.exam_every_s) > 0.0
            cur_exam_every_s = (
                tr.failure_curr.current_exam_every_s(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
                if tr.failure_curr is not None
                else float(args.exam_every_s)
            )
            exam_due = (
                (last_exam_wall_s is None and train_wall_s >= float(args.exam_start_s))
                or (last_exam_wall_s is not None and train_wall_s >= (last_exam_wall_s + cur_exam_every_s))
            )
        if (
            exam_enabled
            and tr.exam_runner is not None
            and (tr.failure_curr is not None or tr.oracle_mgr is not None)
            and exam_due
            and (max_wall_lim is None or (float(max_wall_lim) - train_wall_s) > 35.0)
        ):
            exam_round += 1
            ex = tr.exam_runner.run_exam(
                tr.actor_mod,
                tr.actor_obs_norm,
                carry_bank=(tr.failure_curr.carry_bank if tr.failure_curr is not None else None),
                oracle_pool=(tr.oracle_mgr.pool if tr.oracle_mgr is not None else None),
                fast_actor=tr.fast_actor,
            )
            ex_st = (
                tr.failure_curr.observe_exam(
                    ex["bin_peak"], ex["clip_risk"], ex["clip_body_peak"], ex["peak_frame"],
                    fail_frame=ex["fail_frame"],
                    swept_this_round=ex.get("swept_this_round"),
                    clip_ori_bad_steps=ex.get("clip_ori_bad_steps"),
                    ori_bad_thresh=int(getattr(args, "exam_ori_bad_thresh", 10)),
                    track_ori_bad=bool(getattr(args, "exam_track_ori_bad", False)),
                    risk_thresh=float(args.exam_risk_thresh),
                    fall_boost=float(args.exam_fall_boost),
                )
                if tr.failure_curr is not None
                else None
            )
            if tr.failure_curr is not None:
                s2_rf_thr = int(getattr(args, "stage2_real_falls_thresh", -1))
                est_real_falls = int(ex_st.get("n_real_falls", 999999)) if ex_st is not None else 999999
                if ex_st is not None and ex["exam_round"] == 0 and 0 < int(ex["n_swept_clips"]) < int(tr.task.n_clips):
                    est_real_falls = int(round(est_real_falls * (float(tr.task.n_clips) / float(ex["n_swept_clips"]))))
                if (
                    s2_rf_thr >= 0
                    and ex_st is not None
                    and (not tr.failure_curr.in_stage2)
                    and est_real_falls <= s2_rf_thr
                ):
                    if tr.failure_curr.trigger_stage2_now(it):
                        tr.failure_curr.update_schedule(wall_s=train_wall_s, current_iter=it, total_iters=args.iters)
                        print(
                            f"[MimicDuo] Online Stage-2 triggered @ it={it} wall={train_wall_s:.1f}s "
                            f"(real_falls={ex_st['n_real_falls']} <= {s2_rf_thr})",
                            flush=True,
                        )
                        if tr.actor_fail_penalty > 0.0 and (not actor_fail_activated):
                            tr._actor_fail_P_t.fill_(float(tr.actor_fail_penalty))
                            actor_fail_activated = True
                tr.failure_curr.refresh_caches(it)
            if tr.ema_stream is not None and float(args.ema_stream_priority_mix) > 0.0:
                tr.ema_stream.set_clip_priority(ex["clip_risk"], float(args.ema_stream_priority_mix))
            now_ex = time.perf_counter()
            train_wall_s += now_ex - last_t
            last_t = now_ex
            last_exam_wall_s = train_wall_s
            last_exam_iter = it
            ex_msg = (
                f"[MimicDuo-EXAM #{exam_round:2d} @ wall={train_wall_s:6.1f}s ({ex['exam_s']:.1f}s)]"
                f" uniq_round={ex.get('unique_swept_this_round', ex['n_swept_clips'])}/{tr.task.n_clips}"
                f" cum_cov={ex.get('cumulative_unique_coverage', ex['n_swept_clips'])}/{tr.task.n_clips}"
                f" mirror_reexam={int(ex.get('reexam_include_mirror', True))}"
            )
            if ex_st is not None:
                ex_msg += (
                    f" front={ex_st.get('n_frontier_clips', 0)}"
                    f" fail_risk={ex_st['n_fail_risk']} real_falls={ex_st['n_real_falls']}"
                    f" cand_bins={ex_st['n_cand_bins']} rev_bins={ex_st['n_review_bins']}"
                    f" grad={ex_st['n_graduated']} rf_only={int(ex_st.get('real_falls_only_active', False))}"
                )
                if bool(getattr(args, "exam_track_ori_bad", False)):
                    ex_msg += f" ori_bad={ex_st.get('n_ori_bad_clips', 0)}"
            if tr.oracle_mgr is not None:
                ex_msg += f" oracle_push=+{ex.get('oracle_hard_pushed', 0)}H/+{ex.get('oracle_carry_pushed', 0)}C"
            print(ex_msg, flush=True)

        if hit_mid_iter:
            mid_switched = True
            mid_h = int(getattr(args, "mid_horizon", 0)) or tr.h
            mid_vu = int(getattr(args, "mid_v_updates", 0))
            recap_mid_s = tr.switch_stage2_physics(
                args.g1_dt, args.g1_substeps, args.g1_max_iters,
                new_horizon=mid_h, new_v_updates=mid_vu,
            )
            print(
                f"[MimicDuo] Mid-Stage switch @ it={it} wall={train_wall_s:.1f}s "
                f"-> H={tr.h} vU={tr.v_updates} (recap={recap_mid_s:.2f}s)",
                flush=True,
            )
            last_t = time.perf_counter()

        if (not stage2_switched) and (
            (float(args.stage2_wall_s) > 0.0 and train_wall_s >= float(args.stage2_wall_s))
            or hit_s2_iter
        ):
            stage2_switched = True
            s2_vu = tr.v_updates_target if tr.v_updates != tr.v_updates_target else 0
            recap_s = tr.switch_stage2_physics(
                args.g1_dt, args.g1_substeps, args.g1_max_iters,
                new_horizon=int(args.stage2_horizon), new_v_updates=s2_vu,
            )
            print(
                f"[MimicDuo] Stage-2 switch @ it={it} wall={train_wall_s:.1f}s "
                f"-> H={tr.h} vU={tr.v_updates} (recap={recap_s:.2f}s)",
                flush=True,
            )
            last_t = time.perf_counter()

        hit_ck_wall = (next_ck_idx < len(ckpt_sched)) and (train_wall_s >= ckpt_sched[next_ck_idx][0])
        hit_max = (max_wall_lim is not None) and (train_wall_s >= float(max_wall_lim))
        do_log = hit_ck_wall or hit_ck_iter or hit_max or (it % args.log_every == 0) or (it == 1) or (it == args.iters)

        if do_log:
            m = tr.read_metrics()
            peak_vram_gb = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
            rec: dict[str, Any] = {
                "iter": it,
                "updates": tr.critic_updates,
                "actor_updates": tr.actor_updates,
                "env_steps": tr.env_steps,
                "wall_s": round(train_wall_s, 2),
                "train_wall_s": round(train_wall_s, 2),
                "compile_s": round(cap_s, 3),
                "peak_vram_gb": peak_vram_gb,
                "total_wall_s": round(time.perf_counter() - total_start, 2),
                "ms_per_iter": round(ms_it, 2),
            }
            rec.update(m)
            log_f.write(json.dumps(rec) + "\n")
            print(
                f"[mimicduo] it={it:5d} aUpd={tr.actor_updates:5d} vUpd={tr.critic_updates:6d} steps={tr.env_steps/1e6:6.2f}M "
                f"wall={train_wall_s:6.1f}s ({ms_it:5.1f}ms/it) rew={rec['rew_mean']:.3f} v={rec['v_mean']:.3f} "
                f"a={rec['alpha']:.4f} vl={rec['v_loss']:.3f} |gPhys|={rec['phys_gnorm']:.3f} "
                f"pv={rec['phys_valid_frac']:.2f} sc={rec['sc_cost']:.3f} vram={peak_vram_gb:.2f}GB",
                flush=True,
            )

        if hit_ck_iter:
            ck_p, ck_done_ep = tr.save_checkpoint(
                out_dir / "ckpt" / f"ckpt_{it:06d}.pt",
                it_num=it, train_wall_s=train_wall_s, compile_s=cap_s, compact=True,
                process_start_epoch=process_start_epoch,
            )
            e2e_ck_s = ck_done_ep - process_start_epoch
            _log_wc_event(
                "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                iter=int(it), pure_train_s=round(train_wall_s, 3),
                process_to_ckpt_s=round(e2e_ck_s, 3),
            )
            print(
                f"[MimicDuo] saved iter ckpt {ck_p.name} @ it={it} wall={train_wall_s:.1f}s e2e={e2e_ck_s:.1f}s",
                flush=True,
            )
            last_t = time.perf_counter()

        if hit_ck_wall:
            while next_ck_idx < len(ckpt_sched) and train_wall_s >= ckpt_sched[next_ck_idx][0]:
                tag_ck = ckpt_sched[next_ck_idx][1]
                ck_p, ck_done_ep = tr.save_checkpoint(
                    out_dir / "ckpt" / f"{tag_ck}.pt",
                    it_num=it, train_wall_s=train_wall_s, compile_s=cap_s, compact=True,
                    process_start_epoch=process_start_epoch,
                )
                e2e_ck_s = ck_done_ep - process_start_epoch
                _log_wc_event(
                    "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                    iter=int(it), pure_train_s=round(train_wall_s, 3),
                    process_to_ckpt_s=round(e2e_ck_s, 3),
                )
                print(
                    f"[MimicDuo] saved wall-clock ckpt {tag_ck}.pt @ wall={train_wall_s:.1f}s "
                    f"e2e={e2e_ck_s:.1f}s it={it}",
                    flush=True,
                )
                next_ck_idx += 1
            last_t = time.perf_counter()
        elif args.ckpt_every > 0 and (it % args.ckpt_every == 0):
            ck_p, ck_done_ep = tr.save_checkpoint(
                out_dir / "ckpt" / f"it_{it:06d}.pt",
                it_num=it, train_wall_s=train_wall_s, compile_s=cap_s,
                process_start_epoch=process_start_epoch,
            )
            _log_wc_event(
                "checkpoint_saved", epoch_s=ck_done_ep, ckpt=ck_p.name,
                iter=int(it), pure_train_s=round(train_wall_s, 3),
                process_to_ckpt_s=round(ck_done_ep - process_start_epoch, 3),
            )
            last_t = time.perf_counter()

        hit_e2e = (float(args.max_e2e_mins) > 0.0) and ((time.time() - process_start_epoch) >= float(args.max_e2e_mins) * 60.0)
        if hit_max or hit_e2e:
            break

    torch.cuda.synchronize()
    fin_p, fin_done_ep = tr.save_checkpoint(
        out_dir / "ckpt" / "final.pt",
        it_num=final_it, train_wall_s=train_wall_s, compile_s=cap_s,
        process_start_epoch=process_start_epoch,
    )
    _log_wc_event(
        "checkpoint_saved", epoch_s=fin_done_ep, ckpt=fin_p.name,
        iter=int(final_it), pure_train_s=round(train_wall_s, 3),
        process_to_ckpt_s=round(fin_done_ep - process_start_epoch, 3),
    )
    _log_wc_event("train_done", epoch_s=fin_done_ep, iter=int(final_it), pure_train_s=round(train_wall_s, 3))
    run_cfg["train_wall_s"] = round(train_wall_s, 3)
    run_cfg["total_process_e2e_s"] = round(fin_done_ep - process_start_epoch, 3)
    run_cfg["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(tr.device) / 1e9, 3)
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2) + "\n")
    log_f.close()
    (out_dir / "DONE").write_text("done\n")


if __name__ == "__main__":
    main()
