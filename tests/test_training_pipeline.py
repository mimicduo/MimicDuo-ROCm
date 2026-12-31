"""Unit, Parity, Launcher & Regression Test Suite for the Canonical MimicDuo Training & Eval Pipeline.

Covers:
  1. Zero-copy raw mmap BONES dir + REAL multi-chunk async double-buffered pinned-DMA H2D transfer
     (asserts async thread started, >= 3 chunks / buffer reuse, non-divisible partial tail, bit-exact parity)
     + curriculum cache parity.
  2. Real name-based mirror-pair sharding (`build_mirror_clip_groups`) on out-of-order catalogs with
     singletons & odd/even cross-shard boundaries (`0` split pairs, 4-round 100% union, per-round unique &
     cumulative coverage, `reexam_include_mirror`, `legacy_idx_shard`).
  3. `swept_this_round` gating in `observe_exam` (unswept clips & unselected real falls outside top-k NEVER
     exit review pool in both early & late branches) + opt-in SO(3) root orientation exceedance
     (`ori_bad_steps > 10` at `> 57 deg`) detection in Triton exam kernels & `observe_exam`.
  4. Unified compact-JSON `names_sha256`, explicit prior-table path precedence, fail-fast rejection of
     missing/stale/same-count-reordered prior tables & `curr_cache`, `prepare_fast_cache` `--allow-no-priors`
     stale cleanup, and `BONES_PT`/`MMAP_DIR` launcher prior-table guard.
  5. Stateless deterministic per-clip paired push perturbations (`mimicduo.data.push_table`) bit-exact
     invariance across `num_envs`, scheduling order, and early terminations.
  6. Stratified exam `first_frac=0.25`, `_ExamSymFastActor` exact Sym-Hadamard BF16 parity vs PyTorch
     FP32 `FlashSACActor`, and `FlatGSACPack.current_lr()` observability.
  7. Canonical `configs/train.sh` CLI argument parsing (`--iters 35000`, `PRIOR_TABLES` / `TIER1_TABLES`,
     `UV_RUN` invocation) and `--method mimicduo` / CLI alias checks across evaluation & utility scripts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mimicduo.curriculum.exam import (
    COS_HALF_STRICT_ORI,
    BonesFastExam,
    _ExamSymFastActor,
    _exam_collect_fin_kernel,
    _exam_step_bookkeeping_kernel,
    build_mirror_clip_groups,
)
from mimicduo.curriculum.failure_curriculum import BonesFailureCurriculum, save_curriculum_cache
from mimicduo.data.bones_motion import (
    BONES_REF_COLS,
    BonesMotionLibGPU,
    compute_legacy_names_sha256,
    compute_names_sha256,
    export_bones_mmap_dir,
)
from mimicduo.data.push_table import generate_clip_push_table, lookup_clip_push
from mimicduo.nn.fast_nets import FastActor, FastRunningNorm
from mimicduo.nn.networks import FlashSACActor
from mimicduo.nn.sym import build_aobs_map
from mimicduo.train.config import build_argparser, resolve_tier1_tables_path
from scripts.prepare_fast_cache import prepare_fast_cache


def _make_synthetic_bones_pt(
    path: Path,
    n_pairs: int = 32,
    clip_len: int = 120,
    *,
    names_override: list[str] | None = None,
    lengths_override: list[int] | None = None,
) -> Path:
    rng = np.random.default_rng(1234)
    if names_override is not None:
        names = list(names_override)
    else:
        names = []
        for i in range(n_pairs):
            names.append(f"clip_{i:04d}")
            names.append(f"clip_{i:04d}_M")
    if lengths_override is not None:
        lengths = list(lengths_override)
        assert len(lengths) == len(names)
    else:
        lengths = [int(clip_len)] * len(names)
    starts: list[int] = []
    cur = 0
    for ln in lengths:
        starts.append(cur)
        cur += ln
    ref = rng.standard_normal((cur, BONES_REF_COLS)).astype(np.float16)
    ref[:, 3] = np.float16(1.0)
    ref[:, 4:7] = np.float16(0.0)
    ref[:, 2] = np.float16(0.78)
    torch.save({"ref": torch.from_numpy(ref), "names": names, "starts": starts, "lengths": lengths}, path)
    return path


def _make_synthetic_tier1_pt(path: Path, names: list[str], *, sha_override: str | None = None) -> Path:
    n_clips = len(names)
    payload = {
        "format": "mimicduo_tier1_tables_v1",
        "n_clips": int(n_clips),
        "names_sha256": compute_names_sha256(names) if sha_override is None else sha_override,
        "mom_off": torch.tensor([0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.int32),
        "mom_clip": torch.tensor([0], dtype=torch.int32),
        "mom_first": torch.tensor([0], dtype=torch.int32),
        "mom_last": torch.tensor([10], dtype=torch.int32),
        "mom_active_kinds": torch.tensor([0], dtype=torch.int32),
        "post_off": torch.tensor([0, 1], dtype=torch.int32),
        "post_clip": torch.tensor([0], dtype=torch.int32),
        "post_first": torch.tensor([0], dtype=torch.int32),
        "post_last": torch.tensor([10], dtype=torch.int32),
        "post_raw_ids": torch.tensor([0], dtype=torch.int32),
    }
    torch.save(payload, path)
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v31_cut1_mmap_async_h2d_and_curriculum_cache_bit_exact(tmp_path: Path) -> None:
    """Exercise REAL multi-chunk double-buffered pinned-DMA async thread + partial tail chunk."""
    dev = torch.device("cuda:0")
    names: list[str] = []
    for i in range(15):
        names.extend([f"clip_{i:04d}", f"clip_{i:04d}_M"])
    lengths = [118] * 29 + [115]  # 29*118 + 115 = 3537 frames
    assert sum(lengths) == 3537

    pt_path = _make_synthetic_bones_pt(tmp_path / "synth_bones.pt", names_override=names, lengths_override=lengths)
    mmap_dir = export_bones_mmap_dir(pt_path, tmp_path / "bones_mmap")

    expected_sha = hashlib.sha256(json.dumps(names, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert compute_names_sha256(names) == expected_sha

    lib_pt = BonesMotionLibGPU(pt_path, device=dev, async_ref_h2d=False)
    assert lib_pt._last_async_used is False
    assert lib_pt._last_async_thread_started is False

    lib_mm = BonesMotionLibGPU(
        mmap_dir,
        device=dev,
        async_ref_h2d=True,
        async_min_frames=100,
        async_chunk_frames=1000,
    )
    lib_mm.wait_ref_ready()

    assert lib_mm._last_async_used is True
    assert lib_mm._last_async_thread_started is True
    assert lib_mm._last_async_chunks == 4
    assert lib_mm._last_async_buffer_reuses == 2
    assert lib_mm._last_async_tail_rows == 537

    assert torch.equal(lib_pt.ref, lib_mm.ref)
    assert torch.equal(lib_pt.starts_i32, lib_mm.starts_i32)
    assert torch.equal(lib_pt.lengths_i32, lib_mm.lengths_i32)
    assert torch.equal(lib_pt.clip_id_i32, lib_mm.clip_id_i32)
    assert torch.equal(lib_pt.last_i32, lib_mm.last_i32)
    assert torch.equal(lib_pt.bin_start_i32, lib_mm.bin_start_i32)
    assert torch.equal(lib_pt.bin_valid_len_i32, lib_mm.bin_valid_len_i32)
    assert lib_pt.names_sha256 == lib_mm.names_sha256 == expected_sha

    cache_p = save_curriculum_cache(lib_mm, mmap_dir / "curr_cache_seed7.pt", seed=7, clusters=1024, iters=12)
    assert cache_p.is_file()
    curr_fresh = BonesFailureCurriculum(lib_pt, num_envs=64, max_episode_steps=200, seed=7)
    curr_cached = BonesFailureCurriculum(lib_mm, num_envs=64, max_episode_steps=200, seed=7)

    assert curr_fresh.n_clusters == curr_cached.n_clusters
    assert curr_fresh.n_mirror_pairs == curr_cached.n_mirror_pairs == 15
    assert torch.equal(curr_fresh.cluster_offset, curr_cached.cluster_offset)
    assert torch.equal(curr_fresh.cluster_size, curr_cached.cluster_size)
    assert torch.equal(curr_fresh.cluster_order, curr_cached.cluster_order)
    assert torch.equal(curr_fresh.mirror_bin, curr_cached.mirror_bin)
    assert torch.equal(curr_fresh.mirror_has, curr_cached.mirror_has)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix41_name_based_mirror_sharding_out_of_order_and_singletons() -> None:
    """Out-of-order mirrors, singletons, odd/even cross-shard boundaries -> 0 split pairs & 100% union."""
    dev = torch.device("cuda:0")
    names = [
        "singleton_head_0",
        "flip_360_001__A415",
        "flip_360_001__A415_M",
        "flip_360_002__A416_M",
        "flip_360_002__A416",
        "distant_clip_A",
        "singleton_mid_1",
        "walk_001",
        "walk_001_M",
        "jump_001",
        "jump_001_M",
        "run_001",
        "run_001_M",
        "singleton_tail_2",
        "distant_clip_A_M",
        "kick_001",
        "kick_001_M",
        "backflip_001",
        "backflip_001_M",
        "cartwheel_001",
        "cartwheel_001_M",
        "vault_001",
        "vault_001_M",
    ]
    n_clips = len(names)
    idx_map = {n: i for i, n in enumerate(names)}
    real_pairs = [(idx_map[n[:-2]], i) for i, n in enumerate(names) if n.endswith("_M") and n[:-2] in idx_map]
    assert len(real_pairs) == 10

    legacy_splits = sum(1 for a, b in real_pairs if ((a // 2) % 4) != ((b // 2) % 4))
    assert legacy_splits > 0

    groups, gid, twin = build_mirror_clip_groups(names)
    assert len(groups) == 10 + 3
    assert sum(1 for a, b in real_pairs if (gid[a] % 4) != (gid[b] % 4)) == 0
    for a, b in real_pairs:
        assert twin[a] == b and twin[b] == a
    for s_nm in ("singleton_head_0", "singleton_mid_1", "singleton_tail_2"):
        si = idx_map[s_nm]
        assert twin[si] == si

    def _make_exam_stub(*, reexam_include_mirror: bool = True, legacy_idx_shard: bool = False) -> BonesFastExam:
        ex_obj = object.__new__(BonesFastExam)
        ex_obj.device = dev
        ex_obj.lib = SimpleNamespace(
            device=dev,
            n_clips=n_clips,
            n_bins=n_clips * 2,
            names=names,
            starts_i32=torch.zeros((n_clips,), dtype=torch.int32, device=dev),
        )
        ex_obj.incremental = True
        ex_obj.near_thresh = 0.35
        ex_obj.rot_period = 8
        ex_obj.first_frac = 0.25
        ex_obj.first_k_slices = 4
        ex_obj.reexam_include_mirror = reexam_include_mirror
        ex_obj.legacy_idx_shard = legacy_idx_shard
        ex_obj.exam_round = 0
        ex_obj.clip_danger_ratio = torch.full((n_clips,), -1.0, dtype=torch.float32, device=dev)
        ex_obj.clip_seen = torch.zeros((n_clips,), dtype=torch.bool, device=dev)
        ex_obj._clip_group_id = None
        ex_obj._clip_twin = None
        return ex_obj

    ex = _make_exam_stub(reexam_include_mirror=True, legacy_idx_shard=False)
    covered: set[int] = set()
    sum_round_sweeps = 0
    for r in range(4):
        todo, is_inc = ex.select_clips_for_round(r)
        assert is_inc == (r > 0)
        t_set = set(todo.cpu().tolist())
        for a, b in real_pairs:
            assert (a in t_set) == (b in t_set), f"Round {r} split mirror pair ({names[a]}, {names[b]})!"
        if r == 0:
            r0_pair = next((a, b) for a, b in real_pairs if a in t_set)
            ex.clip_danger_ratio[r0_pair[0]] = 0.90
            flagged_a, flagged_b = r0_pair
        else:
            assert flagged_a in t_set and flagged_b in t_set
        ex.clip_seen[todo] = True
        sum_round_sweeps += len(t_set)
        covered.update(t_set)
        assert int(ex.clip_seen.sum().item()) == len(covered)
    assert covered == set(range(n_clips))
    assert sum_round_sweeps > n_clips

    ex_nomir = _make_exam_stub(reexam_include_mirror=False, legacy_idx_shard=False)
    todo0, _ = ex_nomir.select_clips_for_round(0)
    t0_set = set(todo0.cpu().tolist())
    r0_pair = next((a, b) for a, b in real_pairs if a in t0_set)
    ex_nomir.clip_danger_ratio[r0_pair[0]] = 0.90
    ex_nomir.clip_seen[todo0] = True
    todo1, _ = ex_nomir.select_clips_for_round(1)
    t1_set = set(todo1.cpu().tolist())
    assert r0_pair[0] in t1_set and r0_pair[1] not in t1_set

    ex_leg = _make_exam_stub(reexam_include_mirror=False, legacy_idx_shard=True)
    todo_leg0, _ = ex_leg.select_clips_for_round(0)
    leg0_set = set(todo_leg0.cpu().tolist())
    assert idx_map["flip_360_001__A415"] in leg0_set and idx_map["flip_360_001__A415_M"] not in leg0_set


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix42_swept_mask_and_optin_so3_ori_bad_tracking() -> None:
    """Unswept clips & unselected top-k falls NEVER graduate; opt-in SO(3) >57 deg flags review even in rf_only."""
    dev = torch.device("cuda:0")
    n_clips = 8
    n_bins = 16
    bin_clip = torch.arange(n_bins, dtype=torch.int32, device=dev) // 2

    def _make_curr_stub(real_falls_only: bool, top_k: int = 0) -> BonesFailureCurriculum:
        curr = object.__new__(BonesFailureCurriculum)
        curr.device = dev
        curr.n_clips = n_clips
        curr.n_bins = n_bins
        curr.exam_count = 0
        curr.real_falls_only = real_falls_only
        curr.stage2_real_falls_only = real_falls_only
        curr.in_stage2 = real_falls_only
        curr.real_fall_top_k = top_k
        curr.real_fall_fallback_top_k = 4
        curr.real_fall_mirror_twins = False
        curr.rv_levels = 2
        curr.review_recent = 3
        curr.recent_flags = []
        curr.nonempty = torch.ones((n_bins,), dtype=torch.bool, device=dev)
        curr.bin_clip = bin_clip
        curr.bin_start = torch.arange(n_bins, dtype=torch.int32, device=dev) * 50
        curr.bin_valid_len = torch.full((n_bins,), 50, dtype=torch.int32, device=dev)
        curr.mirror_bin = torch.arange(n_bins, dtype=torch.int64, device=dev)
        curr.mirror_has = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
        curr.failures = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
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
        return curr

    curr_late = _make_curr_stub(real_falls_only=True, top_k=1)
    for c in (0, 1, 2, 3, 4):
        curr_late.rv_member[2 * c] = True
        curr_late.rv_level[2 * c] = 2.0
    curr_late.clip_fail_frame[0] = 42

    bin_peak = torch.zeros((n_bins,), dtype=torch.float32, device=dev)
    clip_risk = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.05, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    clip_body = torch.tensor([0.0, 0.0, 0.50, 0.10, 0.01, 0.0, 0.0, 0.0], dtype=torch.float32, device=dev)
    peak_frame = curr_late.lib.starts_i32 + 10
    swept = torch.tensor([False, True, True, True, True, False, False, False], dtype=torch.bool, device=dev)
    ori_bad = torch.tensor([0, 0, 0, 0, 37, 0, 0, 0], dtype=torch.int32, device=dev)

    st = curr_late.observe_exam(
        bin_peak, clip_risk, clip_body, peak_frame,
        swept_this_round=swept, clip_ori_bad_steps=ori_bad,
        ori_bad_thresh=10, track_ori_bad=True,
    )
    assert st["n_graduated"] == 1
    assert st["n_ori_bad_clips"] == 1
    assert bool(curr_late.rv_member[0].item()) is True
    assert int(curr_late.clip_fail_frame[0].item()) == 42
    assert bool(curr_late.rv_member[2].item()) is False
    assert bool(curr_late.rv_member[4].item()) is True
    assert bool(curr_late.rv_member[6].item()) is True
    assert bool(curr_late.rv_member[8].item()) is True
    assert bool(curr_late.exam_real_fall_flag[8].item()) is True

    curr_early = _make_curr_stub(real_falls_only=False)
    for c in (0, 1):
        curr_early.rv_member[2 * c] = True
        curr_early.rv_level[2 * c] = 2.0
    st_e = curr_early.observe_exam(
        bin_peak,
        torch.zeros((n_clips,), dtype=torch.float32, device=dev),
        torch.zeros((n_clips,), dtype=torch.float32, device=dev),
        peak_frame,
        swept_this_round=torch.tensor([False, True, False, False, False, False, False, False], dtype=torch.bool, device=dev),
        clip_ori_bad_steps=ori_bad,
        track_ori_bad=False,
    )
    assert st_e["n_ori_bad_clips"] == 0
    assert st_e["n_graduated"] == 1
    assert bool(curr_early.rv_member[0].item()) is True
    assert bool(curr_early.rv_member[2].item()) is False

    # Real GPU Triton exam bookkeeping + collect kernels detect yaw-flipped (>57 deg) SO(3) exceedance
    W = 2
    step_idx_t = torch.zeros((1,), dtype=torch.int32, device=dev)
    q_n = torch.zeros((W, 36), dtype=torch.float32, device=dev)
    q_n[:, 2] = 0.78
    q_n[0, 5] = 1.0  # 180 deg yaw flip
    q_n[1, 6] = 1.0  # identity
    ref_qp = torch.zeros((W, 36), dtype=torch.float32, device=dev)
    ref_qp[:, 2] = 0.78
    ref_qp[:, 6] = 1.0
    v_n = torch.zeros((W, 35), dtype=torch.float32, device=dev)
    ws_n = torch.zeros((W, 35), dtype=torch.float32, device=dev)
    a_nm = torch.zeros((W, 29), dtype=torch.float32, device=dev)
    xpos_n = torch.zeros((W, 32, 3), dtype=torch.float32, device=dev)
    prop_n = torch.zeros((W, 93), dtype=torch.float32, device=dev)
    anc_n = torch.zeros((W, 9), dtype=torch.float32, device=dev)
    gl_n = torch.zeros((W, 68), dtype=torch.float32, device=dev)
    ref_bp = torch.zeros((W, 14, 3), dtype=torch.float32, device=dev)
    bm_lids = torch.arange(14, dtype=torch.int32, device=dev)
    f_cur = torch.tensor([0, 100], dtype=torch.int32, device=dev)
    f_next = torch.tensor([1, 101], dtype=torch.int32, device=dev)
    end_cur = torch.tensor([99, 199], dtype=torch.int32, device=dev)
    slot_clip = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    q_cur = q_n.clone()
    v_cur = v_n.clone()
    ws_cur = ws_n.clone()
    pa_cur = a_nm.clone()
    aobs_dim = 2 * 93 + 6 + 68
    aobs_buf = torch.zeros((W, aobs_dim), dtype=torch.float32, device=dev)
    speak = torch.zeros((W,), dtype=torch.float32, device=dev)
    sdanger = torch.zeros((W,), dtype=torch.float32, device=dev)
    sbody = torch.zeros((W,), dtype=torch.float32, device=dev)
    spf = torch.zeros((W,), dtype=torch.int64, device=dev)
    sff = torch.full((W,), -1, dtype=torch.int32, device=dev)
    sori = torch.zeros((W,), dtype=torch.int32, device=dev)
    done = torch.zeros((W,), dtype=torch.bool, device=dev)
    active = torch.ones((W,), dtype=torch.bool, device=dev)
    clip_id_f = torch.cat([torch.zeros((100,), dtype=torch.int32, device=dev), torch.ones((100,), dtype=torch.int32, device=dev)])
    starts_c = torch.tensor([0, 100], dtype=torch.int32, device=dev)
    cboff = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    bin_peak_ws = torch.zeros((4,), dtype=torch.float32, device=dev)
    cap_bin = torch.full((W,), -1, dtype=torch.int32, device=dev)
    carry_win = torch.full((16,), -1, dtype=torch.int32, device=dev)
    d_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
    d_f16 = torch.zeros((1,), dtype=torch.float16, device=dev)
    d_i32 = torch.zeros((1,), dtype=torch.int32, device=dev)
    d_i64 = torch.zeros((1,), dtype=torch.int64, device=dev)
    d_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)

    for step_i in range(15):
        step_idx_t.fill_(step_i)
        f_cur.copy_(torch.tensor([step_i, 100 + step_i], dtype=torch.int32, device=dev))
        f_next.copy_(torch.tensor([step_i + 1, 101 + step_i], dtype=torch.int32, device=dev))
        _exam_step_bookkeeping_kernel[(W,)](
            step_idx_t, q_n, v_n, ws_n, a_nm, xpos_n, prop_n, anc_n, gl_n, ref_qp, ref_bp, bm_lids,
            f_cur, f_next, end_cur, slot_clip, q_cur, v_cur, ws_cur, pa_cur, aobs_buf,
            speak, sdanger, sbody, spf, sff, sori, done.view(torch.uint8), active.view(torch.uint8),
            clip_id_f, starts_c, cboff, bin_peak_ws.view(torch.int32),
            cap_bin, carry_win,
            d_f32, d_f32, d_f32, d_i32, d_i32, d_u8, d_f16,
            d_i64, d_i32, d_i64, d_i32, d_f32, d_f32, d_f32, d_i32, d_i32, d_u8, d_u8, d_f16,
            d_i32, d_i32, d_i32, 0.0, 5, 25,
            H_HIST=2, HIST_DIM=93, OBS_ORI_HIST=0, GOAL_DIM=68, AOBS_DIM=aobs_dim,
            ANC_STRIDE=9, BODY_EVERY=4, CK_STRIDE=5, CK_SLOTS=2, BIN_SIZE_C=50,
            CARRY_MASK=15, EASY_CAP=1, HARD_CAP=1, HAS_CARRY=0, HAS_ORACLE=0, USE_ORACLE_HIST=0,
            COPY_GOAL=1, TRACK_ORI_BAD=1, COS_HALF_ORI=float(COS_HALF_STRICT_ORI), BLOCK_G=128, num_warps=4,
        )

    assert float(speak[0].item()) == 0.0 and int(sff[0].item()) == -1
    assert int(sori[0].item()) == 15 and int(sori[1].item()) == 0

    clip_risk_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    clip_dang_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    clip_body_out = torch.zeros((2,), dtype=torch.float32, device=dev)
    ff_min_out = torch.full((2,), 2_000_000_000, dtype=torch.int32, device=dev)
    clip_ori_out = torch.zeros((2,), dtype=torch.int32, device=dev)
    _exam_collect_fin_kernel[(1,)](
        torch.tensor([0, 1], dtype=torch.int64, device=dev),
        slot_clip, speak, sdanger, sbody, sff, sori,
        clip_risk_out.view(torch.int32), clip_dang_out.view(torch.int32), clip_body_out.view(torch.int32),
        ff_min_out, clip_ori_out, 2, TRACK_ORI_BAD=1, BLOCK=256, num_warps=4,
    )
    assert int(clip_ori_out[0].item()) == 15 and int(clip_ori_out[1].item()) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_issue4_fix61_tier1_cache_precedence_and_strict_order_validation(tmp_path: Path) -> None:
    """Explicit --tier1-tables precedence, same-count reordered table/cache rejection, & launcher guards."""
    dev = torch.device("cuda:0")
    names = [f"motion_{i:02d}{s}" for i in range(6) for s in ("", "_M")]
    pt_path = _make_synthetic_bones_pt(tmp_path / "bones.pt", names_override=names, clip_len=60)
    mmap_dir = export_bones_mmap_dir(pt_path, tmp_path / "mmap")
    lib_mm = BonesMotionLibGPU(mmap_dir, device=dev, async_ref_h2d=False)

    cached_t1 = _make_synthetic_tier1_pt(mmap_dir / "tier1_tables.pt", names)
    explicit_t1 = _make_synthetic_tier1_pt(tmp_path / "explicit_tier1.pt", names)
    resolved = resolve_tier1_tables_path(str(explicit_t1), mmap_dir, shares_active=True)
    assert Path(resolved).resolve() == explicit_t1.resolve()

    assert Path(resolve_tier1_tables_path(None, mmap_dir, shares_active=True)).resolve() == cached_t1.resolve()
    with pytest.raises(FileNotFoundError):
        resolve_tier1_tables_path(str(tmp_path / "does_not_exist.pt"), mmap_dir, shares_active=True)
    empty_dir = tmp_path / "empty_mmap"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        resolve_tier1_tables_path(None, empty_dir, shares_active=True)

    curr_ok = BonesFailureCurriculum(
        lib_mm, num_envs=32, max_episode_steps=100, seed=0,
        tier1_tables_pt=str(explicit_t1), tier1_moments_share=0.30,
    )
    assert curr_ok.has_tier1 is True

    reordered_names = list(names)
    reordered_names[0], reordered_names[1] = reordered_names[1], reordered_names[0]
    reordered_t1 = _make_synthetic_tier1_pt(tmp_path / "reordered_tier1.pt", reordered_names)
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(reordered_t1), tier1_moments_share=0.30,
        )

    with pytest.raises(FileNotFoundError):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(tmp_path / "missing_t1.pt"), tier1_moments_share=0.30,
        )
    with pytest.raises(ValueError, match="tier1_tables_pt was not provided"):
        BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=None, tier1_moments_share=0.30,
        )

    leg_no_nl, _ = compute_legacy_names_sha256(names)
    legacy_t1 = _make_synthetic_tier1_pt(tmp_path / "legacy_tier1.pt", names, sha_override=leg_no_nl)
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        curr_leg = BonesFailureCurriculum(
            lib_mm, num_envs=32, max_episode_steps=100, seed=0,
            tier1_tables_pt=str(legacy_t1), tier1_moments_share=0.30,
        )
        assert curr_leg.has_tier1 is True
        assert any(issubclass(w.category, DeprecationWarning) for w in wrec)

    cc_path = save_curriculum_cache(lib_mm, tmp_path / "curr_cache_stale.pt", seed=0, clusters=1024, iters=12)
    cc_data = torch.load(cc_path, map_location="cpu", weights_only=False)
    cc_data["names_sha256"] = compute_names_sha256(reordered_names)
    torch.save(cc_data, cc_path)
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        BonesFailureCurriculum(lib_mm, num_envs=32, max_episode_steps=100, seed=0, curriculum_cache_pt=str(cc_path))
    with pytest.raises(FileNotFoundError):
        BonesFailureCurriculum(lib_mm, num_envs=32, max_episode_steps=100, seed=0, curriculum_cache_pt=str(tmp_path / "no_cc.pt"))

    prep_out = tmp_path / "prep_cache"
    with pytest.raises(FileNotFoundError):
        prepare_fast_cache(pt_path, prep_out, prior_tables=None, allow_no_priors=False, seeds=[0], device="cuda:0")
    with pytest.raises(ValueError, match="names_sha256 mismatch"):
        prepare_fast_cache(pt_path, prep_out, prior_tables=reordered_t1, allow_no_priors=False, seeds=[0], device="cuda:0")
    prepare_fast_cache(pt_path, prep_out, prior_tables=explicit_t1, allow_no_priors=False, seeds=[0], device="cuda:0")
    assert (prep_out / "tier1_tables.pt").is_file()
    prepare_fast_cache(pt_path, prep_out, prior_tables=None, allow_no_priors=True, seeds=[0], device="cuda:0")
    assert not (prep_out / "tier1_tables.pt").is_file()

    env = dict(os.environ)
    for k in ("MMAP_DIR", "PRIOR_TABLES", "TIER1_TABLES", "ALLOW_NO_PRIORS", "ALLOW_NO_TIER1"):
        env.pop(k, None)
    env["BONES_PT"] = str(pt_path)
    env["OUT_DIR"] = str(tmp_path / "launcher_out")
    res = subprocess.run(["bash", str(ROOT / "configs/train.sh")], env=env, capture_output=True, text=True)
    assert res.returncode == 2 and "PRIOR_TABLES is required" in res.stderr, (
        f"configs/train.sh should fail fast without PRIOR_TABLES: rc={res.returncode}, stderr={res.stderr}"
    )


def test_issue4_fix62_push_perturbation_paired_invariance() -> None:
    """Stateless per-(seed, clip_id, push_idx, profile) push table is bit-exact across num_envs, order, & early terms."""
    num_clips = 24
    clip_lens = [300 + (i % 5) * 125 for i in range(num_clips)]
    push_every = 125
    max_pushes = max(clip_lens) // push_every + 1

    dv_t, dw_t, sha1 = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    dv_t2, dw_t2, sha2 = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    assert sha1 == sha2 and torch.equal(dv_t, dv_t2) and torch.equal(dw_t, dw_t2)
    assert dv_t.abs().max().item() <= 1.0 + 1e-6 and dw_t.abs().max().item() <= 2.0 + 1e-6

    _, _, sha_other_seed = generate_clip_push_table(
        num_clips, max_pushes, seed=43, profile_name="strong_push", lin_mag=1.0, ang_mag=2.0
    )
    _, _, sha_light = generate_clip_push_table(
        num_clips, max_pushes, seed=42, profile_name="light_push", lin_mag=0.5, ang_mag=1.0
    )
    assert sha_other_seed != sha1 and sha_light != sha1

    def _simulate_schedule(num_envs: int, clip_order: list[int], early_term_at: dict[int, int]):
        assigned = torch.tensor(clip_order[:num_envs], dtype=torch.long)
        ep_step = torch.zeros((num_envs,), dtype=torch.long)
        nxt = num_envs
        recorded: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        while True:
            active = assigned >= 0
            if not bool(active.any().item()):
                break
            due = active & (ep_step > 0) & ((ep_step % push_every) == 0)
            if bool(due.any().item()):
                due_ids = due.nonzero(as_tuple=False).flatten()
                dv, dw = lookup_clip_push(dv_t, dw_t, assigned[due_ids], ep_step[due_ids], push_every)
                for k_i, env_i in enumerate(due_ids.tolist()):
                    recorded[(int(assigned[env_i].item()), int(ep_step[env_i].item()))] = (
                        dv[k_i].clone(), dw[k_i].clone()
                    )
            ep_step += active.long()
            for env_i in range(num_envs):
                cid = int(assigned[env_i].item())
                if cid < 0:
                    continue
                lim = min(clip_lens[cid] - 1, early_term_at.get(cid, clip_lens[cid] - 1))
                if int(ep_step[env_i].item()) >= lim:
                    if nxt < len(clip_order):
                        assigned[env_i] = clip_order[nxt]
                        ep_step[env_i] = 0
                        nxt += 1
                    else:
                        assigned[env_i] = -1
                        ep_step[env_i] = 0
        return recorded

    rec_a = _simulate_schedule(4, list(range(num_clips)), {})
    rec_b = _simulate_schedule(16, list(reversed(range(num_clips))), {c: 150 + (c % 3) * 100 for c in range(0, num_clips, 2)})

    shared_keys = set(rec_a.keys()) & set(rec_b.keys())
    assert len(shared_keys) >= 24
    for key in shared_keys:
        assert torch.equal(rec_a[key][0], rec_b[key][0])
        assert torch.equal(rec_a[key][1], rec_b[key][1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exam_stratified_first_frac_and_sym_exam_actor_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    names = [f"c_{i:03d}{s}" for i in range(80) for s in ("", "_M")]

    class _DummyLib:
        device = dev
        n_clips = 160
        n_bins = 320
        starts_i32 = torch.zeros((160,), dtype=torch.int32, device=dev)

    _DummyLib.names = names  # type: ignore[attr-defined]

    ex_obj = object.__new__(BonesFastExam)
    ex_obj.device = dev
    ex_obj.lib = _DummyLib()
    ex_obj.incremental = True
    ex_obj.near_thresh = 0.35
    ex_obj.rot_period = 8
    ex_obj.first_frac = 0.25
    ex_obj.first_k_slices = 4
    ex_obj.reexam_include_mirror = True
    ex_obj.legacy_idx_shard = False
    ex_obj.exam_round = 0
    ex_obj.clip_danger_ratio = torch.full((160,), -1.0, dtype=torch.float32, device=dev)
    ex_obj.clip_seen = torch.zeros((160,), dtype=torch.bool, device=dev)
    ex_obj._clip_group_id = None
    ex_obj._clip_twin = None

    covered = set()
    for r in range(4):
        todo, is_inc = ex_obj.select_clips_for_round(r)
        assert is_inc == (r > 0)
        t_list = todo.cpu().tolist()
        if r == 0:
            assert len(t_list) == 40
            for idx in t_list:
                assert (idx ^ 1) in t_list
            ex_obj.clip_danger_ratio[0] = 0.80
        else:
            assert 0 in t_list and 1 in t_list
        ex_obj.clip_seen[todo] = True
        covered.update(t_list)
    assert len(covered) == 160 and bool(ex_obj.clip_seen.all().item())
    todo4, is_inc4 = ex_obj.select_clips_for_round(4)
    assert is_inc4 and 0 in todo4.cpu().tolist() and 1 in todo4.cpu().tolist() and int(todo4.numel()) < 40

    obs_hist, goal_steps = 10, 8
    aobs_sym = build_aobs_map("deployable", obs_hist, goal_steps, use_pi_body=True)
    in_dim = len(aobs_sym[0])
    goal_dim = goal_steps * 68
    actor = FlashSACActor(
        num_blocks=2, input_dim=in_dim, hidden_dim=512, action_dim=29,
        norm_type="ln", emb_norm_type="rms", act="silu",
        goal_dim=goal_dim, goal_enc_dim=64, goal_enc_hidden=(512, 256),
        goal_skip_dim=3 * 68, hidden_dims=(2048, 1024, 512, 256),
        action_head_beta=1.0, device=dev,
    )
    obs_norm = FastRunningNorm(in_dim, device=dev, eps=1e-2, sym_map=aobs_sym)
    obs_norm.update(torch.randn((256, in_dim), device=dev))
    fa = FastActor(
        actor, opt_type="normuon", obs_norm=obs_norm, sym_in_map=aobs_sym,
        hoist_goal_bwd=True,
    )
    W_big = 8192
    x_big = torch.randn((W_big, in_dim), dtype=torch.float32, device=dev)

    sym_bf = _ExamSymFastActor(fa, W_big, device=dev)
    sym_bf.sync_weights(fa)

    with torch.no_grad():
        for M in (W_big, 2048, 512):
            x_n = obs_norm.apply_fwd_copy(x_big[:M]).float()
            mean_ref, _ = actor.get_mean_and_std(x_n, training=False)
            y_bf = sym_bf.forward_raw_mean(x_big[:M]).float() * actor.predictor.mean_scale + actor.predictor.mean_bias
            assert (mean_ref - y_bf).abs().mean().item() < 1.0e-2
            assert (mean_ref - y_bf).abs().max().item() < 0.1
            assert torch.nn.functional.cosine_similarity(mean_ref.flatten(), y_bf.flatten(), dim=0).item() > 0.9999

    fa.pack.step(do_renorm=False, do_polyak=False)
    torch.cuda.synchronize(dev)
    assert abs(fa.pack.current_lr() - float(fa.pack.lr_cur_t[0].item())) < 1e-9


def test_canonical_cli_defaults_launcher_and_eval_aliases(tmp_path: Path) -> None:
    """Verify CLI defaults, canonical configs/train.sh flags (--iters 35000), and eval/prior script aliases."""
    ap = build_argparser()
    args = ap.parse_args(["--out", "/tmp/test_mimicduo_cli"])
    assert args.bones_mmap_dir is None
    assert args.curriculum_cache == ""
    assert args.exam_first_frac == 1.0
    assert args.exam_reexam_mirror is True
    assert args.exam_legacy_shard is False
    assert ap.parse_args(["--out", "/tmp/t", "--exam-legacy-shard"]).exam_legacy_shard is True
    assert ap.parse_args(["--out", "/tmp/t", "--exam-legacy-idx-shard"]).exam_legacy_shard is True
    assert args.exam_track_ori_bad is False
    assert args.exam_ori_bad_thresh == 10
    assert args.mid_horizon == 0
    assert args.mid_switch_iter == 0
    assert args.early_v_updates == 0
    assert args.mid_v_updates == 0

    # Dummy UV_RUN shim capturing exact argv emitted by configs/train.sh
    shim = tmp_path / "echo_argv.sh"
    shim.write_text("#!/usr/bin/env bash\nprintf '%s\\0' \"$@\"\n")
    shim.chmod(0o755)
    dummy_pt = tmp_path / "bones.pt"
    dummy_pt.write_bytes(b"")
    dummy_priors = tmp_path / "prior_tables.pt"
    dummy_priors.write_bytes(b"")

    def _capture_train_args(extra_env: dict[str, str] | None = None) -> argparse.Namespace:
        env = dict(os.environ)
        for k in ("MMAP_DIR", "BONES_PT", "PRIOR_TABLES", "TIER1_TABLES", "ALLOW_NO_PRIORS", "ALLOW_NO_TIER1", "CKPT_ITERS"):
            env.pop(k, None)
        env["UV_RUN"] = str(shim)
        env["BONES_PT"] = str(dummy_pt)
        env["PRIOR_TABLES"] = str(dummy_priors)
        env["OUT_DIR"] = str(tmp_path / "out")
        if extra_env:
            env.update(extra_env)
        res = subprocess.run(["bash", str(ROOT / "configs/train.sh")], env=env, capture_output=True, check=True)
        raw_argv = [x.decode("utf-8") for x in res.stdout.split(b"\0") if x]
        assert raw_argv[0] == "mimicduo/train/cli.py", f"Unexpected launcher entrypoint: {raw_argv[:3]}"
        return ap.parse_args(raw_argv[1:])

    # 1. Canonical training launcher (Paper Table 4 & Table A1: 35,000 updates)
    a_can = _capture_train_args()
    assert a_can.horizon == 12 and a_can.stage2_horizon == 24 and a_can.stage2_switch_iter == 2300
    assert a_can.early_v_updates == 2 and a_can.v_updates == 3 and a_can.num_atoms == 32
    assert a_can.actor_pi_body is True and a_can.pi_skip == 3
    assert a_can.pi_muon_in is True and a_can.pi_white == 0.2 and a_can.pi_white_in_only is True
    assert a_can.lr_actor == 1.25e-3 and a_can.lr_actor_mid == 2.1e-4 and a_can.lr_decay_iters == 35000
    assert a_can.iters == 35000 and a_can.exam_first_frac == 0.25 and a_can.exam_every_iters_stage2 == 1500
    assert a_can.ckpt_iters == "3950,4000,4700,6500,15000,25000,35000"
    assert a_can.tier1_tables == str(dummy_priors) and a_can.tier1_moments_share == 0.30
    assert a_can.sc_leg_margin == 0.024 and a_can.w_q_track == 0.20 and a_can.q_track_deadzone == 0.18

    # 2. MMAP_DIR auto-discovery supports BOTH prior_tables.pt and tier1_tables.pt
    mmap_a = tmp_path / "mmap_prior"
    mmap_a.mkdir()
    (mmap_a / "prior_tables.pt").write_bytes(b"")
    a_mm = _capture_train_args({"MMAP_DIR": str(mmap_a), "PRIOR_TABLES": ""})
    assert a_mm.bones_mmap_dir == str(mmap_a) and a_mm.tier1_tables == str(mmap_a / "prior_tables.pt")

    mmap_b = tmp_path / "mmap_t1"
    mmap_b.mkdir()
    (mmap_b / "tier1_tables.pt").write_bytes(b"")
    a_mm2 = _capture_train_args({"MMAP_DIR": str(mmap_b), "PRIOR_TABLES": ""})
    assert a_mm2.bones_mmap_dir == str(mmap_b) and a_mm2.tier1_tables == str(mmap_b / "tier1_tables.pt")

    # 3. Verify --method mimicduo & canonical CLI aliases across eval & utility scripts
    from scripts.eval_sim2sim_gap import build_parser as build_sim2sim_parser

    s2s_ap = build_sim2sim_parser()
    s1 = s2s_ap.parse_args(["--motrixgrad-json", "a.json", "--mjwarp-json", "b.json", "--out", "c.json"])
    s2 = s2s_ap.parse_args(["--g1cuda-json", "a.json", "--mjwarp-json", "b.json", "--out", "c.json"])
    assert s1.motrixgrad_json == Path("a.json") and s2.motrixgrad_json == Path("a.json")
    s3 = s2s_ap.parse_args(["--method", "mimicduo", "--ckpt", "c.pt", "--out", "o.json"])
    assert s3.method == "mimicduo"

    # Check standalone ROCm MotrixGrad evaluator parser accepts --method mimicduo (zero NVIDIA/third-party deps)
    from scripts.eval_bones_motrixgrad import METHODS, build_parser as build_mg_parser

    assert "mimicduo" in METHODS
    assert build_mg_parser().parse_args(["--method", "mimicduo", "--ckpt", "c.pt"]).method == "mimicduo"

    # 4. Verify configs/eval.sh exports HIP/ROCR GPU selection & emits standalone MotrixGrad-HIP eval (zero NVIDIA scripts)
    eval_shim = tmp_path / "echo_eval.sh"
    eval_shim.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'HIP=%s ROCR=%s\\n' \"${HIP_VISIBLE_DEVICES:-}\" \"${ROCR_VISIBLE_DEVICES:-}\"\n"
        "printf '%s\\n' \"$*\"\n"
    )
    eval_shim.chmod(0o755)
    ev_env = dict(os.environ)
    ev_env.pop("HIP_VISIBLE_DEVICES", None)
    ev_env.pop("ROCR_VISIBLE_DEVICES", None)
    ev_env.update({
        "UV_RUN": str(eval_shim),
        "CKPT": str(dummy_pt),
        "BONES_PT": str(dummy_pt),
        "OUT_DIR": str(tmp_path / "eval_out"),
        "SAVE_PER_CLIP": "1",
    })
    ev_res = subprocess.run(["bash", str(ROOT / "configs/eval.sh")], env=ev_env, capture_output=True, text=True, check=True)
    ev_out = ev_res.stdout
    assert "HIP=0 ROCR=0" in ev_out, f"Expected default HIP/ROCR GPU selection in configs/eval.sh: {ev_out}"
    assert "scripts/eval_bones_motrixgrad.py --method mimicduo" in ev_out
    assert "--dataset bones_seed" in ev_out and "--save-per-clip" in ev_out
    for forbidden in (
        "eval_bones_unified.py",
        "eval_push_robustness.py",
        "parkour16",
        "php5",
        "hardtail2471",
        "eval_bones_g1cuda_129k",
    ):
        assert forbidden not in ev_out, f"Unexpected NVIDIA/non-paper script {forbidden!r} in configs/eval.sh output"


def test_deadzone_huber_qtrack_kernel_and_symmetry():
    """Verify fused deadzone-Huber joint tracking gradient, saturation cap, Z2 symmetry, bad masking, and --bare-sim."""
    if not torch.cuda.is_available():
        pytest.skip("ROCm GPU required for Triton kernel verification")

    from mimicduo.nn.sym import G1_JOINT_PERM, G1_JOINT_SIGN
    from mimicduo.train.config import apply_bare_sim_overrides
    from mimicduo.train.runner import _bwd_inject_gr_sc_fail_kernel

    dev = torch.device("cuda")
    w = 4
    dz = 0.15
    q_scale = 0.10
    cap = 0.35
    rscale = torch.tensor(1.75, dtype=torch.float32, device=dev)
    p_zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
    bad = torch.tensor([0, 0, 1, 0], dtype=torch.uint8, device=dev)
    sc_dq = torch.zeros((w, 29), dtype=torch.float32, device=dev)

    q_ref = torch.zeros((w, 36), dtype=torch.float32, device=dev)
    q_post = torch.zeros((w, 36), dtype=torch.float32, device=dev)
    errs0 = torch.linspace(-1.2, 1.2, 29, device=dev)
    errs0[0] = 0.10
    errs0[1] = -0.14
    errs0[2] = 0.30
    errs0[3] = -0.40
    errs0[4] = 1.80
    errs0[5] = -2.50
    q_post[0, 7:36] = errs0

    perm = torch.tensor(G1_JOINT_PERM, dtype=torch.long, device=dev)
    sign = torch.tensor(G1_JOINT_SIGN, dtype=torch.float32, device=dev)
    q_post[1, 7:36] = errs0[perm] * sign
    q_post[2, 7:36] = 2.0
    q_ref[3, 7:36] = 0.4
    q_post[3, 7:36] = 0.65

    gr = torch.empty((w,), dtype=torch.float32, device=dev)
    gq = torch.full((w, 36), 3.0, dtype=torch.float32, device=dev)

    _bwd_inject_gr_sc_fail_kernel[(w,)](
        bad, rscale, sc_dq, q_post, q_ref, p_zero, gr, gq,
        0.25, 0.80, 1.0, 1.0, 1.0, 1.0, q_scale, dz,
        HAS_SC=0, HAS_FAIL=0, HAS_QTRACK=1, num_warps=2,
    )
    torch.cuda.synchronize()

    err_all = q_post[:, 7:36] - q_ref[:, 7:36]
    excess_exp = torch.clamp(err_all.abs() - dz, min=0.0, max=cap)
    dq_exp = q_scale * torch.where(err_all >= 0.0, excess_exp, -excess_exp)
    gr_exp = torch.where(bad != 0, torch.zeros_like(rscale), rscale)
    gq_exp = 3.0 - dq_exp * gr_exp.unsqueeze(-1)

    assert torch.allclose(gr, gr_exp, atol=1e-6)
    assert torch.allclose(gq[:, 7:36], gq_exp, atol=1e-6)
    assert torch.allclose(gq[0, 7:9], torch.full((2,), 3.0, device=dev), atol=1e-7)
    assert torch.allclose(gq[2, 7:36], torch.full((29,), 3.0, device=dev), atol=1e-7)
    dgq0 = 3.0 - gq[0, 7:36]
    dgq1 = 3.0 - gq[1, 7:36]
    assert torch.allclose(dgq1, dgq0[perm] * sign, atol=1e-6)

    # Strict SC priority: opposing sc_dq cancels q_dq, while aligned or zero sc_dq preserves q_dq
    sc_conflict = torch.zeros((w, 29), dtype=torch.float32, device=dev)
    sc_conflict[0, 2] = -0.5
    sc_conflict[0, 3] = -0.5
    gq_sc = torch.full((w, 36), 3.0, dtype=torch.float32, device=dev)
    _bwd_inject_gr_sc_fail_kernel[(w,)](
        bad, rscale, sc_conflict, q_post, q_ref, p_zero, gr, gq_sc,
        0.25, 0.80, 1.0, 1.0, 1.0, 1.0, q_scale, dz,
        HAS_SC=1, HAS_FAIL=0, HAS_QTRACK=1, num_warps=2,
    )
    torch.cuda.synchronize()
    q_dq_gated = torch.where(sc_conflict * dq_exp < 0.0, torch.zeros_like(dq_exp), dq_exp)
    gq_sc_exp = 3.0 - (sc_conflict + q_dq_gated) * gr_exp.unsqueeze(-1)
    assert torch.allclose(gq_sc[:, 7:36], gq_sc_exp, atol=1e-6)
    assert torch.allclose(gq_sc[0, 7 + 2], 3.0 - sc_conflict[0, 2] * rscale, atol=1e-6)
    assert torch.allclose(gq_sc[0, 7 + 3], 3.0 - (sc_conflict[0, 3] + dq_exp[0, 3]) * rscale, atol=1e-6)

    ap = build_argparser()
    a_bare = ap.parse_args(["--out", "/tmp/bare_test", "--bare-sim", "--w-q-track", "1.0"])
    apply_bare_sim_overrides(a_bare)
    assert a_bare.w_q_track == 0.0
