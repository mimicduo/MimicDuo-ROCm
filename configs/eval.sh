#!/usr/bin/env bash
# Native MotrixGrad-HIP Evaluation Suite for MimicDuo-ROCm Checkpoints (129,514 BONES-SEED)
#
# Runs strict deterministic full-library MotrixGrad-HIP physics evaluation (4 x 5 ms = 20 ms,
# max_iters=12, zero noise, zero DR, friction=1.0, longest-first clip recycling, passive GPU
# capsule self-contact probe) on AMD ROCm (e.g., Radeon Pro W7900 / gfx1100) cleanly via `uv run`.
#
# Usage:
#   BONES_PT=/path/to/bones_seed_129514_compact.pt \
#   CKPT=runs/mimicduo_rocm_s0/ckpt/ckpt_035000.pt \
#   OUT_DIR=eval_out/mimicduo_rocm_s0_35k \
#   SAVE_PER_CLIP=1 \
#     bash configs/eval.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_RUN="${UV_RUN:-uv run}"
read -r -a UV_CMD <<< "$UV_RUN"
CKPT="${CKPT:?Set CKPT=/path/to/ckpt.pt}"
BONES_PT="${BONES_PT:-}"
MMAP_DIR="${MMAP_DIR:-}"
OUT_DIR="${OUT_DIR:-$ROOT/eval_out}"
METHOD="${METHOD:-mimicduo}"
POLICY_MODE="${POLICY_MODE:-ema}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-16384}"
SAVE_PER_CLIP="${SAVE_PER_CLIP:-0}"

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
export ROCBLAS_TENSILE_LAZY_LOAD="${ROCBLAS_TENSILE_LAZY_LOAD:-1}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"
cd "$ROOT"

DATA_ARGS=()
if [[ -n "$MMAP_DIR" ]]; then
  DATA_ARGS=(--bones-mmap-dir "$MMAP_DIR")
elif [[ -n "$BONES_PT" ]]; then
  DATA_ARGS=(--motion-pt "$BONES_PT")
else
  echo "ERROR: Set either BONES_PT=/path/to/bones_seed_129514_compact.pt or MMAP_DIR=/path/to/bones_mmap_cache" >&2
  exit 2
fi

PER_CLIP_ARG=()
if [[ "$SAVE_PER_CLIP" == "1" ]]; then
  PER_CLIP_ARG=(--save-per-clip)
fi

echo "=== MotrixGrad-HIP BONES-SEED 129,514 Evaluation (method=$METHOD, policy_mode=$POLICY_MODE, num_envs=$NUM_ENVS, save_per_clip=$SAVE_PER_CLIP) ==="
"${UV_CMD[@]}" scripts/eval_bones_motrixgrad.py \
  --method "$METHOD" --ckpt "$CKPT" --dataset bones_seed "${DATA_ARGS[@]}" \
  --policy-mode "$POLICY_MODE" --num-envs "$NUM_ENVS" --device "$DEVICE" \
  "${PER_CLIP_ARG[@]}" \
  --out "$OUT_DIR/bones_seed_motrixgrad.json" \
  "$@"

echo "MotrixGrad-HIP evaluation completed -> $OUT_DIR/bones_seed_motrixgrad.json"
