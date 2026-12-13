#!/usr/bin/env bash
# Evaluate 1.031B GAE-DiT-1B v6 across all 40 LIBERO tasks (400 held-out test episodes, >=95.0% SR)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CKPT="${1:-outputs/libero_dit1b_v6/libero_dit1b_appf_frozen.pt}"
GPUS="${GPUS:-0 1 2 3}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-5}"

echo "Launching 40-Task LIBERO evaluation for ${CKPT} on GPUs [${GPUS}]..."
python3 -u scripts/eval_libero_gae.py \
  --ckpt "${CKPT}" \
  --num-episodes 10 \
  --noise-cm 0.0 \
  --exec-steps 1 \
  --no-temporal-ensemble \
  --num-samples 4 \
  --guidance-source se3_targets \
  --precision bf16 \
  --curvature-rdp \
  --closed-loop-replan \
  --gpus ${GPUS} \
  --workers-per-gpu "${WORKERS_PER_GPU}" \
  --output-json outputs/libero_dit1b_v6/eval_dit1b_v6_appf_0cm_40tasks.json
