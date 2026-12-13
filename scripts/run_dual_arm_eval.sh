#!/usr/bin/env bash
# Train/Verify Dual-Arm 16D (TwoArmLift), 3-Camera Rig, Multi-Embodiment Dexterous Hands & Jerk Suppression

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

python3 -u scripts/train_dual_arm_gae.py \
  --output-dir outputs/dual_arm_gae_16d \
  --num-collect-eps 80 \
  --num-pcd-eps 40 \
  --eval-eps 20 \
  --stage1-epochs 120 \
  --stage2-epochs 80 \
  "$@"

python3 -u scripts/generate_acceptance_visuals.py
