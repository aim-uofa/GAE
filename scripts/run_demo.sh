#!/usr/bin/env bash
# GAE (ICML 2026) One-Command Base Acceptance Demo Launcher (基地一键验收启动脚本)
#
# Usage:
#   bash scripts/run_demo.sh              # Fast acceptance demo (CPU or GPU, ~30s)
#   bash scripts/run_demo.sh --live-gpu   # Full live GPU demo incl. 1.031B DiT INT8 benchmark

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "========================================================================"
echo "  GAE (ICML 2026) Base Acceptance Demo Launcher"
echo "  Repo Root : ${REPO_ROOT}"
echo "  Python    : $(python3 --version)"
echo "========================================================================"

python3 -u scripts/run_gae_acceptance_demo.py \
  --jerk-episodes 40 \
  --output-dir outputs/acceptance_demo \
  "$@"

echo ""
echo "Done! Open outputs/acceptance_demo/GAE_Acceptance_Report.html in any browser."
