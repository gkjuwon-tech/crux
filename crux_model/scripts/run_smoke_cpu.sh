#!/usr/bin/env bash
set -euo pipefail

PYTHON="/home/antigravity/crux_data/.venv/bin/python"
REPO_ROOT="/home/antigravity/crux_model"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "=== [1/4] Running Full Unit & Integration Test Suite ==="
"${PYTHON}" -m pytest "${REPO_ROOT}/tests/test_full_suite.py" -v 2>/dev/null || "${PYTHON}" "${REPO_ROOT}/tests/test_full_suite.py"

OUT_DIR="/home/antigravity/crux_runs/smoke_cpu_e2e"
rm -rf "${OUT_DIR}"

echo "=== [2/4] Running Mini 3-Stage End-to-End Training on Actual CRUX Parquets ==="
"${PYTHON}" -m crux_model.train.cli \
  --config "${REPO_ROOT}/configs/crux_tiny_debug.yaml" \
  --stage all \
  --output-dir "${OUT_DIR}" \
  --max-steps 4

echo "=== [3/4] Building Sample Historical Precedent Index ==="
"${PYTHON}" "${REPO_ROOT}/scripts/build_retrieval_index.py" \
  --config "${REPO_ROOT}/configs/crux_tiny_debug.yaml" \
  --checkpoint "${OUT_DIR}/ckpt_final.pt" \
  --output-dir "${OUT_DIR}/precedent_index" \
  --max-items 120

echo "=== [4/4] Running End-to-End Non-LLM Inference + Anti-Ego Report ==="
"${PYTHON}" "${REPO_ROOT}/scripts/run_demo_inference.py" \
  --config "${REPO_ROOT}/configs/crux_tiny_debug.yaml" \
  --checkpoint "${OUT_DIR}/ckpt_final.pt" \
  --index-dir "${OUT_DIR}/precedent_index" \
  --lang ko
