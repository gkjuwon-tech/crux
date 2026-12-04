#!/usr/bin/env bash
set -euo pipefail

# Single-GPU Launch Script for 급소 (CRUX)
# Usage:
#   bash scripts/launch_single_gpu.sh [CONFIG_PATH] [OUTPUT_DIR] [STAGE] [RESUME]
# Example (24GB RTX 4090 / A10G / L4):
#   bash scripts/launch_single_gpu.sh configs/crux_base_120m.yaml /home/antigravity/crux_runs/base_120m all auto

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CRUX_PYTHON:-/home/antigravity/crux_data/.venv/bin/python}"

CONFIG="${1:-${REPO_ROOT}/configs/crux_base_120m.yaml}"
OUT_DIR="${2:-/home/antigravity/crux_runs/crux_base_120m}"
STAGE="${3:-all}"
RESUME="${4:-auto}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[CRUX Single-GPU] config=${CONFIG} out=${OUT_DIR} stage=${STAGE} resume=${RESUME}"

"${PYTHON}" -m crux_model.train.cli \
  --config "${CONFIG}" \
  --stage "${STAGE}" \
  --output-dir "${OUT_DIR}" \
  --resume "${RESUME}"

echo "[CRUX Single-GPU] Building Full Historical Precedent Index (50,000 cases)..."
"${PYTHON}" "${REPO_ROOT}/scripts/build_retrieval_index.py" \
  --config "${CONFIG}" \
  --checkpoint "${OUT_DIR}/ckpt_best.pt" \
  --output-dir "${OUT_DIR}/precedent_index" \
  --max-items 50000

echo "[CRUX Single-GPU] Running Final Test Split Evaluation..."
"${PYTHON}" -m crux_model.eval.evaluator \
  --config "${CONFIG}" \
  --checkpoint "${OUT_DIR}/ckpt_best.pt" \
  --split test \
  --max-batches 512 \
  --output-json "${OUT_DIR}/final_test_eval.json" \
  --output-md "${OUT_DIR}/final_test_eval.md"
