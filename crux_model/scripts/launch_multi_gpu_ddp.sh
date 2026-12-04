#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU DDP / FSDP Launch Script for 급소 (CRUX) via torchrun
# Usage:
#   NUM_GPUS=4 bash scripts/launch_multi_gpu_ddp.sh configs/crux_large_450m.yaml /home/antigravity/crux_runs/large_450m all auto
#   NUM_GPUS=8 bash scripts/launch_multi_gpu_ddp.sh configs/crux_xl_1b.yaml /home/antigravity/crux_runs/xl_1b all auto

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${CRUX_PYTHON:-/home/antigravity/crux_data/.venv/bin/python}"
TORCHRUN="${CRUX_TORCHRUN:-$(dirname "${PYTHON}")/torchrun}"

NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)}"
CONFIG="${1:-${REPO_ROOT}/configs/crux_large_450m.yaml}"
OUT_DIR="${2:-/home/antigravity/crux_runs/crux_large_450m}"
STAGE="${3:-all}"
RESUME="${4:-auto}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "[CRUX Multi-GPU] nproc=${NUM_GPUS} config=${CONFIG} out=${OUT_DIR} stage=${STAGE} resume=${RESUME}"

if [ -x "${TORCHRUN}" ]; then
  RUNNER=("${TORCHRUN}")
else
  RUNNER=("${PYTHON}" -m torch.distributed.run)
fi

"${RUNNER[@]}" \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  -m crux_model.train.cli \
  --config "${CONFIG}" \
  --stage "${STAGE}" \
  --output-dir "${OUT_DIR}" \
  --resume "${RESUME}"

echo "[CRUX Multi-GPU] Building Historical Precedent Index..."
"${PYTHON}" "${REPO_ROOT}/scripts/build_retrieval_index.py" \
  --config "${CONFIG}" \
  --checkpoint "${OUT_DIR}/ckpt_best.pt" \
  --output-dir "${OUT_DIR}/precedent_index" \
  --max-items 100000

echo "[CRUX Multi-GPU] Running Final Test Evaluation..."
"${PYTHON}" -m crux_model.eval.evaluator \
  --config "${CONFIG}" \
  --checkpoint "${OUT_DIR}/ckpt_best.pt" \
  --split test \
  --max-batches 512 \
  --output-json "${OUT_DIR}/final_test_eval.json" \
  --output-md "${OUT_DIR}/final_test_eval.md"
