#!/usr/bin/env bash
set -euo pipefail

# One-command resume helper for CRUX 53.93M from Stage 1 Step 1,100.
# Downloads checkpoints (v0.1-ckpt-step1100) and dataset (v0.1-dataset) from
# gkjuwon-tech/crux GitHub Releases, verifies SHA-256 checksums, and either prints
# or immediately runs the exact training resume command (`--run`).

REPO_OWNER_NAME="${CRUX_GH_REPO:-gkjuwon-tech/crux}"
CKPT_TAG="${CRUX_CKPT_TAG:-v0.1-ckpt-step1100}"
DATA_TAG="${CRUX_DATA_TAG:-v0.1-dataset}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUN_DIR="${ROOT_DIR}/runs/crux_t4_55m"
DATA_DIR="${ROOT_DIR}/crux_data/final"

AUTO_RUN=0
SKIP_DATASET=0
PRECISION_OVERRIDE=""

for arg in "$@"; do
  case "$arg" in
    --run) AUTO_RUN=1 ;;
    --skip-dataset) SKIP_DATASET=1 ;;
    --fp32) PRECISION_OVERRIDE="fp32" ;;
    --bf16) PRECISION_OVERRIDE="bf16" ;;
    --fp16) PRECISION_OVERRIDE="fp16" ;;
    -h|--help)
      echo "Usage: $0 [--run] [--skip-dataset] [--fp16|--bf16|--fp32]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

mkdir -p "${RUN_DIR}" "${DATA_DIR}"

if ! command -v gh >/dev/null 2>&1; then
  echo "ERROR: GitHub CLI ('gh') is required to download private release assets." >&2
  echo "Install gh (https://cli.github.com/) and run 'gh auth login' first." >&2
  exit 1
fi

echo "[1/3] Downloading checkpoints (${CKPT_TAG}) into ${RUN_DIR} ..."
if [ ! -f "${RUN_DIR}/ckpt_latest.pt" ] || [ ! -f "${RUN_DIR}/ckpt_best.pt" ]; then
  gh release download "${CKPT_TAG}" \
    -R "${REPO_OWNER_NAME}" \
    --dir "${RUN_DIR}" \
    --pattern "ckpt_latest.pt" \
    --pattern "ckpt_best.pt" \
    --clobber
else
  echo "  -> ckpt_latest.pt & ckpt_best.pt already exist locally, verifying hashes..."
fi

echo "[Verify] Checking checkpoint SHA-256 checksums..."
(cd "${RUN_DIR}" && sha256sum -c SHA256SUMS.txt)

if [ "${SKIP_DATASET}" -eq 0 ]; then
  if [ ! -f "${DATA_DIR}/crux_items_train.parquet" ] || [ ! -f "${DATA_DIR}/crux_twins_train.parquet" ]; then
    echo "[2/3] Downloading 6 final Parquet files (${DATA_TAG}, ~1.2 GiB) into ${DATA_DIR} ..."
    gh release download "${DATA_TAG}" \
      -R "${REPO_OWNER_NAME}" \
      --dir "${DATA_DIR}" \
      --pattern "*.parquet" \
      --clobber
  else
    echo "[2/3] Parquet files already present in ${DATA_DIR}."
  fi

  if [ -f "${RUN_DIR}/local_data.sha256" ]; then
    echo "[Verify] Checking dataset Parquet SHA-256 checksums..."
    (cd "${DATA_DIR}" && grep '\.parquet$' "${RUN_DIR}/local_data.sha256" | sha256sum -c -)
  fi
else
  echo "[2/3] Skipping dataset download (--skip-dataset)."
fi

PY_BIN="${PYTHON_BIN:-python3}"
PREC_FLAG=""
if [ -n "${PRECISION_OVERRIDE}" ]; then
  PREC_FLAG="--precision ${PRECISION_OVERRIDE}"
fi

RESUME_CMD="PYTHONPATH=\"${ROOT_DIR}/crux_model\" ${PY_BIN} -u \"${ROOT_DIR}/crux_model/scripts/colab_train_driver.py\" --config \"${ROOT_DIR}/crux_model/configs/crux_t4_55m.yaml\" --data-dir \"${DATA_DIR}\" --output-dir \"${RUN_DIR}\" --stage all --resume auto --build-index ${PREC_FLAG}"

echo "[3/3] Ready! Stage 1 resumes cleanly from Step 1,100 -> 25,000 (then Stage 2 + Stage 3 GRPO):"
echo ""
echo "  ${RESUME_CMD}"
echo ""

if [ "${AUTO_RUN}" -eq 1 ]; then
  echo "[Launch] Starting training now..."
  eval "${RESUME_CMD}"
fi
