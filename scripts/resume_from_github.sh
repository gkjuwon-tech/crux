#!/usr/bin/env bash
set -euo pipefail

# One-command resume helper for CRUX 53.93M from Stage 1 Step 1,100 using pure git.
# Fetches 45 MiB binary chunks from dedicated orphan branches (`ckpt-step1100` and
# `dataset-final`), reassembles checkpoints & Parquets, verifies SHA-256 checksums,
# and prints or immediately launches `colab_train_driver.py --resume auto`.

CKPT_BRANCH="${CRUX_CKPT_BRANCH:-ckpt-step1100}"
DATA_BRANCH="${CRUX_DATA_BRANCH:-dataset-final}"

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

if ! git -C "${ROOT_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "ERROR: ${ROOT_DIR} is not a git working tree." >&2
  exit 1
fi

TMP_STAGE="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_STAGE}"
}
trap cleanup EXIT

echo "[1/3] Restoring Stage 1 Step 1,100 checkpoints from branch '${CKPT_BRANCH}'..."
if [ ! -f "${RUN_DIR}/ckpt_latest.pt" ] || [ ! -f "${RUN_DIR}/ckpt_best.pt" ]; then
  git -C "${ROOT_DIR}" fetch --depth=1 origin "${CKPT_BRANCH}"
  mkdir -p "${TMP_STAGE}/ckpt"
  git -C "${ROOT_DIR}" archive FETCH_HEAD | tar -x -C "${TMP_STAGE}/ckpt"
  cat "${TMP_STAGE}/ckpt"/ckpt_latest.pt.part* > "${RUN_DIR}/ckpt_latest.pt"
  cat "${TMP_STAGE}/ckpt"/ckpt_best.pt.part* > "${RUN_DIR}/ckpt_best.pt"
  rm -rf "${TMP_STAGE}/ckpt"
else
  echo "  -> ckpt_latest.pt & ckpt_best.pt already exist locally, verifying hashes..."
fi

echo "[Verify] Checking checkpoint SHA-256 checksums..."
(cd "${RUN_DIR}" && sha256sum -c SHA256SUMS.txt)

if [ "${SKIP_DATASET}" -eq 0 ]; then
  if [ ! -f "${DATA_DIR}/crux_items_train.parquet" ] || [ ! -f "${DATA_DIR}/crux_twins_train.parquet" ]; then
    echo "[2/3] Restoring 6 final Parquet files (~1.16 GiB) from branch '${DATA_BRANCH}'..."
    git -C "${ROOT_DIR}" fetch --depth=1 origin "${DATA_BRANCH}"
    mkdir -p "${TMP_STAGE}/data"
    git -C "${ROOT_DIR}" archive FETCH_HEAD | tar -x -C "${TMP_STAGE}/data"
    for name in \
      crux_items_train.parquet \
      crux_items_val.parquet \
      crux_items_test.parquet \
      crux_twins_train.parquet \
      crux_twins_val.parquet \
      crux_twins_test.parquet; do
      cat "${TMP_STAGE}/data/${name}".part* > "${DATA_DIR}/${name}"
    done
    rm -rf "${TMP_STAGE}/data"
  else
    echo "[2/3] Parquet files already present in ${DATA_DIR}."
  fi

  if [ -f "${RUN_DIR}/local_data.sha256" ]; then
    echo "[Verify] Checking dataset Parquet SHA-256 checksums..."
    (cd "${DATA_DIR}" && grep '\.parquet$' "${RUN_DIR}/local_data.sha256" | sha256sum -c -)
  fi
else
  echo "[2/3] Skipping dataset restore (--skip-dataset)."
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
