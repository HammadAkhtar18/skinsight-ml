#!/usr/bin/env bash
# SkinSight AI — Download DermNet 23-class (Kaggle) & Run Leakage-Free Audit
#
# Prerequisites:
#   1. pip install kaggle
#   2. Place your Kaggle API token at ~/.kaggle/kaggle.json (chmod 600)
#      OR export KAGGLE_USERNAME and KAGGLE_KEY in your environment.
#      NEVER commit kaggle.json or paste tokens into chat.
#
# Usage:
#   bash scripts/download_and_audit_dermnet.sh

set -euo pipefail

RAW_DIR="${1:-ai/data/raw/dermnet}"
OUT_DIR="${2:-ai/data/manifests/dermnet_audit_v1}"
KAGGLE_SLUG="shubhamgoel27/dermnet"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "[ERROR] 'kaggle' CLI not found. Install it with: pip install kaggle" >&2
  exit 1
fi

if [[ ! -f "${HOME}/.kaggle/kaggle.json" ]] && [[ -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ]]; then
  echo "[ERROR] Kaggle credentials missing. Put kaggle.json in ~/.kaggle/ (chmod 600)." >&2
  exit 1
fi

mkdir -p "${RAW_DIR}" "${OUT_DIR}"

echo "[1/3] Downloading ${KAGGLE_SLUG} -> ${RAW_DIR} (git-ignored)..."
kaggle datasets download -d "${KAGGLE_SLUG}" -p "${RAW_DIR}" --unzip

echo "[2/3] Running dataset audit & generating leakage-free 70/15/15 manifests..."
python3 scripts/audit_dataset.py \
  --data-dir "${RAW_DIR}" \
  --output-dir "${OUT_DIR}" \
  --dhash-threshold 6 \
  --make-splits \
  --seed 42

echo "[3/3] Verifying manifest leakage gate..."
PYTHONPATH=src python3 src/skinsight/train_pipeline.py \
  --manifests-dir "${OUT_DIR}" \
  --data-dir "${RAW_DIR}" \
  --mode check_gate

echo "[DONE] Audit summary written to ${OUT_DIR}/audit_summary.json"
echo "[NEXT] Inspect conflicts.csv, duplicate_clusters.csv, and drop the 2 excluded classes before training."
