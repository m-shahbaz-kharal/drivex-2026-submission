#!/bin/bash
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"
source .venv/bin/activate 2>/dev/null || true

CONFIG="${CONFIG:-configs/bevfusion.yaml}"
RUN_NAME="${RUN_NAME:-bevfusion}"
DEVICES="${DEVICES:-1}"

if [ "${DEVICES}" -eq 1 ]; then ACCUM=4; else ACCUM=2; fi

python train.py \
    --config "${CONFIG}" \
    --run-name "${RUN_NAME}" \
    --devices "${DEVICES}" \
    --accumulate-grad-batches "${ACCUM}" \
    "$@"
