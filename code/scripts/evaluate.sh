#!/bin/bash
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"
source .venv/bin/activate 2>/dev/null || true

CHECKPOINT="${1:?Usage: $0 <checkpoint.ckpt>}"
CONFIG="${CONFIG:-configs/bevfusion.yaml}"
SPLIT="${SPLIT:-val}"

python evaluate.py --checkpoint "${CHECKPOINT}" --config "${CONFIG}" --split "${SPLIT}" "${@:2}"
