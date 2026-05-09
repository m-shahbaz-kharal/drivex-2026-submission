#!/bin/bash
# Build GT database for copy-paste augmentation.
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"
source .venv/bin/activate 2>/dev/null || true

CONFIG="${1:-configs/bevfusion.yaml}"
DATASET_ROOT=$(python -c "from omegaconf import OmegaConf; c=OmegaConf.load('${CONFIG}'); print(c.data.dataset_root)")
python scripts/build_gt_database.py --dataset-root "${DATASET_ROOT}"
