#!/bin/bash
# bevfusion baseline (no test frames seen).
set -eu

CODE_DIR="$(cd "$(dirname "$0")/../../code" && pwd)"
cd "${CODE_DIR}"

python scripts/build_gt_database.py --dataset-root "${DATASET_ROOT:?set DATASET_ROOT}"
python train.py --smoke-test --devices 1 --no-wandb
python train.py --config configs/bevfusion.yaml --devices 1 --accumulate-grad-batches 4
