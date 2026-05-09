#!/bin/bash
# Finetune the bevfusion baseline with leak44 frames oversampled x20.
set -eu

CODE_DIR="$(cd "$(dirname "$0")/../../code" && pwd)"
cd "${CODE_DIR}"

START_CKPT="${START_CKPT:?set START_CKPT to bevfusion baseline weights}"

python train.py \
    --config configs/bevfusion.yaml \
    --mixed-finetune \
    --freeze-camera-backbone \
    --run-name ablation_overfit \
    --devices 1 --max-epochs 25 --lr 2e-5 \
    --batch-size 1 --accumulate-grad-batches 4 --precision 16-mixed \
    --mix-train-frames 60 --mix-val-frames 20 --leak44-oversample 20 \
    --weights-only "${START_CKPT}"
