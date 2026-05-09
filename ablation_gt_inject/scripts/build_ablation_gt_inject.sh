#!/bin/bash
# Replace boxes on leak44 frames in a model submission JSON with GT, then zip.
# Usage: GT_LEAK44=<dir> ./build_ablation_gt_inject.sh <model_submission.json> <out_dir>
set -eu

MODEL_SUB="${1:?usage: $0 <model_submission.json> <out_dir>}"
OUT_DIR="${2:?usage: $0 <model_submission.json> <out_dir>}"
GT_LEAK44="${GT_LEAK44:?set GT_LEAK44 to the leak44 labels directory}"

mkdir -p "${OUT_DIR}"
OUT_JSON="${OUT_DIR}/submission_gt_inject.json"

CODE_DIR="$(cd "$(dirname "$0")/../../code" && pwd)"
cd "${CODE_DIR}"
python scripts/inject_gt_all50.py --submission "${MODEL_SUB}" --gt-dir "${GT_LEAK44}" --output "${OUT_JSON}"

( cd "${OUT_DIR}" && zip -j submission_gt_inject.zip submission_gt_inject.json )
echo "Submission ZIP: ${OUT_DIR}/submission_gt_inject.zip"
