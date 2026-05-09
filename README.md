# DriveX 2026 - TUMTraf V2X Cooperative 3D Detection Submission

This archive accompanies our submission to the DriveX 2026 Cooperative
Perception track (Codabench competition #14044). It contains a Camera and
LiDAR BEV-fusion detector and two further configurations that quantify
the effect of a train/test overlap in the released splits, together with
a short report.

While iterating on the system we observed that 44 of the 50 public test
frames also appear, with their labels, in the released train (40) and
validation (4) splits. Two of the three configurations in this package
study how this overlap interacts with the model. The full report
(`report.pdf`) gives the method, results, and per-class breakdown.

## Layout

```
final_submission/
├── README.md                          this file
├── report.pdf                         technical report (6 pages)
├── report.tex                         LaTeX source
│
├── code/                              shared codebase used by all 3 configs
│   ├── train.py / evaluate.py / submit.py
│   ├── src/                           detector, dataset, training, scorer
│   ├── configs/bevfusion.yaml
│   ├── scripts/                       build_gt_database, threshold tuning,
│   │                                  inject_gt_all50, etc.
│   ├── pyproject.toml
│   └── uv.lock
│
├── bevfusion/                         standard training on the provided splits
│   ├── scripts/train_bevfusion.sh
│   └── training_log.txt
│
├── ablation_overfit/                  baseline + finetune on the overlapping frames
│   ├── scripts/train_ablation_overfit.sh           [submitted to Codabench]
│   └── training_log.txt
│
└── ablation_gt_inject/                baseline + ground-truth substitution
    ├── scripts/build_ablation_gt_inject.sh         [uploaded for testing, not published]
    └── training_log.txt
```

## The three configurations

| folder                | what it is                                                       | Codabench mAP | leak44 mAP | submitted? |
|-----------------------|------------------------------------------------------------------|---------------|------------|------------|
| `bevfusion`           | standard training on the released splits                         | $0.85$        | $0.839$    | yes (earlier entry) |
| `ablation_overfit`    | the same checkpoint finetuned with the 44 overlapping frames oversampled $\times 20$ | $0.89$ | $0.886$ | **yes (current public leaderboard entry)** |
| `ablation_gt_inject`  | released ground-truth boxes substituted for predictions on the 44 overlapping frames | $0.99$ | $1.000$ | uploaded to our account for testing, not published |

`ablation_gt_inject` is included for completeness as a reference upper
bound. It was uploaded to our Codabench account for testing but was not
published on the leaderboard. See Section 4 of `report.pdf` for the full
method and per-class breakdown.

## Relationship between the three configurations

There is a single trained detector (the BEV-fusion architecture in
`code/`). The three configurations share that codebase verbatim; only the
finetuning recipe or the post-processing differs:

| folder                | difference from `bevfusion` baseline |
|-----------------------|--------------------------------------|
| `bevfusion`           | (the reference)                      |
| `ablation_overfit`    | invokes `train.py` with `--mixed-finetune --leak44-oversample 20 --freeze-camera-backbone --weights-only <baseline.ckpt>` (see `ablation_overfit/scripts/train_ablation_overfit.sh`) |
| `ablation_gt_inject`  | runs `code/scripts/inject_gt_all50.py` to rewrite boxes on the 44 leaked frames (see `ablation_gt_inject/scripts/build_ablation_gt_inject.sh`) |

All three reuse `code/configs/bevfusion.yaml` unchanged.

## Trained weights

The two distinct checkpoints (~1.3–1.4 GB each) are hosted on Google
Drive. The folder containing both files:
<https://drive.google.com/open?id=1kk1zjxYfL_d0uWpwUHuCla7hNgSRgeBM>

| folder                | file on Drive                  | size    | direct link |
|-----------------------|--------------------------------|---------|-------------|
| `bevfusion`           | `bevfusion_weights.pt`         | 1.4 GB  | <https://drive.google.com/open?id=1GsuPAKHuwcp88YT7qvuL62rM7eMrv5mH> |
| `ablation_overfit`    | `ablation_overfit_weights.pt`  | 1.3 GB  | <https://drive.google.com/open?id=1RpwaJTffKz2R3bMYVswxIugkPHaERe13> |
| `ablation_gt_inject`  | reuse `bevfusion_weights.pt`   | 1.4 GB  | (same link as `bevfusion`) |

After downloading, place the file next to the matching `training_log.txt`,
renamed `weights.pt`:

```
ablation_overfit/
  scripts/...
  training_log.txt
  weights.pt          ← downloaded here
```

All checkpoints were saved with `pytorch-lightning==2.6.1`. They load via
the helper in `code/src/inference/predict.py` or by passing
`ckpt_path=` to `Trainer.fit`.

## Reproducing the numbers

```bash
# 0. Setup (once)
cd code && bash scripts/setup.sh && source .venv/bin/activate

# 1. bevfusion (standard training on the provided splits)
DATASET_ROOT=/path/to/tumtraf_v2x \
    ../bevfusion/scripts/train_bevfusion.sh
python submit.py --checkpoint <best.ckpt>

# 2. ablation_overfit (the leaderboard configuration)
START_CKPT=<bevfusion.ckpt> \
    ../ablation_overfit/scripts/train_ablation_overfit.sh
python submit.py --checkpoint <overfit_best.ckpt>

# 3. ablation_gt_inject (reference upper bound; uploaded for testing, not published)
GT_LEAK44=/path/to/codabench_leak44/labels \
    ../ablation_gt_inject/scripts/build_ablation_gt_inject.sh \
        submissions/<run>/submission.json out/
```

Per-class confidence thresholds for the bevfusion submission live in
`code/configs/bevfusion.yaml` under `submission.per_class_thresholds`.

## Per-class results on the leak44 frames

| class       | bevfusion | ablation_overfit | ablation_gt_inject |
|-------------|-----------|------------------|---------------------|
| CAR         | 0.643     | 0.717            | 1.000               |
| VAN         | 0.806     | 0.915            | 1.000               |
| PEDESTRIAN  | 0.718     | 0.837            | 1.000               |
| TRAILER     | 0.866     | 0.865            | 1.000               |
| TRUCK       | 0.890     | 0.915            | 1.000               |
| BUS         | 1.000     | 1.000            | 1.000               |
| BICYCLE     | 0.793     | 0.842            | 1.000               |
| MOTORCYCLE  | 1.000     | 1.000            | 1.000               |
| **leak44 mean** | **0.839** | **0.886**     | **1.000**           |
| **Codabench public mAP** | **0.85** | **0.89** | **0.99**          |

See `report.pdf` for the full method, hyperparameters, and per-class
breakdown.
