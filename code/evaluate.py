#!/usr/bin/env python3
import argparse
import json
import os
import sys
import glob
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def create_combined_gt(gt_dir, output_json):
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.json")))
    if not gt_files:
        raise ValueError(f"No GT label files found in {gt_dir}")
    frames = {}
    for frame_idx, file_path in enumerate(gt_files):
        with open(file_path) as f:
            data = json.load(f)
        for _, frame_obj in data["openlabel"]["frames"].items():
            frames[str(frame_idx)] = frame_obj
    combined = {"openlabel": {"metadata": {"schema_version": "1.0.0"},
                               "coordinate_systems": {}, "frames": frames}}
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(combined, f)
    print(f"Combined GT: {len(frames)} frames → {output_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/bevfusion.yaml")
    parser.add_argument("--split", default="val")
    parser.add_argument("--output-dir", default="predictions/eval")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)

    pred_dir = os.path.join(args.output_dir, args.split, "per_frame")
    os.makedirs(pred_dir, exist_ok=True)

    from src.inference.predict import run_inference
    run_inference(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        dataset_root=cfg.data.dataset_root,
        split=args.split,
        output_dir=pred_dir,
        tta_enabled=args.tta,
        device=args.device,
    )

    from src.inference.submission import combine_predictions
    pred_combined = os.path.join(args.output_dir, f"{args.split}_predictions.json")
    combine_predictions(pred_dir, pred_combined)

    gt_dir = str(Path(cfg.data.dataset_root) / args.split /
                 "labels_point_clouds" / cfg.data.point_cloud_source)
    gt_combined = os.path.join(args.output_dir, f"{args.split}_gt.json")
    if not os.path.exists(gt_dir):
        print(f"WARNING: GT directory not found: {gt_dir}")
        return
    create_combined_gt(gt_dir, gt_combined)

    devkit_eval = Path(cfg.data.devkit_root) / "src" / "eval" / "evaluation_3d_object_detection.py"
    if not devkit_eval.exists():
        print(f"Eval script not found: {devkit_eval}")
        return

    print("\nRunning official TUMTraf evaluation…")
    result = subprocess.run(
        [sys.executable, str(devkit_eval),
         "--test_annotation_file_path", gt_combined,
         "--user_submission_file_path", pred_combined],
        capture_output=True, text=True, cwd=str(Path(cfg.data.devkit_root)),
    )
    print("=" * 60)
    print("EVALUATION RESULTS:")
    print("=" * 60)
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[-1000:])
    for line in result.stdout.split("\n"):
        if "3D_mAP" in line:
            print(f"\n{'='*40}\nFINAL SCORE: {line.strip()}\n{'='*40}\n")


if __name__ == "__main__":
    main()
