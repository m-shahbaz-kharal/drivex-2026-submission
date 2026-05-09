#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path.")
    parser.add_argument("--config", default="configs/bevfusion.yaml")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: submissions/<experiment_name>)")
    parser.add_argument("--split", default=None,
                        help="Dataset split (default: from config submission.split)")
    parser.add_argument("--tta", action="store_true", help="Test-time augmentation")
    parser.add_argument("--ensemble", nargs="+", default=None,
                        help="Additional checkpoints for ensemble")
    parser.add_argument("--no-threshold-tuning", action="store_true",
                        help="Skip per-class thresholds (keep all predictions above inference.score_threshold)")
    args = parser.parse_args()

    from src.inference.submission import run_submission_pipeline
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)

    # Derive output directory from experiment name if not specified
    output_dir = args.output_dir or f"submissions/{cfg.experiment_name}"

    # Resolve submission split
    split = args.split or cfg.get("submission", {}).get("split", "codabench_test")

    # Per-class thresholds from config (tuned for Codabench P×R metric)
    sub_cfg = cfg.get("submission", {})
    if args.no_threshold_tuning:
        per_class_thresholds = None
        excluded_classes = None
    else:
        per_class_thresholds = dict(sub_cfg.get("per_class_thresholds", {})) or None
        excluded_classes = list(sub_cfg.get("excluded_classes", [])) or None

    if per_class_thresholds:
        print(f"Using per-class thresholds: {per_class_thresholds}")
    if excluded_classes:
        print(f"Excluded classes: {excluded_classes}")

    run_submission_pipeline(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        dataset_root=cfg.data.dataset_root,
        output_base_dir=output_dir,
        split=split,
        tta_enabled=args.tta,
        ensemble_checkpoints=args.ensemble,
        per_class_thresholds=per_class_thresholds,
        excluded_classes=excluded_classes,
    )


if __name__ == "__main__":
    main()
