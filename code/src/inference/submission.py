import json
import os
import zipfile
import glob
from typing import Optional


def combine_predictions(
    predictions_dir: str,
    output_json: str,
    score_threshold: float = 0.0,
    per_class_thresholds: Optional[dict] = None,
    excluded_classes: Optional[list] = None,
):
    """Combine per-frame prediction JSONs into a single submission.json.

    Args:
        predictions_dir: directory with per-frame prediction JSONs
        output_json: path for the combined output JSON
        score_threshold: global minimum score to keep (0 = keep all)
        per_class_thresholds: dict mapping class name → minimum score threshold;
            overrides score_threshold for those classes
        excluded_classes: list of class names to drop entirely (e.g. EMERGENCY_VEHICLE
            which has no GT in the competition test set)
    """
    pred_files = sorted(glob.glob(os.path.join(predictions_dir, "*.json")))

    if not pred_files:
        raise ValueError(f"No prediction files found in {predictions_dir}")

    print(f"Combining {len(pred_files)} prediction files...")
    excluded_classes = set(excluded_classes or [])

    frames = {}
    total_kept = 0
    total_dropped = 0
    for frame_idx, file_path in enumerate(pred_files):
        with open(file_path) as f:
            label_data = json.load(f)
        for _, frame_obj in label_data["openlabel"]["frames"].items():
            filtered_objects = {}
            for obj_id, obj in frame_obj["objects"].items():
                cls_name = obj["object_data"].get("type", "")
                if cls_name in excluded_classes:
                    total_dropped += 1
                    continue
                score = None
                for attr in obj["object_data"]["cuboid"]["attributes"]["num"]:
                    if attr["name"] == "score":
                        score = float(attr["val"])
                        break
                # Per-class threshold overrides global threshold
                thr = score_threshold
                if per_class_thresholds and cls_name in per_class_thresholds:
                    thr = per_class_thresholds[cls_name]
                if thr > 0.0 and (score is None or score < thr):
                    total_dropped += 1
                else:
                    filtered_objects[obj_id] = obj
                    total_kept += 1
            frame_obj = dict(frame_obj)
            frame_obj["objects"] = filtered_objects
            frames[str(frame_idx)] = frame_obj

    output_data = {
        "openlabel": {
            "metadata": {"schema_version": "1.0.0"},
            "coordinate_systems": {},
            "frames": frames,
        }
    }

    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Kept {total_kept}, dropped {total_dropped} objects")
    print(f"Saved combined submission to {output_json} ({len(frames)} frames)")


def create_submission_zip(submission_json: str, output_zip: str):
    """Create zip file for Codabench submission."""
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(submission_json, "submission.json")
    print(f"Created {output_zip} ({os.path.getsize(output_zip) / 1024:.1f} KB)")


def run_submission_pipeline(
    checkpoint_path: str,
    config_path: str,
    dataset_root: str,
    output_base_dir: str,
    split: str = "codabench_test",
    tta_enabled: bool = False,
    ensemble_checkpoints: Optional[list] = None,
    per_class_thresholds: Optional[dict] = None,
    excluded_classes: Optional[list] = None,
) -> str:
    """
    Run inference → combine predictions → create submission ZIP.
    Returns the path to the ZIP file.
    """
    from src.inference.predict import run_inference

    predictions_dir = os.path.join(output_base_dir, f"predictions_{split}")
    submission_json = os.path.join(output_base_dir, "submission.json")
    submission_zip = os.path.join(output_base_dir, "submission.zip")

    print(f"\n{'='*60}")
    print("STEP 1: Running inference")
    print(f"{'='*60}")
    run_inference(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        dataset_root=dataset_root,
        split=split,
        output_dir=predictions_dir,
        tta_enabled=tta_enabled,
        ensemble_checkpoints=ensemble_checkpoints,
    )

    print(f"\n{'='*60}")
    print("STEP 2: Combining predictions")
    print(f"{'='*60}")
    combine_predictions(
        predictions_dir,
        submission_json,
        per_class_thresholds=per_class_thresholds,
        excluded_classes=excluded_classes,
    )

    print(f"\n{'='*60}")
    print("STEP 3: Creating submission ZIP")
    print(f"{'='*60}")
    create_submission_zip(submission_json, submission_zip)

    print(f"\nSubmission ZIP ready: {submission_zip}")
    print("Upload it at: https://www.codabench.org/competitions/14044/#/participate-tab")

    return submission_zip
