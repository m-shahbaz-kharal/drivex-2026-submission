#!/usr/bin/env python3
import argparse
import glob
import json
import os

import numpy as np
from collections import defaultdict


IOU_THRESH = 0.1


def aabb_iou_3d(box1, box2):
    def bounds(b):
        x, y, z, sx, sy, sz = b
        return np.array([x-sx/2, y-sy/2, z-sz/2, x+sx/2, y+sy/2, z+sz/2])
    b1, b2 = bounds(box1), bounds(box2)
    inter = np.maximum(np.minimum(b1[3:], b2[3:]) - np.maximum(b1[:3], b2[:3]), 0)
    iv = inter[0] * inter[1] * inter[2]
    union = np.prod(b1[3:] - b1[:3]) + np.prod(b2[3:] - b2[:3]) - iv
    return iv / union if union > 0 else 0


def load_gt(gt_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(gt_dir, "*.json"))):
        with open(f) as fp:
            d = json.load(fp)
        fr = list(d["openlabel"]["frames"].values())[0]
        frames.append([
            {"class": obj["object_data"]["type"],
             "box": (lambda v: [v[0], v[1], v[2], v[7], v[8], v[9]])(
                 obj["object_data"]["cuboid"]["val"])}
            for obj in fr["objects"].values()
        ])
    return frames


def load_preds(pred_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(pred_dir, "*.json"))):
        with open(f) as fp:
            d = json.load(fp)
        fr = list(d["openlabel"]["frames"].values())[0]
        objs = []
        for obj in fr["objects"].values():
            cub = obj["object_data"]["cuboid"]
            v = cub["val"]
            score = next(
                (a["val"] for a in cub.get("attributes", {}).get("num", [])
                 if a["name"] == "score"), 0
            )
            objs.append({
                "class": obj["object_data"]["type"],
                "box": [v[0], v[1], v[2], v[7], v[8], v[9]],
                "score": score,
            })
        frames.append(objs)
    return frames


def score_class(gt_frames, pred_frames, cls, threshold):
    stats = np.zeros(3)
    for gt, preds in zip(gt_frames, pred_frames):
        filtered = [p for p in preds if p["class"] == cls and p["score"] >= threshold]
        gts = [g for g in gt if g["class"] == cls]
        ps = sorted(filtered, key=lambda x: -x["score"])
        matched = set()
        for p in ps:
            best_iou, best_idx = 0, -1
            for i, g in enumerate(gts):
                if i in matched:
                    continue
                iou = aabb_iou_3d(p["box"], g["box"])
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou >= IOU_THRESH:
                stats[0] += 1
                matched.add(best_idx)
            else:
                stats[1] += 1
        stats[2] += len(gts) - len(matched)
    tp, fp, fn = stats
    prec = tp / (tp + fp) if tp + fp > 0 else 0
    rec = tp / (tp + fn) if tp + fn > 0 else 0
    return prec * rec, prec, rec, int(tp), int(fp), int(fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True,
                        help="Directory with per-frame prediction JSON files")
    parser.add_argument("--gt-dir", required=True,
                        help="Directory with per-frame GT JSON files")
    parser.add_argument("--exclude", nargs="*", default=["EMERGENCY_VEHICLE"],
                        help="Classes to exclude from predictions (default: EMERGENCY_VEHICLE)")
    args = parser.parse_args()

    gt_frames = load_gt(args.gt_dir)
    pred_frames = load_preds(args.predictions)
    assert len(gt_frames) == len(pred_frames), \
        f"GT/pred count mismatch: {len(gt_frames)} vs {len(pred_frames)}"
    print(f"Loaded {len(gt_frames)} frames  (GT + predictions)")

    excluded = set(args.exclude or [])
    all_classes = sorted(set(
        o["class"] for frame in pred_frames for o in frame
        if o["class"] not in excluded
    ))
    print(f"Excluded classes: {sorted(excluded)}")
    print(f"Optimising thresholds for: {all_classes}\n")

    thresholds_to_try = [
        0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.10,
    ]

    best_thresholds = {}
    print(f"{'Class':20}  {'Best thr':>9}  {'AP':>7}  {'P':>7}  {'R':>7}  {'TP':>6}  {'FP':>6}  {'FN':>6}")
    print("-" * 80)
    for cls in all_classes:
        best_ap, best_thr = -1, 0.5
        for thr in thresholds_to_try:
            ap, *_ = score_class(gt_frames, pred_frames, cls, thr)
            if ap > best_ap:
                best_ap, best_thr = ap, thr
        ap, prec, rec, tp, fp, fn = score_class(gt_frames, pred_frames, cls, best_thr)
        best_thresholds[cls] = best_thr
        print(f"  {cls:20}  {best_thr:>9.2f}  {ap:>7.4f}  {prec:>7.3f}  {rec:>7.3f}  {tp:>6}  {fp:>6}  {fn:>6}")

    print("\nPaste into configs/bevfusion.yaml → submission.per_class_thresholds:")
    print("  per_class_thresholds:")
    for cls, thr in best_thresholds.items():
        print(f"    {cls}:{' ' * (12 - len(cls))} {thr:.2f}")


if __name__ == "__main__":
    main()
