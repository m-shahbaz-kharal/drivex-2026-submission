from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np


IOU_THRESH = 0.1


def _aabb_iou_3d(box1: np.ndarray, box2: np.ndarray) -> float:
    """box = [x, y, z, sx, sy, sz] (size, NOT half-size)."""
    b1_lo = box1[:3] - box1[3:6] / 2
    b1_hi = box1[:3] + box1[3:6] / 2
    b2_lo = box2[:3] - box2[3:6] / 2
    b2_hi = box2[:3] + box2[3:6] / 2

    inter = np.maximum(np.minimum(b1_hi, b2_hi) - np.maximum(b1_lo, b2_lo), 0.0)
    inter_vol = float(inter[0] * inter[1] * inter[2])
    vol1 = float(np.prod(b1_hi - b1_lo))
    vol2 = float(np.prod(b2_hi - b2_lo))
    union = vol1 + vol2 - inter_vol
    return inter_vol / union if union > 0 else 0.0


def _match_frame(
    gt_boxes: np.ndarray, gt_classes: List[str],
    pred_boxes: np.ndarray, pred_scores: np.ndarray, pred_classes: List[str],
    iou_thresh: float = IOU_THRESH,
) -> Dict[str, np.ndarray]:
    """Returns {class: [TP, FP, FN]} for the frame."""
    results = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    classes = set(gt_classes) | set(pred_classes)

    for cls in classes:
        gts = [gt_boxes[i] for i in range(len(gt_classes)) if gt_classes[i] == cls]
        preds = [(pred_boxes[i], pred_scores[i])
                 for i in range(len(pred_classes)) if pred_classes[i] == cls]
        preds.sort(key=lambda x: -x[1])  # highest score first

        matched = set()
        for p_box, _ in preds:
            best_iou, best_idx = 0.0, -1
            for i, g_box in enumerate(gts):
                if i in matched:
                    continue
                iou = _aabb_iou_3d(p_box, g_box)
                if iou > best_iou:
                    best_iou, best_idx = iou, i
            if best_iou >= iou_thresh and best_idx >= 0:
                results[cls][0] += 1
                matched.add(best_idx)
            else:
                results[cls][1] += 1
        results[cls][2] += len(gts) - len(matched)

    return dict(results)


def codabench_map(
    pred_boxes_xyzsxsysz: List[np.ndarray],
    pred_scores: List[np.ndarray],
    pred_classes: List[List[str]],
    gt_boxes_xyzsxsysz: List[np.ndarray],
    gt_classes: List[List[str]],
    iou_thresh: float = IOU_THRESH,
) -> Tuple[float, Dict[str, dict]]:
    """
    Inputs are aligned per-frame lists (pred_boxes[i] for frame i, etc.).
    Boxes are [x, y, z, sx, sy, sz] (size, not half-size) — yaw is ignored
    since the official scorer uses AABB IoU.

    Returns (mAP, per_class_dict). per_class_dict[cls] = {prec, rec, AP}.
    """
    assert (
        len(pred_boxes_xyzsxsysz) == len(pred_scores) == len(pred_classes)
        == len(gt_boxes_xyzsxsysz) == len(gt_classes)
    ), "frame count mismatch"

    class_stats = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for pb, ps, pc, gb, gc in zip(
        pred_boxes_xyzsxsysz, pred_scores, pred_classes,
        gt_boxes_xyzsxsysz, gt_classes,
    ):
        per_cls = _match_frame(gb, gc, pb, ps, pc, iou_thresh)
        for cls, vec in per_cls.items():
            class_stats[cls] += vec

    per_class = {}
    for cls, (tp, fp, fn) in class_stats.items():
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[cls] = {"precision": float(prec), "recall": float(rec), "AP": float(prec * rec)}

    mAP = float(np.mean([v["AP"] for v in per_class.values()])) if per_class else 0.0
    return mAP, per_class


def lwh_yaw_to_aabb_size(boxes_xyzlwhyaw: np.ndarray) -> np.ndarray:
    """Convert oriented [x,y,z,l,w,h,yaw] to AABB-aligned size [x,y,z,sx,sy,sz].

    Mirrors what the codabench scorer effectively does: it loads (sx,sy,sz)
    from the cuboid val[7..10] which are the model-frame extents — but the IoU
    is then computed axis-aligned in the world frame, so a rotated box's
    effective AABB extents are |R(yaw) @ (l,w,h)|. We replicate that here
    so the local val metric matches what the server computes.
    """
    out = np.empty((len(boxes_xyzlwhyaw), 6), dtype=np.float32)
    out[:, :3] = boxes_xyzlwhyaw[:, :3]
    if len(boxes_xyzlwhyaw) == 0:
        return out
    yaw = boxes_xyzlwhyaw[:, 6]
    l = boxes_xyzlwhyaw[:, 3]
    w = boxes_xyzlwhyaw[:, 4]
    h = boxes_xyzlwhyaw[:, 5]
    cos_y = np.abs(np.cos(yaw))
    sin_y = np.abs(np.sin(yaw))
    out[:, 3] = l * cos_y + w * sin_y  # sx
    out[:, 4] = l * sin_y + w * cos_y  # sy
    out[:, 5] = h
    return out


def lwh_passthrough_size(boxes_xyzlwhyaw: np.ndarray) -> np.ndarray:
    """Drop yaw and pass [l, w, h] through as [sx, sy, sz] (the literal scorer
    behaviour: it reads val[7], val[8], val[9] from the cuboid and treats
    them as axis-aligned extents directly, ignoring rotation entirely)."""
    out = np.empty((len(boxes_xyzlwhyaw), 6), dtype=np.float32)
    if len(boxes_xyzlwhyaw) == 0:
        return out
    out[:, :3] = boxes_xyzlwhyaw[:, :3]
    out[:, 3:6] = boxes_xyzlwhyaw[:, 3:6]
    return out
