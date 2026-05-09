import json
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.dataset import TUMTrafDataset
from src.training.module import DetectorModule
from src.utils.geometry import IDX_TO_CLASS, yaw_to_quaternion


def run_inference(
    checkpoint_path: str,
    config_path: str,
    dataset_root: str,
    split: str,
    output_dir: str,
    tta_enabled: bool = False,
    ensemble_checkpoints: Optional[List[str]] = None,
    device: str = "cuda",
    batch_size: int = 1,
    per_class_thresholds: Optional[dict] = None,
):
    cfg = OmegaConf.load(config_path)

    checkpoints = [checkpoint_path]
    if ensemble_checkpoints:
        checkpoints += ensemble_checkpoints

    models = []
    for ckpt in checkpoints:
        module = DetectorModule.load_from_checkpoint(ckpt, cfg=cfg, map_location="cpu")
        module.eval()
        module.to(device)
        models.append(module.model)
    print(f"Loaded {len(models)} model(s)")

    os.makedirs(output_dir, exist_ok=True)

    camera_cfg = OmegaConf.to_container(cfg.data.camera, resolve=True)
    dataset = TUMTrafDataset(
        dataset_root=dataset_root,
        split=split,
        point_cloud_range=list(cfg.data.point_cloud_range),
        calib_dir=cfg.data.calib_dir,
        point_cloud_source=cfg.data.point_cloud_source,
        min_points=0,
        augmentation=None,
        camera_cfg=camera_cfg,
        classes=list(cfg.data.classes),
        load_images=True,
    )

    print(f"Running inference on {len(dataset)} frames [{split}]")

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc=f"Inference [{split}]"):
            sample = dataset[idx]
            frame_id = sample["frame_id"]

            points = sample["points"].to(device)
            batch_idx = torch.zeros(len(points), 1, device=device)
            batched_points = torch.cat([batch_idx, points], dim=1)

            images = sample.get("images")
            proj_mats = sample.get("proj_mats")
            if images is not None:
                images = images.unsqueeze(0).to(device)       # [1, N_cam, 3, H, W]
                proj_mats = proj_mats.unsqueeze(0).to(device)  # [1, N_cam, 3, 4]

            if tta_enabled:
                all_preds = _run_tta(models, batched_points, images, proj_mats, cfg, device)
            else:
                all_preds = _run_single(models, batched_points, images, proj_mats)

            merged = _merge_predictions(all_preds, cfg) if len(all_preds) > 1 else all_preds[0]

            if per_class_thresholds and len(merged["boxes"]) > 0:
                merged = _apply_per_class_thresholds(merged, per_class_thresholds)

            frame_key = sample.get("frame_key", "1")
            output_json = _predictions_to_openlabel(merged, frame_id=frame_id,
                                                    frame_key=frame_key, sample=sample)
            with open(os.path.join(output_dir, f"{frame_id}.json"), "w") as f:
                json.dump(output_json, f, indent=2)

    print(f"Saved {len(dataset)} prediction files to {output_dir}")


def _run_single(models, batched_points, images, proj_mats):
    all_preds = []
    for model in models:
        preds = model.predict(batched_points, images, proj_mats)
        all_preds.append(preds[0])
    return all_preds


def _run_tta(models, batched_points, images, proj_mats, cfg, device):
    tta_preds = []
    for model in models:
        preds = model.predict(batched_points, images, proj_mats)
        tta_preds.append(preds[0])

    tta_cfg = cfg.inference.tta
    pts = batched_points.clone()

    if tta_cfg.get("flip_x", True):
        flipped = pts.clone()
        flipped[:, 2] = -flipped[:, 2]
        for model in models:
            preds = model.predict(flipped, images, proj_mats)
            pred = preds[0]
            if len(pred["boxes"]) > 0:
                pred["boxes"][:, 1] = -pred["boxes"][:, 1]
                pred["boxes"][:, 6] = -pred["boxes"][:, 6]
            tta_preds.append(pred)

    if tta_cfg.get("flip_y", True):
        flipped = pts.clone()
        flipped[:, 1] = -flipped[:, 1]
        for model in models:
            preds = model.predict(flipped, images, proj_mats)
            pred = preds[0]
            if len(pred["boxes"]) > 0:
                pred["boxes"][:, 0] = -pred["boxes"][:, 0]
                pred["boxes"][:, 6] = np.pi - pred["boxes"][:, 6]
            tta_preds.append(pred)

    return tta_preds


def _apply_per_class_thresholds(merged, per_class_thresholds):
    from src.utils.geometry import CLASSES
    boxes = merged["boxes"]
    scores = merged["scores"]
    labels = merged["labels"]
    boxes_np = boxes.cpu().numpy() if hasattr(boxes, "cpu") else boxes
    scores_np = scores.cpu().numpy() if hasattr(scores, "cpu") else scores
    labels_np = labels.cpu().numpy() if hasattr(labels, "cpu") else labels
    keep = np.ones(len(boxes_np), dtype=bool)
    for cls_idx, cls_name in enumerate(CLASSES):
        thr = per_class_thresholds.get(cls_name, 0.1)
        keep[(labels_np == cls_idx) & (scores_np < thr)] = False
    keep_t = torch.from_numpy(keep)
    return {"boxes": boxes[keep_t], "scores": scores[keep_t], "labels": labels[keep_t]}


def _merge_predictions(preds_list, cfg):
    from src.utils.geometry import circle_nms_numpy, CLASSES
    if not preds_list:
        return {"boxes": torch.zeros((0, 7)), "scores": torch.zeros(0),
                "labels": torch.zeros(0, dtype=torch.long)}
    all_boxes = torch.cat([p["boxes"] for p in preds_list if len(p["boxes"]) > 0], dim=0)
    all_scores = torch.cat([p["scores"] for p in preds_list if len(p["scores"]) > 0], dim=0)
    all_labels = torch.cat([p["labels"] for p in preds_list if len(p["labels"]) > 0], dim=0)
    if len(all_boxes) == 0:
        return {"boxes": all_boxes, "scores": all_scores, "labels": all_labels}
    nms_thr = dict(cfg.inference.nms_circle_thresholds)
    boxes_np, scores_np, labels_np = all_boxes.cpu().numpy(), all_scores.cpu().numpy(), all_labels.cpu().numpy()
    keep_all = []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_mask = labels_np == cls_idx
        if cls_mask.sum() == 0:
            continue
        cls_indices = np.where(cls_mask)[0]
        radius = nms_thr.get(cls_name, 2.0)
        kept = circle_nms_numpy(boxes_np[cls_indices], scores_np[cls_indices], radius)
        keep_all.extend(cls_indices[kept].tolist())
    keep = torch.tensor(sorted(keep_all), dtype=torch.long)
    return {"boxes": all_boxes[keep], "scores": all_scores[keep], "labels": all_labels[keep]}


def _predictions_to_openlabel(predictions, frame_id, frame_key, sample):
    boxes = predictions["boxes"]
    scores = predictions["scores"]
    labels = predictions["labels"]
    objects = {}
    for i in range(len(boxes)):
        box = boxes[i]
        score = float(scores[i].item()) if hasattr(scores[i], "item") else float(scores[i])
        label_idx = int(labels[i].item()) if hasattr(labels[i], "item") else int(labels[i])
        cls_name = IDX_TO_CLASS.get(label_idx, "CAR")
        x, y, z = float(box[0]), float(box[1]), float(box[2])
        length, width, height = float(box[3]), float(box[4]), float(box[5])
        yaw = float(box[6])
        q = yaw_to_quaternion(yaw)
        obj_uuid = str(uuid.uuid4())[:8]
        objects[obj_uuid] = {
            "object_data": {
                "name": f"{cls_name}_{obj_uuid}",
                "type": cls_name,
                "cuboid": {
                    "name": "shape3D",
                    "val": [x, y, z, float(q[0]), float(q[1]), float(q[2]), float(q[3]),
                            length, width, height],
                    "attributes": {
                        "text": [{"name": "occlusion_level", "val": "NOT_OCCLUDED"},
                                 {"name": "body_color", "val": ""},
                                 {"name": "sensor_id", "val": "s110_lidar_ouster_south"},
                                 {"name": "type", "val": ""}],
                        "num": [{"name": "num_points", "val": 0},
                                {"name": "number_of_trailers", "val": -1},
                                {"name": "score", "val": score}],
                        "boolean": [{"name": "is_electric", "val": False}],
                    },
                },
            }
        }
    return {
        "openlabel": {
            "metadata": {"schema_version": "1.0.0"},
            "coordinate_systems": {},
            "frames": {
                frame_key: {
                    "frame_properties": {
                        "timestamp": 0.0,
                        "image_file_names": [],
                        "point_cloud_file_names": [frame_id + ".pcd"],
                    },
                    "objects": objects,
                }
            },
        }
    }


import numpy as np
