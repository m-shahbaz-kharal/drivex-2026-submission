from typing import Dict, List
import torch
import numpy as np


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate a list of samples into a batch.

    Points and GT boxes have variable sizes.
    Camera images are stacked into a single tensor.
    """
    batch_size = len(batch)

    # Stack variable-length point clouds with batch index
    all_points = []
    for i, sample in enumerate(batch):
        pts = sample["points"]
        batch_idx = torch.full((len(pts), 1), i, dtype=torch.float32)
        all_points.append(torch.cat([batch_idx, pts], dim=1))

    # Camera images: [B, N_cam, 3, H, W] (optional)
    has_images = "images" in batch[0]
    images = None
    proj_mats = None
    if has_images:
        images = torch.stack([s["images"] for s in batch], dim=0)   # [B, N_cam, 3, H, W]
        proj_mats = torch.stack([s["proj_mats"] for s in batch], dim=0)  # [B, N_cam, 3, 4]

    # Augmentation transforms: [B, 4, 4]
    T_augs = torch.stack([s["T_aug"] for s in batch], dim=0)

    result = {
        "points": torch.cat(all_points, dim=0) if all_points else torch.zeros((0, 5)),
        "gt_boxes": [s["gt_boxes"] for s in batch],
        "gt_labels": [s["gt_labels"] for s in batch],
        "T_augs": T_augs,
        "frame_ids": [s["frame_id"] for s in batch],
        "batch_size": batch_size,
    }

    if has_images:
        result["images"] = images
        result["proj_mats"] = proj_mats

    return result
