import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class SepHead(nn.Module):
    """Separate head with shared backbone conv → independent output heads."""

    def __init__(
        self,
        in_channels: int,
        heads: Dict[str, Tuple[int, int]],  # {name: (out_ch, num_conv)}
        share_conv_channel: int = 64,
    ):
        super().__init__()

        # Shared convolution
        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, share_conv_channel, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # Individual prediction heads
        self.heads_dict = nn.ModuleDict()
        for head_name, (out_ch, num_conv) in heads.items():
            layers = []
            prev_ch = share_conv_channel
            for _ in range(num_conv - 1):
                layers += [
                    nn.Conv2d(prev_ch, share_conv_channel, 3, padding=1, bias=True),
                    nn.ReLU(inplace=True),
                ]
                prev_ch = share_conv_channel
            layers.append(nn.Conv2d(prev_ch, out_ch, 1, bias=True))
            self.heads_dict[head_name] = nn.Sequential(*layers)

        # Initialize heatmap head bias (focal loss init)
        if "heatmap" in self.heads_dict:
            self.heads_dict["heatmap"][-1].bias.data.fill_(-2.19)  # -log((1-0.1)/0.1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.shared_conv(x)
        return {name: head(x) for name, head in self.heads_dict.items()}


class CenterPointHead(nn.Module):
    """
    Multi-task CenterPoint head with IoU quality branch.
    """

    def __init__(
        self,
        in_channels: int,
        tasks: List[Dict],       # [{name: str, classes: List[str]}]
        all_classes: List[str],
        point_cloud_range: List[float],
        voxel_size: List[float],
        gaussian_overlap: float = 0.1,
        min_radius: int = 2,
        common_heads: Dict = None,
        share_conv_channel: int = 64,
        post_center_limit_range: List[float] = None,
        max_pool_nms: bool = True,
        score_threshold: float = 0.1,
        nms_circle_thresholds: Dict[str, float] = None,
        max_predictions: int = 500,
    ):
        super().__init__()

        self.tasks = tasks
        self.all_classes = all_classes
        self.pc_range = point_cloud_range
        self.voxel_size = voxel_size
        self.gaussian_overlap = gaussian_overlap
        self.min_radius = min_radius
        self.score_threshold = score_threshold
        self.max_predictions = max_predictions
        self.post_center_limit_range = post_center_limit_range or [-80, -80, -12, 80, 80, 4]

        # Class to task mapping
        self.cls_to_task = {}
        self.cls_to_task_cls_idx = {}
        for task_idx, task in enumerate(tasks):
            for cls_idx, cls_name in enumerate(task["classes"]):
                self.cls_to_task[cls_name] = task_idx
                self.cls_to_task_cls_idx[cls_name] = cls_idx

        # Default common heads
        if common_heads is None:
            common_heads = {
                "center": [2, 2],
                "center_z": [1, 2],
                "dim": [3, 2],
                "rot": [2, 2],
                "iou": [1, 2],
            }

        # Build one SepHead per task
        self.task_heads = nn.ModuleList()
        for task in tasks:
            num_cls = len(task["classes"])
            heads = {"heatmap": (num_cls, 2)}
            heads.update({k: tuple(v) for k, v in common_heads.items()})
            self.task_heads.append(
                SepHead(in_channels, heads, share_conv_channel)
            )

        # NMS parameters
        self.nms_circle_thresholds = nms_circle_thresholds or {}

        # BEV feature map size (computed from pc_range and voxel_size)
        x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
        vx, vy = voxel_size[0], voxel_size[1]
        self.nx = round((x_max - x_min) / vx)
        self.ny = round((y_max - y_min) / vy)

    def forward(
        self,
        features: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Args:
            features: [B, C, H, W] BEV features from neck
        Returns:
            list of per-task prediction dicts
        """
        return [head(features) for head in self.task_heads]

    # ─── Loss Computation ──────────────────────────────────────────────────────

    def compute_loss(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        gt_boxes: List[torch.Tensor],       # list of [M_i, 7] per sample
        gt_labels: List[torch.Tensor],      # list of [M_i] per sample
        feature_map_size: Tuple[int, int],  # (H, W) of head output
    ) -> Dict[str, torch.Tensor]:
        """
        Compute CenterPoint losses.

        Returns dict with:
          - loss_heatmap (focal)
          - loss_center (L1)
          - loss_center_z (L1)
          - loss_dim (L1)
          - loss_rot (L1)
          - loss_iou (BCE)
          - total_loss
        """
        batch_size = len(gt_boxes)
        H, W = feature_map_size
        device = predictions[0]["heatmap"].device

        # Build per-task GT heatmaps and regression targets
        task_heatmaps = []
        task_regression_targets = []

        for task_idx, task in enumerate(self.tasks):
            num_cls = len(task["classes"])
            heatmap_gt = torch.zeros(batch_size, num_cls, H, W, device=device)
            # Regression targets [B, max_objs, 8]: (cx, cy, z, l, w, h, sin_yaw, cos_yaw)
            max_objs = 500
            regression_gt = torch.zeros(batch_size, max_objs, 8, device=device)
            regression_mask = torch.zeros(batch_size, max_objs, device=device, dtype=torch.bool)
            regression_indices = torch.zeros(batch_size, max_objs, device=device, dtype=torch.long)

            for b in range(batch_size):
                boxes_b = gt_boxes[b]   # [M, 7]
                labels_b = gt_labels[b] # [M]
                if len(boxes_b) == 0:
                    continue

                obj_count = 0
                for obj_idx in range(len(boxes_b)):
                    box = boxes_b[obj_idx]
                    label = labels_b[obj_idx].item()
                    cls_name = self.all_classes[label]

                    if cls_name not in self.cls_to_task:
                        continue
                    if self.cls_to_task[cls_name] != task_idx:
                        continue

                    task_cls_idx = self.cls_to_task_cls_idx[cls_name]

                    # Convert box center to feature map coordinates
                    x_bev = (box[0] - self.pc_range[0]) / self.voxel_size[0]
                    y_bev = (box[1] - self.pc_range[1]) / self.voxel_size[1]

                    # Scale to feature map resolution
                    stride_x = self.nx / W
                    stride_y = self.ny / H
                    x_feat = x_bev / stride_x
                    y_feat = y_bev / stride_y

                    if not (0 <= x_feat < W and 0 <= y_feat < H):
                        continue

                    xi = int(x_feat.item())
                    yi = int(y_feat.item())

                    # Compute Gaussian radius from box dimensions
                    radius = self._gaussian_radius(
                        box[3].item() / (self.voxel_size[0] * stride_x),
                        box[4].item() / (self.voxel_size[1] * stride_y),
                    )
                    radius = max(int(radius), self.min_radius)

                    # Draw Gaussian
                    heatmap_gt[b, task_cls_idx] = self._draw_gaussian(
                        heatmap_gt[b, task_cls_idx], (xi, yi), radius
                    )

                    # Store regression target
                    if obj_count < max_objs:
                        regression_gt[b, obj_count, 0] = x_feat - xi  # sub-voxel offset x
                        regression_gt[b, obj_count, 1] = y_feat - yi  # sub-voxel offset y
                        regression_gt[b, obj_count, 2] = box[2]       # z
                        regression_gt[b, obj_count, 3] = torch.log(box[3].clamp(min=1e-3))  # log(l)
                        regression_gt[b, obj_count, 4] = torch.log(box[4].clamp(min=1e-3))  # log(w)
                        regression_gt[b, obj_count, 5] = torch.log(box[5].clamp(min=1e-3))  # log(h)
                        regression_gt[b, obj_count, 6] = torch.sin(box[6])   # sin(yaw)
                        regression_gt[b, obj_count, 7] = torch.cos(box[6])   # cos(yaw)
                        regression_mask[b, obj_count] = True
                        regression_indices[b, obj_count] = yi * W + xi
                        obj_count += 1

            task_heatmaps.append((heatmap_gt, regression_gt, regression_mask, regression_indices))

        # Compute losses
        total_heatmap_loss = torch.tensor(0.0, device=device)
        total_center_loss = torch.tensor(0.0, device=device)
        total_z_loss = torch.tensor(0.0, device=device)
        total_dim_loss = torch.tensor(0.0, device=device)
        total_rot_loss = torch.tensor(0.0, device=device)
        total_giou_loss = torch.tensor(0.0, device=device)
        total_iou_loss = torch.tensor(0.0, device=device)

        for task_idx, (pred, (hm_gt, reg_gt, reg_mask, reg_idx)) in enumerate(
            zip(predictions, task_heatmaps)
        ):
            # Heatmap loss (Gaussian Focal Loss)
            hm_pred = torch.sigmoid(pred["heatmap"])
            total_heatmap_loss = total_heatmap_loss + gaussian_focal_loss(hm_pred, hm_gt)

            # Regression losses (only at GT locations)
            if reg_mask.sum() == 0:
                continue

            batch_size_t = reg_gt.shape[0]

            # Gather predictions at GT locations
            reg_idx_flat = reg_idx  # [B, max_objs]

            # Extract predictions at GT positions
            for head_name, target_cols, log_transform in [
                ("center", [0, 1], False),
                ("center_z", [2], False),
                ("dim", [3, 4, 5], True),
                ("rot", [6, 7], False),
            ]:
                if head_name not in pred:
                    continue
                pred_map = pred[head_name]  # [B, C, H, W]
                C_head = pred_map.shape[1]

                # Flatten spatial dims
                pred_flat = pred_map.view(batch_size_t, C_head, -1)  # [B, C, H*W]

                # Gather at GT locations
                idx = reg_idx_flat.unsqueeze(1).expand(-1, C_head, -1)  # [B, C, max_objs]
                pred_at_gt = pred_flat.gather(2, idx)  # [B, C, max_objs]
                pred_at_gt = pred_at_gt.permute(0, 2, 1)  # [B, max_objs, C]

                target = reg_gt[..., target_cols]  # [B, max_objs, C_target]
                mask = reg_mask.unsqueeze(-1).expand_as(target)  # [B, max_objs, C]

                if log_transform:
                    # For dimensions, target is already log-transformed
                    pass

                loss = F.l1_loss(pred_at_gt[mask], target[mask], reduction="mean")

                if head_name == "center":
                    total_center_loss = total_center_loss + loss
                elif head_name == "center_z":
                    total_z_loss = total_z_loss + loss
                elif head_name == "dim":
                    total_dim_loss = total_dim_loss + loss
                elif head_name == "rot":
                    total_rot_loss = total_rot_loss + loss

            # ── GIoU regression loss + proper IoU quality target ──────────────
            if reg_mask.sum() > 0 and "center" in pred and "dim" in pred:
                stride_x = self.nx / W
                stride_y = self.ny / H
                xi_float = (reg_idx_flat % W).float()   # [B, max_objs]
                yi_float = (reg_idx_flat // W).float()

                def _gather_head(feat_map, C):
                    flat = feat_map.view(batch_size_t, C, -1)
                    idx = reg_idx_flat.unsqueeze(1).expand(-1, C, -1)
                    return flat.gather(2, idx).permute(0, 2, 1)  # [B, max_objs, C]

                p_ctr = _gather_head(pred["center"], 2)  # [B, max_objs, 2]
                p_dim = _gather_head(pred["dim"],    3)  # [B, max_objs, 3]

                # Predicted world-space BEV box
                x_pred = (xi_float + p_ctr[..., 0] + 0.5) * stride_x * self.voxel_size[0] + self.pc_range[0]
                y_pred = (yi_float + p_ctr[..., 1] + 0.5) * stride_y * self.voxel_size[1] + self.pc_range[1]
                l_pred = torch.exp(p_dim[..., 0].clamp(-3, 3))
                w_pred = torch.exp(p_dim[..., 1].clamp(-3, 3))

                # GT world-space BEV box (decoded from regression targets)
                x_gt = (xi_float + reg_gt[..., 0] + 0.5) * stride_x * self.voxel_size[0] + self.pc_range[0]
                y_gt = (yi_float + reg_gt[..., 1] + 0.5) * stride_y * self.voxel_size[1] + self.pc_range[1]
                l_gt = torch.exp(reg_gt[..., 3])
                w_gt = torch.exp(reg_gt[..., 4])

                valid = reg_mask  # [B, max_objs]
                pred_bev = torch.stack([x_pred, y_pred, l_pred, w_pred], -1)[valid]
                gt_bev   = torch.stack([x_gt,   y_gt,   l_gt,   w_gt],   -1)[valid]

                if pred_bev.shape[0] > 0:
                    giou_loss_vals, bev_iou = bev_giou_loss(pred_bev, gt_bev)
                    total_giou_loss = total_giou_loss + giou_loss_vals.mean()

                    # IoU quality head: L1 regression to actual BEV IoU
                    if "iou" in pred:
                        p_iou = _gather_head(pred["iou"], 1)[..., 0]  # [B, max_objs]
                        iou_tgt = bev_iou.detach().clamp(0.0, 1.0)
                        iou_loss = F.l1_loss(
                            torch.sigmoid(p_iou[valid]),
                            iou_tgt,
                            reduction="mean",
                        )
                        total_iou_loss = total_iou_loss + iou_loss

        num_tasks = len(self.tasks)
        losses = {
            "loss_heatmap": total_heatmap_loss / num_tasks,
            "loss_center": total_center_loss / num_tasks,
            "loss_center_z": total_z_loss / num_tasks,
            "loss_dim": total_dim_loss / num_tasks,
            "loss_rot": total_rot_loss / num_tasks,
            "loss_giou": total_giou_loss / num_tasks,
            "loss_iou": total_iou_loss / num_tasks,
        }
        losses["total_loss"] = (
            losses["loss_heatmap"] * 1.0 +
            (losses["loss_center"] + losses["loss_center_z"] +
             losses["loss_dim"] + losses["loss_rot"]) * 2.0 +
            losses["loss_giou"] * 1.0 +   # GIoU: smoother box regression signal
            losses["loss_iou"] * 1.0      # IoU quality: L1 to actual BEV IoU
        )

        return losses

    # ─── Post-processing / Inference ──────────────────────────────────────────

    def decode_predictions(
        self,
        predictions: List[Dict[str, torch.Tensor]],
        batch_size: int,
    ) -> List[Dict]:
        """
        Decode raw head outputs to boxes.

        Returns list (per batch sample) of:
          {"boxes": [N,7], "scores": [N], "labels": [N] (global class idx)}
        """
        results = [{
            "boxes": torch.zeros((0, 7)),
            "scores": torch.zeros(0),
            "labels": torch.zeros(0, dtype=torch.long),
        } for _ in range(batch_size)]

        for task_idx, (task, pred) in enumerate(zip(self.tasks, predictions)):
            H, W = pred["heatmap"].shape[2], pred["heatmap"].shape[3]
            stride_x = self.nx / W
            stride_y = self.ny / H

            heatmap = torch.sigmoid(pred["heatmap"])  # [B, num_cls, H, W]

            # Apply max-pool for NMS-free peak finding
            if True:  # max_pool_nms
                heatmap = self._heatmap_nms(heatmap)

            # Decode for each batch sample
            for b in range(batch_size):
                hm_b = heatmap[b]  # [num_cls, H, W]

                # Find top-K peaks
                scores_b, cls_ids_b, ys_b, xs_b = self._topk(hm_b, K=self.max_predictions)
                # scores_b: [K], cls_ids_b: [K], ys_b, xs_b: [K]

                mask = scores_b > self.score_threshold
                if mask.sum() == 0:
                    continue

                scores_b = scores_b[mask]
                cls_ids_b = cls_ids_b[mask]
                ys_b = ys_b[mask]
                xs_b = xs_b[mask]

                # Decode box parameters from heads
                # Center offset
                if "center" in pred:
                    center = pred["center"][b]  # [2, H, W]
                    dx = center[0, ys_b, xs_b]
                    dy = center[1, ys_b, xs_b]
                else:
                    dx = torch.zeros_like(scores_b)
                    dy = torch.zeros_like(scores_b)

                # Absolute world coordinates
                x_world = (xs_b.float() + dx + 0.5) * stride_x * self.voxel_size[0] + self.pc_range[0]
                y_world = (ys_b.float() + dy + 0.5) * stride_y * self.voxel_size[1] + self.pc_range[1]

                # Z
                if "center_z" in pred:
                    z_world = pred["center_z"][b, 0, ys_b, xs_b]
                else:
                    z_world = torch.full_like(scores_b, -6.0)

                # Dimensions (log-encoded)
                if "dim" in pred:
                    dim = pred["dim"][b]  # [3, H, W]
                    l = torch.exp(dim[0, ys_b, xs_b].clamp(-3, 3))
                    w = torch.exp(dim[1, ys_b, xs_b].clamp(-3, 3))
                    h = torch.exp(dim[2, ys_b, xs_b].clamp(-3, 3))
                else:
                    l = torch.ones_like(scores_b) * 4.0
                    w = torch.ones_like(scores_b) * 2.0
                    h = torch.ones_like(scores_b) * 1.5

                # Rotation
                if "rot" in pred:
                    sin_yaw = pred["rot"][b, 0, ys_b, xs_b]
                    cos_yaw = pred["rot"][b, 1, ys_b, xs_b]
                    yaw = torch.atan2(sin_yaw, cos_yaw)
                else:
                    yaw = torch.zeros_like(scores_b)

                # IoU quality (novel: re-rank by score × iou)
                if "iou" in pred:
                    iou_quality = torch.sigmoid(pred["iou"][b, 0, ys_b, xs_b])
                    scores_b = (scores_b * iou_quality).sqrt()  # geometric mean

                # Assemble boxes [N, 7]: x, y, z, l, w, h, yaw
                boxes_b = torch.stack([x_world, y_world, z_world, l, w, h, yaw], dim=1)

                # Filter by post-processing range
                plr = self.post_center_limit_range
                valid = (
                    (boxes_b[:, 0] >= plr[0]) & (boxes_b[:, 0] <= plr[3]) &
                    (boxes_b[:, 1] >= plr[1]) & (boxes_b[:, 1] <= plr[4]) &
                    (boxes_b[:, 2] >= plr[2]) & (boxes_b[:, 2] <= plr[5])
                )
                boxes_b = boxes_b[valid]
                scores_b = scores_b[valid]
                cls_ids_b = cls_ids_b[valid]

                if len(boxes_b) == 0:
                    continue

                # Map task-local class ids to global class ids
                global_labels = torch.tensor(
                    [self.all_classes.index(task["classes"][c.item()]) for c in cls_ids_b],
                    dtype=torch.long, device=boxes_b.device
                )

                # Accumulate results
                prev = results[b]
                results[b] = {
                    "boxes": torch.cat([prev["boxes"].to(boxes_b.device), boxes_b], dim=0),
                    "scores": torch.cat([prev["scores"].to(scores_b.device), scores_b], dim=0),
                    "labels": torch.cat([prev["labels"].to(global_labels.device), global_labels], dim=0),
                }

        # Apply per-class circle NMS
        for b in range(batch_size):
            res = results[b]
            if len(res["boxes"]) == 0:
                continue
            keep = self._apply_nms(res["boxes"], res["scores"], res["labels"])
            results[b] = {
                "boxes": res["boxes"][keep],
                "scores": res["scores"][keep],
                "labels": res["labels"][keep],
            }

        return results

    def _apply_nms(
        self,
        boxes: torch.Tensor,  # [N, 7]
        scores: torch.Tensor, # [N]
        labels: torch.Tensor, # [N]
    ) -> torch.Tensor:
        """Apply per-class circle NMS, return kept indices."""
        from src.utils.geometry import circle_nms_numpy
        boxes_np = boxes.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()

        keep_all = []
        for cls_idx, cls_name in enumerate(self.all_classes):
            cls_mask = labels_np == cls_idx
            if cls_mask.sum() == 0:
                continue

            cls_indices = np.where(cls_mask)[0]
            cls_boxes = boxes_np[cls_indices]
            cls_scores = scores_np[cls_indices]

            radius = self.nms_circle_thresholds.get(cls_name, 2.0)
            kept_local = circle_nms_numpy(cls_boxes, cls_scores, radius)
            keep_all.extend(cls_indices[kept_local].tolist())

        if not keep_all:
            return torch.zeros(0, dtype=torch.long)
        return torch.tensor(sorted(keep_all), dtype=torch.long)

    @staticmethod
    def _heatmap_nms(heatmap: torch.Tensor, kernel: int = 3) -> torch.Tensor:
        """Local maximum suppression via max-pool."""
        pad = (kernel - 1) // 2
        hmax = F.max_pool2d(heatmap, kernel, stride=1, padding=pad)
        keep = (hmax == heatmap).float()
        return heatmap * keep

    @staticmethod
    def _topk(heatmap: torch.Tensor, K: int) -> Tuple:
        """Extract top-K peaks from heatmap [num_cls, H, W]."""
        num_cls, H, W = heatmap.shape
        hm_flat = heatmap.view(num_cls, -1)  # [num_cls, H*W]

        # Top-K per class, then merge
        K_per_cls = max(1, K // num_cls)
        all_scores, all_cls, all_y, all_x = [], [], [], []

        for c in range(num_cls):
            k = min(K_per_cls, H * W)
            topk_scores, topk_inds = hm_flat[c].topk(k)
            topk_y = topk_inds // W
            topk_x = topk_inds % W
            all_scores.append(topk_scores)
            all_cls.append(torch.full((k,), c, dtype=torch.long, device=heatmap.device))
            all_y.append(topk_y)
            all_x.append(topk_x)

        all_scores = torch.cat(all_scores)
        all_cls = torch.cat(all_cls)
        all_y = torch.cat(all_y)
        all_x = torch.cat(all_x)

        # Keep global top-K
        if len(all_scores) > K:
            _, top_k = all_scores.topk(K)
            all_scores = all_scores[top_k]
            all_cls = all_cls[top_k]
            all_y = all_y[top_k]
            all_x = all_x[top_k]

        return all_scores, all_cls, all_y, all_x

    @staticmethod
    def _gaussian_radius(height: float, width: float, min_overlap: float = 0.1) -> float:
        """Compute Gaussian radius for box of given size."""
        a1 = 1
        b1 = height + width
        c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
        sq1 = np.sqrt(b1**2 - 4 * a1 * c1)
        r1 = (b1 - sq1) / (2 * a1)
        return r1

    @staticmethod
    def _draw_gaussian(
        heatmap: torch.Tensor,  # [H, W]
        center: Tuple[int, int],
        radius: int,
    ) -> torch.Tensor:
        """Draw a 2D Gaussian on the heatmap."""
        H, W = heatmap.shape
        cx, cy = center

        # Gaussian kernel
        diameter = 2 * radius + 1
        sigma = diameter / 6.0
        y = torch.arange(diameter, device=heatmap.device) - radius
        gaussian_1d = torch.exp(-0.5 * (y / sigma) ** 2)
        gaussian = gaussian_1d[:, None] * gaussian_1d[None, :]  # [D, D]

        # Clip to valid region
        x_min = max(0, cx - radius)
        x_max = min(W, cx + radius + 1)
        y_min = max(0, cy - radius)
        y_max = min(H, cy + radius + 1)

        gx_min = radius - (cx - x_min)
        gx_max = radius + (x_max - cx)
        gy_min = radius - (cy - y_min)
        gy_max = radius + (y_max - cy)

        if x_min < x_max and y_min < y_max and gx_min < gx_max and gy_min < gy_max:
            heatmap[y_min:y_max, x_min:x_max] = torch.maximum(
                heatmap[y_min:y_max, x_min:x_max],
                gaussian[gy_min:gy_max, gx_min:gx_max],
            )

        return heatmap


def bev_giou_loss(
    pred_boxes: torch.Tensor,  # [N, 4]  (cx, cy, l, w)  world coords
    gt_boxes: torch.Tensor,    # [N, 4]  same format
) -> tuple:
    """
    Axis-aligned GIoU loss for BEV boxes.

    Ignores heading — treats boxes as axis-aligned rectangles in the BEV plane.
    This is a good approximation for common road objects and provides smooth
    gradient flow even for non-overlapping predictions (unlike IoU which gives
    zero gradient when boxes don't overlap).

    Reference: "Generalized Intersection over Union" (Rezatofighi et al., CVPR 2019)

    Returns:
        giou_loss: [N]  (1 − GIoU), in [0, 2]
        iou:       [N]  standard IoU in [0, 1], used as quality head target
    """
    # Convert (cx, cy, l, w) → (x1, y1, x2, y2)
    px1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    py1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    px2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    py2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

    gx1 = gt_boxes[:, 0] - gt_boxes[:, 2] / 2
    gy1 = gt_boxes[:, 1] - gt_boxes[:, 3] / 2
    gx2 = gt_boxes[:, 0] + gt_boxes[:, 2] / 2
    gy2 = gt_boxes[:, 1] + gt_boxes[:, 3] / 2

    # Intersection
    ix1 = torch.max(px1, gx1)
    iy1 = torch.max(py1, gy1)
    ix2 = torch.min(px2, gx2)
    iy2 = torch.min(py2, gy2)
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)

    # Areas
    pred_area = (px2 - px1).clamp(0) * (py2 - py1).clamp(0)
    gt_area   = (gx2 - gx1).clamp(0) * (gy2 - gy1).clamp(0)
    union = pred_area + gt_area - inter + 1e-7

    iou = inter / union

    # Smallest enclosing box
    ex1 = torch.min(px1, gx1)
    ey1 = torch.min(py1, gy1)
    ex2 = torch.max(px2, gx2)
    ey2 = torch.max(py2, gy2)
    enclosing = (ex2 - ex1).clamp(0) * (ey2 - ey1).clamp(0) + 1e-7

    giou = iou - (enclosing - union) / enclosing
    return 1.0 - giou, iou  # (loss, iou)


def gaussian_focal_loss(
    pred: torch.Tensor,  # [B, C, H, W] sigmoid output
    gt: torch.Tensor,    # [B, C, H, W] Gaussian heatmap in [0,1]
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """
    Modified focal loss for Gaussian heatmap targets (CornerNet/CenterPoint style).
    """
    pos_mask = gt.eq(1).float()
    neg_mask = 1.0 - pos_mask
    neg_weights = (1.0 - gt).pow(beta)

    # 1e-4 is the safe floor for fp16 (fp16 min normal ≈ 6.1e-5; 1e-6 underflows to 0 → log(0)=NaN)
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pos_loss = pos_mask * (1 - pred).pow(alpha) * torch.log(pred)
    neg_loss = neg_mask * neg_weights * pred.pow(alpha) * torch.log(1 - pred)

    num_pos = pos_mask.sum().clamp(min=1)
    loss = -(pos_loss + neg_loss).sum() / num_pos
    return loss


# numpy import for NMS
import numpy as np
