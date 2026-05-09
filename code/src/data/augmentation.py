import numpy as np
from typing import Dict, List, Optional, Tuple

from src.utils.geometry import limit_period


class Augmentation3D:
    """Composable 3D augmentation pipeline that also returns the augmentation transform."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.gt_paste_cfg = cfg.get("gt_paste", {})
        self.flip_x_prob = cfg.get("random_flip_x", 0.5)
        self.flip_y_prob = cfg.get("random_flip_y", 0.5)
        self.rot_range = cfg.get("random_rotation", [-0.7854, 0.7854])
        self.scale_range = cfg.get("random_scale", [0.95, 1.05])
        self.trans_range = cfg.get("random_translation", [-1.0, 1.0])
        self.point_dropout = cfg.get("point_dropout", 0.0)
        self.intensity_noise = cfg.get("intensity_noise", 0.0)
        self.point_xyz_noise = cfg.get("point_xyz_noise", 0.0)

    def __call__(
        self,
        points: np.ndarray,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        gt_database: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply augmentation pipeline.

        Returns:
            points, gt_boxes, gt_labels, T_aug (4×4 float64)

        T_aug maps points from ORIGINAL LiDAR space to AUGMENTED LiDAR space.
        Camera BEV projection uses T_aug^{-1} to bring BEV grid points back
        to original space before projecting to image coordinates.
        """
        T_aug = np.eye(4, dtype=np.float64)

        # 1. GT-Paste (no 3D transform → T_aug unchanged)
        if (self.gt_paste_cfg.get("enabled", False) and
                gt_database is not None and len(gt_database) > 0):
            points, gt_boxes, gt_labels = self._gt_paste(
                points, gt_boxes, gt_labels, gt_database
            )

        # 2. Random flip X (negate Y)
        if np.random.random() < self.flip_x_prob:
            points, gt_boxes = self._flip_x(points, gt_boxes)
            T_flip = np.diag([1.0, -1.0, 1.0, 1.0])
            T_aug = T_flip @ T_aug

        # 3. Random flip Y (negate X)
        if np.random.random() < self.flip_y_prob:
            points, gt_boxes = self._flip_y(points, gt_boxes)
            T_flip = np.diag([-1.0, 1.0, 1.0, 1.0])
            T_aug = T_flip @ T_aug

        # 4. Random global rotation
        angle = np.random.uniform(*self.rot_range)
        points, gt_boxes = self._rotate(points, gt_boxes, angle)
        ca, sa = np.cos(angle), np.sin(angle)
        T_rot = np.array([
            [ca, -sa, 0, 0],
            [sa,  ca, 0, 0],
            [0,   0,  1, 0],
            [0,   0,  0, 1],
        ], dtype=np.float64)
        T_aug = T_rot @ T_aug

        # 5. Random scaling
        scale = np.random.uniform(*self.scale_range)
        points, gt_boxes = self._scale(points, gt_boxes, scale)
        T_scale = np.diag([scale, scale, scale, 1.0])
        T_aug = T_scale @ T_aug

        # 6. Random translation
        tx = np.random.uniform(*self.trans_range)
        ty = np.random.uniform(*self.trans_range)
        points, gt_boxes = self._translate(points, gt_boxes, tx, ty)
        T_trans = np.eye(4, dtype=np.float64)
        T_trans[0, 3] = tx
        T_trans[1, 3] = ty
        T_aug = T_trans @ T_aug

        # 7. Point dropout
        if self.point_dropout > 0:
            keep = np.random.random(len(points)) > self.point_dropout
            points = points[keep]

        # 8. Intensity noise
        if self.intensity_noise > 0:
            noise = np.random.uniform(-self.intensity_noise, self.intensity_noise, len(points))
            points[:, 3] = np.clip(points[:, 3] + noise, 0, 1)

        # 9. XYZ position noise
        if self.point_xyz_noise > 0:
            points = points.copy()
            points[:, :3] += np.random.randn(len(points), 3).astype(np.float32) * self.point_xyz_noise

        return points, gt_boxes, gt_labels, T_aug

    # ─── GT-Paste ──────────────────────────────────────────────────────────────

    def _gt_paste(self, points, gt_boxes, gt_labels, gt_database):
        from src.utils.geometry import CLASS_TO_IDX, IDX_TO_CLASS

        max_per_class = self.gt_paste_cfg.get("max_num_objects_per_class", {})
        min_points = self.gt_paste_cfg.get("min_points", 5)

        sampled_boxes = []
        sampled_labels = []
        sampled_points_list = []

        for cls_name, max_count in max_per_class.items():
            if cls_name not in gt_database or not gt_database[cls_name]:
                continue

            available = [obj for obj in gt_database[cls_name]
                         if obj["num_points"] >= min_points]
            if not available:
                continue

            num_sample = np.random.randint(0, max_count + 1)
            if num_sample == 0:
                continue

            sampled_objects = np.random.choice(
                available, min(num_sample, len(available)), replace=False
            )

            for obj in sampled_objects:
                new_box = obj["box"].copy()
                new_box[0] += np.random.uniform(-2.0, 2.0)
                new_box[1] += np.random.uniform(-2.0, 2.0)
                new_box[6] += np.random.uniform(-np.pi / 4, np.pi / 4)

                all_existing = np.concatenate(
                    [gt_boxes, np.array(sampled_boxes)], axis=0
                ) if sampled_boxes else gt_boxes

                if len(all_existing) > 0 and self._check_collision(new_box, all_existing):
                    continue

                cos_a, sin_a = np.cos(new_box[6]), np.sin(new_box[6])
                local_pts = obj["points_local"].copy()
                world_pts = local_pts.copy()
                world_pts[:, 0] = cos_a * local_pts[:, 0] - sin_a * local_pts[:, 1] + new_box[0]
                world_pts[:, 1] = sin_a * local_pts[:, 0] + cos_a * local_pts[:, 1] + new_box[1]
                world_pts[:, 2] = local_pts[:, 2] + new_box[2]

                sampled_boxes.append(new_box)
                sampled_labels.append(CLASS_TO_IDX[cls_name])
                sampled_points_list.append(world_pts)

        if not sampled_boxes:
            return points, gt_boxes, gt_labels

        new_boxes_arr = np.array(sampled_boxes)
        points = self._remove_points_in_boxes(points, new_boxes_arr)

        all_new_points = np.concatenate(sampled_points_list, axis=0)
        points = np.concatenate([points, all_new_points], axis=0)
        gt_boxes = np.concatenate([gt_boxes, new_boxes_arr], axis=0) if len(gt_boxes) > 0 else new_boxes_arr
        gt_labels = np.concatenate([gt_labels, np.array(sampled_labels, dtype=np.int64)], axis=0)

        return points, gt_boxes, gt_labels

    def _check_collision(self, new_box, existing_boxes):
        dx = np.abs(new_box[0] - existing_boxes[:, 0])
        dy = np.abs(new_box[1] - existing_boxes[:, 1])
        half_x = (new_box[3] + existing_boxes[:, 3]) / 2 + 0.5
        half_y = (new_box[4] + existing_boxes[:, 4]) / 2 + 0.5
        return bool(np.any((dx < half_x) & (dy < half_y)))

    def _remove_points_in_boxes(self, points, boxes):
        inside_any = np.zeros(len(points), dtype=bool)
        for box in boxes:
            x, y, z, l, w, h, yaw = box
            cos_a, sin_a = np.cos(-yaw), np.sin(-yaw)
            dx = points[:, 0] - x
            dy = points[:, 1] - y
            dz = points[:, 2] - z
            lx = cos_a * dx - sin_a * dy
            ly = sin_a * dx + cos_a * dy
            inside = (np.abs(lx) <= l / 2) & (np.abs(ly) <= w / 2) & (np.abs(dz) <= h / 2)
            inside_any |= inside
        return points[~inside_any]

    # ─── Geometric transforms ──────────────────────────────────────────────────

    @staticmethod
    def _flip_x(points, gt_boxes):
        points = points.copy()
        gt_boxes = gt_boxes.copy()
        points[:, 1] = -points[:, 1]
        if len(gt_boxes) > 0:
            gt_boxes[:, 1] = -gt_boxes[:, 1]
            gt_boxes[:, 6] = -gt_boxes[:, 6]
        return points, gt_boxes

    @staticmethod
    def _flip_y(points, gt_boxes):
        points = points.copy()
        gt_boxes = gt_boxes.copy()
        points[:, 0] = -points[:, 0]
        if len(gt_boxes) > 0:
            gt_boxes[:, 0] = -gt_boxes[:, 0]
            gt_boxes[:, 6] = np.pi - gt_boxes[:, 6]
        return points, gt_boxes

    @staticmethod
    def _rotate(points, gt_boxes, angle):
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_mat = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        points = points.copy()
        points[:, :2] = points[:, :2] @ rot_mat.T
        if len(gt_boxes) > 0:
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, :2] = gt_boxes[:, :2] @ rot_mat.T
            gt_boxes[:, 6] += angle
        return points, gt_boxes

    @staticmethod
    def _scale(points, gt_boxes, scale):
        points = points.copy()
        points[:, :3] *= scale
        if len(gt_boxes) > 0:
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, :6] *= scale
        return points, gt_boxes

    @staticmethod
    def _translate(points, gt_boxes, tx, ty):
        points = points.copy()
        points[:, 0] += tx
        points[:, 1] += ty
        if len(gt_boxes) > 0:
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, 0] += tx
            gt_boxes[:, 1] += ty
        return points, gt_boxes
