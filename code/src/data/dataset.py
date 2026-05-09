import json
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.geometry import CLASSES, CLASS_TO_IDX, IDX_TO_CLASS, quaternion_to_yaw
from src.utils.pcd_io import read_pcd


# Camera names in the order they appear in frame_properties.image_file_names
CAMERA_ORDER = [
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
    "s110_camera_basler_north_8mm",
    "s110_camera_basler_east_8mm",
    "vehicle_camera_basler_16mm",
]


def _load_projection_matrices(calib_dir: str) -> Dict[str, np.ndarray]:
    """
    Load 3×4 projection matrices from s110_lidar_ouster_south frame to
    each camera's image plane.

    south1, south2: use 'projection_from_s110_lidar_ouster_south' directly.
    north, east:    computed as P_base_to_cam @ T_lidar_to_base.
    """
    calib_dir = Path(calib_dir)
    proj_matrices = {}

    # Load lidar-to-base transform (needed for north/east cameras)
    lidar_calib_path = calib_dir / "s110_lidar_ouster_south.json"
    with open(lidar_calib_path) as f:
        lidar_calib = json.load(f)
    T_lidar_to_base = np.array(
        lidar_calib["transformation_matrix_s110_lidar_ouster_south_to_s110_base"],
        dtype=np.float64
    )  # 4×4

    cam_configs = {
        "s110_camera_basler_south1_8mm": {"direct_key": "projection_from_s110_lidar_ouster_south"},
        "s110_camera_basler_south2_8mm": {"direct_key": "projection_from_s110_lidar_ouster_south"},
        "s110_camera_basler_north_8mm":  {"via_base": True},
        "s110_camera_basler_east_8mm":   {"via_base": True},
    }

    for cam_name, cfg_entry in cam_configs.items():
        cam_path = calib_dir / f"{cam_name}.json"
        with open(cam_path) as f:
            cam_calib = json.load(f)

        if "direct_key" in cfg_entry:
            P = np.array(cam_calib[cfg_entry["direct_key"]], dtype=np.float64)  # 3×4
        else:
            # P_base_to_cam (3×4) @ T_lidar_to_base (4×4) → 3×4
            pm = cam_calib.get("projection_matrix", [])
            if not pm or (isinstance(pm, list) and len(pm) == 0):
                print(f"  Skipping {cam_name}: empty projection_matrix")
                continue
            P_base = np.array(pm, dtype=np.float64)  # 3×4
            if P_base.ndim != 2 or P_base.shape != (3, 4):
                print(f"  Skipping {cam_name}: unexpected P shape {P_base.shape}")
                continue
            P = P_base @ T_lidar_to_base

        proj_matrices[cam_name] = P

    return proj_matrices


class TUMTrafDataset(Dataset):
    """
    Multi-modal TUMTraf V2X dataset.

    Returns per-sample dict with:
      - points:      [N, 4] float32 (x, y, z, intensity) in LiDAR frame
      - gt_boxes:    [M, 7] float32 (x, y, z, l, w, h, yaw)
      - gt_labels:   [M] int64
      - images:      [N_cam, 3, H, W] float32 normalised (or None)
      - T_aug:       [4, 4] float64 — LiDAR-space augmentation transform
      - proj_mats:   [N_cam, 3, 4] float32 — fixed lidar→image projection matrices
      - frame_id:    str
    """

    CLASSES = CLASSES
    CLASS_TO_IDX = CLASS_TO_IDX

    def __init__(
        self,
        dataset_root: str,
        split: str,
        point_cloud_range: List[float],
        calib_dir: Optional[str] = None,
        point_cloud_source: str = "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered",
        min_points: int = 1,
        augmentation=None,
        camera_cfg: Optional[dict] = None,  # from cfg.data.camera
        classes: Optional[List[str]] = None,
        voxel_size: List[float] = None,
        gt_database_path: Optional[str] = None,
        load_images: bool = True,
    ):
        self.root = Path(dataset_root)
        self.split = split
        self.pc_range = point_cloud_range
        self.pc_source = point_cloud_source
        self.min_points = min_points
        self.augmentation = augmentation
        self.classes = classes or CLASSES
        self.voxel_size = voxel_size or [0.1, 0.1, 0.2]
        self.load_images = load_images
        self.camera_cfg = camera_cfg

        # Build file list
        split_dir = self.root / split
        self.label_dir = split_dir / "labels_point_clouds" / point_cloud_source
        self.pc_dir = split_dir / "point_clouds" / point_cloud_source
        self.img_root = split_dir / "images"

        self.sample_files = sorted(self.label_dir.glob("*.json"))
        if len(self.sample_files) == 0:
            raise ValueError(f"No label files found in {self.label_dir}")

        # Load GT database
        self.gt_database = None
        if gt_database_path and os.path.exists(gt_database_path) and split == "train":
            with open(gt_database_path, "rb") as f:
                self.gt_database = pickle.load(f)
            print(f"Loaded GT database: {sum(len(v) for v in self.gt_database.values())} objects")

        # Load camera calibration
        self.proj_matrices = None
        self.camera_names = []
        self.img_w, self.img_h = 800, 512  # default

        if load_images and calib_dir is not None:
            try:
                self.proj_matrices = _load_projection_matrices(calib_dir)
                if camera_cfg is not None:
                    self.camera_names = [c["name"] for c in camera_cfg["cameras"]]
                    self.img_w, self.img_h = camera_cfg["image_size"]
                else:
                    self.camera_names = list(self.proj_matrices.keys())
            except Exception as e:
                print(f"Warning: camera calibration loading failed: {e}")
                self.proj_matrices = None

        # Image normalisation (ImageNet statistics)
        self.img_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.img_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        # Photometric augmentation (training only)
        self._build_img_aug()

        print(f"TUMTrafDataset [{split}]: {len(self.sample_files)} frames, "
              f"{len(self.camera_names)} cameras")

    def _build_img_aug(self):
        """Build torchvision colour-jitter augmentation for cameras."""
        import torchvision.transforms as T
        import torchvision.transforms.functional as TF

        if self.split == "train" and self.camera_cfg is not None:
            jitter = self.camera_cfg.get("color_jitter", [0.4, 0.4, 0.4, 0.1])
            blur_p = self.camera_cfg.get("blur_prob", 0.1)
            gs_p = self.camera_cfg.get("grayscale_prob", 0.05)
            self.img_aug = T.Compose([
                T.ColorJitter(brightness=jitter[0], contrast=jitter[1],
                              saturation=jitter[2], hue=jitter[3]),
                T.RandomGrayscale(p=gs_p),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=blur_p),
            ])
        else:
            self.img_aug = None

    def __len__(self) -> int:
        return len(self.sample_files)

    def __getitem__(self, idx: int) -> Dict:
        label_file = self.sample_files[idx]

        with open(label_file) as f:
            label_data = json.load(f)

        frames = label_data["openlabel"]["frames"]
        frame_key = list(frames.keys())[0]
        frame = frames[frame_key]
        frame_props = frame.get("frame_properties", {})
        objects = frame.get("objects", {})

        # ── Point cloud ────────────────────────────────────────────────────────
        pc_stem = label_file.stem
        pc_file = self.pc_dir / (pc_stem + ".pcd")

        if pc_file.exists():
            points = read_pcd(str(pc_file))
        else:
            pc_files = list(self.pc_dir.glob(f"*{label_file.stem.split('_')[0]}*.pcd"))
            points = read_pcd(str(pc_files[0])) if pc_files else np.zeros((0, 4), dtype=np.float32)

        valid_mask = np.isfinite(points[:, :3]).all(axis=1)
        points = points[valid_mask]

        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        range_mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
            (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
        )
        points = points[range_mask]
        if points.shape[0] > 0 and points[:, 3].max() > 1.0:
            points[:, 3] = points[:, 3] / 255.0

        # ── GT boxes ──────────────────────────────────────────────────────────
        gt_boxes, gt_labels, gt_names, gt_num_points = self._parse_objects(objects)

        if len(gt_boxes) > 0 and self.min_points > 0:
            keep = (gt_num_points >= self.min_points) | (gt_num_points < 0)
            gt_boxes = gt_boxes[keep]
            gt_labels = gt_labels[keep]
            gt_names = [gt_names[i] for i in range(len(gt_names)) if keep[i]]
            gt_num_points = gt_num_points[keep]

        # ── Augmentation (LiDAR + returns T_aug) ──────────────────────────────
        T_aug = np.eye(4, dtype=np.float64)
        if self.augmentation is not None and self.split == "train":
            points, gt_boxes, gt_labels, T_aug = self.augmentation(
                points, gt_boxes, gt_labels, gt_database=self.gt_database
            )

        # ── Camera images ─────────────────────────────────────────────────────
        images = None
        proj_mats = None
        if self.load_images and self.proj_matrices is not None:
            images, proj_mats = self._load_images(frame_props, T_aug)

        result = {
            "points": torch.from_numpy(points.astype(np.float32)),
            "gt_boxes": (torch.from_numpy(gt_boxes.astype(np.float32))
                         if len(gt_boxes) > 0 else torch.zeros((0, 7), dtype=torch.float32)),
            "gt_labels": (torch.from_numpy(gt_labels.astype(np.int64))
                          if len(gt_labels) > 0 else torch.zeros(0, dtype=torch.int64)),
            "T_aug": torch.from_numpy(T_aug.astype(np.float32)),
            "frame_id": label_file.stem,
            "frame_key": frame_key,
            "num_points": len(points),
            "num_gt": len(gt_boxes),
        }
        if images is not None:
            result["images"] = images
            result["proj_mats"] = proj_mats

        return result

    def _load_images(
        self,
        frame_props: dict,
        T_aug: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and preprocess camera images.

        Returns:
            images:    [N_cam, 3, H, W] float32
            proj_mats: [N_cam, 3, 4] float32
                       Already incorporates T_aug^{-1} so BEV grid points in
                       augmented space can be directly projected to image space.
        """
        image_file_names = frame_props.get("image_file_names", [])

        # Map filename → which camera it belongs to
        fname_to_cam = {}
        for fname in image_file_names:
            for cam in CAMERA_ORDER:
                if cam in fname:
                    fname_to_cam[cam] = fname
                    break

        T_aug_inv = np.linalg.inv(T_aug)  # T_aug^{-1}: augmented → original LiDAR space

        imgs = []
        projs = []

        for cam_name in self.camera_names:
            P_orig = self.proj_matrices.get(cam_name)  # 3×4 in original LiDAR space
            if P_orig is None:
                # Fallback: use identity image + zero projection
                imgs.append(torch.zeros(3, self.img_h, self.img_w))
                projs.append(torch.zeros(3, 4))
                continue

            # Effective projection from augmented LiDAR space:
            # P_eff = P_orig @ T_aug^{-1}  (3×4 @ 4×4 → 3×4)
            P_eff = (P_orig @ T_aug_inv).astype(np.float32)
            projs.append(torch.from_numpy(P_eff))

            # Load image
            fname = fname_to_cam.get(cam_name)
            img_loaded = False
            if fname is not None:
                img_path = self.img_root / cam_name / fname
                if img_path.exists():
                    try:
                        img = Image.open(img_path).convert("RGB")
                        img = img.resize((self.img_w, self.img_h), Image.BILINEAR)
                        # Photometric augmentation (training only)
                        if self.img_aug is not None:
                            img = self.img_aug(img)
                        img_np = np.array(img, dtype=np.float32) / 255.0
                        img_np = (img_np - self.img_mean) / self.img_std
                        imgs.append(torch.from_numpy(img_np.transpose(2, 0, 1)))
                        img_loaded = True
                    except Exception:
                        pass

            if not img_loaded:
                imgs.append(torch.zeros(3, self.img_h, self.img_w))

        images = torch.stack(imgs, dim=0)       # [N_cam, 3, H, W]
        proj_mats = torch.stack(projs, dim=0)   # [N_cam, 3, 4]

        return images, proj_mats

    def _parse_objects(self, objects: dict):
        boxes, labels, names, num_points_list = [], [], [], []
        for obj_id, obj in objects.items():
            od = obj["object_data"]
            obj_type = od.get("type", "").upper()
            if obj_type not in self.CLASS_TO_IDX:
                continue
            cuboid_val = od["cuboid"]["val"]
            if len(cuboid_val) < 10:
                continue
            x, y, z = cuboid_val[0], cuboid_val[1], cuboid_val[2]
            qx, qy, qz, qw = cuboid_val[3], cuboid_val[4], cuboid_val[5], cuboid_val[6]
            length, width, height = cuboid_val[7], cuboid_val[8], cuboid_val[9]
            if length <= 0 or width <= 0 or height <= 0 or abs(z) > 100:
                continue
            yaw = quaternion_to_yaw(qx, qy, qz, qw)
            num_pts = 0
            for attr in od["cuboid"].get("attributes", {}).get("num", []):
                if attr["name"] == "num_points":
                    num_pts = int(attr.get("val", 0))
                    break
            boxes.append([x, y, z, length, width, height, yaw])
            labels.append(self.CLASS_TO_IDX[obj_type])
            names.append(obj_type)
            num_points_list.append(num_pts)

        if not boxes:
            return (np.zeros((0, 7), np.float32), np.zeros(0, np.int64), [], np.zeros(0, np.int64))
        return (
            np.array(boxes, np.float32),
            np.array(labels, np.int64),
            names,
            np.array(num_points_list, np.int64),
        )

    @staticmethod
    def build_gt_database(dataset_root: str, output_path: str, classes: List[str] = None):
        from tqdm import tqdm

        classes = classes or CLASSES
        dataset = TUMTrafDataset(
            dataset_root=dataset_root,
            split="train",
            point_cloud_range=[-200, -200, -20, 200, 200, 10],
            min_points=1,
            load_images=False,
        )
        db = {cls: [] for cls in classes}

        for idx in tqdm(range(len(dataset)), desc="Building GT database"):
            sample = dataset[idx]
            points = sample["points"].numpy()
            gt_boxes = sample["gt_boxes"].numpy()
            gt_labels = sample["gt_labels"].numpy()

            for box_idx in range(len(gt_boxes)):
                box = gt_boxes[box_idx]
                label = gt_labels[box_idx]
                cls_name = IDX_TO_CLASS[label]
                box_points = _extract_points_in_box(points, box)
                if len(box_points) < 3:
                    continue
                box_points_local = box_points.copy()
                box_points_local[:, 0] -= box[0]
                box_points_local[:, 1] -= box[1]
                box_points_local[:, 2] -= box[2]
                db[cls_name].append({
                    "box": box,
                    "points_local": box_points_local,
                    "num_points": len(box_points),
                })

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(db, f)

        total = sum(len(v) for v in db.values())
        print(f"GT database saved to {output_path} ({total} objects)")
        for cls, items in db.items():
            print(f"  {cls}: {len(items)}")


def _extract_points_in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    x, y, z, l, w, h, yaw = box
    cos_a, sin_a = np.cos(-yaw), np.sin(-yaw)
    dx = points[:, 0] - x
    dy = points[:, 1] - y
    dz = points[:, 2] - z
    local_x = cos_a * dx - sin_a * dy
    local_y = sin_a * dx + cos_a * dy
    inside = (np.abs(local_x) <= l / 2) & (np.abs(local_y) <= w / 2) & (np.abs(dz) <= h / 2)
    return points[inside]
