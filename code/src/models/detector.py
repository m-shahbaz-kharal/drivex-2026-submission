import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from typing import Dict, List, Optional

from src.models.vfe.pillar_vfe import AttentionPillarVFE
from src.models.backbone.bev_backbone import LargeKernelBEVBackbone
from src.models.neck.fpn_neck import FPNNeck
from src.models.camera.image_backbone import CameraBackbone
from src.models.camera.bev_projection import CalibBEVProjection
from src.models.fusion.bev_fusion import BEVFusion
from src.models.head.centerpoint_head import CenterPointHead
from src.utils.geometry import CLASSES


class BEVFusionDetector(nn.Module):
    """
    End-to-end Camera-LiDAR BEV Fusion Detector.

    Input (training):
        batched_points:  [total_N, 5] (batch_idx, x, y, z, intensity)
        images:          [B, N_cam, 3, H_img, W_img]   (optional)
        proj_mats:       [B, N_cam, 3, 4]              (optional)
        gt_boxes / gt_labels: per-sample lists

    Output (training):  loss dict
    Output (inference): list of per-sample detection dicts
    """

    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg

        pc_range = list(cfg.data.point_cloud_range)
        voxel_size = list(cfg.data.voxel_size)
        classes = list(cfg.data.classes)

        # ── LiDAR VFE ─────────────────────────────────────────────────────────
        vfe_cfg = cfg.model.vfe
        self.vfe = AttentionPillarVFE(
            point_cloud_range=pc_range,
            voxel_size=voxel_size,
            in_channels=vfe_cfg.in_channels,
            hidden_channels=list(vfe_cfg.hidden_channels),
            out_channels=vfe_cfg.out_channels,
            use_attention=vfe_cfg.use_attention,
            attention_heads=vfe_cfg.attention_heads,
            max_points_per_voxel=cfg.data.max_points_per_voxel,
            max_num_voxels=cfg.data.max_num_voxels.train,
        )

        # ── BEV Backbone ──────────────────────────────────────────────────────
        bb_cfg = cfg.model.backbone
        self.backbone = LargeKernelBEVBackbone(
            in_channels=vfe_cfg.out_channels,
            layer_nums=list(bb_cfg.layer_nums),
            layer_strides=list(bb_cfg.layer_strides),
            num_filters=list(bb_cfg.num_filters),
            use_large_kernel=bb_cfg.use_large_kernel,
            large_kernel_size=bb_cfg.large_kernel_size,
            use_se=bb_cfg.get("use_se", False),
        )

        # ── LiDAR Neck (FPN) ─────────────────────────────────────────────────
        neck_cfg = cfg.model.neck
        self.neck = FPNNeck(
            in_channels=list(bb_cfg.num_filters),
            out_channels=neck_cfg.out_channels,
            upsample_strides=list(neck_cfg.upsample_strides),
            num_upsample_filters=list(neck_cfg.num_upsample_filters),
        )
        lidar_out_ch = neck_cfg.out_channels

        # ── Camera Branch ─────────────────────────────────────────────────────
        cam_model_cfg = cfg.model.camera
        cam_data_cfg = cfg.data.camera
        n_cameras = len(cam_data_cfg.cameras)
        img_size = list(cam_data_cfg.image_size)

        self.camera_backbone = CameraBackbone(
            model_name=cam_model_cfg.backbone,
            pretrained=cam_model_cfg.pretrained,
            out_channels=cam_model_cfg.fpn_out_channels,
        )

        self.bev_projection = CalibBEVProjection(
            pc_range=pc_range,
            bev_h=cam_data_cfg.bev_h,
            bev_w=cam_data_cfg.bev_w,
            z_levels=list(cam_data_cfg.z_levels),
            img_size=img_size,
            n_cameras=n_cameras,
            in_channels=cam_model_cfg.fpn_out_channels,
        )
        cam_bev_ch = cam_model_cfg.camera_bev_channels

        # ── Camera-LiDAR Fusion ───────────────────────────────────────────────
        fusion_cfg = cfg.model.fusion
        self.fusion = BEVFusion(
            in_channels_lidar=fusion_cfg.in_channels_lidar,
            in_channels_camera=fusion_cfg.in_channels_camera,
            out_channels=fusion_cfg.out_channels,
        )
        fused_ch = fusion_cfg.out_channels

        # ── Detection Head ────────────────────────────────────────────────────
        head_cfg = cfg.model.head
        tasks = [{"name": t.name, "classes": list(t.classes)} for t in head_cfg.tasks]
        common_heads = {k: list(v) for k, v in head_cfg.common_heads.items()}
        nms_thr = dict(cfg.inference.nms_circle_thresholds) if hasattr(
            cfg.inference, "nms_circle_thresholds") else {}

        self.head = CenterPointHead(
            in_channels=fused_ch,
            tasks=tasks,
            all_classes=classes,
            point_cloud_range=pc_range,
            voxel_size=voxel_size,
            gaussian_overlap=head_cfg.gaussian_overlap,
            min_radius=head_cfg.min_radius,
            common_heads=common_heads,
            share_conv_channel=head_cfg.share_conv_channel,
            post_center_limit_range=list(head_cfg.post_center_limit_range),
            score_threshold=cfg.inference.score_threshold,
            nms_circle_thresholds=nms_thr,
            max_predictions=cfg.inference.max_predictions,
        )

        total = sum(p.numel() for p in self.parameters())
        print(f"BEVFusionDetector: {total / 1e6:.1f}M parameters total")

    def forward(
        self,
        batched_points: torch.Tensor,
        images: Optional[torch.Tensor] = None,      # [B, N_cam, 3, H, W]
        proj_mats: Optional[torch.Tensor] = None,   # [B, N_cam, 3, 4]
        gt_boxes: Optional[List[torch.Tensor]] = None,
        gt_labels: Optional[List[torch.Tensor]] = None,
        mode: str = "loss",
    ):
        B = int(batched_points[:, 0].max().item()) + 1 if len(batched_points) > 0 else 1

        # ── LiDAR branch ──────────────────────────────────────────────────────
        bev_feat = self.vfe(batched_points)                # [B, C_vfe, H_bev, W_bev]
        multi_scale = self.backbone(bev_feat)              # list of 3 tensors
        lidar_bev = self.neck(multi_scale)                 # [B, C_lidar, H, W]

        # ── Camera branch (optional) ───────────────────────────────────────────
        if images is not None and proj_mats is not None:
            N_cam = images.shape[1]
            # Flatten cameras into batch for backbone: [B*N_cam, 3, H, W]
            imgs_flat = images.view(B * N_cam, *images.shape[2:])
            cam_feats_flat = self.camera_backbone(imgs_flat)   # [B*N_cam, C, H', W']
            # BEV projection: [B, C_cam, bev_h, bev_w]
            cam_bev = self.bev_projection(cam_feats_flat, proj_mats, B)
        else:
            # Lidar-only fallback: zero camera features
            cam_bev = torch.zeros(
                B, self.fusion.fusion_conv[0].in_channels - lidar_bev.shape[1],
                lidar_bev.shape[2], lidar_bev.shape[3],
                device=lidar_bev.device, dtype=lidar_bev.dtype,
            )

        # ── Fusion ────────────────────────────────────────────────────────────
        fused = self.fusion(lidar_bev, cam_bev)             # [B, C_fused, H, W]

        # ── Head ──────────────────────────────────────────────────────────────
        predictions = self.head(fused)

        if mode == "loss":
            assert gt_boxes is not None and gt_labels is not None
            H, W = fused.shape[2], fused.shape[3]
            return self.head.compute_loss(predictions, gt_boxes, gt_labels, (H, W))
        elif mode == "predict":
            return self.head.decode_predictions(predictions, B)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def predict(self, batched_points, images=None, proj_mats=None):
        return self.forward(batched_points, images, proj_mats, mode="predict")
