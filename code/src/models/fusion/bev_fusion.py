import torch
import torch.nn as nn
import torch.nn.functional as F


class BEVFusion(nn.Module):
    """
    Fuse LiDAR and Camera BEV feature maps.

    Args:
        in_channels_lidar:  channels from LiDAR neck
        in_channels_camera: channels from camera BEV projection
        out_channels:       output channels fed to the detection head
        camera_bev_size:    (H_cam, W_cam) of camera BEV (may differ from lidar)
    """

    def __init__(
        self,
        in_channels_lidar: int,
        in_channels_camera: int,
        out_channels: int,
    ):
        super().__init__()
        c_in = in_channels_lidar + in_channels_camera

        # Cross-modal squeeze-excitation:
        # Let the camera features gate which LiDAR channels are important.
        reduced = max(c_in // 8, 32)
        self.se_cam_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels_camera, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, in_channels_lidar, bias=False),
            nn.Sigmoid(),
        )

        # Fusion: concatenated → out
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(c_in, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Refinement with skip connection
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        lidar_bev: torch.Tensor,   # [B, C_lidar, H, W]
        camera_bev: torch.Tensor,  # [B, C_cam, H_cam, W_cam]
    ) -> torch.Tensor:
        """Returns [B, out_channels, H, W]."""
        # Align camera BEV to lidar BEV spatial size (bilinear upsample if needed)
        if camera_bev.shape[2:] != lidar_bev.shape[2:]:
            camera_bev = F.interpolate(
                camera_bev, size=lidar_bev.shape[2:],
                mode="bilinear", align_corners=False
            )

        # Cross-modal gating: camera SE-weights applied to lidar features
        cam_gate = self.se_cam_gate(camera_bev)                    # [B, C_lidar]
        lidar_gated = lidar_bev * cam_gate.view(*cam_gate.shape, 1, 1)

        # Concatenate and fuse
        fused = torch.cat([lidar_gated, camera_bev], dim=1)        # [B, C_lidar+C_cam, H, W]
        out = self.fusion_conv(fused)                               # [B, C_out, H, W]
        out = out + self.refine(out)                                # residual refinement

        return out
