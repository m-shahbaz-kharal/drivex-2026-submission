import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class CalibBEVProjection(nn.Module):
    """
    Projects camera features to a BEV grid using calibration matrices.

    Args:
        pc_range:    [x_min, y_min, z_min, x_max, y_max, z_max] in metres
        bev_h:       BEV output height (number of cells along Y axis)
        bev_w:       BEV output width  (number of cells along X axis)
        z_levels:    list of Z values (metres) to sample from the BEV grid
        img_size:    (W, H) of camera images fed to the backbone
        n_cameras:   number of cameras
        in_channels: feature channels from image backbone
    """

    def __init__(
        self,
        pc_range: List[float],
        bev_h: int,
        bev_w: int,
        z_levels: List[float],
        img_size: List[int],  # [W, H]
        n_cameras: int,
        in_channels: int,
    ):
        super().__init__()
        self.pc_range = pc_range
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.z_levels = z_levels
        self.img_w, self.img_h = img_size
        self.n_cameras = n_cameras
        self.n_z = len(z_levels)

        x_min, y_min, _, x_max, y_max, _ = pc_range
        bev_dx = (x_max - x_min) / bev_w
        bev_dy = (y_max - y_min) / bev_h

        # Pre-build the BEV sampling grid [bev_h * bev_w, 3]: (x, y, 1)
        # We'll append z during forward and apply P_eff there.
        xs = torch.arange(bev_w) * bev_dx + x_min + bev_dx / 2.0
        ys = torch.arange(bev_h) * bev_dy + y_min + bev_dy / 2.0
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # [bev_h, bev_w]
        # [bev_h*bev_w, 3] → (x, y, 1); we'll set col-4 to z per level
        ones = torch.ones_like(grid_x)
        # Store as (x, y) flat; z added in forward
        self.register_buffer("grid_xy",
                             torch.stack([grid_x, grid_y, ones], dim=-1)
                             .view(-1, 3).float())  # [H*W, 3]

        # Learnable camera→BEV feature blending weight
        self.cam_weights = nn.Parameter(torch.ones(n_cameras))

        # Optional refinement conv on merged camera BEV
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        cam_feats: torch.Tensor,   # [B*N_cam, C, H_feat, W_feat]
        proj_mats: torch.Tensor,   # [B, N_cam, 3, 4]
        batch_size: int,
    ) -> torch.Tensor:
        """
        Returns: [B, C, bev_h, bev_w]
        """
        B = batch_size
        N = self.n_cameras
        C = cam_feats.shape[1]
        H_feat, W_feat = cam_feats.shape[2], cam_feats.shape[3]
        device = cam_feats.device

        # Reshape cam_feats: [B, N, C, H_feat, W_feat]
        cam_feats_bn = cam_feats.view(B, N, C, H_feat, W_feat)

        # Camera weights (softmax so they sum to 1 per BEV position)
        cam_w = torch.softmax(self.cam_weights, dim=0)  # [N]

        # Accumulate BEV features over Z levels and cameras
        bev_acc = torch.zeros(B, C, self.bev_h, self.bev_w, device=device, dtype=cam_feats.dtype)
        bev_weight = torch.zeros(B, 1, self.bev_h, self.bev_w, device=device, dtype=cam_feats.dtype)

        grid_xy = self.grid_xy.to(device)  # [H*W, 3]
        n_pts = self.bev_h * self.bev_w

        for zi, z_val in enumerate(self.z_levels):
            # Build homogeneous 3D points at this Z: [H*W, 4]
            z_col = torch.full((n_pts, 1), z_val, device=device, dtype=grid_xy.dtype)
            pts = torch.cat([grid_xy[:, :2], z_col, grid_xy[:, 2:3]], dim=1)  # [H*W, 4]

            for ci in range(N):
                # P_eff: [B, 3, 4]
                P = proj_mats[:, ci, :, :]  # [B, 3, 4]

                # Project: [B, 3, H*W] = [B, 3, 4] @ [4, H*W]
                pts_t = pts.T.unsqueeze(0).expand(B, -1, -1)  # [B, 4, H*W]
                uvw = torch.bmm(P.float(), pts_t.float())      # [B, 3, H*W]

                depth = uvw[:, 2, :]  # [B, H*W]
                valid = depth > 0.1   # in front of camera

                # Normalised image coordinates in [-1, 1] for grid_sample
                u = uvw[:, 0, :] / (depth + 1e-6)  # [B, H*W]
                v = uvw[:, 1, :] / (depth + 1e-6)

                # grid_sample expects [-1, 1], where -1 is left/top
                u_norm = (2.0 * u / self.img_w - 1.0)
                v_norm = (2.0 * v / self.img_h - 1.0)

                # Mark out-of-bounds as invalid
                in_bounds = (u_norm >= -1.0) & (u_norm <= 1.0) & \
                            (v_norm >= -1.0) & (v_norm <= 1.0)
                valid = valid & in_bounds  # [B, H*W]

                # Build grid [B, H_bev, W_bev, 2] for grid_sample
                grid = torch.stack([u_norm, v_norm], dim=-1)  # [B, H*W, 2]
                grid = grid.view(B, self.bev_h, self.bev_w, 2)

                # Sample camera features [B, C, H_feat, W_feat] at projected locations
                # → [B, C, H_bev, W_bev]
                feat_b = cam_feats_bn[:, ci]  # [B, C, H_feat, W_feat]
                sampled = F.grid_sample(
                    feat_b.float(), grid, mode="bilinear",
                    padding_mode="zeros", align_corners=False
                )  # [B, C, H_bev, W_bev]

                # Mask: only accumulate valid projected pixels
                mask = valid.view(B, 1, self.bev_h, self.bev_w).float()

                bev_acc = bev_acc + cam_w[ci] * sampled.to(bev_acc.dtype) * mask
                bev_weight = bev_weight + cam_w[ci] * mask

        # Normalise by accumulated weight (avoid div-by-zero)
        bev_out = bev_acc / (bev_weight + 1e-6)

        # Refinement conv
        bev_out = self.refine(bev_out)

        return bev_out
