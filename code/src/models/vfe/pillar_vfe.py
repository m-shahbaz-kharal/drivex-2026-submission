import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class PillarPointNet(nn.Module):
    """
    PointNet-style MLP for per-point feature extraction within pillars.
    """

    def __init__(self, in_channels: int, hidden_channels: List[int]):
        super().__init__()
        layers = []
        prev = in_channels
        for ch in hidden_channels:
            layers += [
                nn.Linear(prev, ch, bias=False),
                nn.BatchNorm1d(ch),
                nn.ReLU(inplace=True),
            ]
            prev = ch
        self.mlp = nn.Sequential(*layers)
        self.out_channels = hidden_channels[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [total_points, in_channels] → [total_points, out_channels]"""
        return self.mlp(x)


class AttentionPool(nn.Module):
    """
    Attention-weighted aggregation across points in a pillar.
    Computes per-point attention weights, then weighted sum.

    This is superior to MaxPool because:
    - Differentiable (gradients flow to all points)
    - Can learn to focus on surface points vs noise
    - Multi-head allows attending to different feature aspects
    """

    def __init__(self, in_channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        # One attention score per head per point
        self.attn_proj = nn.Linear(in_channels, num_heads, bias=True)
        # Output projection: concat heads
        self.out_proj = nn.Linear(in_channels * num_heads, in_channels, bias=False)

    def forward(
        self,
        features: torch.Tensor,     # [total_points, C]
        pillar_counts: torch.Tensor, # [num_pillars] number of points per pillar
    ) -> torch.Tensor:
        """
        Returns: [num_pillars, C] pooled features
        """
        total_points, C = features.shape
        num_pillars = len(pillar_counts)

        # Compute attention logits [total_points, num_heads]
        attn_logits = self.attn_proj(features)

        # Segment softmax: normalize within each pillar
        # Create pillar index for each point
        pillar_idx = torch.repeat_interleave(
            torch.arange(num_pillars, device=features.device),
            pillar_counts
        )

        # Compute softmax per pillar using scatter
        attn_weights = _segment_softmax(attn_logits, pillar_idx, num_pillars)
        # attn_weights: [total_points, num_heads]

        # Weighted sum per head per pillar
        # [total_points, num_heads, 1] * [total_points, 1, C] → [total_points, num_heads, C]
        weighted = attn_weights.unsqueeze(-1) * features.unsqueeze(1)
        # Sum over points within each pillar
        # pillar_idx: [total_points] → scatter_add to [num_pillars, num_heads, C]
        aggregated = torch.zeros(
            num_pillars, self.num_heads, C,
            device=features.device, dtype=features.dtype
        )
        pillar_idx_exp = pillar_idx.unsqueeze(-1).unsqueeze(-1).expand_as(weighted)
        aggregated.scatter_add_(0, pillar_idx_exp, weighted)

        # Reshape and project: [num_pillars, num_heads * C] → [num_pillars, C]
        aggregated = aggregated.view(num_pillars, -1)
        return self.out_proj(aggregated)


def _segment_softmax(
    logits: torch.Tensor,  # [N, H]
    segment_ids: torch.Tensor,  # [N]
    num_segments: int
) -> torch.Tensor:
    """Compute softmax within each segment (pillar).

    Internally uses float32 to avoid dtype mismatches under bf16/fp16 autocast
    (torch.exp upcasts to float32, causing scatter dtype errors with bf16 tensors).
    """
    orig_dtype = logits.dtype
    logits = logits.float()  # compute in float32 for stability

    max_vals = torch.zeros(num_segments, logits.shape[1], device=logits.device, dtype=torch.float32)
    max_vals.scatter_reduce_(
        0,
        segment_ids.unsqueeze(-1).expand_as(logits),
        logits,
        reduce="amax",
        include_self=True
    )
    point_max = max_vals[segment_ids]  # [N, H]
    exp_logits = torch.exp(logits - point_max)

    exp_sums = torch.zeros(num_segments, logits.shape[1], device=logits.device, dtype=torch.float32)
    exp_sums.scatter_add_(0, segment_ids.unsqueeze(-1).expand_as(exp_logits), exp_logits)

    point_exp_sums = exp_sums[segment_ids]  # [N, H]
    return (exp_logits / (point_exp_sums + 1e-6)).to(orig_dtype)


class MaxPool1D(nn.Module):
    """Simple max-pooling aggregation (used as ablation baseline)."""

    def forward(
        self,
        features: torch.Tensor,     # [total_points, C]
        pillar_counts: torch.Tensor, # [num_pillars]
    ) -> torch.Tensor:
        num_pillars = len(pillar_counts)
        C = features.shape[1]
        pillar_idx = torch.repeat_interleave(
            torch.arange(num_pillars, device=features.device), pillar_counts
        )
        out = torch.full((num_pillars, C), -1e9, device=features.device, dtype=features.dtype)
        out.scatter_reduce_(
            0,
            pillar_idx.unsqueeze(-1).expand_as(features),
            features,
            reduce="amax",
            include_self=True
        )
        # Replace -inf with 0 for empty pillars
        out[out < -1e8] = 0.0
        return out


class AttentionPillarVFE(nn.Module):
    """
    Full Attention-based Pillar VFE.

    Input: batched point cloud [total_points, 5] (batch_idx, x, y, z, intensity)
    Output: BEV pseudo-image [batch, out_channels, ny, nx]

    Point features engineered:
      [x, y, z, intensity,
       x - pillar_center_x,    ← offset from pillar XY center
       y - pillar_center_y,
       z - pillar_mean_z,      ← offset from mean Z in pillar
       sqrt(x²+y²),            ← radial distance
       z + sensor_height]      ← approximate AGL height (sensor at ~6m)
    """

    SENSOR_HEIGHT = 6.5  # Approximate height of roadside sensor above ground

    def __init__(
        self,
        point_cloud_range: List[float],
        voxel_size: List[float],
        in_channels: int = 9,
        hidden_channels: List[int] = None,
        out_channels: int = 128,
        use_attention: bool = True,
        attention_heads: int = 4,
        max_points_per_voxel: int = 20,
        max_num_voxels: int = 60000,
    ):
        super().__init__()
        hidden_channels = hidden_channels or [64, 128]

        self.pc_range = point_cloud_range
        self.voxel_size = voxel_size
        self.max_pts = max_points_per_voxel
        self.max_voxels = max_num_voxels
        self.out_channels = out_channels

        x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
        vx, vy, vz = voxel_size
        self.nx = round((x_max - x_min) / vx)
        self.ny = round((y_max - y_min) / vy)
        self.x_offset = vx / 2 + x_min
        self.y_offset = vy / 2 + y_min

        # PointNet MLP
        # Ensure hidden_channels ends with out_channels
        all_channels = hidden_channels.copy()
        if all_channels[-1] != out_channels:
            all_channels.append(out_channels)

        self.point_net = PillarPointNet(in_channels, all_channels)

        # Aggregation
        if use_attention:
            self.pool = AttentionPool(out_channels, num_heads=attention_heads)
        else:
            self.pool = MaxPool1D()

    def forward(self, batched_points: torch.Tensor) -> torch.Tensor:
        """
        Args:
            batched_points: [total_N, 5] (batch_idx, x, y, z, intensity)
        Returns:
            bev_features: [batch_size, out_channels, ny, nx]
        """
        batch_size = int(batched_points[:, 0].max().item()) + 1
        device = batched_points.device

        # Voxelize: assign each point to a pillar
        voxel_coords, point_to_voxel, voxel_counts, valid_mask = self._voxelize(
            batched_points, batch_size
        )
        # voxel_coords: [num_voxels, 3] (batch_idx, y_idx, x_idx)

        # Filter out-of-range points
        valid_points = batched_points[valid_mask]
        valid_voxel_ids = point_to_voxel[valid_mask]
        num_voxels = len(voxel_coords)

        if num_voxels == 0:
            return torch.zeros(batch_size, self.out_channels, self.ny, self.nx, device=device)

        # Engineer per-point features
        point_features = self._engineer_features(valid_points, voxel_coords, valid_voxel_ids)

        # Run PointNet MLP
        pillar_point_features = self.point_net(point_features)  # [valid_N, C]

        # Aggregate to per-pillar features
        pillar_features = self.pool(pillar_point_features, voxel_counts)  # [num_voxels, C]

        # Scatter to BEV grid
        bev = self._scatter_to_bev(pillar_features, voxel_coords, batch_size)

        return bev

    def _voxelize(
        self,
        batched_points: torch.Tensor,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute voxel assignments for each point.
        Returns:
            voxel_coords: [num_voxels, 3] (batch, y, x) as int
            point_to_voxel: [total_N] voxel index (-1 if out of range)
            voxel_counts: [num_voxels] points per voxel
            valid_mask: [total_N] bool
        """
        x_min, y_min, z_min, x_max, y_max, z_max = self.pc_range
        vx, vy, vz = self.voxel_size
        device = batched_points.device

        pts = batched_points[:, 1:4]  # x, y, z
        batch_ids = batched_points[:, 0].long()

        # Compute voxel indices
        xi = ((pts[:, 0] - x_min) / vx).floor().long()
        yi = ((pts[:, 1] - y_min) / vy).floor().long()

        # Valid mask: within range
        valid = (
            (xi >= 0) & (xi < self.nx) &
            (yi >= 0) & (yi < self.ny) &
            (pts[:, 2] >= z_min) & (pts[:, 2] <= z_max)
        )

        # Unique voxel key: batch * ny * nx + y * nx + x
        voxel_key = batch_ids * (self.ny * self.nx) + yi * self.nx + xi
        voxel_key[~valid] = -1

        # Get unique voxels (only valid)
        valid_keys = voxel_key[valid]
        unique_keys, inverse = torch.unique(valid_keys, return_inverse=True, sorted=True)

        num_voxels = len(unique_keys)

        # Decode keys back to (batch, y, x)
        batch_coords = unique_keys // (self.ny * self.nx)
        remainder = unique_keys % (self.ny * self.nx)
        y_coords = remainder // self.nx
        x_coords = remainder % self.nx
        voxel_coords = torch.stack([batch_coords, y_coords, x_coords], dim=1)

        # Point to voxel mapping
        point_to_voxel = torch.full((len(batched_points),), -1, dtype=torch.long, device=device)
        point_to_voxel[valid] = inverse

        # Count actual points per voxel (NOT clamped — must match actual point tensor size)
        voxel_counts = torch.zeros(num_voxels, dtype=torch.long, device=device)
        voxel_counts.scatter_add_(0, inverse, torch.ones(len(inverse), device=device, dtype=torch.long))

        # If too many voxels, truncate to max (keep first max_voxels)
        if num_voxels > self.max_voxels:
            keep_voxels = self.max_voxels
            # Mark points in dropped voxels as invalid
            valid_voxel_mask = torch.zeros(num_voxels, dtype=torch.bool, device=device)
            valid_voxel_mask[:keep_voxels] = True
            point_valid_voxel = valid_voxel_mask[inverse]

            # Update valid mask
            new_valid = valid.clone()
            new_valid[valid] = point_valid_voxel

            valid = new_valid
            valid_keys = voxel_key[valid]
            unique_keys, inverse = torch.unique(valid_keys, return_inverse=True, sorted=True)
            num_voxels = len(unique_keys)
            batch_coords = unique_keys // (self.ny * self.nx)
            remainder = unique_keys % (self.ny * self.nx)
            y_coords = remainder // self.nx
            x_coords = remainder % self.nx
            voxel_coords = torch.stack([batch_coords, y_coords, x_coords], dim=1)
            point_to_voxel = torch.full((len(batched_points),), -1, dtype=torch.long, device=device)
            point_to_voxel[valid] = inverse
            voxel_counts = torch.zeros(num_voxels, dtype=torch.long, device=device)
            voxel_counts.scatter_add_(0, inverse, torch.ones(len(inverse), device=device, dtype=torch.long))

        return voxel_coords, point_to_voxel, voxel_counts, valid

    def _engineer_features(
        self,
        valid_points: torch.Tensor,   # [valid_N, 5] (batch, x, y, z, intensity)
        voxel_coords: torch.Tensor,   # [num_voxels, 3] (batch, y, x)
        point_voxel_ids: torch.Tensor, # [valid_N]
    ) -> torch.Tensor:
        """
        Compute 9-dimensional per-point features:
        [x, y, z, i, dx_from_pillar_center, dy_from_pillar_center, dz_from_mean_z,
         radial_dist, height_above_ground]
        """
        batch_ids = valid_points[:, 0]
        x, y, z = valid_points[:, 1], valid_points[:, 2], valid_points[:, 3]
        intensity = valid_points[:, 4]

        # Pillar centers (XY)
        pillar_x = voxel_coords[point_voxel_ids, 2].float() * self.voxel_size[0] + self.x_offset
        pillar_y = voxel_coords[point_voxel_ids, 1].float() * self.voxel_size[1] + self.y_offset

        # Mean Z per voxel
        num_voxels = len(voxel_coords)
        z_sum = torch.zeros(num_voxels, device=z.device, dtype=z.dtype)
        z_count = torch.zeros(num_voxels, device=z.device, dtype=z.dtype)
        z_sum.scatter_add_(0, point_voxel_ids, z)
        z_count.scatter_add_(0, point_voxel_ids, torch.ones_like(z))
        mean_z = z_sum / (z_count + 1e-6)
        pillar_mean_z = mean_z[point_voxel_ids]

        # Engineered features
        dx = x - pillar_x
        dy = y - pillar_y
        dz = z - pillar_mean_z
        dist = torch.sqrt(x**2 + y**2)
        height_agl = z + self.SENSOR_HEIGHT  # approximate above-ground height

        features = torch.stack([x, y, z, intensity, dx, dy, dz, dist, height_agl], dim=1)
        return features

    def _scatter_to_bev(
        self,
        pillar_features: torch.Tensor,  # [num_voxels, C]
        voxel_coords: torch.Tensor,      # [num_voxels, 3] (batch, y, x)
        batch_size: int,
    ) -> torch.Tensor:
        """Scatter pillar features to BEV 2D grid."""
        C = pillar_features.shape[1]
        device = pillar_features.device

        bev = torch.zeros(
            batch_size, C, self.ny, self.nx,
            device=device, dtype=pillar_features.dtype
        )

        batch_idx = voxel_coords[:, 0]
        y_idx = voxel_coords[:, 1]
        x_idx = voxel_coords[:, 2]

        bev[batch_idx, :, y_idx, x_idx] = pillar_features

        return bev
