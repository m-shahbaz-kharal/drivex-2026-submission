import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ConvBN(nn.Sequential):
    def __init__(self, in_c, out_c, k=1, s=1, p=0):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class CameraFPN(nn.Module):
    """
    Lightweight FPN fusing EfficientNet-B4 multi-scale features.

    EfficientNet-B4 feature sizes for input 800×512 (W×H):
      - 'reduce_mean' stride 2 (stem):  400×256, 48 ch
      - stage 1  stride 2 (1/4):       200×128, 32 ch   (actually stride 2 total from input=1/4 at this pt)
      - stage 2  stride 2 (1/8):       100×64,  56 ch
      - stage 3  stride 2 (1/16):       50×32, 112 ch
      - stage 4  stride 2 (1/32):       25×16, 272 ch

    We use feature_info from timm to grab the correct channels.
    Output: 256-channel features at 1/8 scale (100×64).
    """

    def __init__(self, encoder_channels: List[int], out_channels: int = 256):
        super().__init__()
        # Use the 3 finest scales (indices correspond to 1/8, 1/16, 1/32)
        c2, c3, c4 = encoder_channels[-3], encoder_channels[-2], encoder_channels[-1]

        # Lateral connections
        self.lat2 = ConvBN(c2, out_channels, 1)
        self.lat3 = ConvBN(c3, out_channels, 1)
        self.lat4 = ConvBN(c4, out_channels, 1)

        # Output conv at 1/8
        self.out_conv = ConvBN(out_channels, out_channels, 3, p=1)

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        features: list of encoder outputs at [1/8, 1/16, 1/32] (last 3 stages)
        Returns:  [B, out_channels, H/8, W/8]
        """
        f2, f3, f4 = features[-3], features[-2], features[-1]

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=f3.shape[2:], mode="nearest")
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[2:], mode="nearest")

        return self.out_conv(p2)


class CameraBackbone(nn.Module):
    """
    EfficientNet-B4 encoder + FPN.

    Input:  [B*N_cam, 3, H, W]
    Output: [B*N_cam, out_channels, H//8, W//8]
    """

    def __init__(self, model_name: str = "efficientnet_b4", pretrained: bool = True,
                 out_channels: int = 256):
        super().__init__()
        try:
            import timm
        except ImportError:
            raise ImportError("Please install timm: pip install timm")

        # Build encoder with feature extraction at multiple scales
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),   # 1/4, 1/8, 1/16, 1/32 scales
        )

        enc_channels = [info["num_chs"] for info in self.encoder.feature_info]
        self.fpn = CameraFPN(enc_channels, out_channels)

        total_params = sum(p.numel() for p in self.parameters())
        print(f"CameraBackbone ({model_name}): {total_params / 1e6:.1f}M parameters")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B*N_cam, 3, H, W] → [B*N_cam, C, H//8, W//8]"""
        feats = self.encoder(x)  # list of [B*N_cam, C_i, H/s, W/s]
        return self.fpn(feats)
