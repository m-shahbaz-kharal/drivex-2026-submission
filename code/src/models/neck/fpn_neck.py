import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class FPNNeck(nn.Module):
    """
    Feature Pyramid Network neck.

    Each backbone stage output is:
    1. Passed through a 1x1 conv to normalize channels
    2. Upsampled to a common resolution
    3. Concatenated together

    The output feature map resolution is: input_BEV_size / min_stride
    Typically: 1280/4 = 320 (if 3 stages with strides [2,2,2] and upsample [2,4,8])
    """

    def __init__(
        self,
        in_channels: List[int],
        out_channels: int,
        upsample_strides: List[int],
        num_upsample_filters: List[int],
    ):
        super().__init__()
        assert len(in_channels) == len(upsample_strides) == len(num_upsample_filters)

        self.deblocks = nn.ModuleList()

        for i, (in_ch, up_stride, num_filt) in enumerate(
            zip(in_channels, upsample_strides, num_upsample_filters)
        ):
            if up_stride >= 1:
                # Standard upsampling with transposed conv
                up_stride = int(up_stride)
                self.deblocks.append(nn.Sequential(
                    nn.ConvTranspose2d(
                        in_ch, num_filt,
                        kernel_size=up_stride,
                        stride=up_stride,
                        bias=False,
                    ),
                    nn.BatchNorm2d(num_filt),
                    nn.ReLU(inplace=True),
                ))
            else:
                # Downsample (stride < 1 means we need to downsample)
                stride = round(1 / up_stride)
                self.deblocks.append(nn.Sequential(
                    nn.Conv2d(in_ch, num_filt, kernel_size=stride, stride=stride, bias=False),
                    nn.BatchNorm2d(num_filt),
                    nn.ReLU(inplace=True),
                ))

        # Final fusion conv: sum of num_upsample_filters → out_channels
        c_in = sum(num_upsample_filters)
        self.out_conv = nn.Sequential(
            nn.Conv2d(c_in, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = out_channels

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            features: list of tensors from backbone stages
        Returns:
            fused: [B, out_channels, H, W]
        """
        upsampled = [deblock(feat) for deblock, feat in zip(self.deblocks, features)]

        # Match spatial size to largest (first element after upsampling)
        target_h, target_w = upsampled[0].shape[2], upsampled[0].shape[3]
        aligned = []
        for x in upsampled:
            if x.shape[2] != target_h or x.shape[3] != target_w:
                x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
            aligned.append(x)

        fused = torch.cat(aligned, dim=1)
        return self.out_conv(fused)
