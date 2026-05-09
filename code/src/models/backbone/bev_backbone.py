import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation channel recalibration (Hu et al., CVPR 2018).

    Computes per-channel global context (squeeze via GAP), then predicts
    per-channel scaling weights (excitation via 2-layer MLP with sigmoid).
    Applied after parallel branch fusion, before the residual skip addition.

    In BEV detection: helps the model focus on discriminative channels
    (e.g., height-correlated channels for pedestrian vs vehicle discrimination).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.pool(x))            # [B, C]
        return x * w.view(x.shape[0], x.shape[1], 1, 1)


class LargeKernelBlock(nn.Module):
    """
    Convolutional block with parallel large-kernel depthwise branch.

    Main branch: Conv3x3 → BN → ReLU
    Large-kernel branch: DWConv(K×K) → Conv1×1 → BN
    Optional SE: channel recalibration after parallel fusion
    Output: SE(main + large_kernel) + shortcut
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 5,
        use_se: bool = False,
    ):
        super().__init__()
        self.stride = stride

        # Main path: standard 3x3 conv
        self.main_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # Large kernel path: depth-wise conv + pointwise
        self.lk_dw = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.lk_pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.lk_bn = nn.BatchNorm2d(out_channels)

        # SE channel attention (applied after parallel fusion, before skip add)
        self.se = SEBlock(out_channels) if use_se else None

        # Shortcut for residual (only when shapes match)
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.main_conv(x)
        lk = self.relu(self.lk_bn(self.lk_pw(self.lk_dw(x))))

        out = main + lk  # Parallel fusion

        # SE channel recalibration before residual add
        if self.se is not None:
            out = self.se(out)

        if self.shortcut is not None:
            out = out + self.shortcut(x)
        else:
            out = out + x  # Identity shortcut (shapes match, stride=1)

        return self.relu(out)


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


class LargeKernelBEVBackbone(nn.Module):
    """
    3-stage BEV backbone with large-kernel parallel branches.

    Input:  [B, in_channels, H, W]
    Output: list of 3 tensors at strides [2, 4, 8] relative to input
    """

    def __init__(
        self,
        in_channels: int = 128,
        layer_nums: List[int] = None,
        layer_strides: List[int] = None,
        num_filters: List[int] = None,
        use_large_kernel: bool = True,
        large_kernel_size: int = 5,
        use_se: bool = False,
    ):
        super().__init__()
        layer_nums = layer_nums or [4, 6, 6]
        layer_strides = layer_strides or [2, 2, 2]
        num_filters = num_filters or [128, 256, 512]

        assert len(layer_nums) == len(layer_strides) == len(num_filters)

        self.use_large_kernel = use_large_kernel
        self.num_stages = len(layer_nums)
        self.out_channels = num_filters

        # Build stages
        self.stages = nn.ModuleList()
        in_ch = in_channels

        for stage_idx in range(self.num_stages):
            out_ch = num_filters[stage_idx]
            stride = layer_strides[stage_idx]
            num_layers = layer_nums[stage_idx]

            layers = []
            for layer_idx in range(num_layers):
                if use_large_kernel:
                    block = LargeKernelBlock(
                        in_ch if layer_idx == 0 else out_ch,
                        out_ch,
                        stride=stride if layer_idx == 0 else 1,
                        kernel_size=large_kernel_size,
                        use_se=use_se,
                    )
                else:
                    block = nn.Sequential(
                        ConvBNReLU(
                            in_ch if layer_idx == 0 else out_ch,
                            out_ch,
                            s=stride if layer_idx == 0 else 1,
                        )
                    )
                layers.append(block)
                in_ch = out_ch

            self.stages.append(nn.Sequential(*layers))
            in_ch = out_ch

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Returns list of feature maps from each stage."""
        outputs = []
        for stage in self.stages:
            x = stage(x)
            outputs.append(x)
        return outputs
