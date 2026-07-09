"""Heatmap network for tennis court keypoints.

The architecture is the encoder-decoder from the TrackNet paper (Huang et al.,
2019): a VGG-16-style encoder with three 2x max-pools, a mirrored decoder with
three 2x nearest-neighbour upsamplings, and 3x3 convolutions throughout, each
followed by ReLU and batch norm. The output has one heatmap per keypoint.

Submodules are named conv1..conv18, each holding a `block` of
(conv, relu, batchnorm), so the public tennis court-keypoint checkpoint that
court_keypoints.py loads fits without renaming keys.
"""

import torch
from torch import nn

# (conv widths in a stage, what follows the stage)
_ENCODER = [((64, 64), "pool"), ((128, 128), "pool"),
            ((256, 256, 256), "pool"), ((512, 512, 512), "up")]
_DECODER = [((256, 256, 256), "up"), ((128, 128), "up"), ((64, 64), None)]


class _ConvUnit(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CourtHeatmapNet(nn.Module):
    """(N, 3, H, W) image in [0, 1] -> (N, out_channels, H, W) heatmap logits.
    H and W must be divisible by 8."""

    def __init__(self, out_channels: int = 15):
        super().__init__()
        self.plan: list[str] = []
        cin, n = 3, 0
        for widths, after in _ENCODER + _DECODER:
            for cout in widths:
                n += 1
                self.add_module(f"conv{n}", _ConvUnit(cin, cout))
                self.plan.append(f"conv{n}")
                cin = cout
            if after:
                self.plan.append(after)
        self.add_module(f"conv{n + 1}", _ConvUnit(cin, out_channels))
        self.plan.append(f"conv{n + 1}")
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for step in self.plan:
            x = getattr(self, step)(x)
        return x
