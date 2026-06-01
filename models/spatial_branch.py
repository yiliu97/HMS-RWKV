"""Ghost-Optimized Multi-Scale Spatial Branch (Sec. III-B).

Each layer: dual-scale asymmetric convolution (1x3+3x1 and 1x5+5x1) ->
concatenation -> MaxPool, matching Fig. 2 of the paper.  Ghost modules
wrap Layer 1 (where feature redundancy is highest, per the paper),
Layers 2-3 use plain asymmetric convolution.  SimAM (parameter-free
attention) is inserted between layers.

Asymmetric convolution decomposes k x k kernels into 1 x k + k x 1
kernels (dual-scale: 3 x 3 and 5 x 5), reducing cost from O(k^2) to
O(2k) while preserving the receptive field.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimAM(nn.Module):
    """Parameter-free 3-D attention based on an energy function (Eq. 2-3)."""

    def __init__(self, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        e = d / (4 * (d.sum(dim=[2, 3], keepdim=True) / n + self.eps)) + 0.5
        return x * self.sigmoid(e)


class AsymmetricConv(nn.Module):
    """Dual-scale asymmetric convolution (1x3+3x1, 1x5+5x1)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 2

        self.small_1x3 = nn.Conv2d(in_ch, mid, (1, 3), padding=(0, 1), bias=False)
        self.small_3x1 = nn.Conv2d(mid, mid, (3, 1), padding=(1, 0), bias=False)

        self.large_1x5 = nn.Conv2d(in_ch, mid, (1, 5), padding=(0, 2), bias=False)
        self.large_5x1 = nn.Conv2d(mid, mid, (5, 1), padding=(2, 0), bias=False)

        self.bn = nn.BatchNorm2d(out_ch, momentum=0.01)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        small = self.small_3x1(self.small_1x3(x))
        large = self.large_5x1(self.large_1x5(x))
        return self.relu(self.bn(torch.cat([small, large], dim=1)))


class GhostAsymmetric(nn.Module):
    """Layer-1 block: Ghost module wrapping an asymmetric primary conv.

    Split ratio s = 2: primary path produces m = ceil(out_ch / 2)
    features via dual-scale asymmetric conv; a cheap 3x3 depthwise
    conv generates the remaining redundant features.
    """

    def __init__(self, in_ch: int, out_ch: int, ratio: int = 2):
        super().__init__()
        init_ch = math.ceil(out_ch / ratio)
        ghost_ch = out_ch - init_ch
        self.primary = AsymmetricConv(in_ch, init_ch)
        self.cheap = nn.Sequential(
            nn.Conv2d(init_ch, ghost_ch, 3, 1, 1, groups=init_ch, bias=False),
            nn.BatchNorm2d(ghost_ch, momentum=0.01),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        primary = self.primary(x)
        ghost = self.cheap(primary)
        return torch.cat([primary, ghost], dim=1)


# Fig. 2 shows MaxPool 2x3 after each layer.  For Widar (input 20x20),
# 2x3 does not fit three times, so we fall back to 2x2.
_POOL_CONFIG = {
    'UT-HAR':          (2, 3),
    'NTU-Fi-HAR':      (2, 3),
    'NTU-Fi-HumanID':  (2, 3),
    'Widar':           (2, 2),
}


class SpatialBranch(nn.Module):
    """Ghost-Optimized Multi-Scale Spatial Branch.

    Channels: C -> 32 -> 64 -> hidden_dim (Sec. III-B: X_S in R^{B x 36}).
    """

    def __init__(self, in_channels: int, hidden_dim: int, dataset: str):
        super().__init__()
        if dataset not in _POOL_CONFIG:
            raise ValueError(f'Unknown dataset for pool config: {dataset}')
        pool_k = _POOL_CONFIG[dataset]

        self.layer1 = GhostAsymmetric(in_channels, 32)
        self.pool1 = nn.MaxPool2d(pool_k)
        self.simam1 = SimAM()

        self.layer2 = AsymmetricConv(32, 64)
        self.pool2 = nn.MaxPool2d(pool_k)
        self.simam2 = SimAM()

        self.layer3 = AsymmetricConv(64, hidden_dim)
        self.pool3 = nn.MaxPool2d(pool_k)

    def forward(self, x):
        x = self.pool1(self.layer1(x))
        x = self.simam1(x)
        x = self.pool2(self.layer2(x))
        x = self.simam2(x)
        x = self.pool3(self.layer3(x))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)
