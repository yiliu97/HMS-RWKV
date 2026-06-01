"""Adaptive Gated Fusion (Sec. III-C, Eq. 4-5)."""

import math

import torch
import torch.nn as nn


class AdaptiveGatedFusion(nn.Module):
    """Z = sigmoid(W_S * X_S + W_T * X_T); Y = Z . X_S + (1 - Z) . X_T.

    Paper: W_S, W_T ~ U(-sqrt(2)/2, sqrt(2)/2) so the initial gate Z_0
    is approximately 0.5 (balanced fusion).
    """

    def __init__(self, dim: int, return_gate: bool = False):
        super().__init__()
        self.w_s = nn.Linear(dim, dim, bias=False)
        self.w_t = nn.Linear(dim, dim, bias=False)
        self.return_gate = return_gate

        bound = math.sqrt(2.0) / 2.0
        nn.init.uniform_(self.w_s.weight, -bound, bound)
        nn.init.uniform_(self.w_t.weight, -bound, bound)

    def forward(self, x_s, x_t):
        z = torch.sigmoid(self.w_s(x_s) + self.w_t(x_t))
        y = z * x_s + (1 - z) * x_t
        if self.return_gate:
            return y, z
        return y
