"""HMS-RWKV: Hybrid Multi-Scale RWKV for efficient WiFi sensing (Fig. 2)."""

import torch
import torch.nn as nn

from .agf import AdaptiveGatedFusion
from .rwkv_block import RWKVBlock, RWKVConfig
from .spatial_branch import SpatialBranch


class HMSRWKV(nn.Module):
    """Dual-branch HMS-RWKV model.

    Args:
        in_channels: CSI input channels C.
        rwkv_input_dim: D_in = C * H, input dim to the RWKV projection.
        num_classes: classification output size.
        dataset: one of the keys in :mod:`models.spatial_branch`.
        hidden_dim: unified branch feature dim (36 in the paper).
        num_layers: RWKV blocks (2 in the paper).
        num_heads: RWKV attention heads.
        dropout: dropout rate inside RWKV blocks.
        return_gate: return gate coefficient Z for analysis / Fig. 3.
    """

    def __init__(
        self,
        in_channels: int,
        rwkv_input_dim: int,
        num_classes: int,
        dataset: str,
        hidden_dim: int = 36,
        num_layers: int = 2,
        num_heads: int = 6,
        dropout: float = 0.15,
        return_gate: bool = False,
    ):
        super().__init__()
        self.return_gate = return_gate

        # --- Temporal branch -------------------------------------------------
        self.input_projection = nn.Linear(rwkv_input_dim, hidden_dim)
        rwkv_cfg = RWKVConfig(n_embd=hidden_dim, n_head=num_heads,
                              n_layer=num_layers, dropout=dropout)
        self.rwkv_blocks = nn.ModuleList([RWKVBlock(rwkv_cfg, i) for i in range(num_layers)])

        # --- Spatial branch --------------------------------------------------
        self.spatial_branch = SpatialBranch(in_channels, hidden_dim, dataset=dataset)

        # --- Fusion + classifier (paper: single-layer MLP) -------------------
        self.agf = AdaptiveGatedFusion(hidden_dim, return_gate=return_gate)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, batch):
        """Accepts the dict produced by :class:`utils.dataset.CSIDataset`.

        ``rwkv_data``: (B, W, D_in) time-first CSI sequence.
        ``spatial_data``: (B, C, H, W) CNN-format CSI tensor.
        """
        rwkv_x = batch['rwkv_data']
        spatial_x = batch['spatial_data']

        # Temporal branch: input projection -> N RWKV blocks -> avg pool
        h = self.input_projection(rwkv_x)
        for block in self.rwkv_blocks:
            h = block(h)
        x_t = h.mean(dim=1)                        # (B, hidden_dim)

        # Spatial branch: Ghost-Optimized CNN -> global avg pool
        x_s = self.spatial_branch(spatial_x)       # (B, hidden_dim)

        # Adaptive Gated Fusion
        if self.return_gate:
            fused, gate = self.agf(x_s, x_t)
            return {'logits': self.classifier(fused), 'gate': gate}
        fused = self.agf(x_s, x_t)
        return {'logits': self.classifier(fused)}
