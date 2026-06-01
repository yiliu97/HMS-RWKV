"""Per-dataset HMS-RWKV model factory."""

from typing import Dict

import torch.nn as nn

from .hms_rwkv import HMSRWKV


# Input shape (C, H, W) for the spatial branch and the derived
# rwkv_input_dim = C * H for the temporal branch.  See Table I / Fig. 2.
DATASET_CONFIGS: Dict[str, Dict] = {
    'UT-HAR':          {'in_channels': 1,  'rwkv_input_dim': 90,  'num_classes': 7},
    'NTU-Fi-HAR':      {'in_channels': 3,  'rwkv_input_dim': 342, 'num_classes': 6},
    'NTU-Fi-HumanID':  {'in_channels': 3,  'rwkv_input_dim': 342, 'num_classes': 14},
    'Widar':           {'in_channels': 22, 'rwkv_input_dim': 400, 'num_classes': 22},
}


def build_model(dataset: str, return_gate: bool = False) -> nn.Module:
    if dataset not in DATASET_CONFIGS:
        raise ValueError(f'Unsupported dataset: {dataset}')
    cfg = DATASET_CONFIGS[dataset]
    return HMSRWKV(
        in_channels=cfg['in_channels'],
        rwkv_input_dim=cfg['rwkv_input_dim'],
        num_classes=cfg['num_classes'],
        dataset=dataset,
        return_gate=return_gate,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
