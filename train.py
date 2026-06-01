"""Training entry point for HMS-RWKV (matches the protocol in Sec. IV-B).

Usage
-----
    python train.py --dataset UT-HAR
    python train.py --dataset NTU-Fi-HAR
    python train.py --dataset NTU-Fi-HumanID
    python train.py --dataset Widar
    python train.py --dataset ALL           # run the four datasets sequentially
"""

import argparse
import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from models import DATASET_CONFIGS, build_model, count_parameters
from utils import build_dataloaders


# Per-dataset epoch budget (Table I).
EPOCHS = {
    'UT-HAR': 200,
    'NTU-Fi-HAR': 30,
    'NTU-Fi-HumanID': 50,
    'Widar': 200,
}

LEARNING_RATE = 1e-4
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-3
GRAD_CLIP_NORM = 1.0
EARLY_STOP_PATIENCE = 20
BN_WARMUP_BATCHES = 50
MIXUP_ALPHA = 0.2  # Mixup augmentation strength (0 = disabled)
TIME_MASK_RATIO = 0.1  # Time masking: fraction of temporal dimension to mask (0 = disabled)
SUBCARRIER_MASK_RATIO = 0.1  # Subcarrier masking: fraction of frequency dimension to mask (0 = disabled)


def _batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def mixup_batch(batch: Dict[str, torch.Tensor], alpha: float) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, float]:
    """Apply mixup augmentation to a batch.

    Returns:
        mixed_batch: batch dict with mixed spatial_data and rwkv_data
        targets_a: original labels (for first samples in pairs)
        targets_b: shuffled labels (for second samples in pairs)
        lam: mixing coefficient
    """
    if alpha <= 0:
        return batch, batch['label'], batch['label'], 1.0

    batch_size = batch['label'].size(0)
    lam = np.random.beta(alpha, alpha)
    index = torch.randperm(batch_size, device=batch['label'].device)

    mixed_batch = {
        'spatial_data': lam * batch['spatial_data'] + (1 - lam) * batch['spatial_data'][index],
        'rwkv_data': lam * batch['rwkv_data'] + (1 - lam) * batch['rwkv_data'][index],
        'label': batch['label']  # not used directly, kept for compatibility
    }

    targets_a = batch['label']
    targets_b = batch['label'][index]

    return mixed_batch, targets_a, targets_b, lam


def apply_masking(batch: Dict[str, torch.Tensor], time_mask_ratio: float, subcarrier_mask_ratio: float) -> Dict[str, torch.Tensor]:
    """Apply time and subcarrier masking to CSI data (SpecAugment-style for CSI).

    Time masking: masks temporal segments (W dimension)
    Subcarrier masking: masks frequency/channel segments (H dimension for spatial, D_in dimension for rwkv)
    """
    if time_mask_ratio <= 0 and subcarrier_mask_ratio <= 0:
        return batch

    masked_batch = {
        'spatial_data': batch['spatial_data'].clone(),
        'rwkv_data': batch['rwkv_data'].clone(),
        'label': batch['label']
    }

    batch_size = batch['label'].size(0)

    # Time masking (apply to both spatial and rwkv)
    if time_mask_ratio > 0:
        # Spatial: (B, C, H, W), mask along W
        _, _, _, W_spatial = masked_batch['spatial_data'].shape
        mask_width = int(W_spatial * time_mask_ratio)
        if mask_width > 0:
            for i in range(batch_size):
                if np.random.rand() < 0.5:  # 50% chance to apply
                    mask_start = np.random.randint(0, max(1, W_spatial - mask_width + 1))
                    masked_batch['spatial_data'][i, :, :, mask_start:mask_start + mask_width] = 0

        # RWKV: (B, W, D_in), mask along W
        _, W_rwkv, _ = masked_batch['rwkv_data'].shape
        mask_width = int(W_rwkv * time_mask_ratio)
        if mask_width > 0:
            for i in range(batch_size):
                if np.random.rand() < 0.5:
                    mask_start = np.random.randint(0, max(1, W_rwkv - mask_width + 1))
                    masked_batch['rwkv_data'][i, mask_start:mask_start + mask_width, :] = 0

    # Subcarrier masking
    if subcarrier_mask_ratio > 0:
        # Spatial: (B, C, H, W), mask along H
        _, _, H_spatial, _ = masked_batch['spatial_data'].shape
        mask_width = int(H_spatial * subcarrier_mask_ratio)
        if mask_width > 0:
            for i in range(batch_size):
                if np.random.rand() < 0.5:
                    mask_start = np.random.randint(0, max(1, H_spatial - mask_width + 1))
                    masked_batch['spatial_data'][i, :, mask_start:mask_start + mask_width, :] = 0

        # RWKV: (B, W, D_in), mask along D_in
        _, _, D_in = masked_batch['rwkv_data'].shape
        mask_width = int(D_in * subcarrier_mask_ratio)
        if mask_width > 0:
            for i in range(batch_size):
                if np.random.rand() < 0.5:
                    mask_start = np.random.randint(0, max(1, D_in - mask_width + 1))
                    masked_batch['rwkv_data'][i, :, mask_start:mask_start + mask_width] = 0

    return masked_batch


@torch.no_grad()
def warmup_batchnorm(model: nn.Module, loader: DataLoader, device: torch.device,
                     num_batches: int = BN_WARMUP_BATCHES) -> None:
    """Run a few forward passes so BatchNorm running statistics stabilise.

    Small-batch training (e.g. 17 batches / epoch on NTU-Fi-HumanID) leaves
    the BN running stats noisy at the start; a short warmup significantly
    improves test-time behaviour.  No gradients are taken.
    """
    model.train()
    for i, batch in enumerate(loader):
        if i >= num_batches:
            break
        model(_batch_to_device(batch, device))


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer,
                    criterion: nn.Module, device: torch.device, mixup_alpha: float = 0.0,
                    time_mask_ratio: float = 0.0, subcarrier_mask_ratio: float = 0.0) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        batch = _batch_to_device(batch, device)

        # Apply time and subcarrier masking first
        if time_mask_ratio > 0 or subcarrier_mask_ratio > 0:
            batch = apply_masking(batch, time_mask_ratio, subcarrier_mask_ratio)

        if mixup_alpha > 0:
            mixed_batch, targets_a, targets_b, lam = mixup_batch(batch, mixup_alpha)
            logits = model(mixed_batch)['logits']
            loss = lam * criterion(logits, targets_a) + (1 - lam) * criterion(logits, targets_b)
            # For accuracy tracking, use the original targets (approximate)
            targets = targets_a
        else:
            targets = batch['label']
            logits = model(batch)['logits']
            loss = criterion(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds, labels = [], []
    for batch in loader:
        batch = _batch_to_device(batch, device)
        targets = batch['label']
        logits = model(batch)['logits']
        loss = criterion(logits, targets)

        total_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += targets.size(0)
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(targets.cpu().numpy())
    return (total_loss / total, 100.0 * correct / total,
            np.concatenate(preds), np.concatenate(labels))


def train_single(dataset: str, device: torch.device, output_dir: str,
                 seed: int = 42) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    epochs = EPOCHS[dataset]
    train_loader, test_loader = build_dataloaders(dataset, batch_size=BATCH_SIZE)
    model = build_model(dataset).to(device)
    num_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f'\n=== {dataset} | classes={DATASET_CONFIGS[dataset]["num_classes"]} '
          f'| params={num_params / 1e6:.3f}M | epochs={epochs} ===')

    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, f'{dataset}_best.pth')
    best_acc, best_epoch, patience = 0.0, 0, 0
    start = time.time()

    print(f'BatchNorm warmup: {BN_WARMUP_BATCHES} batches')
    warmup_batchnorm(model, train_loader, device)

    print(f'Mixup alpha: {MIXUP_ALPHA if dataset=="Widar" else 0.0}, Time mask: {TIME_MASK_RATIO if dataset=="Widar" else 0.0}, Subcarrier mask: {SUBCARRIER_MASK_RATIO if dataset=="Widar" else 0.0} (Widar-only)')
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                          mixup_alpha=(MIXUP_ALPHA if dataset == 'Widar' else 0.0),
                                          time_mask_ratio=(TIME_MASK_RATIO if dataset == 'Widar' else 0.0),
                                          subcarrier_mask_ratio=(SUBCARRIER_MASK_RATIO if dataset == 'Widar' else 0.0))
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        print(f'Epoch {epoch:3d}/{epochs} | train {tr_loss:.4f}/{tr_acc:5.2f}% '
              f'| test {val_loss:.4f}/{val_acc:5.2f}% | lr {optimizer.param_groups[0]["lr"]:.2e}')

        if val_acc > best_acc:
            best_acc, best_epoch, patience = val_acc, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f'Early stopping at epoch {epoch} (best {best_acc:.2f}% @ {best_epoch}).')
                break

    total_time = time.time() - start

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, final_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)
    f1_macro = f1_score(y_true, y_pred, average='macro')

    summary = {
        'dataset': dataset,
        'params': num_params,
        'best_epoch': best_epoch,
        'best_accuracy': best_acc,
        'final_accuracy': final_acc,
        'f1_macro': f1_macro,
        'time_minutes': total_time / 60.0,
        'checkpoint': ckpt_path,
    }
    with open(os.path.join(output_dir, f'{dataset}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'{dataset} done: acc={final_acc:.2f}% f1_macro={f1_macro:.4f} '
          f'params={num_params:,} time={total_time / 60.0:.1f}min')
    return summary


def main():
    parser = argparse.ArgumentParser(description='Train HMS-RWKV.')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=list(EPOCHS) + ['ALL'])
    parser.add_argument('--output_dir', type=str, default='./results')
    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}' if args.gpu is not None else 'cuda')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    datasets = list(EPOCHS) if args.dataset == 'ALL' else [args.dataset]
    results = {d: train_single(d, device, args.output_dir, seed=args.seed) for d in datasets}

    if len(results) > 1:
        print('\n=== Summary ===')
        for d, r in results.items():
            print(f'{d:15s}  acc={r["final_accuracy"]:.2f}%  '
                  f'f1_macro={r["f1_macro"]:.4f}  params={r["params"]:,}')


if __name__ == '__main__':
    main()
