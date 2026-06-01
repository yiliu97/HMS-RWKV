"""Dataset loaders for the four WiFi-sensing benchmarks used in HMS-RWKV.

Each dataset directory is located under ``data/`` (relative to the project
root).  Each ``__getitem__`` returns a dict with:

* ``rwkv_data``     -- time-first (W, D_in) float tensor for the RWKV branch
* ``spatial_data``  -- CNN-format (C, H, W) float tensor for the spatial branch
* ``label``         -- int64 class index

The normalisation and reshape rules follow the WiFi-CSI-Sensing-Benchmark
reference implementation (Yang et al., 2023) and the shapes in Table I.
"""

import glob
import os
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from torch.utils.data import DataLoader, Dataset


DEFAULT_DATA_ROOT = os.path.join(os.path.dirname(__file__), '..', 'data')


# ---------------------------------------------------------------------------
# UT-HAR (1 x 250 x 90)
# ---------------------------------------------------------------------------
class UTHARDataset(Dataset):
    def __init__(self, root: str, train: bool):
        data_dir = os.path.join(root, 'UT_HAR', 'data')
        label_dir = os.path.join(root, 'UT_HAR', 'label')
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(data_dir)

        def _load(name):
            with open(os.path.join(data_dir, f'X_{name}.csv'), 'rb') as f:
                x = np.load(f)
            with open(os.path.join(label_dir, f'y_{name}.csv'), 'rb') as f:
                y = np.load(f)
            return x, y

        if train:
            data, labels = _load('train')
        else:
            x_val, y_val = _load('val')
            x_test, y_test = _load('test')
            data = np.concatenate([x_val, x_test], axis=0)
            labels = np.concatenate([y_val, y_test], axis=0)

        data = data.reshape(len(data), 1, 250, 90)
        data = (data - data.min()) / (data.max() - data.min())
        data = (data - data.mean()) / (data.std() + 1e-8)

        self.data = data.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.data[idx])           # (1, 250, 90)
        return {
            'spatial_data': x,
            'rwkv_data': x.squeeze(0),                  # (250, 90)
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# NTU-Fi (3 x 114 x 500); HAR and HumanID share the same layout
# ---------------------------------------------------------------------------
class NTUFiDataset(Dataset):
    def __init__(self, root: str, split: str, train: bool):
        folder = {'HAR': 'NTU-Fi_HAR', 'HumanID': 'NTU-Fi-HumanID'}[split]
        base = os.path.join(root, folder, 'train_amp' if train else 'test_amp')
        if not os.path.isdir(base):
            raise FileNotFoundError(base)
        classes = sorted(os.path.basename(p.rstrip(os.sep))
                         for p in glob.glob(os.path.join(base, '*/')))
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.files = sorted(glob.glob(os.path.join(base, '*', '*.mat')))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        label = self.class_to_idx[os.path.basename(os.path.dirname(path))]
        x = sio.loadmat(path)['CSIamp']                 # (342, 2000)
        x = (x - 42.3199) / 4.9802
        x = x[:, ::4]                                   # (342, 500)
        x = x.reshape(3, 114, 500).astype(np.float32)
        spatial = torch.from_numpy(x)                   # (3, 114, 500)
        rwkv = spatial.view(342, 500).transpose(0, 1)   # (500, 342)
        return {
            'spatial_data': spatial,
            'rwkv_data': rwkv,
            'label': torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Widar (22 x 20 x 20)
# ---------------------------------------------------------------------------
class WidarDataset(Dataset):
    """Widar dataset with in-memory preloading.

    Reading 34k CSV files per epoch via pandas is a bottleneck that
    leaves the GPU idle.  Loading everything once at construction time
    (~260 MB for train + ~65 MB for test) makes subsequent epochs fast.
    """

    def __init__(self, root: str, train: bool):
        base = os.path.join(root, 'Widardata', 'train' if train else 'test')
        if not os.path.isdir(base):
            raise FileNotFoundError(base)
        classes = sorted(os.path.basename(p.rstrip(os.sep))
                         for p in glob.glob(os.path.join(base, '*/')))
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        files = sorted(glob.glob(os.path.join(base, '*', '*.csv')))

        split = 'train' if train else 'test'
        print(f'Preloading Widar {split} set: {len(files)} samples...', flush=True)
        data = np.empty((len(files), 22, 20, 20), dtype=np.float32)
        labels = np.empty(len(files), dtype=np.int64)
        for i, path in enumerate(files):
            arr = pd.read_csv(path, header=None).values.astype(np.float32)
            arr = (arr - 0.0025) / 0.0119
            data[i] = arr.reshape(22, 20, 20)
            labels[i] = self.class_to_idx[os.path.basename(os.path.dirname(path))]
            if (i + 1) % 5000 == 0:
                print(f'  {i + 1}/{len(files)}', flush=True)
        self.data = data
        self.labels = labels
        print(f'Widar {split} preload done: {data.nbytes / 1024**2:.1f} MB', flush=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        spatial = torch.from_numpy(self.data[idx])      # (22, 20, 20)
        rwkv = spatial.view(22, 400)                    # (22, 400)
        return {
            'spatial_data': spatial,
            'rwkv_data': rwkv,
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------
def build_datasets(dataset: str, root: str = DEFAULT_DATA_ROOT) -> Tuple[Dataset, Dataset]:
    if dataset == 'UT-HAR':
        return UTHARDataset(root, True), UTHARDataset(root, False)
    if dataset == 'NTU-Fi-HAR':
        return NTUFiDataset(root, 'HAR', True), NTUFiDataset(root, 'HAR', False)
    if dataset == 'NTU-Fi-HumanID':
        return NTUFiDataset(root, 'HumanID', True), NTUFiDataset(root, 'HumanID', False)
    if dataset == 'Widar':
        return WidarDataset(root, True), WidarDataset(root, False)
    raise ValueError(f'Unsupported dataset: {dataset}')


def build_dataloaders(dataset: str, batch_size: int = 32, num_workers: int = 0,
                      root: str = DEFAULT_DATA_ROOT) -> Tuple[DataLoader, DataLoader]:
    train_ds, test_ds = build_datasets(dataset, root=root)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, test_loader
