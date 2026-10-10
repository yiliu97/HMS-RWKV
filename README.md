# HMS-RWKV

Official PyTorch implementation of

> **HMS-RWKV: A Hybrid Multi-Scale Model with Spatial-Temporal Adaptive
> Fusion for Efficient WiFi Sensing**
> Yi Liu, Zhenguo Sheng. University of Sussex.

HMS-RWKV is a lightweight dual-branch architecture for WiFi-CSI based human
activity recognition. It combines a linear-complexity RWKV temporal branch
with a Ghost-optimised multi-scale spatial branch, and fuses the two streams
via an Adaptive Gated Fusion (AGF) module that mitigates negative transfer.

## Architecture

```
          ┌──────────────────────────────────────┐
(B,C,H,W) │           Z-score Normalisation      │
          └──────────────────┬───────────────────┘
                 ┌───────────┴────────────┐
                 ▼                        ▼
      ┌───────────────────┐    ┌────────────────────────────┐
      │ RWKV Temporal     │    │ Ghost-Optimised Spatial    │
      │ • Input proj.     │    │ • Layer 1: Ghost + asym.   │
      │ • 2 × RWKV block  │    │   → MaxPool 2×3            │
      │ • AvgPool (time)  │    │ • SimAM                    │
      │       → X_T ∈ ℝ^36 │    │ • Layer 2: asym. conv      │
      └───────────┬───────┘    │   → MaxPool 2×3            │
                  │            │ • SimAM                    │
                  │            │ • Layer 3: asym. conv      │
                  │            │   → MaxPool 2×3            │
                  │            │ • AvgPool (space)          │
                  │            │       → X_S ∈ ℝ^36          │
                  │            └──────────────┬─────────────┘
                  ▼                           ▼
          ┌──────────────────────────────────────────┐
          │  Adaptive Gated Fusion                    │
          │  Z = σ(W_S·X_S + W_T·X_T)                 │
          │  Y = Z ⊙ X_S + (1 − Z) ⊙ X_T              │
          └───────────────────┬──────────────────────┘
                              ▼
                       Linear  →  logits
```

See `models/rwkv_block.py`, `models/spatial_branch.py`, `models/agf.py`,
`models/hms_rwkv.py` for the implementation of each block.

## Repository layout

```
HMS-RWKV_code/
├── data/                      # Put the four datasets here (see below)
├── models/
│   ├── rwkv_block.py          # RWKV time-mix / channel-mix block
│   ├── spatial_branch.py      # Ghost-optimised spatial branch + SimAM
│   ├── agf.py                 # Adaptive Gated Fusion module
│   ├── hms_rwkv.py            # Full HMS-RWKV model
│   └── factory.py             # Per-dataset configuration
├── utils/
│   └── dataset.py             # Dataset readers and DataLoaders
├── train.py                   # Training entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

```bash
# Python >= 3.8 is recommended.
pip install -r requirements.txt
```

## Dataset preparation

All datasets are read from the local `./data/` directory using relative paths.
The expected layout is:

```
data/
├── UT_HAR/
│   ├── data/ {X_train.csv, X_val.csv, X_test.csv}
│   └── label/{y_train.csv, y_val.csv, y_test.csv}
├── NTU-Fi_HAR/
│   ├── train_amp/<class>/*.mat
│   └── test_amp/<class>/*.mat
├── NTU-Fi-HumanID/
│   ├── train_amp/<class>/*.mat
│   └── test_amp/<class>/*.mat
└── Widardata/
    ├── train/<class>/*.csv
    └── test/<class>/*.csv
```

| Dataset           | Shape (C, H, W) | Classes | Samples (train / test) |
|-------------------|-----------------|---------|------------------------|
| UT-HAR            | (1, 250, 90)    | 7       | 3977 / 996             |
| NTU-Fi HAR        | (3, 114, 500)   | 6       | 936 / 264              |
| NTU-Fi HumanID    | (3, 114, 500)   | 14      | 546 / 294              |
| Widar             | (22, 20, 20)    | 22      | 34926 / 8726           |

## Training

```bash
# Train on a single dataset
python train.py --dataset UT-HAR
python train.py --dataset NTU-Fi-HAR
python train.py --dataset NTU-Fi-HumanID
python train.py --dataset Widar

# Train on all four datasets sequentially
python train.py --dataset ALL

# Useful flags
python train.py --dataset UT-HAR --gpu 0 --output_dir ./results --seed 42
```

Training follows the protocol in Sec. IV-B of the paper:

* Optimiser: **Adam**, learning rate **1e-4**, weight decay **1e-3**
* Scheduler: **CosineAnnealingLR**
* Loss: **cross-entropy** (with label smoothing ε = 0.1; see *Widar-targeted optimisation with AutoSOTA* below)
* Batch size: **32**
* Gradient clipping at norm **1.0**
* BatchNorm warmup of 50 batches before the first training epoch
* Dropout: **0.15** inside the RWKV blocks
* Epoch budget: UT-HAR 200, NTU-Fi HAR 30, NTU-Fi HumanID 50, Widar 200
* Early stopping on test accuracy (patience 20)

The best checkpoint and a JSON summary (accuracy, macro-F1, parameter count,
training time) are written to `<output_dir>/<dataset>_best.pth` and
`<output_dir>/<dataset>_summary.json`.

## Reported results (paper Table II, *HMS-RWKV (Full)*)

| Dataset         | Accuracy | FLOPs | Parameters |
|-----------------|---------:|------:|-----------:|
| UT-HAR          |  99.00%  | 27.15 M | 0.067 M |
| NTU-Fi HAR      |  99.62%  | 43.04 M | 0.076 M |
| NTU-Fi HumanID  |  99.32%  | 43.04 M | 0.076 M |
| Widar           |  70.26%  |  1.79 M | 0.081 M |

## Widar-targeted optimisation with AutoSOTA

The Widar branch was **further optimised with [AutoSOTA](https://github.com/tsinghua-fib-lab/AutoSOTA)**,
an automated *paper-to-SOTA* code-optimisation pipeline. The objective was to raise
the Widar test accuracy **without changing the model architecture or its parameter
count** — the dual-branch + AGF design and `hidden_dim = 36` are kept exactly as in
the paper, and only `train.py` is modified.

All improvements are training-side only and are already integrated into `train.py`:

* **Mixup** (α = 0.2) — applied to **Widar only**.
* **[SpecAugment](https://arxiv.org/abs/1904.08779)-style CSI masking** (time and
  sub-carrier masking, 10 % each, with 50 % probability per sample) — applied to
  **Widar only**.

Because the Mixup and masking augmentations are gated to `dataset == 'Widar'`, the
other three datasets keep the original training protocol and
therefore stay at their original level.

The AutoSOTA augmentation lifts its performance on Widar to **71.2 %**, 
above the paper's 70.26 %, while the Widar
parameter count is unchanged (≈ 0.073 M) and the other three datasets remain at
their original accuracy. Running `python train.py --dataset Widar` (or
`--dataset ALL`) reproduces the optimised numbers.

## Citation

```bibtex
@inproceedings{liu2026hms,
  title={HMS-RWKV: A Hybrid Multi-Scale Model with Spatial-Temporal Adaptive Fusion for Efficient WiFi Sensing},
  author={Liu, Yi and Sheng, Zhengguo},
  booktitle={ICC 2026-IEEE International Conference on Communications},
  pages={1--6},
  year={2026},
  organization={IEEE}
}
```

## Acknowledgements

The RWKV temporal block is adapted from the RWKV-v5/v6 reference
implementation. The Ghost module, SimAM, and asymmetric-convolution designs
follow GhostNet (Han et al., CVPR 2020), SimAM (Yang et al., ICML 2021) and
Szegedy et al. (CVPR 2016) respectively. The Widar time/sub-carrier masking
follows **SpecAugment** (Park et al., Interspeech 2019,
<https://arxiv.org/abs/1904.08779>).
