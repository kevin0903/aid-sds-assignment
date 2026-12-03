"""MNIST loading, the imbalanced training scenario, and fast in-memory batching.

The whole dataset (60k x 28 x 28 uint8 = 47 MB) fits in memory, so batches are sliced straight
from tensors instead of going through a DataLoader; on CPU this is several times faster.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MEAN, STD = 0.1307, 0.3081

# The imbalanced scenario used throughout the notebook.
# Three "rare" digits, each paired with a majority digit it is easily confused with
# (2<->7, 5<->3/6, 8<->3/9), keep only RATIO of their training images.
MINORITY = (2, 5, 8)
RATIO = 0.01
VAL_PER_CLASS = 500  # 5,000 balanced validation images carved from the official training set


@dataclass
class Split:
    x: torch.Tensor  # uint8 [N, 28, 28]
    y: torch.Tensor  # int64 [N]

    def __len__(self):
        return len(self.y)

    def counts(self, k=10):
        return torch.bincount(self.y, minlength=k).numpy()


def load_mnist():
    """Official MNIST via torchvision (downloaded on first use)."""
    from torchvision.datasets import MNIST
    tr = MNIST(DATA_DIR, train=True, download=True)
    te = MNIST(DATA_DIR, train=False, download=True)
    return Split(tr.data.clone(), tr.targets.clone()), Split(te.data.clone(), te.targets.clone())


def train_val_split(train: Split, seed: int = 0):
    """Balanced validation set (500/class) carved out once; same split for every experiment."""
    g = np.random.default_rng(seed)
    y = train.y.numpy()
    val_idx = np.concatenate([g.choice(np.where(y == c)[0], VAL_PER_CLASS, replace=False) for c in range(10)])
    mask = np.ones(len(y), bool)
    mask[val_idx] = False
    tr_idx = np.where(mask)[0]
    return tr_idx, np.sort(val_idx)


def imbalanced_indices(y: np.ndarray, idx: np.ndarray, minority=MINORITY, ratio=RATIO, seed: int = 0):
    """Keep every majority image and `ratio` of each minority class (fixed seed -> the same
    rare images in every experiment, so methods are compared on identical data).
    Returns (kept, leftover) index arrays."""
    g = np.random.default_rng(seed + 1000)
    keep, left = [], []
    for c in range(10):
        ic = idx[y[idx] == c]
        if c in minority:
            n = max(1, int(round(ratio * len(ic))))
            perm = g.permutation(ic)
            keep.append(perm[:n])
            left.append(perm[n:])
        else:
            keep.append(ic)
    return np.sort(np.concatenate(keep)), np.sort(np.concatenate(left)) if left else np.array([], int)


POOL_PER_CLASS = 1000  # images per digit set aside for the human-in-the-loop experiment


def pool_split(y: np.ndarray, tr_idx: np.ndarray, seed: int = 0):
    """In the imbalanced scenario 1,000 images per digit are set aside before training (never trained on).
    The unlabelled 'production batch' of the human-in-the-loop experiment is drawn from them (get_pool)."""
    g = np.random.default_rng(seed + 2000)
    pool = np.concatenate([g.choice(tr_idx[y[tr_idx] == c], POOL_PER_CLASS, replace=False) for c in range(10)])
    return np.setdiff1d(tr_idx, pool), np.sort(pool)


def get_splits(scenario: str = "balanced", ratio: float = RATIO, minority=MINORITY):
    """Returns train, val, test Splits for 'balanced' or 'imbalanced'."""
    train, test = load_mnist()
    tr_idx, val_idx = train_val_split(train)
    if scenario == "imbalanced":
        tr_idx, _ = pool_split(train.y.numpy(), tr_idx)
        tr_idx, _ = imbalanced_indices(train.y.numpy(), tr_idx, minority, ratio)
    elif scenario != "balanced":
        raise ValueError(scenario)
    return (Split(train.x[tr_idx], train.y[tr_idx]), Split(train.x[val_idx], train.y[val_idx]), test)


def get_pool(minority=MINORITY, ratio=RATIO, seed: int = 0) -> Split:
    """Unlabelled production batch with the SAME class mix as the training data: 1,000 images of every
    common digit and `ratio` x 1,000 (= 10) of every rare digit, i.e. ~0.4 % rare images. Only the
    set-aside images are used, so the training sets of all other experiments are unchanged."""
    train, _ = load_mnist()
    tr_idx, _ = train_val_split(train)
    y = train.y.numpy()
    _, pool = pool_split(y, tr_idx)
    g = np.random.default_rng(seed + 3000)
    keep = []
    for c in range(10):
        pc = pool[y[pool] == c]
        if c in minority:
            pc = g.choice(pc, max(1, int(round(ratio * len(pc)))), replace=False)
        keep.append(pc)
    keep = np.sort(np.concatenate(keep))
    return Split(train.x[keep], train.y[keep])


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return ((x_uint8.float() / 255.0) - MEAN).div_(STD).unsqueeze(1)


def augment(x: torch.Tensor, gen: torch.Generator, max_rot=10.0, max_shift=0.08, scale=(0.9, 1.1)):
    """Batch random affine (rotation, scale, translation) with one grid_sample call.
    Mild on purpose: digits like 6/9 must not be rotated into each other."""
    b = x.shape[0]
    ang = (torch.rand(b, generator=gen) * 2 - 1) * math.radians(max_rot)
    s = torch.empty(b).uniform_(scale[0], scale[1], generator=gen)
    t = (torch.rand(b, 2, generator=gen) * 2 - 1) * max_shift * 2
    cos, sin = torch.cos(ang) / s, torch.sin(ang) / s
    theta = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    bg = (0 - MEAN) / STD  # pad with the normalised background value
    return F.grid_sample(x - bg, grid, align_corners=False, padding_mode="zeros") + bg


def class_balanced_indices(y: torch.Tensor, n: int, gen: torch.Generator):
    """Equivalent of WeightedRandomSampler with weights 1/n_c: every class equally likely."""
    counts = torch.bincount(y, minlength=10).float()
    w = (1.0 / counts.clamp(min=1))[y]
    return torch.multinomial(w, n, replacement=True, generator=gen)


def iterate_batches(split: Split, batch_size: int, gen: torch.Generator, sampler: str = "shuffle",
                    aug: bool = False, extra: Split | None = None):
    """Yields (x_float, y) for one epoch. `extra` = synthetic images appended to the train set."""
    x, y = split.x, split.y
    if extra is not None and len(extra):
        x, y = torch.cat([x, extra.x]), torch.cat([y, extra.y])
    n = len(y)
    if sampler == "shuffle":
        order = torch.randperm(n, generator=gen)
    elif sampler == "balanced":
        order = class_balanced_indices(y, n, gen)
    else:
        raise ValueError(sampler)
    for i in range(0, n, batch_size):
        idx = order[i:i + batch_size]
        xb = to_float(x[idx])
        if aug:
            xb = augment(xb, gen)
        yield xb, y[idx]
