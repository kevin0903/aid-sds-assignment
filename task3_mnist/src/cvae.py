"""Conditional VAE (Kingma et al. 2014; Sohn et al. 2015) used as a generative over-sampler.

Idea from my AUO work: when real defect images are too rare, generate more of them. Here the cVAE is
trained on the *imbalanced* training set only (it never sees the removed minority images), with
class-balanced batches so the 39-45 real images of each rare digit are visited as often as the others.
Because the decoder is shared across classes, stroke style learned from the majority digits
transfers to the rare digits, which is what could make ~40 real examples per class usable.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D

Z = 16


class CVAE(nn.Module):
    def __init__(self, z=Z):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1 + 10, 32, 4, 2, 1), nn.LeakyReLU(0.2),   # 14
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),  # 7
            nn.Flatten(), nn.Linear(64 * 49, 256), nn.LeakyReLU(0.2))
        self.mu = nn.Linear(256, z)
        self.logvar = nn.Linear(256, z)
        self.dec_fc = nn.Sequential(nn.Linear(z + 10, 256), nn.ReLU(), nn.Linear(256, 64 * 49), nn.ReLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),  # 14
            nn.ConvTranspose2d(32, 1, 4, 2, 1))  # 28, logits

    def encode(self, x01, y1h):
        h = torch.cat([x01, y1h[:, :, None, None].expand(-1, -1, 28, 28)], 1)
        h = self.enc(h)
        return self.mu(h), self.logvar(h)

    def decode(self, z, y1h):
        h = self.dec_fc(torch.cat([z, y1h], 1)).view(-1, 64, 7, 7)
        return self.dec(h)

    def forward(self, x01, y):
        y1h = F.one_hot(y, 10).float()
        mu, lv = self.encode(x01, y1h)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        return self.decode(z, y1h), mu, lv


def train_cvae(epochs=30, seed=0, threads=8, beta=1.0, verbose=True):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    train, _, _ = D.get_splits("imbalanced")
    m = CVAE()
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    hist = []
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        idx = D.class_balanced_indices(train.y, len(train), gen)
        tot = 0.0
        for i in range(0, len(idx), 256):
            b = idx[i:i + 256]
            x = train.x[b].float().div(255).unsqueeze(1)
            # light augmentation stops the decoder from memorising the few rare images
            x = (D.augment((x - D.MEAN) / D.STD, gen) * D.STD + D.MEAN).clamp(0, 1)
            y = train.y[b]
            logits, mu, lv = m(x, y)
            rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(b)
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / len(b)
            loss = rec + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        hist.append(tot / len(idx))
        if verbose:
            print(f"  cVAE ep {ep + 1:>2}  loss {hist[-1]:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    return m, hist


@torch.no_grad()
def sample(m: CVAE, classes, n_per_class: int, seed=0, temperature=1.0) -> tuple[np.ndarray, np.ndarray]:
    m.eval()
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for k in classes:
        z = torch.randn(n_per_class, Z, generator=g) * temperature
        y1h = F.one_hot(torch.full((n_per_class,), k), 10).float()
        x = torch.sigmoid(m.decode(z, y1h)).squeeze(1)
        xs.append((x * 255).round().clamp(0, 255).to(torch.uint8).numpy())
        ys.append(np.full(n_per_class, k))
    return np.concatenate(xs), np.concatenate(ys)
