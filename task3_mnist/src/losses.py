"""Losses for class imbalance. Hyper-parameters are the defaults from the original papers;
none of them was tuned on the test set."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_freq_weights(counts: np.ndarray) -> torch.Tensor:
    w = 1.0 / np.maximum(counts, 1)
    return torch.tensor(w / w.sum() * len(counts), dtype=torch.float32)


def effective_number_weights(counts: np.ndarray, beta: float = 0.999) -> torch.Tensor:
    """Class-balanced weights, Cui et al., 'Class-Balanced Loss Based on Effective Number of Samples', CVPR 2019."""
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-8)
    return torch.tensor(w / w.sum() * len(counts), dtype=torch.float32)


class WeightedCE(nn.Module):
    """Class-weighted cross-entropy where the weight multiplies each *sample's* loss (by its true class)
    and label smoothing is applied to the target distribution.

    Why not nn.CrossEntropyLoss(weight=w, label_smoothing=eps)? PyTorch weights the smoothing term
    by the weight of every class j it smooths towards. With a 100:1 imbalance the rare-class weights are
    ~100x larger, so the smoothing term of every common-class image pushes it towards the rare classes;
    in my first run the model collapsed to 29 % accuracy (kept as `imb_weighted_ce_torch_builtin_ls`)."""

    def __init__(self, weight: torch.Tensor, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("w", weight)
        self.ls = label_smoothing

    def forward(self, logits, y):
        logp = F.log_softmax(logits, 1)
        k = logits.shape[1]
        q = torch.full_like(logp, self.ls / k)
        q.scatter_(1, y[:, None], 1 - self.ls + self.ls / k)
        per_sample = -(q * logp).sum(1)
        w = self.w[y]
        return (w * per_sample).sum() / w.sum()


class FocalLoss(nn.Module):
    """Lin et al., 'Focal Loss for Dense Object Detection', ICCV 2017 (gamma = 2)."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        logp = F.log_softmax(logits, 1)
        logp_t = logp.gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logp_t.exp()) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[y]
        return loss.mean()


class LogitAdjustedCE(nn.Module):
    """Menon et al., 'Long-tail learning via logit adjustment', ICLR 2021 (tau = 1).
    Adds tau * log(prior) to the logits during training only; at test time the raw logits are used,
    which makes the classifier approximately balanced-error optimal."""

    def __init__(self, counts: np.ndarray, tau: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        prior = counts / counts.sum()
        self.register_buffer("adj", torch.tensor(tau * np.log(prior + 1e-12), dtype=torch.float32))
        self.ls = label_smoothing

    def forward(self, logits, y):
        return F.cross_entropy(logits + self.adj, y, label_smoothing=self.ls)


def posthoc_logit_adjust(logits: np.ndarray, counts: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Post-hoc version (no retraining): subtract tau * log(prior) from a normally trained model's logits."""
    prior = counts / counts.sum()
    return logits - tau * np.log(prior + 1e-12)
