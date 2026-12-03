"""One training run = one config dict. Results are written to results/runs/<name>/seed<k>/:
    meta.json         config, parameter count, timings, final metrics
    history.json      per-epoch train loss / val accuracy / val macro-F1 / learning rate
    test_logits.npy   float16 [10000, 10] logits on the official MNIST test set (all plots are made from these)
    model.pt          weights (only when cfg['save_model'] is True)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import data as D
from .losses import FocalLoss, LogitAdjustedCE, WeightedCE, effective_number_weights, inverse_freq_weights
from .models import build_model, n_params

RESULTS = D.ROOT / "results"

DEFAULTS = dict(
    model="mini_inception", model_kwargs={}, scenario="balanced", ratio=D.RATIO,
    epochs=8, batch_size=128, opt="adamw", lr=3e-3, wd=5e-4, sched="onecycle",
    aug=True, loss="ce", label_smoothing=0.1, sampler="shuffle", drw_frac=0.7,
    synthetic=None, synthetic_per_real=None, init_from=None, extra_labeled=None, save_model=False, threads=2,
)


def _path(p) -> Path:
    """Paths in configs are stored relative to the task3_mnist folder (portable results)."""
    p = Path(p)
    return p if p.is_absolute() else D.ROOT / p


def run_dir(name: str, seed: int) -> Path:
    return RESULTS / "runs" / name / f"seed{seed}"


def _optimizer(cfg, params):
    if cfg["opt"] == "adamw":
        return torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    if cfg["opt"] == "adam":
        return torch.optim.Adam(params, lr=cfg["lr"])
    if cfg["opt"] == "sgd":
        return torch.optim.SGD(params, lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=cfg["wd"])
    raise ValueError(cfg["opt"])


def _scheduler(cfg, opt, steps_per_epoch):
    total = cfg["epochs"] * steps_per_epoch
    if cfg["sched"] == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total, pct_start=0.25)
    if cfg["sched"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    if cfg["sched"] == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    raise ValueError(cfg["sched"])


def _criterion(cfg, counts, epoch):
    ls = cfg["label_smoothing"]
    loss = cfg["loss"]
    if loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=ls)
    if loss == "weighted_ce":  # inverse class frequency
        return WeightedCE(inverse_freq_weights(counts), ls)
    if loss == "cb_ce":  # class-balanced (effective number)
        return WeightedCE(effective_number_weights(counts), ls)
    if loss == "weighted_ce_torch_builtin":  # kept only to document the pitfall described in losses.WeightedCE
        return nn.CrossEntropyLoss(weight=inverse_freq_weights(counts), label_smoothing=ls)
    if loss == "focal":
        return FocalLoss(gamma=2.0)
    if loss == "logit_adjusted":
        return LogitAdjustedCE(counts, tau=1.0, label_smoothing=ls)
    if loss == "drw":  # deferred re-weighting (Cao et al., NeurIPS 2019): plain CE first, CB weights at the end
        if epoch < int(cfg["drw_frac"] * cfg["epochs"]):
            return nn.CrossEntropyLoss(label_smoothing=ls)
        return WeightedCE(effective_number_weights(counts), ls)
    raise ValueError(loss)


@torch.no_grad()
def predict_logits(model, x_uint8: torch.Tensor, bs: int = 1000) -> np.ndarray:
    model.eval()
    out = [model(D.to_float(x_uint8[i:i + bs])) for i in range(0, len(x_uint8), bs)]
    return torch.cat(out).numpy()


def train_one(cfg: dict, seed: int, save: bool = True, verbose: bool = False) -> dict:
    cfg = {**DEFAULTS, **cfg}
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    train, val, test = D.get_splits(cfg["scenario"], cfg["ratio"])
    if cfg["extra_labeled"] is not None:  # human-in-the-loop: newly labelled images added to the train set
        ex = np.load(_path(cfg["extra_labeled"]))
        train = D.Split(torch.cat([train.x, torch.from_numpy(ex["x"])]), torch.cat([train.y, torch.from_numpy(ex["y"]).long()]))
    synth = None
    if cfg["synthetic"]:
        s = np.load(_path(cfg["synthetic"]))
        sx, sy = s["x"], s["y"]
        if cfg["synthetic_per_real"]:  # e.g. 1.0 -> as many synthetic images per rare digit as real ones
            rng = np.random.default_rng(seed)
            real = train.counts()
            keep = np.concatenate([rng.choice(np.where(sy == c)[0], min((sy == c).sum(),
                                   int(round(cfg["synthetic_per_real"] * real[c]))), replace=False)
                                   for c in np.unique(sy)])
            sx, sy = sx[keep], sy[keep]
        synth = D.Split(torch.from_numpy(sx), torch.from_numpy(sy).long())
    counts = train.counts() + (synth.counts() if synth is not None else 0)

    model = build_model(cfg["model"], **cfg["model_kwargs"])
    if cfg["init_from"]:
        model.load_state_dict(torch.load(_path(cfg["init_from"]), map_location="cpu"))
    opt = _optimizer(cfg, model.parameters())
    n_train = len(train) + (len(synth) if synth is not None else 0)
    steps = int(np.ceil(n_train / cfg["batch_size"]))
    sched = _scheduler(cfg, opt, steps)

    hist = {"epoch": [], "train_loss": [], "val_acc": [], "val_macro_f1": [], "lr": [], "sec": []}
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        crit = _criterion(cfg, counts, ep)
        tot, nb = 0.0, 0
        te = time.time()
        for xb, yb in D.iterate_batches(train, cfg["batch_size"], gen, cfg["sampler"], cfg["aug"], synth):
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        vl = predict_logits(model, val.x)
        vp = vl.argmax(1)
        hist["epoch"].append(ep + 1)
        hist["train_loss"].append(tot / nb)
        hist["val_acc"].append(float((vp == val.y.numpy()).mean()))
        hist["val_macro_f1"].append(float(f1_score(val.y.numpy(), vp, average="macro")))
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["sec"].append(time.time() - te)
        if verbose:
            print(f"  ep {ep + 1:>2} loss {tot / nb:.4f} val_acc {hist['val_acc'][-1]:.4f} ({hist['sec'][-1]:.0f}s)", flush=True)
    train_sec = time.time() - t0

    t1 = time.time()
    logits = predict_logits(model, test.x)
    infer_ms = (time.time() - t1) / len(test) * 1000
    yt = test.y.numpy()
    pred = logits.argmax(1)
    recall = [float((pred[yt == k] == k).mean()) for k in range(10)]
    meta = {
        "name": cfg.get("name"), "seed": seed, "cfg": {k: v for k, v in cfg.items()},
        "n_params": n_params(model), "train_counts": counts.tolist(),
        "train_sec": train_sec, "infer_ms_per_img": infer_ms,
        "test_acc": float((pred == yt).mean()), "test_macro_f1": float(f1_score(yt, pred, average="macro")),
        "test_recall": recall,
        "minority_recall": float(np.mean([recall[k] for k in D.MINORITY])),
    }
    if save:
        d = run_dir(cfg["name"], seed)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "test_logits.npy", logits.astype(np.float16))
        (d / "history.json").write_text(json.dumps(hist))
        (d / "meta.json").write_text(json.dumps(meta, default=str, indent=1))
        if cfg["save_model"]:
            torch.save(model.state_dict(), d / "model.pt")
    return meta
