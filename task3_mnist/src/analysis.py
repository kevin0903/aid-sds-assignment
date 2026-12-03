"""Loading results and making every table / plot used in the notebook."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from . import data as D
from .train import RESULTS

FIG = D.ROOT / "figures"
FIG.mkdir(exist_ok=True)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#999999",
           "#F0E442", "#882255", "#44AA99", "#117733"]
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.titleweight": "bold", "font.size": 10})

_TEST_Y = None


def test_y() -> np.ndarray:
    global _TEST_Y
    if _TEST_Y is None:
        _TEST_Y = D.load_mnist()[1].y.numpy()
    return _TEST_Y


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    return fig


# ------------------------------------------------------------------ loading
def runs(name: str):
    d = RESULTS / "runs" / name
    out = []
    for sd in sorted(d.glob("seed*")):
        if not (sd / "meta.json").exists():
            continue
        meta = json.loads((sd / "meta.json").read_text())
        meta["history"] = json.loads((sd / "history.json").read_text())
        meta["logits"] = np.load(sd / "test_logits.npy").astype(np.float32)
        out.append(meta)
    return out


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics_from_logits(logits, y=None):
    y = test_y() if y is None else y
    pred = logits.argmax(1)
    rec = np.array([(pred[y == k] == k).mean() for k in range(10)])
    p = softmax(logits)
    conf = p.max(1)
    # expected calibration error, 15 bins
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return {
        "acc": (pred == y).mean(),
        "error_%": 100 * (pred != y).mean(),
        "macro_f1": f1_score(y, pred, average="macro"),
        "minority_recall": rec[list(D.MINORITY)].mean(),
        "majority_recall": np.delete(rec, list(D.MINORITY)).mean(),
        "worst_class_recall": rec.min(),
        "minority_AP": np.mean([average_precision_score(y == k, p[:, k]) for k in D.MINORITY]),
        "ECE": ece,
    }


def summarize(names, labels=None, logit_fn=None, extra=True) -> pd.DataFrame:
    """Mean, std, min and max over seeds of the test metrics, plus the last-epoch VALIDATION accuracy and
    macro-F1 (the numbers used for choosing between methods). `logit_fn` optionally transforms the test
    logits (e.g. post-hoc adjustment); validation logits were not saved, so the validation columns are
    left empty in that case."""
    rows = []
    for i, n in enumerate(names):
        rs = runs(n)
        if not rs:
            continue
        ms = [metrics_from_logits(logit_fn(r["logits"]) if logit_fn else r["logits"]) for r in rs]
        for m, r in zip(ms, rs):
            m["val_acc"] = np.nan if logit_fn else r["history"]["val_acc"][-1]
            m["val_macro_f1"] = np.nan if logit_fn else r["history"]["val_macro_f1"][-1]
        row = {"run": labels[i] if labels else n, "seeds": len(rs)}
        for k in ms[0]:
            v = np.array([m[k] for m in ms])
            row[k] = v.mean()
            row[k + "_std"] = v.std(ddof=1) if len(v) > 1 else 0.0
            row[k + "_min"], row[k + "_max"] = v.min(), v.max()
        if extra:
            row["params"] = rs[0]["n_params"]
            row["sec_per_epoch"] = np.mean([r["train_sec"] / r["cfg"]["epochs"] for r in rs])
            row["infer_ms_per_img"] = np.mean([r["infer_ms_per_img"] for r in rs])
        rows.append(row)
    return pd.DataFrame(rows)


PCT = ("acc", "macro_f1", "minority_recall", "majority_recall", "worst_class_recall", "minority_AP",
       "val_acc", "val_macro_f1")


def fmt(df: pd.DataFrame, cols, pct=PCT):
    """Pretty table: 'mean ± std' with 3 seeds; with 2 seeds 'mean (min–max)', since a 2-point std means little."""
    out = pd.DataFrame({"run": df["run"]})
    for c in cols:
        if c + "_std" in df:
            k = 100 if c in pct else 1
            d = 2 if (c in pct or c == "error_%") else 3
            cells = []
            for _, r in df.iterrows():
                m = r[c] * k
                if np.isnan(m):
                    cells.append("–")
                elif r["seeds"] >= 3:
                    cells.append(f"{m:.{d}f} ± {r[c + '_std'] * k:.{d}f}")
                else:
                    cells.append(f"{m:.{d}f} ({r[c + '_min'] * k:.{d}f}–{r[c + '_max'] * k:.{d}f})")
            out[c] = cells
        elif c == "params":
            out[c] = [f"{int(v):,}" for v in df[c]]
        else:
            out[c] = [f"{v:.2f}" for v in df[c]]
    return out.set_index("run")


def mcnemar(a, b, logit_fn_a=None, logit_fn_b=None):
    """Paired comparison of two methods on the same test images, seed by seed (exact McNemar test):
    counts the images only A gets right and only B gets right; p-value = binomial test on those."""
    from scipy.stats import binomtest
    y = test_y()
    ra, rb = {r["seed"]: r for r in runs(a)}, {r["seed"]: r for r in runs(b)}
    rows = []
    for s in sorted(set(ra) & set(rb)):
        la = logit_fn_a(ra[s]["logits"]) if logit_fn_a else ra[s]["logits"]
        lb = logit_fn_b(rb[s]["logits"]) if logit_fn_b else rb[s]["logits"]
        ca, cb = la.argmax(1) == y, lb.argmax(1) == y
        n_a, n_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(n_a, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
        rows.append({"seed": s, "right only with A": n_a, "right only with B": n_b, "McNemar p": p})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data plots
def plot_class_distribution():
    tr_b, _, te = D.get_splits("balanced")
    tr_i, _, _ = D.get_splits("imbalanced")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharey=False)
    for ax, s, t in [(axes[0], tr_b, "Balanced train (55,000)"), (axes[1], tr_i, f"Imbalanced train ({len(tr_i):,})"),
                     (axes[2], te, "Official test (10,000) - untouched")]:
        cnt = s.counts()
        cols = [PALETTE[5] if (k in D.MINORITY and s is tr_i) else PALETTE[0] for k in range(10)]
        ax.bar(range(10), cnt, color=cols)
        for k, v in enumerate(cnt):
            ax.text(k, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(10))
        ax.set_title(t)
        ax.set_xlabel("digit")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("images (log scale)")
    axes[0].set_ylabel("images")
    return save(fig, "01_class_distribution")


def plot_samples(n=10):
    tr, _, _ = D.get_splits("imbalanced")
    g = np.random.default_rng(0)
    fig, axes = plt.subplots(10, n, figsize=(n * 0.9, 10 * 0.95))
    for k in range(10):
        idx = np.where(tr.y.numpy() == k)[0]
        for j, i in enumerate(g.choice(idx, n, replace=False)):
            ax = axes[k, j]
            ax.imshow(tr.x[i], cmap="gray_r")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(k in D.MINORITY); s.set_color(PALETTE[5]); s.set_linewidth(2)
        axes[k, 0].set_ylabel(f"{k}" + ("  (rare)" if k in D.MINORITY else ""), rotation=0, ha="right", va="center")
    fig.suptitle("Training images per digit (rare digits framed in orange)", fontweight="bold")
    return save(fig, "02_sample_images")


def plot_tsne(names_labels, n=2500):
    """t-SNE of the penultimate-layer features (GAP output) on test images."""
    from sklearn.manifold import TSNE
    from .models import build_model
    _, _, te = D.get_splits("balanced")
    g = np.random.default_rng(0)
    idx = g.choice(len(te), n, replace=False)
    fig, axes = plt.subplots(1, len(names_labels), figsize=(6.2 * len(names_labels), 5.4))
    axes = np.atleast_1d(axes)
    for ax, (name, label) in zip(axes, names_labels):
        m = build_model("mini_inception")
        m.load_state_dict(torch.load(RESULTS / "runs" / name / "seed0" / "model.pt", map_location="cpu"))
        m.eval()
        with torch.no_grad():
            f = m.features(D.to_float(te.x[idx])).numpy()
        emb = TSNE(2, init="pca", perplexity=35, random_state=0).fit_transform(f)
        y = te.y.numpy()[idx]
        for k in range(10):
            mk = y == k
            ax.scatter(emb[mk, 0], emb[mk, 1], s=5 if k not in D.MINORITY else 9, color=PALETTE[k], alpha=0.75,
                       label=str(k) + (" (rare)" if k in D.MINORITY else ""))
            cx, cy = np.median(emb[mk], 0)
            ax.text(cx, cy, str(k), fontsize=13, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PALETTE[k], alpha=0.85))
        ax.set_title(label)
        ax.set_xticks([]); ax.set_yticks([])
    axes[-1].legend(markerscale=2.5, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    return save(fig, "tsne_features")


# ------------------------------------------------------------------ result plots
def plot_bar(df, metric, title, fname, ref=None, ylab=None, scale=100, sort=False, color_rule=None, ylim=None, dec=2):
    """Bars = mean over seeds; error bars = ± std with 3 seeds, min–max with 2 seeds."""
    d = df.sort_values(metric, ascending=False) if sort else df
    fig, ax = plt.subplots(figsize=(max(6, 0.85 * len(d)), 4))
    cols = [color_rule(r) if color_rule else PALETTE[0] for r in d["run"]]
    m = d[metric].to_numpy() * scale
    three = (d["seeds"] >= 3).to_numpy()
    lo = np.where(three, d[metric + "_std"] * scale, m - d[metric + "_min"].to_numpy() * scale)
    hi = np.where(three, d[metric + "_std"] * scale, d[metric + "_max"].to_numpy() * scale - m)
    ax.bar(range(len(d)), m, yerr=[lo, hi], color=cols, capsize=3)
    for i in range(len(d)):
        ax.text(i, m[i] + hi[i], f"{m[i]:.{dec}f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(d)), d["run"], rotation=30, ha="right")
    if ref is not None:
        ax.axhline(ref * scale, color=PALETTE[5], ls="--", lw=1)
    if ylim:
        ax.set_ylim(*ylim)
        if ylim[0] > 0:
            ax.text(0.995, 0.02, f"axis starts at {ylim[0]:g}", transform=ax.transAxes, ha="right",
                    fontsize=8, color="grey")
    ax.set_ylabel(ylab or metric)
    ax.set_title(title)
    return save(fig, fname)


def plot_learning_curves(names_labels, fname, key="val_acc", title="Validation accuracy per epoch (mean of seeds)"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for i, (n, lab) in enumerate(names_labels):
        rs = runs(n)
        if not rs:
            continue
        H = np.array([r["history"][key] for r in rs])
        L = np.array([r["history"]["train_loss"] for r in rs])
        ep = rs[0]["history"]["epoch"]
        c = PALETTE[i % len(PALETTE)]
        axes[0].plot(ep, L.mean(0), "-o", ms=3, color=c, label=lab)
        axes[1].plot(ep, 100 * H.mean(0), "-o", ms=3, color=c, label=lab)
        axes[1].fill_between(ep, 100 * H.min(0), 100 * H.max(0), color=c, alpha=0.15)
    axes[0].set(title="Training loss (label smoothing 0.1 puts a floor near 0.5)", xlabel="epoch", yscale="log")
    axes[1].set(title=title, xlabel="epoch", ylabel="%")
    lo = axes[1].get_ylim()
    axes[1].set_ylim(max(lo[0], 97.0), 100)
    axes[1].legend(fontsize=8)
    return save(fig, fname)


def plot_per_class_recall(names_labels, fname, title="Per-class recall on the balanced test set (mean of seeds)"):
    fig, ax = plt.subplots(figsize=(13, 4.2))
    w = 0.8 / len(names_labels)
    for i, (n, lab) in enumerate(names_labels):
        rs = runs(n)
        rec = np.array([[r["test_recall"][k] for k in range(10)] for r in rs]).mean(0) if rs else np.zeros(10)
        ax.bar(np.arange(10) + (i - (len(names_labels) - 1) / 2) * w, rec * 100, w, color=PALETTE[i % len(PALETTE)],
               label=lab)
    for k in D.MINORITY:
        ax.axvspan(k - 0.45, k + 0.45, color=PALETTE[5], alpha=0.07)
    ax.set_xticks(range(10), [f"{k}\n(rare)" if k in D.MINORITY else str(k) for k in range(10)])
    ax.set_ylim(60, 100.5)
    ax.set_ylabel("recall %")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1), borderaxespad=0)
    return save(fig, fname)


def plot_confusions(items, fname):
    """items: list of (label, logits). Row-normalised confusion matrices (seed 0)."""
    y = test_y()
    fig, axes = plt.subplots(1, len(items), figsize=(5.6 * len(items), 5))
    for ax, (lab, lg) in zip(np.atleast_1d(axes), items):
        cm = confusion_matrix(y, lg.argmax(1), normalize="true") * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 0.5:
                    ax.text(j, i, f"{cm[i, j]:.0f}" if cm[i, j] >= 9.5 else f"{cm[i, j]:.1f}", ha="center",
                            va="center", fontsize=7, color="white" if cm[i, j] > 50 else "black")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(lab)
    return save(fig, fname)


def plot_pr_roc(items, fname, classes=D.MINORITY):
    """One-vs-rest PR and ROC curves for the rare digits (seed 0)."""
    y = test_y()
    fig, axes = plt.subplots(2, len(classes), figsize=(5 * len(classes), 8.4))
    for j, k in enumerate(classes):
        for i, (lab, lg) in enumerate(items):
            p = softmax(lg)[:, k]
            pr, rc, _ = precision_recall_curve(y == k, p)
            fpr, tpr, _ = roc_curve(y == k, p)
            c = PALETTE[i % len(PALETTE)]
            axes[0, j].plot(rc, pr, color=c, lw=1.6, label=f"{lab} AP={average_precision_score(y == k, p):.3f}")
            axes[1, j].plot(fpr, tpr, color=c, lw=1.6, label=f"{lab} AUC={roc_auc_score(y == k, p):.4f}")
        axes[0, j].set(title=f"Precision-Recall, digit {k} (rare)", xlabel="recall", ylabel="precision", ylim=(0.4, 1.01))
        axes[1, j].set(title=f"ROC (zoomed), digit {k} (rare)", xlabel="false positive rate", ylabel="true positive rate",
                       xscale="log", xlim=(1e-4, 1), ylim=(0.5, 1.005))
        axes[0, j].legend(fontsize=7, loc="lower left")
        axes[1, j].legend(fontsize=7, loc="lower right")
    return save(fig, fname)


def plot_reliability(items, fname):
    y = test_y()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for i, (lab, lg) in enumerate(items):
        p = softmax(lg)
        conf, pred = p.max(1), p.argmax(1)
        bins = np.quantile(conf, np.linspace(0, 1, 11))
        bins[0] -= 1e-9
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() > 0:
                xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean())
        ax.plot(xs, ys, "-o", ms=4, color=PALETTE[i], label=f"{lab} (ECE {metrics_from_logits(lg)['ECE']:.4f})")
    ax.set(xlabel="confidence", ylabel="accuracy", title="Reliability diagram (test set, decile bins)",
           xlim=(0.5, 1.01), ylim=(0.5, 1.01))
    ax.legend(fontsize=8)
    return save(fig, fname)


def plot_errors(logits, fname, title, n=40):
    _, _, te = D.get_splits("balanced")
    y = te.y.numpy()
    p = softmax(logits)
    pred = p.argmax(1)
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-p[wrong, pred[wrong]])][:n]  # most confident mistakes first
    cols = 10
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.45))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), wrong):
        ax.imshow(te.x[i], cmap="gray_r")
        ax.set_title(f"true {y[i]} -> {pred[i]}\n{p[i, pred[i]]:.0%}", fontsize=7,
                     color=PALETTE[5] if y[i] in D.MINORITY else "black")
    fig.suptitle(title, fontweight="bold")
    return save(fig, fname)


def gradcam(model, x_float, target):
    """Grad-CAM (Selvaraju et al., ICCV 2017) on the last Inception block (7x7 maps)."""
    model.eval()
    feats = model.feature_maps(x_float)
    feats.retain_grad()
    logits = model.head(feats.mean((2, 3)))
    logits.gather(1, target[:, None]).sum().backward()
    w = feats.grad.mean((2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1)).detach()
    cam = cam / cam.amax((1, 2), keepdim=True).clamp(min=1e-8)
    return torch.nn.functional.interpolate(cam[:, None], size=(28, 28), mode="bilinear", align_corners=False)[:, 0]


def plot_gradcam(run_name, fname, title, n=8):
    from .models import build_model
    _, _, te = D.get_splits("balanced")
    m = build_model("mini_inception")
    m.load_state_dict(torch.load(RESULTS / "runs" / run_name / "seed0" / "model.pt", map_location="cpu"))
    lg = np.load(RESULTS / "runs" / run_name / "seed0" / "test_logits.npy").astype(np.float32)
    y = te.y.numpy()
    pred = lg.argmax(1)
    g = np.random.default_rng(1)
    right = [g.choice(np.where((y == k) & (pred == k))[0]) for k in D.MINORITY]
    wrong = np.where((pred != y) & np.isin(y, D.MINORITY))[0][: n - len(right)]
    idx = np.array(list(right) + list(wrong))
    x = D.to_float(te.x[idx]).requires_grad_(False)
    cam_pred = gradcam(m, x, torch.from_numpy(pred[idx]))
    cam_true = gradcam(m, x, torch.from_numpy(y[idx]))
    fig, axes = plt.subplots(3, len(idx), figsize=(len(idx) * 1.5, 5))
    for j, i in enumerate(idx):
        axes[0, j].imshow(te.x[i], cmap="gray_r")
        axes[0, j].set_title(f"true {y[i]} / pred {pred[i]}", fontsize=8,
                             color="black" if y[i] == pred[i] else PALETTE[5])
        axes[1, j].imshow(te.x[i], cmap="gray"); axes[1, j].imshow(cam_pred[j], cmap="jet", alpha=0.45)
        axes[2, j].imshow(te.x[i], cmap="gray"); axes[2, j].imshow(cam_true[j], cmap="jet", alpha=0.45)
        for r in range(3):
            axes[r, j].axis("off")
    axes[1, 0].text(-4, 14, "CAM for\npredicted", ha="right", va="center", fontsize=8)
    axes[2, 0].text(-4, 14, "CAM for\ntrue class", ha="right", va="center", fontsize=8)
    fig.suptitle(title, fontweight="bold")
    return save(fig, fname)


def plot_cvae_samples(n=12):
    s = np.load(RESULTS / "cvae" / "synthetic_minority.npz")
    tr, _, _ = D.get_splits("imbalanced")
    fig, axes = plt.subplots(2 * len(D.MINORITY), n, figsize=(n * 0.85, 2 * len(D.MINORITY) * 0.95))
    g = np.random.default_rng(0)
    for r, k in enumerate(D.MINORITY):
        real = np.where(tr.y.numpy() == k)[0]
        fake = np.where(s["y"] == k)[0]
        for j in range(n):
            axes[2 * r, j].imshow(tr.x[g.choice(real)], cmap="gray_r")
            axes[2 * r + 1, j].imshow(s["x"][g.choice(fake)], cmap="gray_r")
        axes[2 * r, 0].set_ylabel(f"real {k}", rotation=0, ha="right", va="center", fontsize=8)
        axes[2 * r + 1, 0].set_ylabel(f"cVAE {k}", rotation=0, ha="right", va="center", fontsize=8, color=PALETTE[5])
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    n_real = int(np.mean([(tr.y.numpy() == k).sum() for k in D.MINORITY]))
    fig.suptitle(f"Rare digits: real training images (only ~{n_real} per digit) vs. cVAE-generated images", fontweight="bold")
    return save(fig, "cvae_samples")


def plot_ratio_sweep(fname="ratio_sweep"):
    methods = [("ce", "plain CE (no handling)", "imb_ce"),
               ("oversample", "class-balanced oversampling", "imb_oversample"),
               ("logit_adjusted", "logit-adjusted loss", "imb_logit_adjusted")]
    ratios = [0.003, 0.01, 0.03, 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    rows = []
    for i, (key, lab, at1) in enumerate(methods):
        mr, f1, n_img = [], [], []
        for r in ratios:
            name = at1 if r == 0.01 else f"ratio{r}_{key}"
            rs = runs(name)
            if not rs:
                mr.append((np.nan, np.nan)); f1.append((np.nan, np.nan)); n_img.append(np.nan)
                continue
            ms = [metrics_from_logits(x["logits"]) for x in rs]
            mr.append((np.mean([m["minority_recall"] for m in ms]), np.std([m["minority_recall"] for m in ms], ddof=1)))
            f1.append((np.mean([m["macro_f1"] for m in ms]), np.std([m["macro_f1"] for m in ms], ddof=1)))
            n_img.append(int(np.mean([rs[0]["train_counts"][k] for k in MINORITY_LIST()])))
            rows.append({"method": lab, "ratio": r, "rare images per class": n_img[-1],
                         "minority recall %": 100 * mr[-1][0], "macro-F1 %": 100 * f1[-1][0]})
        c = PALETTE[i]
        for ax, v in ((axes[0], mr), (axes[1], f1)):
            m = np.array([a for a, _ in v]) * 100
            s = np.array([b for _, b in v]) * 100
            ax.errorbar(ratios, m, yerr=s, fmt="-o", ms=4, capsize=3, color=c, label=lab)
    for ax, t in ((axes[0], "Recall of the rare digits"), (axes[1], "Macro-F1 (all 10 digits)")):
        ax.set_xscale("log")
        n_by_ratio = {row["ratio"]: row["rare images per class"] for row in rows}
        ax.set_xticks(ratios, [f"{r:.1%}\n(~{n_by_ratio.get(r, round(r * 4400))} imgs)" for r in ratios])
        ax.set_xlabel("fraction of each rare digit kept for training")
        ax.set_ylabel("%")
        ax.set_title(t)
        ax.legend(fontsize=8)
    save(fig, fname)
    return pd.DataFrame(rows)


def MINORITY_LIST():
    return list(D.MINORITY)


def plot_hitl(fname="hitl"):
    """Rare-digit recall / macro-F1 after the reviewer labels 0-1,000 images of the new batch."""
    budgets = [0, 100, 300, 1000]
    pool_y = D.get_pool().y.numpy()
    n_pool, n_rare = len(pool_y), int(np.isin(pool_y, D.MINORITY).sum())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    rows = []
    arms = [("hitl", "random", "plain-CE model, random images labelled", PALETTE[0], "-o"),
            ("hitl", "least_confidence", "plain-CE model, least-confident images labelled", PALETTE[1], "-o"),
            ("hitl_la", "least_confidence", "logit-adjusted model, least-confident images labelled", PALETTE[2], "-s")]
    for prefix, strat, lab, col, mk in arms:
        m_mr, s_mr, m_f1, s_f1 = [], [], [], []
        for b in budgets:
            name = f"{prefix}_control_0" if b == 0 else f"{prefix}_{strat}_{b}"
            d = summarize([name], extra=False)
            if d.empty:
                m_mr.append(np.nan); s_mr.append(np.nan); m_f1.append(np.nan); s_f1.append(np.nan)
                continue
            m_mr.append(100 * d["minority_recall"][0]); s_mr.append(100 * d["minority_recall_std"][0])
            m_f1.append(100 * d["macro_f1"][0]); s_f1.append(100 * d["macro_f1_std"][0])
            rare = 0.0
            if b:
                fs = sorted((RESULTS / "hitl").glob(f"labels_{prefix}_{strat}_{b}_seed*.npz"))
                rare = np.mean([np.isin(np.load(f)["y"], D.MINORITY).sum() for f in fs]) if fs else np.nan
            rows.append({"deployed model": "logit-adjusted" if prefix == "hitl_la" else "plain CE",
                         "images chosen": "control (no new labels)" if b == 0 else strat.replace("_", " "),
                         "labels": b, f"rare images among them (of {n_rare})": rare,
                         "minority recall %": m_mr[-1], "± std": s_mr[-1], "macro-F1 %": m_f1[-1]})
        axes[0].errorbar(budgets, m_mr, yerr=s_mr, fmt=mk, ms=4, capsize=3, color=col, label=lab)
        axes[1].errorbar(budgets, m_f1, yerr=s_f1, fmt=mk, ms=4, capsize=3, color=col, label=lab)
    for base, col, lab in (("imb_ce", "grey", "plain-CE model before fine-tuning"),
                           ("imb_logit_adjusted", PALETTE[2], "logit-adjusted model before fine-tuning")):
        d = summarize([base], extra=False)
        axes[0].axhline(100 * d["minority_recall"][0], color=col, ls=":", lw=1, label=lab)
        axes[1].axhline(100 * d["macro_f1"][0], color=col, ls=":", lw=1, label=lab)
    for ax, t in ((axes[0], "Recall of the rare digits"), (axes[1], "Macro-F1")):
        ax.set_xlabel(f"images labelled by the reviewer (batch of {n_pool:,}, of which {n_rare} rare)")
        ax.set_ylabel("%"); ax.set_title(t)
        ax.set_xscale("symlog", linthresh=100); ax.set_xticks(budgets, [str(b) for b in budgets])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))
    save(fig, fname)
    return pd.DataFrame(rows).drop_duplicates()


def lr_range_test(lr_min=1e-5, lr_max=1.0, steps=250, threads=4, fname="lr_range_test"):
    """Smith (2017) LR range test: raise the LR exponentially each batch and watch the loss.
    Used to pick the peak LR of the one-cycle schedule (3e-3 for AdamW)."""
    from .models import build_model
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    tr, _, _ = D.get_splits("balanced")
    g = torch.Generator().manual_seed(0)
    out = {}
    for opt_name in ("adamw", "sgd"):
        m = build_model("mini_inception")
        opt = (torch.optim.AdamW(m.parameters(), lr=lr_min, weight_decay=5e-4) if opt_name == "adamw"
               else torch.optim.SGD(m.parameters(), lr=lr_min, momentum=0.9, nesterov=True))
        mult = (lr_max / lr_min) ** (1 / steps)
        lrs, losses, avg = [], [], None
        it = D.iterate_batches(tr, 128, g, "shuffle", True)
        for s in range(steps):
            xb, yb = next(it)
            m.train()
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(m(xb), yb)
            loss.backward()
            opt.step()
            avg = loss.item() if avg is None else 0.9 * avg + 0.1 * loss.item()
            lrs.append(opt.param_groups[0]["lr"]); losses.append(avg / (1 - 0.9 ** (s + 1)) if s < 10 else avg)
            if avg > 4 * min(losses):
                break
            for pg in opt.param_groups:
                pg["lr"] *= mult
        out[opt_name] = (lrs, losses)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (k, (l, v)) in enumerate(out.items()):
        ax.plot(l, v, color=PALETTE[i], label=k)
    ax.axvline(3e-3, color=PALETTE[0], ls="--", lw=1, label="AdamW peak LR used (3e-3)")
    ax.axvline(0.1, color=PALETTE[1], ls="--", lw=1, label="SGD peak LR used (0.1)")
    ax.set(xscale="log", xlabel="learning rate", ylabel="smoothed training loss", title="LR range test (Smith, 2017)",
           ylim=(0, 3))
    ax.legend(fontsize=8)
    save(fig, fname)
    return out
