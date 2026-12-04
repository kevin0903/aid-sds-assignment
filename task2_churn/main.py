"""
Task 2 - Bank customer churn: predict the probability of `Exited`.

Run:
    python main.py                # full run (~10–25 min on a 12-core CPU; CatBoost takes most of it)
    python main.py --quick        # smoke test on a 20k-row sample (~2-3 min)

Outputs (written to ./outputs):
    submission.csv                 id, Exited  (predicted probability for every row of test.csv)
    test_predictions_detailed.csv  id, Exited_proba, Exited_pred (label at the F1-optimal threshold)
    evaluation_metrics.csv         per-model metrics (5-fold CV on the dev set + untouched hold-out)
    confusion_matrix.csv           hold-out confusion matrix of the final model (0.5 and tuned threshold)
    ensemble_steps.csv             greedy forward-selection log (how each model changes the score)
    robustness_checks.csv          plateau / label-permutation / two-halves checks
    metrics.json                   everything above in one machine-readable file
    plots/*.png                    data and prediction-curve plots

Validation design (why the numbers can be trusted):
    train.csv is split once into DEV (80%) and HOLD-OUT (20%), stratified on Exited.
    * All model choices (features, blend weights, threshold) are made with 5-fold CV on DEV only.
    * HOLD-OUT is scored exactly once at the end, so its metrics are an unbiased estimate.
    * The final models are then refit on 100% of train.csv to predict test.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "Exited"
ID_COLS = ["id", "CustomerId", "Surname"]  # identifiers -> never used as features
CAT_COLS = ["Geography", "Gender"]
BASE_NUM = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
            "HasCrCard", "IsActiveMember", "EstimatedSalary"]

# Colour-blind-safe palette (Okabe-Ito) used for every plot
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "font.size": 10,
})

HERE = Path(__file__).resolve().parent
LOG_LINES: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)


# --------------------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Five candidate domain features. They are tested as a set against the base features with a
    fold-paired 5-fold CV comparison on DEV (the `feature_set` rows of evaluation_metrics.csv) and are
    used only if they improve CV AUC. On this data they did not (-0.0003 +/- 0.0002), so the final
    models use the base features."""
    out = df.copy()
    out["ZeroBalance"] = (out["Balance"] == 0).astype(int)
    out["BalancePerProduct"] = out["Balance"] / out["NumOfProducts"]
    out["AgeXActive"] = out["Age"] * out["IsActiveMember"]
    out["IsSenior"] = (out["Age"] >= 60).astype(int)
    out["ProductsIs2"] = (out["NumOfProducts"] == 2).astype(int)
    return out


ENG_NUM = ["ZeroBalance", "BalancePerProduct", "AgeXActive", "IsSenior", "ProductsIs2"]


def to_model_frame(df: pd.DataFrame, use_fe: bool) -> pd.DataFrame:
    df = add_features(df) if use_fe else df.copy()
    cols = CAT_COLS + BASE_NUM + (ENG_NUM if use_fe else [])
    out = df[cols].copy()
    for c in CAT_COLS:
        out[c] = out[c].astype("category")
    return out


# --------------------------------------------------------------------------------------
# Models (fixed, moderately regularised hyper-parameters; the plateau check below shows
# the results are not sensitive to the exact values)
# --------------------------------------------------------------------------------------
def make_model(name: str, X: pd.DataFrame, quick: bool = False):
    n_jobs = max(1, (os.cpu_count() or 4) - 2)
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    if name == "LogisticRegression":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS + ["NumOfProducts"]),
            ("num", StandardScaler(), num_cols),
        ])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    if name == "RandomForest":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", num_cols),
        ])
        return Pipeline([("pre", pre), ("clf", RandomForestClassifier(
            n_estimators=150 if quick else 400, min_samples_leaf=20, max_features=0.5,
            n_jobs=n_jobs, random_state=SEED))])
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=200 if quick else 700, learning_rate=0.03, max_depth=5,
            subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0,
            tree_method="hist", enable_categorical=True, eval_metric="auc",
            n_jobs=n_jobs, random_state=SEED)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=200 if quick else 800, learning_rate=0.03, num_leaves=31,
            min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_lambda=2.0, n_jobs=n_jobs, random_state=SEED, verbose=-1)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=300 if quick else 800, learning_rate=0.06, depth=6, l2_leaf_reg=3,
            cat_features=CAT_COLS, thread_count=min(n_jobs, 12),
            random_seed=SEED, verbose=0, allow_writing_files=False)
    raise ValueError(name)


def fit_predict(name: str, X_tr, y_tr, X_te, quick=False) -> tuple:
    model = make_model(name, X_tr, quick)
    if name == "CatBoost":
        X_tr = X_tr.astype({c: str for c in CAT_COLS})
        X_te = X_te.astype({c: str for c in CAT_COLS})
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1], model


def cv_oof(name: str, X: pd.DataFrame, y: np.ndarray, folds, quick=False):
    """Out-of-fold predictions + per-fold AUC."""
    oof = np.zeros(len(y))
    fold_auc = []
    t0 = time.time()
    for tr, va in folds:
        p, _ = fit_predict(name, X.iloc[tr], y[tr], X.iloc[va], quick)
        oof[va] = p
        fold_auc.append(roc_auc_score(y[va], p))
    return oof, np.array(fold_auc), time.time() - t0


# --------------------------------------------------------------------------------------
# Metrics helpers
# --------------------------------------------------------------------------------------
def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def scores(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "brier": brier_score_loss(y, p),
        "threshold": thr,
        "f1": f1_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat),
        "accuracy": accuracy_score(y, yhat),
    }


def greedy_blend(oofs: dict[str, np.ndarray], y, n_steps=25):
    """Caruana-style forward selection (with replacement) on OOF AUC.
    Returns weights and a step-by-step log, so every model's contribution is visible."""
    names = list(oofs)
    chosen: list[str] = []
    steps = []
    blend = np.zeros(len(y))
    best_prev = -np.inf
    for step in range(1, n_steps + 1):
        cand = []
        for n in names:
            b = (blend * len(chosen) + oofs[n]) / (len(chosen) + 1)
            cand.append((roc_auc_score(y, b), n, b))
        auc, n, b = max(cand, key=lambda t: t[0])
        if auc <= best_prev + 1e-6 and step > 1:
            break
        chosen.append(n)
        blend = b
        best_prev = auc
        steps.append({"step": step, "added": n, "oof_auc": auc})
    w = pd.Series(chosen).value_counts(normalize=True).to_dict()
    return w, pd.DataFrame(steps)


def blend_pred(preds: dict[str, np.ndarray], w: dict[str, float]):
    return sum(w[n] * preds[n] for n in w)


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def savefig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_eda(train: pd.DataFrame, test: pd.DataFrame, P: Path):
    # 1. target distribution
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    vc = train[TARGET].value_counts().sort_index()
    ax.bar(["Stayed (0)", "Exited (1)"], vc.values, color=PALETTE[:2], width=0.55)
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, vc.max() * 1.2)
    ax.set_title("Target distribution (train.csv)")
    ax.set_ylabel("customers")
    savefig(fig, P / "01_target_distribution.png")

    # 2. numeric distributions by class
    cols = ["CreditScore", "Age", "Balance", "EstimatedSalary", "Tenure", "NumOfProducts"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, c in zip(axes.ravel(), cols):
        for k, lab in [(0, "Stayed"), (1, "Exited")]:
            v = train.loc[train[TARGET] == k, c]
            discrete = c in ("Tenure", "NumOfProducts")
            bins = np.arange(v.min() - 0.5, train[c].max() + 1.5) if discrete else 50
            ax.hist(v, bins=bins, density=True, alpha=0.55, color=PALETTE[k], label=lab)
        ax.set_title(c)
    axes[0, 0].legend()
    fig.suptitle("Feature distributions by class (density, train.csv)", fontweight="bold")
    savefig(fig, P / "02_numeric_distributions.png")

    # 3. churn rate by category
    cats = ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard", "Tenure"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    overall = train[TARGET].mean()
    for ax, c in zip(axes.ravel(), cats):
        g = train.groupby(c)[TARGET].agg(["mean", "size"])
        labels = [str(int(v)) if isinstance(v, float) and float(v).is_integer() else str(v) for v in g.index]
        ax.bar(labels, g["mean"], color=PALETTE[0], width=0.6)
        ax.axhline(overall, color=PALETTE[5], ls="--", lw=1, label=f"overall {overall:.1%}")
        for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(i, m, f"{m:.0%}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"Churn rate by {c}")
        ax.set_ylim(0, min(1, g["mean"].max() * 1.25))
    axes[0, 0].legend(fontsize=8)
    savefig(fig, P / "03_churn_rate_by_category.png")

    # 4. churn rate vs age (second only to NumOfProducts in the SHAP ranking) with 95% CI
    fig, ax = plt.subplots(figsize=(7, 3.5))
    b = pd.cut(train["Age"], bins=np.arange(18, 93, 3))
    g = train.groupby(b, observed=True)[TARGET].agg(["mean", "size"])
    mid = [i.mid for i in g.index]
    se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
    ax.plot(mid, g["mean"], "-o", color=PALETTE[0], ms=3)
    ax.fill_between(mid, g["mean"] - 1.96 * se, g["mean"] + 1.96 * se, color=PALETTE[0], alpha=0.2)
    ax.set_xlabel("Age")
    ax.set_ylabel("churn rate")
    ax.set_title("Churn rate vs Age (band = 95% CI)")
    savefig(fig, P / "04_churn_vs_age.png")

    # 5. correlation
    num = train[BASE_NUM + [TARGET]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(num, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)), num.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(num)), num.columns)
    for i in range(len(num)):
        for j in range(len(num)):
            ax.text(j, i, f"{num.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation (train.csv)")
    savefig(fig, P / "05_correlation.png")

    # 6. train vs test distribution (covariate shift check)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3))
    for ax, c in zip(axes, ["Age", "CreditScore", "Balance", "EstimatedSalary"]):
        ax.hist(train[c], bins=50, density=True, alpha=0.5, color=PALETTE[0], label="train")
        ax.hist(test[c], bins=50, density=True, alpha=0.5, color=PALETTE[1], label="test")
        ax.set_title(c)
    axes[0].legend()
    fig.suptitle("train.csv vs test.csv distributions", fontweight="bold")
    savefig(fig, P / "06_train_vs_test.png")


def plot_curves(y, preds: dict[str, np.ndarray], final_name: str, P: Path, tag="hold-out"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, (n, p) in enumerate(preds.items()):
        lw = 2.6 if n == final_name else 1.3
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, lw=lw, color=PALETTE[i % len(PALETTE)],
                     label=f"{n}  AUC={roc_auc_score(y, p):.4f}")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, lw=lw, color=PALETTE[i % len(PALETTE)],
                     label=f"{n}  AP={average_precision_score(y, p):.4f}")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC curve ({tag})")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=1, label=f"no-skill = {y.mean():.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall curve ({tag})")
    for a in axes:
        a.legend(fontsize=8, loc="lower right" if a is axes[0] else "upper right")
    savefig(fig, P / "07_roc_pr_curves.png")


def plot_threshold(y, p, thr, P: Path):
    ts = np.linspace(0.02, 0.98, 97)
    f1s = [f1_score(y, p >= t) for t in ts]
    ps = [precision_score(y, p >= t, zero_division=0) for t in ts]
    rs = [recall_score(y, p >= t) for t in ts]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ts, ps, color=PALETTE[0], label="precision")
    ax.plot(ts, rs, color=PALETTE[1], label="recall")
    ax.plot(ts, f1s, color=PALETTE[2], lw=2.4, label="F1")
    ax.axvline(thr, color=PALETTE[5], ls="--", lw=1.2, label=f"chosen threshold = {thr:.3f}")
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="default 0.5")
    ax.set(xlabel="decision threshold", ylabel="score",
           title="Threshold vs precision / recall / F1 (DEV out-of-fold)")
    ax.legend(fontsize=8)
    savefig(fig, P / "08_threshold_tuning.png")


def plot_confusion(y, p, thr, P: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, t, title in [(axes[0], 0.5, "threshold 0.5"), (axes[1], thr, f"F1-optimal threshold {thr:.3f}")]:
        cm = confusion_matrix(y, p >= t)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j] / cm[i].sum():.1%} of row", ha="center",
                        va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred Stayed", "pred Exited"])
        ax.set_yticks([0, 1], ["true Stayed", "true Exited"])
        ax.grid(False)
        ax.set_title(f"Hold-out confusion matrix\n{title}")
    savefig(fig, P / "09_confusion_matrix.png")


def plot_calibration_and_dist(y, p, p_test, P: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fr, mp = calibration_curve(y, p, n_bins=15, strategy="quantile")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1, label="perfect")
    axes[0].plot(mp, fr, "-o", color=PALETTE[0], ms=4, label=f"final model (Brier={brier_score_loss(y, p):.4f})")
    axes[0].set(xlabel="mean predicted probability", ylabel="observed churn rate",
                title="Calibration (hold-out, quantile bins)")
    axes[0].legend(fontsize=8)
    bins = np.linspace(0, 1, 41)
    axes[1].hist(p[y == 0], bins=bins, density=True, alpha=0.55, color=PALETTE[0], label="hold-out: Stayed")
    axes[1].hist(p[y == 1], bins=bins, density=True, alpha=0.55, color=PALETTE[1], label="hold-out: Exited")
    axes[1].hist(p_test, bins=bins, density=True, histtype="step", lw=1.6, color="k", label="test.csv predictions")
    axes[1].set(xlabel="predicted P(Exited)", ylabel="density", title="Predicted probability distribution")
    axes[1].legend(fontsize=8)
    savefig(fig, P / "10_calibration_and_score_distribution.png")


def plot_gain(y, p, P: Path):
    order = np.argsort(-p)
    cum = np.cumsum(y[order]) / y.sum()
    frac = np.arange(1, len(y) + 1) / len(y)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(frac, cum, color=PALETTE[0], lw=2, label="final model")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="random")
    for q in (0.1, 0.2, 0.3):
        k = int(q * len(y))
        ax.plot(q, cum[k - 1], "o", color=PALETTE[5])
        ax.annotate(f"top {q:.0%} -> {cum[k - 1]:.0%} of churners", (q, cum[k - 1]),
                    textcoords="offset points", xytext=(10, -12), fontsize=8)
    ax.set(xlabel="fraction of customers contacted (highest risk first)",
           ylabel="fraction of churners captured", title="Cumulative gain (hold-out)")
    ax.legend(fontsize=8)
    savefig(fig, P / "11_cumulative_gain.png")


def plot_plateau(grid: pd.DataFrame, P: Path):
    piv = grid.pivot(index="num_leaves", columns="learning_rate", values="cv_auc")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.4f}", ha="center", va="center", fontsize=8,
                    color="white" if piv.values[i, j] < piv.values.mean() else "black")
    ax.set(xlabel="learning_rate", ylabel="num_leaves",
           title=f"LightGBM CV AUC plateau check\nrange = {piv.values.max() - piv.values.min():.4f}")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    savefig(fig, P / "12_plateau_check.png")


def plot_shap(model, X: pd.DataFrame, P: Path):
    try:
        import shap
        Xs = X.sample(min(4000, len(X)), random_state=SEED)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1]
        plt.figure()
        shap.summary_plot(sv, Xs, show=False, max_display=15)
        fig = plt.gcf()
        fig.suptitle("SHAP values (LightGBM, 4,000 hold-out rows)", fontweight="bold")
        savefig(fig, P / "13_shap_summary.png")
        imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
        return imp
    except Exception as e:  # SHAP is optional; never fail the run because of a plot
        log(f"  (SHAP skipped: {e})")
        return None


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--out-dir", default=str(HERE / "outputs"))
    ap.add_argument("--quick", action="store_true", help="20k-row sample, fewer trees (smoke test)")
    args = ap.parse_args()

    t_start = time.time()
    OUT = Path(args.out_dir)
    PLOTS = OUT / "plots"
    PLOTS.mkdir(parents=True, exist_ok=True)

    # ---------------- 1. Load & sanity checks ----------------
    train = pd.read_csv(Path(args.data_dir) / "train.csv")
    test = pd.read_csv(Path(args.data_dir) / "test.csv")
    if args.quick:
        train = train.sample(20000, random_state=SEED).reset_index(drop=True)
    log(f"train {train.shape}, test {test.shape}")
    log(f"missing values: train={int(train.isna().sum().sum())}, test={int(test.isna().sum().sum())}")
    feat_cols = CAT_COLS + BASE_NUM
    dup = int(train.duplicated(subset=feat_cols + [TARGET]).sum())
    nlab = train.groupby(feat_cols, observed=True)[TARGET].agg(["nunique", "size"])
    conflict = nlab[nlab["nunique"] > 1]
    log(f"ignoring the ID columns, {dup:,} rows duplicate another row's features and label, and {len(conflict):,} "
        f"feature combinations ({int(conflict['size'].sum()):,} rows) appear with both labels")
    log(f"churn rate: {train[TARGET].mean():.4f}")
    log("dropped identifier columns: " + ", ".join(ID_COLS) + " (row/customer IDs and surnames carry no causal signal "
        "and would not generalise to new customers)")
    plot_eda(train, test, PLOTS)

    y_all = train[TARGET].values.astype(int)
    dev_idx, hold_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_all, random_state=SEED)
    y_dev, y_hold = y_all[dev_idx], y_all[hold_idx]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = list(skf.split(dev_idx, y_dev))
    log(f"DEV {len(dev_idx):,} rows (5-fold CV) | HOLD-OUT {len(hold_idx):,} rows (scored once at the end)")

    rows = []

    # ---------------- 2. Adversarial validation: is test.csv drawn from the same distribution? ----------------
    from lightgbm import LGBMClassifier
    adv_X = pd.concat([to_model_frame(train, False), to_model_frame(test, False)], ignore_index=True)
    adv_y = np.r_[np.zeros(len(train)), np.ones(len(test))]
    adv_auc = []
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=SEED).split(adv_X, adv_y):
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=SEED)
        m.fit(adv_X.iloc[tr], adv_y[tr])
        adv_auc.append(roc_auc_score(adv_y[va], m.predict_proba(adv_X.iloc[va])[:, 1]))
    log(f"adversarial validation AUC (train vs test) = {np.mean(adv_auc):.4f}  (~0.5 means no covariate shift)")

    # ---------------- 3. Feature-set check (LightGBM, 5-fold CV on DEV) ----------------
    log("\n[feature set check]")
    fe_res = {}
    for use_fe in (False, True):
        X_dev = to_model_frame(train.iloc[dev_idx], use_fe)
        _, fa, _ = cv_oof("LightGBM", X_dev, y_dev, folds, args.quick)
        fe_res[use_fe] = fa
        log(f"  {'base + engineered' if use_fe else 'base features   '}: CV AUC {fa.mean():.5f} ± {fa.std():.5f}")
        rows.append({"model": "LightGBM", "stage": "feature_set", "variant": "base+engineered" if use_fe else "base",
                     "cv_auc_mean": fa.mean(), "cv_auc_std": fa.std()})
    diff = fe_res[True] - fe_res[False]  # paired by fold
    USE_FE = bool(diff.mean() > 0)
    log(f"  paired fold difference = {diff.mean():+.5f} ± {diff.std():.5f} -> use engineered features: {USE_FE}")

    X_full = to_model_frame(train, USE_FE)
    X_dev, X_hold = X_full.iloc[dev_idx], X_full.iloc[hold_idx]
    X_test = to_model_frame(test, USE_FE)

    # ---------------- 4. Five model families, same folds ----------------
    log("\n[5-fold CV on DEV]")
    names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
    oofs, cvinfo = {}, {}
    for n in names:
        oof, fa, sec = cv_oof(n, X_dev, y_dev, folds, args.quick)
        oofs[n] = oof
        cvinfo[n] = (fa, sec)
        log(f"  {n:<18} CV AUC {fa.mean():.5f} ± {fa.std():.5f}   ({sec:.0f}s)")

    # ---------------- 5. Greedy blend on OOF (each step logged) ----------------
    weights, steps = greedy_blend(oofs, y_dev)
    log("\n[greedy forward selection on OOF AUC]")
    for _, r in steps.iterrows():
        log(f"  step {int(r.step):>2}: + {r.added:<18} OOF AUC {r.oof_auc:.5f}")
    log("  final weights: " + ", ".join(f"{k}={v:.2f}" for k, v in weights.items()))
    oof_blend = blend_pred(oofs, weights)
    thr, f1_oof = best_f1_threshold(y_dev, oof_blend)
    log(f"  F1-optimal threshold on DEV OOF = {thr:.3f} (OOF F1 {f1_oof:.4f})")
    plot_threshold(y_dev, oof_blend, thr, PLOTS)

    # ---------------- 6. Hold-out evaluation (scored once) ----------------
    log("\n[HOLD-OUT evaluation: models refit on all DEV rows]")
    hold_preds, dev_models = {}, {}
    for n in names:
        p, m = fit_predict(n, X_dev, y_dev, X_hold, args.quick)
        hold_preds[n] = p
        dev_models[n] = m
    hold_preds["Blend (final)"] = blend_pred(hold_preds, weights)
    for n in names + ["Blend (final)"]:
        oof = oof_blend if n == "Blend (final)" else oofs[n]
        t_n = thr if n == "Blend (final)" else best_f1_threshold(y_dev, oof)[0]
        s = scores(y_hold, hold_preds[n], t_n)
        fa = cvinfo[n][0] if n in cvinfo else np.array([roc_auc_score(y_dev[va], oof_blend[va]) for _, va in folds])
        rows.append({"model": n, "stage": "final", "variant": "",
                     "cv_auc_mean": fa.mean(), "cv_auc_std": fa.std(),
                     **{f"holdout_{k}": v for k, v in s.items()}})
        log(f"  {n:<18} AUC {s['roc_auc']:.5f}  PR-AUC {s['pr_auc']:.4f}  logloss {s['log_loss']:.4f}  "
            f"F1 {s['f1']:.4f} @ {t_n:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}")

    p_hold = hold_preds["Blend (final)"]
    plot_curves(y_hold, hold_preds, "Blend (final)", PLOTS)
    plot_confusion(y_hold, p_hold, thr, PLOTS)
    plot_gain(y_hold, p_hold, PLOTS)

    cm_rows = []
    for t in (0.5, thr):
        cm = confusion_matrix(y_hold, p_hold >= t)
        cm_rows.append({"threshold": round(t, 4), "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]})
    pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrix.csv", index=False)

    # ---------------- 7. Robustness checks ----------------
    log("\n[robustness checks]")
    rob = []
    # 7a. plateau: neighbourhood of LightGBM hyper-parameters
    grid = []
    folds3 = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X_dev, y_dev))
    for nl in (15, 31, 63):
        for lr in (0.015, 0.03, 0.06):
            aucs = []
            for tr, va in folds3:
                m = LGBMClassifier(n_estimators=int(800 * 0.03 / lr) if not args.quick else 150, learning_rate=lr,
                                   num_leaves=nl, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, random_state=SEED,
                                   n_jobs=max(1, (os.cpu_count() or 4) - 2))
                m.fit(X_dev.iloc[tr], y_dev[tr])
                aucs.append(roc_auc_score(y_dev[va], m.predict_proba(X_dev.iloc[va])[:, 1]))
            grid.append({"num_leaves": nl, "learning_rate": lr, "cv_auc": float(np.mean(aucs))})
    grid = pd.DataFrame(grid)
    plot_plateau(grid, PLOTS)
    spread = grid.cv_auc.max() - grid.cv_auc.min()
    log(f"  plateau: 3x3 grid around the chosen LightGBM setting, AUC range {grid.cv_auc.min():.5f}-{grid.cv_auc.max():.5f} "
        f"(spread {spread:.5f})")
    rob.append({"check": "plateau (LightGBM 3x3 grid)", "result": f"AUC {grid.cv_auc.min():.4f}-{grid.cv_auc.max():.4f}",
                "pass": bool(spread < 0.005)})

    # 7b. label permutation: a model trained on shuffled labels must score ~0.5
    rng = np.random.default_rng(SEED)
    perm_auc = []
    for r in range(2):
        y_perm = rng.permutation(y_dev)
        _, fa, _ = cv_oof("LightGBM", X_dev, y_perm, folds3, quick=True)
        perm_auc.append(fa.mean())
    log(f"  label permutation: CV AUC with shuffled labels = {np.mean(perm_auc):.4f} (real: {cvinfo['LightGBM'][0].mean():.4f})")
    rob.append({"check": "label permutation (LightGBM, 2 shuffles)", "result": f"AUC {np.mean(perm_auc):.4f}",
                "pass": bool(abs(np.mean(perm_auc) - 0.5) < 0.02)})

    # 7c. two independent halves: does the model ranking and score replicate?
    half = rng.permutation(len(dev_idx))
    halves = [half[: len(half) // 2], half[len(half) // 2:]]
    half_rows = []
    for h, (a, b) in enumerate([(halves[0], halves[1]), (halves[1], halves[0])]):
        for n in names:
            p, _ = fit_predict(n, X_dev.iloc[a], y_dev[a], X_dev.iloc[b], args.quick)
            half_rows.append({"train_half": h + 1, "model": n, "auc": roc_auc_score(y_dev[b], p)})
    hr = pd.DataFrame(half_rows).pivot(index="model", columns="train_half", values="auc")
    rank_rho = float(pd.Series(hr[1]).rank().corr(pd.Series(hr[2]).rank()))  # Spearman rank correlation
    log("  two halves (train on one half, score the other):")
    for n, r in hr.iterrows():
        log(f"    {n:<18} half1->2 {r[1]:.5f}   half2->1 {r[2]:.5f}")
    # GBDTs differ by <0.001 AUC, so their exact order can swap; a rank correlation >= 0.8 means the
    # model families keep the same order (boosting > random forest > logistic regression).
    rob.append({"check": "two halves: Spearman rank corr. of model AUCs", "result": f"{rank_rho:.2f}",
                "pass": bool(rank_rho >= 0.8)})
    rob.append({"check": "two halves: max |AUC difference|", "result": f"{(hr[1] - hr[2]).abs().max():.4f}",
                "pass": bool((hr[1] - hr[2]).abs().max() < 0.005)})

    # 7d. CV vs hold-out gap
    final_row = [r for r in rows if r["model"] == "Blend (final)"][0]
    gap = final_row["cv_auc_mean"] - final_row["holdout_roc_auc"]
    rob.append({"check": "CV AUC - hold-out AUC (blend)", "result": f"{gap:+.4f}", "pass": bool(abs(gap) < 0.005)})
    log(f"  CV vs hold-out AUC gap (blend): {gap:+.5f}")
    pd.DataFrame(rob).to_csv(OUT / "robustness_checks.csv", index=False)

    # 7e. explanation
    imp = plot_shap(dev_models["LightGBM"], X_hold, PLOTS)
    if imp is not None:
        log("  top SHAP features: " + ", ".join(f"{k} ({v:.3f})" for k, v in imp.head(6).items()))

    # ---------------- 8. Refit on 100% of train.csv, predict test.csv ----------------
    log("\n[refit on all of train.csv -> predict test.csv]")
    test_preds = {}
    for n in weights:
        test_preds[n], _ = fit_predict(n, X_full, y_all, X_test, args.quick)
    p_test = blend_pred(test_preds, weights)
    plot_calibration_and_dist(y_hold, p_hold, p_test, PLOTS)

    pd.DataFrame({"id": test["id"], "Exited": p_test}).to_csv(OUT / "submission.csv", index=False)
    pd.DataFrame({"id": test["id"], "Exited_proba": p_test, "Exited_pred": (p_test >= thr).astype(int)}).to_csv(
        OUT / "test_predictions_detailed.csv", index=False)
    log(f"  test predictions: mean P(Exited) = {p_test.mean():.4f}, predicted churners @ {thr:.3f} = "
        f"{int((p_test >= thr).sum()):,} / {len(p_test):,}")

    # ---------------- 9. Save tables ----------------
    pd.DataFrame(rows).to_csv(OUT / "evaluation_metrics.csv", index=False)
    steps.to_csv(OUT / "ensemble_steps.csv", index=False)
    summary = {
        "data": {"train_rows": len(train), "test_rows": len(test), "churn_rate": float(train[TARGET].mean()),
                 "adversarial_validation_auc": float(np.mean(adv_auc))},
        "use_engineered_features": USE_FE,
        "blend_weights": weights,
        "threshold_f1_optimal": thr,
        "final_holdout": {k: float(v) for k, v in final_row.items() if k.startswith("holdout_")},
        "final_cv_auc": [float(final_row["cv_auc_mean"]), float(final_row["cv_auc_std"])],
        "confusion_matrix_holdout": cm_rows,
        "robustness_checks": rob,
        "runtime_seconds": round(time.time() - t_start, 1),
        "quick_mode": args.quick,
    }
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    try:  # never print an absolute (personal) path into the committed log
        shown = OUT.resolve().relative_to(HERE.parent).as_posix()
    except ValueError:
        shown = OUT.name
    log(f"\nDone in {time.time() - t_start:.0f}s. Outputs in {shown}/")
    (OUT / "run_log.txt").write_text("\n".join(LOG_LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
