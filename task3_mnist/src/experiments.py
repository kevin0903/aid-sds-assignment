"""All experiments, declared as data. Run from the task3_mnist folder:

    python -m src.experiments --group model      # modelling: reference CNN vs Mini-Inception + ablations
    python -m src.experiments --group optim      # optimisation: optimiser / LR schedule / augmentation
    python -m src.experiments --group cvae       # train the conditional VAE and generate rare digits
    python -m src.experiments --group imbalance  # class-imbalance methods at a 1% minority ratio
    python -m src.experiments --group ratio      # how each method degrades as the minority shrinks
    python -m src.experiments --group hitl       # human-in-the-loop relabel-and-retrain simulation
    python -m src.experiments --group all        # everything above (the results in this repo)
    python -m src.experiments --group extra      # optional: third seed for the 2-seed groups

Each (config, seed) is an independent process (2 CPU threads each, 6 in parallel by default; --workers to change).
Finished runs are skipped, so the script can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import data as D
from .train import RESULTS, run_dir, train_one

SEEDS = (0, 1, 2)
# CPU budget: 3 seeds for the imbalance study and the human-in-the-loop study (the core of the task),
# 2 seeds for the balanced-data ablations, optimisation and ratio sweep; the 'extra' group adds the
# third seed to those (optional; not run for the saved results).
GROUP_SEEDS = {"imbalance": 3, "hitl": 3, "model": 2, "optim": 2, "ratio": 2}
MI = "mini_inception"
IMB = dict(scenario="imbalanced")

GROUPS: dict[str, list[dict]] = {
    # ---------------- Modelling (balanced MNIST) ----------------
    "model": [
        dict(name="official_cnn", model="official", label_smoothing=0.0),
        dict(name="mi_full", model=MI, save_model=True),
        dict(name="mi_single_branch", model=MI, model_kwargs=dict(branches="single")),
        dict(name="mi_no_1x1_reduce", model=MI, model_kwargs=dict(reduce=False)),
        dict(name="mi_no_asym", model=MI, model_kwargs=dict(asym=False)),
        dict(name="mi_no_bn", model=MI, model_kwargs=dict(bn=False), lr=1e-3),
        dict(name="mi_no_gap", model=MI, model_kwargs=dict(gap=False)),
        dict(name="mi_no_label_smoothing", model=MI, label_smoothing=0.0),
        dict(name="mi_width_0.5", model=MI, model_kwargs=dict(width=0.5)),
        dict(name="mi_width_2.0", model=MI, model_kwargs=dict(width=2.0)),
    ],
    # ---------------- Optimisation (balanced MNIST, one change at a time vs mi_full) ----------------
    "optim": [
        dict(name="opt_sgd_nesterov", model=MI, opt="sgd", lr=0.1),
        dict(name="opt_adam_no_wd", model=MI, opt="adam"),
        dict(name="sched_constant", model=MI, sched="constant", lr=1e-3),
        dict(name="sched_cosine", model=MI, sched="cosine"),
        dict(name="no_augmentation", model=MI, aug=False),
        dict(name="batch_512", model=MI, batch_size=512, lr=6e-3),
    ],
    # ---------------- Class imbalance: 2, 5, 8 keep 1% of their images (39-45 each) ----------------
    "imbalance": [
        dict(name="imb_ce", model=MI, **IMB, save_model=True),
        dict(name="imb_weighted_ce", model=MI, **IMB, loss="weighted_ce"),
        # documents a pitfall (see losses.WeightedCE): built-in class weights + label smoothing collapse training
        dict(name="imb_weighted_ce_torch_builtin_ls", model=MI, **IMB, loss="weighted_ce_torch_builtin"),
        dict(name="imb_cb_ce", model=MI, **IMB, loss="cb_ce"),
        dict(name="imb_oversample", model=MI, **IMB, sampler="balanced"),
        dict(name="imb_focal", model=MI, **IMB, loss="focal"),
        dict(name="imb_drw", model=MI, **IMB, loss="drw"),
        # Logit adjustment is run WITHOUT label smoothing (as in Menon et al.). Smoothing gives every class a
        # probability floor of eps/K; dividing by a 1% prior multiplies that floor ~100x for the rare digits,
        # which then beats the true class. The run with smoothing is kept to document this.
        dict(name="imb_logit_adjusted", model=MI, **IMB, loss="logit_adjusted", label_smoothing=0.0, save_model=True),
        dict(name="imb_logit_adjusted_with_ls", model=MI, **IMB, loss="logit_adjusted"),
        dict(name="imb_ce_no_ls", model=MI, **IMB, label_smoothing=0.0),  # base for post-hoc logit adjustment
        dict(name="imb_cvae", model=MI, **IMB, synthetic="cvae"),  # 1,000 synthetic per rare digit (~23:1)
        dict(name="imb_cvae_1to1", model=MI, **IMB, synthetic="cvae", synthetic_per_real=1.0),  # as many as real
        dict(name="imb_cvae_logit_adjusted", model=MI, **IMB, synthetic="cvae", loss="logit_adjusted",
             label_smoothing=0.0),
        # does the model choice still hold under imbalance?
        dict(name="imb_official_ce", model="official", **IMB, label_smoothing=0.0),
        dict(name="imb_official_logit_adjusted", model="official", **IMB, loss="logit_adjusted", label_smoothing=0.0),
        dict(name="imb_single_branch_ce", model=MI, model_kwargs=dict(branches="single"), **IMB),
        dict(name="imb_single_branch_logit_adjusted", model=MI, model_kwargs=dict(branches="single"), **IMB,
             loss="logit_adjusted", label_smoothing=0.0),
    ],
    # ---------------- Ratio sweep ----------------
    "ratio": [
        dict(name=f"ratio{r}_{m}", model=MI, scenario="imbalanced", ratio=r, **kw)
        for r in (0.1, 0.03, 0.003)
        for m, kw in [("ce", {}), ("logit_adjusted", dict(loss="logit_adjusted", label_smoothing=0.0)),
                      ("oversample", dict(sampler="balanced"))]
    ],
}


def cvae_path():
    return RESULTS / "cvae" / "synthetic_minority.npz"


def rel(p) -> str:
    """Store paths relative to the task3_mnist folder so saved configs are portable."""
    return Path(p).resolve().relative_to(D.ROOT).as_posix()


def resolve(cfg: dict) -> dict:
    cfg = dict(cfg)
    if cfg.get("synthetic") == "cvae":
        cfg["synthetic"] = rel(cvae_path())
    return cfg


def _job(cfg, seed):
    t = time.time()
    meta = train_one(resolve(cfg), seed)
    return cfg["name"], seed, meta["test_acc"], meta["test_macro_f1"], meta["minority_recall"], time.time() - t


def run_group(cfgs, seeds=SEEDS, workers=6):
    jobs = [(c, s) for c in cfgs for s in seeds if not (run_dir(c["name"], s) / "meta.json").exists()]
    print(f"{len(jobs)} runs to do", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_job, c, s) for c, s in jobs]
        for f in as_completed(futs):
            n, s, acc, f1, mr, sec = f.result()
            print(f"  done {n:<32} seed{s}  acc {acc:.4f}  macroF1 {f1:.4f}  minority recall {mr:.4f}  ({sec / 60:.1f} min)",
                  flush=True)


def run_cvae(n_per_class=1000):
    from .cvae import sample, train_cvae
    import torch
    out = RESULTS / "cvae"
    out.mkdir(parents=True, exist_ok=True)
    if cvae_path().exists():
        print("cVAE samples exist, skipping")
        return
    m, hist = train_cvae(epochs=60, threads=os.cpu_count() // 2)
    torch.save(m.state_dict(), out / "cvae.pt")
    x, y = sample(m, D.MINORITY, n_per_class)
    np.savez_compressed(cvae_path(), x=x, y=y)
    (out / "history.json").write_text(json.dumps(hist))
    print(f"saved {len(y)} synthetic images -> {cvae_path()}")


def run_hitl(budgets=(100, 300, 1000), seeds=SEEDS, workers=6):
    """Human-in-the-loop simulation (the relabel-and-retrain loop of a deployed classifier).
    A trained imbalanced model is 'deployed' on a new unlabelled batch with the same class mix as
    the training data (7,030 images: 1,000 of each common digit, 10 of each rare digit = 0.4 % rare;
    see data.get_pool). A reviewer labels `budget` of them, chosen at random or where the model is
    least confident; the labelled images are added to the training set and the deployed model is
    fine-tuned for 4 epochs. A 0-label fine-tune is the control (gain from extra epochs alone).
    Two deployed models: plain CE (imb_ce; random vs least-confidence) and the logit-adjusted model
    (imb_logit_adjusted; least-confidence, fine-tuned with the same loss) to see whether the two
    remedies add up."""
    import torch
    from .models import build_model
    from .train import predict_logits
    pool = D.get_pool()
    out = RESULTS / "hitl"
    out.mkdir(parents=True, exist_ok=True)
    arms = [("hitl", "imb_ce", {}, ("random", "least_confidence")),
            ("hitl_la", "imb_logit_adjusted", dict(loss="logit_adjusted", label_smoothing=0.0), ("least_confidence",))]
    f0 = out / "labels_none_0.npz"
    np.savez_compressed(f0, x=pool.x[:0].numpy(), y=pool.y[:0].numpy())
    cfgs = []
    for s in seeds:
        for prefix, base_name, kw, strategies in arms:
            base = run_dir(base_name, s) / "model.pt"
            assert base.exists(), "run --group imbalance first"
            m = build_model(MI)
            m.load_state_dict(torch.load(base, map_location="cpu"))
            conf = torch.softmax(torch.from_numpy(predict_logits(m, pool.x)), 1).numpy().max(1)
            rng = np.random.default_rng(100 + s)
            common = dict(model=MI, scenario="imbalanced", init_from=rel(base), epochs=4, lr=1e-3, **kw)
            for strat in strategies:
                for b in budgets:
                    sel = rng.choice(len(pool), b, replace=False) if strat == "random" else np.argsort(conf)[:b]
                    f = out / f"labels_{prefix}_{strat}_{b}_seed{s}.npz"
                    np.savez_compressed(f, x=pool.x[sel].numpy(), y=pool.y[sel].numpy())
                    cfgs.append((dict(name=f"{prefix}_{strat}_{b}", extra_labeled=rel(f), **common), s))
            cfgs.append((dict(name=f"{prefix}_control_0", extra_labeled=rel(f0), **common), s))
    todo = [(c, s) for c, s in cfgs if not (run_dir(c["name"], s) / "meta.json").exists()]
    print(f"{len(todo)} fine-tunes to do", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(_job, c, s) for c, s in todo]):
            n, s, acc, f1, mr, sec = f.result()
            print(f"  done {n:<32} seed{s}  acc {acc:.4f}  minority recall {mr:.4f}  ({sec / 60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=0, help="0 = per-group default (GROUP_SEEDS)")
    a = ap.parse_args()
    order = ["cvae", "imbalance", "hitl", "model", "optim", "ratio"] if a.group == "all" else [a.group]
    for gname in order:
        print(f"\n=== {gname} ===", flush=True)
        n = a.seeds if a.seeds else GROUP_SEEDS.get(gname, 3)
        if gname == "cvae":
            run_cvae()
        elif gname == "hitl":
            run_hitl(seeds=tuple(range(n)), workers=a.workers)
        elif gname == "extra":  # third seed for the 2-seed groups, if time allows
            run_group(GROUPS["model"] + GROUPS["optim"] + GROUPS["ratio"], (0, 1, 2), a.workers)
        else:
            run_group(GROUPS[gname], tuple(range(n)), a.workers)


if __name__ == "__main__":
    main()
