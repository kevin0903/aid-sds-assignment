# Task 2 · Bank Customer Churn (predict P(Exited))

```bash
cd task2_churn
python main.py            # full run, ~10–25 min on a 12-core CPU (CatBoost is most of it), no GPU
python main.py --quick    # 20k-row smoke test, ≈2–3 min
```

`train.csv` / `test.csv` are expected in `task2_churn/data/` (`--data-dir` to change). The data files are not in this repository (they belong to the assignment provider); copy them there before running.
Everything below is produced by that one command; the console log is saved to `outputs/run_log.txt`.

## Results at a glance

| | value |
|---|---|
| **Final model** | weighted blend of XGBoost 0.44 · LightGBM 0.33 · CatBoost 0.11 · Random Forest 0.11 |
| **ROC-AUC** (5-fold CV on DEV / untouched hold-out) | **0.8898 ± 0.0017 / 0.8905** |
| PR-AUC (hold-out, base rate 0.212) | 0.731 |
| Log-loss / Brier (hold-out) | 0.318 / 0.098 |
| **F1 at the F1-optimal threshold 0.331** (hold-out) | **0.665** (precision 0.645, recall 0.686) |
| F1 at the default 0.5 threshold (hold-out) | 0.637 (precision 0.748, recall 0.555) |
| Contacting the 10 % / 20 % / 30 % highest-risk customers captures | 40 % / 65 % / 79 % of all churners (cumulative-gain plot) |

Hold-out confusion matrix (33,007 customers):

| threshold | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| 0.5 | 24,720 | 1,303 | 3,107 | 3,877 |
| **0.331** (F1-optimal, chosen on DEV) | 23,380 | 2,643 | 2,191 | 4,793 |

## Output files (`outputs/`)

| file | content |
|---|---|
| `submission.csv` | `id, Exited` – predicted **probability** for all 110,023 rows of `test.csv` |
| `test_predictions_detailed.csv` | `id, Exited_proba, Exited_pred` (label at threshold 0.331) |
| `evaluation_metrics.csv` | every model: CV AUC mean ± std, hold-out AUC, PR-AUC, log-loss, Brier, F1, precision, recall, accuracy |
| `confusion_matrix.csv` | hold-out confusion matrix at 0.5 and at the tuned threshold |
| `ensemble_steps.csv` | greedy forward-selection log (what each added model contributes) |
| `robustness_checks.csv` | plateau, label-permutation, two-halves and CV-vs-hold-out checks |
| `metrics.json` | all of the above in one file |
| `plots/` | 13 figures, listed below |

## Approach

### 1. Validation design first
`train.csv` is split once, stratified on `Exited`, into **DEV (80 %)** and **HOLD-OUT (20 %)**.
Every decision (features, model weights, threshold) is made with **5-fold CV on DEV only**; the hold-out is scored **once**, at the end, so its numbers are an unbiased estimate. The final models are then refit on all of `train.csv` to predict `test.csv`.

### 2. Data checks
* No missing values; ignoring the ID columns, 123 rows duplicate another row's features and label, and 52 feature combinations (104 rows) appear with both labels (kept – too few to matter).
* **Identifiers removed**: `id`, `CustomerId`, `Surname`. They identify a customer but do not describe behaviour, so a model that used them would not generalise to new customers.
* **Adversarial validation**: a classifier trying to tell `train.csv` from `test.csv` rows scores AUC **0.501**, i.e. the test set comes from the same distribution, so CV scores should transfer.

### 3. What is associated with churn (plots 01–06, 13)
* **Number of products** is the strongest signal and is non-monotonic: churn is 35 % with 1 product, **6 %** with 2, and **88 %** with 3–4.
* **Age**: churn rises from 8 % (≤30) to 61 % (51–60) and drops after 60.
* **Inactive members** churn 2.4× more (30 % vs 13 %); **Germany** 38 % vs 17 % for France/Spain; **female** 28 % vs 16 % male.
* Tenure, credit card and salary carry little signal.
SHAP (plot 13) ranks the same features: NumOfProducts, Age, IsActiveMember, Gender, Geography, Balance.

### 4. Models (same 5 folds for all)

| model | CV AUC | hold-out AUC | hold-out PR-AUC |
|---|---|---|---|
| Logistic Regression (one-hot + scaling, baseline) | 0.8707 ± 0.0022 | 0.8697 | 0.683 |
| Random Forest | 0.8859 ± 0.0020 | 0.8862 | 0.722 |
| XGBoost | 0.8897 ± 0.0017 | 0.8905 | 0.731 |
| LightGBM | 0.8895 ± 0.0017 | 0.8902 | 0.731 |
| CatBoost | 0.8890 ± 0.0016 | 0.8901 | 0.730 |
| **Blend (final)** | **0.8898 ± 0.0017** | **0.8905** | **0.731** |

The linear baseline is clearly behind (the NumOfProducts and Age effects are non-linear); the three gradient-boosting libraries are within 0.0007 CV AUC of each other, far inside the fold-to-fold spread (0.0017).

**Feature engineering was tested, not assumed.** Five domain features (zero balance, balance per product, age × active, senior flag, two-products flag) changed CV AUC by **−0.0003 ± 0.0002** (paired by fold), so they were **not** used. Trees already find these interactions.

### 5. Blending, step by step
Greedy forward selection on out-of-fold AUC (Caruana et al., 2004) adds one model at a time and logs the gain (`ensemble_steps.csv`): XGBoost alone 0.88965 → blend 0.88982. The blend's CV AUC (0.8898) is measured on the same out-of-fold predictions used to pick its weights, so it is slightly optimistic.
The blend gains only +0.0002 AUC, ten times smaller than the fold-to-fold standard deviation (0.0017), and its hold-out F1 (0.6648) is the same as CatBoost alone (0.6657) within noise. The blend was fixed on DEV out-of-fold AUC / log-loss before the hold-out was scored, so it is reported as the final model rather than swapped after looking at hold-out numbers. It does not hurt, but it does not clearly help either: **in production I would ship LightGBM or XGBoost alone** – one model is simpler to monitor and retrain for practically the same accuracy.

### 6. Robustness checks
These are the same checks I use in my own back-testing work to reject results that only fit the past.

| check | result | pass |
|---|---|---|
| **Plateau**: LightGBM on a 3×3 grid around the chosen setting (num_leaves 15/31/63 × learning rate 0.015/0.03/0.06) | AUC 0.8875 – 0.8896; the chosen point (31, 0.03) is not the best cell, and smaller trees are marginally better | ✅ flat surface, no sharp peak |
| **Label permutation**: same pipeline on shuffled labels | AUC 0.502 | ✅ no leakage |
| **Two halves**: train on one half of DEV, score the other, and swap | max AUC difference 0.0011; Spearman rank correlation of the 5 models' AUCs 0.90 (the three boosting models are within 0.0012 of each other and swap places; boosting > random forest > logistic regression in both halves) | ✅ |
| **CV vs hold-out** gap (blend) | −0.0007 | ✅ no optimistic CV |

### 7. Threshold and calibration
* The F1-optimal threshold is chosen on **DEV out-of-fold predictions** (0.331) and only then applied to the hold-out (plot 08). Because churn is 21 %, 0.5 is too strict: it misses 45 % of churners.
* The right threshold is a **business decision**. If a retention call costs C, a lost customer costs L, and a call keeps a would-be churner with probability u (the uplift), a call is worth it when P(Exited) · u · L > C, i.e. contact everyone with P(Exited) > C / (u · L). The probabilities can be used directly for that because they are well calibrated (plot 10, Brier 0.098; calibration curve on the diagonal); u has to be measured, e.g. with a small randomised retention campaign.
* **Fairness note:** `Gender` is one of the stronger predictors (SHAP rank 4). Using it to rank customers for a retention offer may be restricted by policy or regulation; before production I would check the effect of dropping it and compare error rates by gender.

## Plots (`outputs/plots/`)

| | |
|---|---|
| `01_target_distribution` | class balance (21 % churn) |
| `02_numeric_distributions` | feature densities by class |
| `03_churn_rate_by_category` | churn rate per category |
| `04_churn_vs_age` | churn vs age with 95 % CI |
| `05_correlation` | Spearman correlation |
| `06_train_vs_test` | train vs test distributions |
| `07_roc_pr_curves` | ROC and precision-recall curves, all models, hold-out |
| `08_threshold_tuning` | precision / recall / F1 vs threshold |
| `09_confusion_matrix` | hold-out confusion matrices (0.5 and tuned) |
| `10_calibration_and_score_distribution` | reliability curve; predicted-probability histograms incl. test.csv |
| `11_cumulative_gain` | % of churners captured vs % of customers contacted |
| `12_plateau_check` | AUC heat-map around the chosen hyper-parameters |
| `13_shap_summary` | SHAP feature effects |

![ROC / PR](outputs/plots/07_roc_pr_curves.png)
![Confusion matrix](outputs/plots/09_confusion_matrix.png)
![Calibration](outputs/plots/10_calibration_and_score_distribution.png)
![SHAP](outputs/plots/13_shap_summary.png)

## What I would do next with more time / real data
* **Time-based validation**: with a snapshot date, validate on later customers than the ones trained on.
* **Uplift instead of churn**: the business question is *who will stay if contacted*, not only *who will leave*.
* **Monitoring**: track input drift (the adversarial-validation check can run on every new batch) and calibration over time.
