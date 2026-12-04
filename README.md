# AID Senior Data Scientist · Interview Assignment

Kevin Liu (劉又寧)

| task | weight | where | one-line summary |
|---|---|---|---|
| **1. General questions** | 20 % | [`task1_general_questions.md`](task1_general_questions.md) | Python, SQL, handling disagreement, strengths and weaknesses |
| **2. Machine learning** | 20 % | [`task2_churn/`](task2_churn/) | `python main.py` → churn probabilities for `test.csv`, metrics, 13 plots. Hold-out ROC-AUC **0.8905**, F1 **0.665** |
| **3. Computer vision** | 60 % | [`task3_mnist/`](task3_mnist/) | Mini-Inception CNN for MNIST (0.40 % test error, 118k parameters, vs 0.585 % for the official PyTorch MNIST example's architecture (1.2 M) trained with the same recipe); modelling, optimisation and class imbalance studied with 2–3 seeds per setting and paired tests. With digits 2, 5, 8 at 1 %, rare-digit recall goes from **79 %** (plain CE) to **97.5 %** (logit-adjusted loss) and **98.4 %** (single-branch CNN + logit adjustment, the model chosen on validation); human-in-the-loop labelling and ONNX / INT8 deployment checked |

## How I worked

* Validation first: a hold-out scored once (Task 2); a test set only reported, with choices made on a validation split (Task 3).
* Design choices are tested, not assumed: features, models and blend weights in Task 2; every part of the CNN and every imbalance remedy in Task 3, with 2–3 seeds and paired tests.
* Negative results are reported as they came out (engineered features in Task 2; focal loss, the cVAE generator and INT8 speed in Task 3).

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows cmd.exe (PowerShell: .venv\Scripts\Activate.ps1); Linux/macOS: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt

# Task 2 (~10–25 min on CPU, ≈2–3 min with --quick) – put the provided train.csv and test.csv in task2_churn/data/ first
cd task2_churn
python main.py
cd ..

# Task 3 – the notebook reads the saved results; to retrain (runs that already have results are skipped; delete task3_mnist/results/runs, results/cvae and results/hitl first to retrain from scratch, ~11 h on a 12-core CPU):
cd task3_mnist
python -m src.experiments --group all
jupyter nbconvert --to notebook --execute --inplace mnist_cnn_imbalance.ipynb
```

On Windows, clone to a short path (e.g. C:\aid) – jupyterlab has very long file paths and Windows limits paths to 260 characters by default.

Environment used: Python 3.10, PyTorch 2.14 (CPU), Windows 10, AMD Ryzen 9 3900XT (12 cores), no GPU.

## Repository layout

```
task1_general_questions.md
task2_churn/
    main.py                    single entry point for Task 2
    README.md                  approach, results, plots
    data/                      put train.csv, test.csv here (not included in the repository)
    outputs/                   submission.csv, metrics, plots/
task3_mnist/
    mnist_cnn_imbalance.ipynb  the report: every table and plot, with explanations
    README.md                  summary of findings
    src/                       data, models, losses, training, cVAE, experiments, analysis, deployment
    results/                   saved test-set logits and histories of every run (the notebook reads these)
    figures/                   all plots as PNG
requirements.txt
```
