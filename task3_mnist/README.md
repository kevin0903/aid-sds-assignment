# Task 3 · MNIST CNN: modelling, optimisation, class imbalance

**Report:** [`mnist_cnn_imbalance.ipynb`](mnist_cnn_imbalance.ipynb) – every table and plot with explanations (already executed; outputs are saved in the notebook).

## Results at a glance

Test set (10,000 images), only reported: choices between methods were made on the validation split, and the validation numbers are shown next to the test numbers in the notebook. 3 seeds: mean ± std; 2 seeds: mean (min–max).

| question | result |
|---|---|
| **Modelling** | **Mini-Inception** (Inception-v3 ideas scaled to 28×28): **0.40 % (0.38–0.42)** test error with **118k** parameters, vs 0.585 % for the official PyTorch MNIST example's architecture trained with the same recipe (1.2 M); better in both seeds by a paired McNemar test. Ablations: BatchNorm matters most (1.13 % without it); 1×1 bottlenecks, asymmetric convolutions and GAP save parameters at equal accuracy; the multi-branch structure itself is not needed on MNIST (single-branch stack 0.325 %, but 3.5× the parameters). |
| **Optimisation** | A decaying LR schedule matters (constant LR 1e-3: 1.35 % error, 0.86–1.84); the optimiser does not (AdamW, Adam, SGD-Nesterov, cosine: 0.39–0.415 %). Augmentation: lower test error without overlap (0.40 vs 0.50 %), but validation points the other way and McNemar is not significant in either seed, so unresolved with 2 seeds. |
| **Class imbalance** (2, 5, 8 at 1 %, ≈100:1) | Plain CE: rare-digit recall **79.0 ± 4.2 %**. Logit-adjusted loss **97.5 ± 0.5 %**, weighted CE 97.4 ± 0.3 %, **post-hoc logit adjustment without retraining 97.4 ± 0.6 %**, class-balanced CE 96.8 %, DRW 96.3 %, oversampling 96.1 % (weighted CE, class-balanced CE, oversampling, logit-adjusted and DRW are all within 0.05 points on validation macro-F1). Focal loss 86.0 %. A cVAE generator hurt at ≈23 generated images per real one (72.3 %) and helped slightly at 1:1 (83.0 %, better than plain CE in all three paired tests, though within plain CE's seed spread). Best on validation: single-branch network + logit adjustment, test rare-digit recall **98.4 ± 0.2 %** (accuracy 99.06 %). |
| **Pitfall found** | Label smoothing combined with class weights (`nn.CrossEntropyLoss(weight, label_smoothing)`) or with any prior correction collapses training to ~29 % accuracy; explained and fixed in `src/losses.py` (weighted CE) and by training logit adjustment without smoothing. |
| **Minority ratio 10 % → 0.3 %** | At 0.3 % (12–13 images per rare digit) plain CE never predicts the rare digits (0 % recall); the logit-adjusted loss keeps **94.7 %**, oversampling 86.3 %. |
| **Human-in-the-loop** | New unlabelled batch with the training class mix (30 rare images among 7,030). The **100 least-confident** images contain ~28 of the 30 rare ones; **1,000 random** images contain ~3. With so few rare images the recall gain over a no-label fine-tune is small (plain CE 88.0 → 90.3 %); starting from the logit-adjusted model, labels add +0.6 points (97.6 → 98.2 %). Correct the prior first, then label what the model is unsure about. |
| **Deployment** | ONNX export gives identical predictions and runs several times faster than PyTorch eager on CPU. INT8 static quantisation halves the file (478 → 219 KB) at −0.07 points accuracy, but is slower on this CPU: profiling shows the Q/DQ conversions are fused away, while the int8 3×3 average-pooling kernels take about two thirds of the INT8 time and the int8 convolutions gain nothing without VNNI, so ONNX FP32 is the choice here. |

Seeds: 3 per configuration for the imbalance and human-in-the-loop studies, 2 for the balanced-data modelling and optimisation studies and the ratio sweep (134 training runs in total, about 54 CPU-process-hours). The 39–45 rare training images are the same in every seed, so the seed spread does not include the luck of which rare images are available.

![Rare-digit recall per imbalance remedy](figures/imbalance_minority_recall.png)
*Rare-digit recall (2, 5, 8 at 1 %) for each remedy, 3 seeds.*

![Minority ratio sweep](figures/ratio_sweep.png)
*Rare-digit recall and macro-F1 as the rare digits shrink from 10 % to 0.3 % of their training images.*

![Human-in-the-loop](figures/hitl.png)
*Rare-digit recall after a reviewer labels 100–1,000 images of a new batch, random vs least-confident selection.*

## Experimental protocol

* **Data:** official `torchvision.datasets.MNIST`. A balanced validation split (500 per digit, rare digits included: a low-noise yardstick for choosing between methods, not extra training data) is carved from the training set once. The official 10,000-image **test set is only reported, never used for any decision**.
* **Imbalanced scenario:** digits **2, 5, 8** keep **1 %** of their training images (39–45 images each, ≈100:1). Each has a common look-alike (2↔7, 5↔3/6, 8↔3/9), like rare defect types that resemble common ones. The test set stays balanced so every digit counts equally.
* **One change at a time** against a fixed reference recipe: AdamW, one-cycle LR (peak 3e-3 from an LR range test), 8 epochs, batch 128, light affine augmentation, label smoothing 0.1.
* **Several seeds per configuration**, reported as mean ± std (3 seeds: imbalance and human-in-the-loop studies) or mean (min–max) (2 seeds: balanced-data modelling and optimisation studies and the ratio sweep; CPU budget). Differences smaller than the seed spread are called "no clear difference"; key pairs are also compared with a paired McNemar test on the test images. McNemar tests test-sample noise for one pair of trained models; seed-to-seed variation is judged separately from the spread, and with ~20 tests a single p ≈ 0.04 is not conclusive.
* Hyper-parameters of the imbalance methods are the published defaults; none was tuned on the test set.
* CPU only (12-core desktop). Each (config, seed) runs as an independent process; `python -m src.experiments --group all` reproduces everything and skips finished runs.

## Code

| file | content |
|---|---|
| `src/data.py` | MNIST loading, validation split, imbalanced scenario, unlabelled pool, fast in-memory batching, batch augmentation, class-balanced sampler |
| `src/models.py` | official PyTorch MNIST CNN; **Mini-Inception** with switches for every ablation |
| `src/losses.py` | weighted / class-balanced CE, focal loss, logit-adjusted loss, post-hoc logit adjustment |
| `src/train.py` | one training run from a config dict; saves test logits, learning curves, metadata |
| `src/cvae.py` | conditional VAE used to generate rare digits |
| `src/experiments.py` | every experiment declared as data; parallel runner; human-in-the-loop simulation |
| `src/analysis.py` | metrics (accuracy, macro-F1, per-class recall, AP, ECE) and all plots, incl. t-SNE and Grad-CAM |
| `src/deploy.py` | ONNX export, ONNX Runtime FP32 and INT8 static quantisation, accuracy and latency |
| `results/` | saved logits / histories of every run (the notebook reads these), cVAE samples, ONNX models |
| `figures/` | all plots as PNG |

## References

* Szegedy et al., *Rethinking the Inception Architecture for Computer Vision*, CVPR 2016 (Inception-v3).
* Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017.
* Cui et al., *Class-Balanced Loss Based on Effective Number of Samples*, CVPR 2019.
* Cao et al., *Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss* (deferred re-weighting), NeurIPS 2019.
* Menon et al., *Long-tail Learning via Logit Adjustment*, ICLR 2021.
* Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014; Sohn et al., *Learning Structured Output Representation using Deep Conditional Generative Models*, NeurIPS 2015.
* Smith, *Cyclical Learning Rates for Training Neural Networks*, WACV 2017 (LR range test).
* Selvaraju et al., *Grad-CAM*, ICCV 2017.
