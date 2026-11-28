# Stage 2 — From the photo to the weight

**Question.** With a modern segmenter fine-tuned on this dataset, how close does the weight estimated
from the photo get to the scale weight, and is its error smaller than that of simply knowing the animal's size group?

## Setup

- **Segmenter:** Ultralytics YOLO26-seg (default family of Ultralytics 8.4.152), sizes `n` and `s`,
  from the official COCO-pretrained weights. 100 epochs, batch 8, mixed precision, default
  hyper-parameters, images at native 640×480. Labels: the manual full-body mask as a polygon.
- **Split:** 5 folds over the 89 animals, stratified by set-up, seed 42 (`splits/folds_5.csv`).
  One photo per animal, so no animal is ever in training and test at once. Validation is switched off during training and the last epoch is evaluated: the
  test fold never chooses a checkpoint.
- **Mask:** highest-confidence instance at native resolution → largest component, holes filled.
- **Descriptors** (`sv/shape.py`, scikit-image `regionprops`): area, perimeter, maximum and minimum Feret
  diameter, major and minor axis of the equivalent ellipse, solidity, extent and the 7 Hu moments
  (log-scaled). Two sets of 15: sizes in **pixels**, or in **cm** using the px/cm published with the dataset
  (`px_por_cm_base`). Solidity, extent and Hu have no units and are the same in both.
- **Weight models**, all fitted **only on the training animals of each fold** (on their manual masks)
  and then applied to the masks of the test animals:
  - **Random forest** (300 trees) and **SVR-RBF** (standardised descriptors and weight), on the px set or
    on the cm set. Hyper-parameters chosen by a 5-fold grid search *inside* the training animals
    (`regressor_params.csv`).
  - **Allometry (baseline, the first version of this stage):** `log W = a + b·log L + c·log A` with
    maximum Feret length L and area A in cm, back-transformed with Duan's smearing factor.
- **Mask sources at test time:** held-out YOLO26n-seg, held-out YOLO26s-seg, and the manual masks
  (reference: what perfect segmentation would give).
- **Baselines:** the mean training weight of the animal's size group (adult / juvenile, from the
  dataset's own weight gap; this baseline is *told* the true group), and the overall mean.
- **Metrics:** MAE (g) and mean relative error |error| / weight, with 95 % percentile bootstrap intervals
  over animals (10,000 resamples), pooled over the 5 test folds. Comparisons are **paired**: per animal,
  |error of the model| − |error of the reference|, averaged, with the same bootstrap. When the interval
  contains zero the result is written "not distinguishable".

## Segmentation quality (test folds; `segmentation.csv`, `predictions.csv`)

| Model | IoU median [Q1, Q3] | IoU min | Mask mAP50 (mean of folds) | Mask mAP50-95 (mean, range) |
|---|---|---|---|---|
| YOLO26n-seg | 0.928 [0.912, 0.944] | 0.805 | 0.995 | 0.865 (0.851–0.887) |
| YOLO26s-seg | 0.924 [0.910, 0.938] | 0.827 | 0.993 | 0.858 (0.832–0.876) |

Every test animal was detected. For comparison, zero-shot SAM 2 with one click (stage 1) has median IoU
0.921 but a worst case of 0.62; fine-tuning mainly removes the bad cases.

## Weight error (test folds; `metrics_regressors.csv`, `predictions_regressors.csv`)

### YOLO26n-seg masks (held-out)

MAE in grams [95 % CI] · mean relative error.

| Estimator | All (n = 89) | Adults (n = 60) | Juveniles (n = 29) |
|---|---|---|---|
| Allometry, length + area (cm), baseline | 2.78 [2.19, 3.44] · 11.6 % | 3.64 [2.85, 4.52] · 11.3 % | 1.00 [0.71, 1.35] · 12.4 % |
| Random forest, px | 1.94 [1.58, 2.33] · 8.7 % | 2.47 [2.00, 2.99] · 7.9 % | 0.83 [0.61, 1.11] · 10.3 % |
| Random forest, cm | 2.28 [1.86, 2.70] · 10.0 % | 2.94 [2.42, 3.49] · 9.3 % | 0.92 [0.62, 1.27] · 11.4 % |
| SVR-RBF, px | 1.77 [1.41, 2.15] · 8.7 % | 2.11 [1.66, 2.60] · 6.6 % | 1.07 [0.64, 1.62] · 13.0 % |
| SVR-RBF, cm | 2.45 [1.93, 3.02] · 11.8 % | 2.92 [2.30, 3.58] · 8.8 % | 1.49 [0.78, 2.62] · 17.8 % |
| Mean of the size group (told the group) | 2.60 [2.09, 3.15] · 12.3 % | 3.29 [2.62, 4.07] · 11.2 % | 1.18 [0.92, 1.45] · 14.3 % |
| Overall mean | 10.40 [9.43, 11.39] · 77.3 % | 7.91 [6.99, 8.84] · 24.1 % | 15.57 [15.05, 16.09] · 187.3 % |

Paired difference in absolute error against the **mean of the size group**, model − group mean, in g [95 % CI]. Negative = smaller error than the group mean.

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Allometry, length + area (cm), baseline | +0.18 [-0.54, +0.91] not distinguishable | +0.35 [-0.66, +1.38] not distinguishable | -0.18 [-0.58, +0.24] not distinguishable |
| Random forest, px | -0.66 [-1.18, -0.21] **lower error** | -0.82 [-1.55, -0.17] **lower error** | -0.35 [-0.68, -0.01] **lower error** |
| Random forest, cm | -0.33 [-0.76, +0.08] not distinguishable | -0.35 [-0.98, +0.22] not distinguishable | -0.27 [-0.65, +0.15] not distinguishable |
| SVR-RBF, px | -0.83 [-1.43, -0.29] **lower error** | -1.18 [-1.99, -0.45] **lower error** | -0.11 [-0.66, +0.55] not distinguishable |
| SVR-RBF, cm | -0.15 [-0.78, +0.48] not distinguishable | -0.37 [-1.20, +0.37] not distinguishable | +0.31 [-0.48, +1.51] not distinguishable |

Paired difference against the **allometry**, model − allometry, in g [95 % CI].

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Random forest, px | -0.84 [-1.44, -0.30] **lower error** | -1.17 [-2.02, -0.39] **lower error** | -0.17 [-0.45, +0.11] not distinguishable |
| Random forest, cm | -0.50 [-1.04, -0.01] **lower error** | -0.70 [-1.48, +0.00] not distinguishable | -0.09 [-0.26, +0.09] not distinguishable |
| SVR-RBF, px | -1.01 [-1.57, -0.47] **lower error** | -1.53 [-2.31, -0.81] **lower error** | +0.06 [-0.41, +0.67] not distinguishable |
| SVR-RBF, cm | -0.33 [-0.91, +0.27] not distinguishable | -0.72 [-1.45, -0.06] **lower error** | +0.49 [-0.32, +1.67] not distinguishable |

### YOLO26s-seg masks (held-out)

MAE in grams [95 % CI] · mean relative error.

| Estimator | All (n = 89) | Adults (n = 60) | Juveniles (n = 29) |
|---|---|---|---|
| Allometry, length + area (cm), baseline | 2.636 [2.09, 3.23] · 10.9 % | 3.47 [2.75, 4.25] · 10.7 % | 0.90 [0.65, 1.22] · 11.3 % |
| Random forest, px | 1.91 [1.55, 2.30] · 8.8 % | 2.386 [1.90, 2.93] · 7.6 % | 0.92 [0.69, 1.20] · 11.2 % |
| Random forest, cm | 2.22 [1.82, 2.63] · 10.1 % | 2.79 [2.27, 3.34] · 8.8 % | 1.03 [0.75, 1.36] · 12.6 % |
| SVR-RBF, px | 1.71 [1.36, 2.09] · 8.6 % | 2.00 [1.55, 2.49] · 6.3 % | 1.11 [0.65, 1.69] · 13.5 % |
| SVR-RBF, cm | 2.50 [2.01, 3.05] · 12.5 % | 2.89 [2.32, 3.52] · 8.8 % | 1.68 [0.92, 2.83] · 20.0 % |
| Mean of the size group (told the group) | 2.60 [2.09, 3.15] · 12.3 % | 3.29 [2.62, 4.07] · 11.2 % | 1.18 [0.92, 1.45] · 14.3 % |
| Overall mean | 10.40 [9.43, 11.39] · 77.3 % | 7.91 [6.99, 8.84] · 24.1 % | 15.57 [15.05, 16.09] · 187.3 % |

Paired difference in absolute error against the **mean of the size group**, model − group mean, in g [95 % CI]. Negative = smaller error than the group mean.

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Allometry, length + area (cm), baseline | +0.03 [-0.62, +0.68] not distinguishable | +0.18 [-0.75, +1.11] not distinguishable | -0.28 [-0.66, +0.10] not distinguishable |
| Random forest, px | -0.69 [-1.19, -0.25] **lower error** | -0.90 [-1.61, -0.28] **lower error** | -0.26 [-0.60, +0.09] not distinguishable |
| Random forest, cm | -0.39 [-0.80, -0.01] **lower error** | -0.50 [-1.07, +0.02] not distinguishable | -0.15 [-0.52, +0.24] not distinguishable |
| SVR-RBF, px | -0.89 [-1.48, -0.34] **lower error** | -1.29 [-2.11, -0.56] **lower error** | -0.07 [-0.66, +0.63] not distinguishable |
| SVR-RBF, cm | -0.11 [-0.73, +0.54] not distinguishable | -0.40 [-1.23, +0.35] not distinguishable | +0.49 [-0.34, +1.73] not distinguishable |

Paired difference against the **allometry**, model − allometry, in g [95 % CI].

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Random forest, px | -0.73 [-1.29, -0.22] **lower error** | -1.09 [-1.88, -0.36] **lower error** | +0.02 [-0.24, +0.30] not distinguishable |
| Random forest, cm | -0.42 [-0.96, +0.07] not distinguishable | -0.69 [-1.44, +0.01] not distinguishable | +0.13 [-0.06, +0.33] not distinguishable |
| SVR-RBF, px | -0.93 [-1.51, -0.38] **lower error** | -1.47 [-2.26, -0.74] **lower error** | +0.21 [-0.30, +0.84] not distinguishable |
| SVR-RBF, cm | -0.14 [-0.66, +0.42] not distinguishable | -0.58 [-1.20, -0.00] **lower error** | +0.77 [-0.05, +1.96] not distinguishable |

### Manual masks (reference)

MAE in grams [95 % CI] · mean relative error.

| Estimator | All (n = 89) | Adults (n = 60) | Juveniles (n = 29) |
|---|---|---|---|
| Allometry, length + area (cm), baseline | 2.84 [2.29, 3.45] · 11.3 % | 3.81 [3.12, 4.58] · 11.8 % | 0.83 [0.57, 1.11] · 10.2 % |
| Random forest, px | 1.88 [1.54, 2.26] · 8.6 % | 2.37 [1.90, 2.87] · 7.7 % | 0.88 [0.66, 1.13] · 10.6 % |
| Random forest, cm | 2.15 [1.77, 2.54] · 9.9 % | 2.71 [2.21, 3.24] · 8.9 % | 0.97 [0.72, 1.27] · 11.9 % |
| SVR-RBF, px | 1.63 [1.28, 2.00] · 7.8 % | 1.97 [1.51, 2.47] · 6.2 % | 0.93 [0.62, 1.33] · 11.0 % |
| SVR-RBF, cm | 2.40 [1.93, 2.91] · 11.8 % | 2.83 [2.27, 3.46] · 8.8 % | 1.50 [0.93, 2.38] · 17.9 % |
| Mean of the size group (told the group) | 2.60 [2.09, 3.15] · 12.3 % | 3.29 [2.62, 4.07] · 11.2 % | 1.18 [0.92, 1.45] · 14.3 % |
| Overall mean | 10.40 [9.43, 11.39] · 77.3 % | 7.91 [6.99, 8.84] · 24.1 % | 15.57 [15.05, 16.09] · 187.3 % |

Paired difference in absolute error against the **mean of the size group**, model − group mean, in g [95 % CI]. Negative = smaller error than the group mean.

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Allometry, length + area (cm), baseline | +0.24 [-0.41, +0.88] not distinguishable | +0.53 [-0.43, +1.44] not distinguishable | -0.35 [-0.69, -0.01] **lower error** |
| Random forest, px | -0.72 [-1.23, -0.27] **lower error** | -0.92 [-1.64, -0.29] **lower error** | -0.30 [-0.64, +0.04] not distinguishable |
| Random forest, cm | -0.46 [-0.90, -0.05] **lower error** | -0.58 [-1.20, -0.01] **lower error** | -0.21 [-0.56, +0.16] not distinguishable |
| SVR-RBF, px | -0.98 [-1.56, -0.45] **lower error** | -1.32 [-2.15, -0.58] **lower error** | -0.26 [-0.65, +0.23] not distinguishable |
| SVR-RBF, cm | -0.21 [-0.79, +0.36] not distinguishable | -0.46 [-1.25, +0.22] not distinguishable | +0.32 [-0.36, +1.27] not distinguishable |

Paired difference against the **allometry**, model − allometry, in g [95 % CI].

| Estimator | All | Adults | Juveniles |
|---|---|---|---|
| Random forest, px | -0.96 [-1.51, -0.43] **lower error** | -1.45 [-2.23, -0.71] **lower error** | +0.05 [-0.20, +0.30] not distinguishable |
| Random forest, cm | -0.70 [-1.23, -0.20] **lower error** | -1.10 [-1.87, -0.38] **lower error** | +0.15 [-0.00, +0.29] not distinguishable |
| SVR-RBF, px | -1.22 [-1.79, -0.68] **lower error** | -1.85 [-2.65, -1.11] **lower error** | +0.10 [-0.26, +0.56] not distinguishable |
| SVR-RBF, cm | -0.45 [-0.95, +0.06] not distinguishable | -0.99 [-1.58, -0.42] **lower error** | +0.67 [+0.01, +1.62] **higher error** |

## What this says, plainly

1. **More descriptors, less error.** With held-out YOLO26n-seg masks, the SVR on pixel descriptors has
   MAE 1.77 g [1.41, 2.15] (8.7 %), against 2.78 g [2.19, 3.44] for the allometry: paired difference
   −1.01 g [−1.57, −0.48]. The random forest on pixel descriptors is close (1.94 g). Overall, SVR and
   forest on pixels are not distinguishable from each other (−0.17 g [−0.44, +0.11]; `extra_checks.csv`).
2. **Adults: smaller error than the group mean with the pixel descriptors.** SVR px gives
   2.11 g on adults against 3.29 g for the adult mean: paired difference −1.18 g [−1.99, −0.45]. With
   the allometry the difference was not distinguishable (+0.35 g [−0.66, +1.38]), and with the cm
   descriptors it is not either (forest −0.35 [−0.98, +0.22], SVR −0.37 [−1.20, +0.37]).
3. **Juveniles: not distinguishable from the group mean** with any model on YOLO26n masks except the
   forest on pixels, whose interval ends at −0.01 g. SVR px: 1.07 g against 1.18 g, difference
   −0.11 g [−0.66, +0.55]; it overestimates juveniles by +0.92 g on average (each training set has about
   twice as many adults as juveniles).
4. **The silhouette–weight relation is specific to each camera set-up; a new installation needs its own
   calibration.**
5. **YOLO masks against manual masks.** SVR px with held-out YOLO26n masks against the same SVR with
   manual masks: not distinguishable with 89 animals (+0.14 g [−0.06, +0.35]). With manual masks the
   SVR px reaches 1.63 g overall and 1.97 g on adults (−1.32 g [−2.15, −0.58] against the adult mean).
   With manual masks the cm descriptors are borderline: the forest on cm has a smaller adult error than
   the adult mean by a narrow margin (−0.58 g [−1.20, −0.01]); the SVR on cm is not distinguishable
   (−0.46 g [−1.25, +0.22]). Either way, the first version's two-variable allometry did not use
   everything the silhouette carries. Numbers in `extra_checks.csv`.
6. **Juveniles and adults stay apart.** The SVR px estimates do not overlap between groups (juveniles
   ≤ 15.7 g, adults ≥ 16.5 g; the scale weights have a gap from 11 to 17 g). Within each group the
   estimate correlates with the scale weight with Pearson r 0.77 (adults) and 0.63 (juveniles)
   (`extra_checks.csv`).
7. **Choice of the demo model.** The rule, written down before the results: the lowest overall MAE with
   YOLO26n masks; a pixel model only if its paired difference against the cm version excludes zero (it
   does: −0.68 g [−1.08, −0.31]). That is SVR px. Choosing the minimum of five models on the same folds is
   somewhat optimistic; the hyper-parameters were tuned inside each training fold, but the choice of
   model family was not.
8. `s` and `n` give similar numbers (SVR px 1.71 vs 1.77 g overall); not tested as a pair.

## Extra: a bigger model (YOLO26m-seg; first version, allometry only)

Trained on the same folds, but with batch 4 instead of 8 (batch 8 used 6 of the 8 GB of GPU memory, and
the laptop's rule is to use about half). It came out **worse**: mask IoU median 0.884 (min 0.622), mask
mAP50-95 0.702, weight MAE 3.81 g [2.93, 4.77] with the allometry (`metrics.csv`, `segmentation.csv`, size
`m`). Because the batch size changed too, this does not show that a bigger model cannot help, only that
under these constraints, with the default recipe and 71 training photos per fold, it did not.

## Limits

- The scale resolves 0.5 g; differences of that order are not meaningful.
- These numbers come from the same cameras and containers in training and test (cross-validation within
  one dataset). They say nothing about other farms or cameras.
- 89 animals (60 adults, 29 juveniles): the intervals are wide.
- The group-mean baseline is told the true size group; the photo models are not.

## Files

- `extract_features.py` → `features.csv` (descriptors of manual and held-out YOLO masks);
  `evaluate_regressors.py` → `predictions_regressors.csv`, `metrics_regressors.csv`,
  `regressor_params.csv`; `extra_checks.py` → `extra_checks.csv`.
- `evaluate.py` → `metrics.csv`, `predictions.csv`, `segmentation.csv`: the first version (allometry
  only, plus segmentation quality and the `m` model). Its allometry predictions match the new ones to
  within 0.0003 g per animal; one interval bound differs by 0.01 g because the bootstrap draws differ.
- `predict.py --image photo.png --px-per-cm 26.4` — CPU, draws mask, Feret length, area and estimated weight
  (SVR px by default; `--model allometry` for the baseline).
- `app.py` — local Gradio page (127.0.0.1), recorded by `record_app.py` (`media/app_demo.mp4`, not in git).
- `weights/` — final segmentation models trained on all 89 animals, `allometry.json` and
  `weight_svr_px.joblib` / `.json` fitted on their manual masks (`fit_final.py`). Because they saw all 89
  animals, running them on dataset photos is in-sample; the held-out numbers are the ones above. The
  examples in `assets/stage2_examples.png` use the fold models that never saw each animal.
