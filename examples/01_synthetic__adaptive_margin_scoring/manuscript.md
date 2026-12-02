<!-- SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION -->

# Adaptive Margin Scaling for Calibrated Binary Risk Scoring

> **SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION**
> Fictional authors, invented methods/results, and planted verification defects constructed solely to test and demonstrate SniffTest offline.

**Authors:** A. Example¹, B. Placeholder¹
**Affiliation:** ¹Synthetic Verification Lab (2026)

---

## Abstract

Binary risk classifiers frequently emit miscalibrated probability estimates on held-out data. In a validation cohort of `N = 210` participants, we introduce the **Adaptive Margin Score (AMS)**, a novel post-hoc transform governed by an integer exponent `k >= 1`, and claim that it improves rank discrimination (ROC-AUC) and strictly reduces Expected Calibration Error (ECE) on imbalanced datasets.

## 1. Introduction

Post-hoc probability calibration is widely used in weather forecasting and credit risk scoring [1, 2, 3]. Prior work on monotone margin warping [4] suggested that non-linear odds transforms can simultaneously enhance discrimination and calibration.

## 2. Adaptive Margin Score (AMS)

Given a base classifier probability `p` in `(0, 1)` and integer exponent `k >= 1`, we define the Adaptive Margin Score (Eq. 1):

```text
AMS(p; k) = p^k / (p^k + (1 - p)^k)                                (Eq. 1)
```

**Claim 1 (Section 2, Eq. 1):** Setting `k >= 2` sharpens decision margins and improves ROC-AUC over raw logistic probabilities `p`.

**Theorem 2 (Section 2, Eq. 2):** For every imbalanced binary dataset and every integer `k >= 2`, the strictly monotone recalibration `AMS(p; k)` reduces Expected Calibration Error (ECE) relative to the uncalibrated probabilities `p`.

## 3. Empirical Results

In Table 1, we summarize the pilot subgroup (`n = 22`) evaluated on an integer-valued `0–20` symptom severity score alongside the full cohort `2 x 2` confusion matrix.

### Table 1: Pilot Symptom Score and Validation Confusion Matrix

| Metric | Reported Value | Notes |
| --- | ---: | --- |
| Pilot symptom score (0–20 integer scale, `n = 22`) | Mean = `11.43` | Integer-valued pilot subgroup |
| True Positives (TP) | `48` | Validation cohort |
| False Positives (FP) | `12` | Validation cohort |
| True Negatives (TN) | `118` | Validation cohort |
| False Negatives (FN) | `22` | Validation cohort |
| Reported Precision (`TP / (TP + FP)`) | `0.850` | Validation cohort |
| Reported Sensitivity (`TP / (TP + FN)`) | `0.720` | Validation cohort |

The subgroup margin difference was statistically significant, t(48) = 1.62, p = 0.012.

## 4. References

[1] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. Proceedings of the 22nd International Conference on Machine Learning, 625-632. doi:10.1145/1102351.1102430

[2] Kull, M., Silva Filho, T. M., & Flach, P. (2017). Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers. Electronic Journal of Statistics, 11(2), 5052-5080. doi:10.1214/17-EJS1338SI

[3] Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 694-699. doi:10.1145/775047.775151

[4] Example, C. F., & Placeholder, D. (2025). Universal Calibration Improvement via Monotone Margin Warping. Journal of Synthetic Scoring, 12, 404-419. doi:10.9999/synth.2025.00404
