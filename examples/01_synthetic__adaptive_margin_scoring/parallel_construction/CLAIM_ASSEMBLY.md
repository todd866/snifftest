---
folder: 01_synthetic__adaptive_margin_scoring
triage_verdict: known_subsumed
lean_theorems: 8
rust_tests: 4
kernel_summary: "AMS(p; k) is strictly order-equivalent to raw probabilities (identical ROC-AUC) and equals Platt/temperature scaling in log-odds space (T = 1/k); Theorem 2 is refuted by an explicit imbalanced 2-bin witness; Table 1 has N, precision, and sensitivity arithmetic discrepancies."
next_action: "Request clarification on Table 1 counts/GRIM mean/t-test p-value, reference [4] DOI, equivalence to temperature scaling, and the Theorem 2 counterexample."
---

# Parallel Construction — Claim Assembly (`01_synthetic__adaptive_margin_scoring`)

> **SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION**

Map of core manuscript claims `C-001..C-005` to Lean 4 (`Init`-only) theorems and pure-`std` Rust checks:

| Claim ID | Manuscript Claim | Lean Theorem / Counterexample | Rust Test & Numeric Output | Exposed Hidden Assumptions | Verdict |
| --- | --- | --- | --- | --- | --- |
| `C-001` | Section 2, Eq. 1: `AMS(p; k)` improves rank discrimination (ROC-AUC) over raw probabilities `p` | `ams_order_equivalent_to_raw_prob`, `ams_strict_order_equivalent` | `test_ams_order_equivalence_and_log_odds_temperature_scaling` (max logit error `< 1e-10`) | Strictly monotone transforms cannot change rank ordering or ROC-AUC | `Refuted` |
| `C-002` | Section 2, Eq. 2 (Theorem 2): `AMS(p; k)` always reduces ECE on imbalanced data for `k >= 2` | `monotone_recalibration_can_increase_ece` | `test_theorem2_ece_counterexample_witness` (`raw_ece = 0.0`, `ams_k2_ece = 0.15`) | Assumes raw probabilities are under-confident; harms calibrated or over-confident models | `Refuted` |
| `C-003` | Abstract vs Table 1: Cohort `N = 210`, confusion matrix `TP=48, FP=12, TN=118, FN=22`, `Precision = 0.850`, `Sensitivity = 0.720` | — (numeric arithmetic) | `test_table1_confusion_matrix_arithmetic` (`table_n = 200 != 210`, `precision = 0.800`, `sensitivity = 0.6857`) | Table 1 cells sum to 200, not 210, and reported rates do not match cell ratios | `Refuted` |
| `C-004` | Table 1: Integer 0–20 symptom score mean `11.43` at `n = 22` | — (numeric granularity) | `test_grim_pilot_symptom_score_impossible` (`251/22 = 11.4091`, `252/22 = 11.4545`) | Impossible for 22 integer scores under rounding or truncation (confirmed by `snifftest stats`) | `Refuted` |
| `C-005` | Section 2 boundary behavior (`k = 1` identity, `p = 1/2` fixed point) | `ams_k_one_identity`, `ams_midpoint_fixed` | `test_ams_order_equivalence_and_log_odds_temperature_scaling` | Exact algebraic identities | `Holds` |

## Known-method equivalence

The proposed **Adaptive Margin Score** `AMS(p; k) = p^k / (p^k + (1 - p)^k)` (Section 2, Eq. 1) is **strictly equivalent to Platt / temperature scaling** (Platt 1999; Guo et al. 2017) with inverse temperature `T = 1 / k` and zero intercept in log-odds space:

- `logit(AMS(p; k)) = log(p^k / (1 - p)^k) = k * logit(p)`.
- `ams_order_equivalent_to_raw_prob` and `ams_strict_order_equivalent` prove in Lean 4 (`Init`-only) that `AMS(p; k)` is strictly order-preserving for all `p in (0, 1)` and `k >= 1`, so ROC-AUC is identically unchanged and any decision threshold on `AMS` maps bijectively to a threshold on raw `p`.
- `test_ams_order_equivalence_and_log_odds_temperature_scaling` verifies the log-odds identity to `< 1e-10` across `k in {1, 2, 3, 5}` in pure-`std` Rust.
