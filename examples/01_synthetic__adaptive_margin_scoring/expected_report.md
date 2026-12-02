# SniffTest Report — `01_synthetic__adaptive_margin_scoring`

- **Mode:** `offline`
- **Overall status:** `FAIL`
- **Construction triage verdict:** `known_subsumed`

| Stage | Pillar | Status | FAIL | FLAG | PASS | Source | Summary |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 1. refs | Reference & retraction check | **FAIL** | 1 | 0 | 3 | `references.txt` | 4 refs: 3 resolved, 1 hard issues, 0 not found ([4] DOI_DEAD (10.9999/synth.2025.00404)) |
| 2. stats | Text + table + column forensics | **FAIL** | 3 | 0 | 2 | `manuscript.md, stats.yaml, tables/pilot_scores.csv` | 5 checks: 3 FAIL, 0 FLAG, 2 PASS, 0 UNDETERMINED |
| 3. prior-art | OA neighborhood & equivalence | **FLAG** | 0 | 3 | 0 | `prior_art_query.txt` | 3 candidates (3 high-overlap; top: "Beta calibration: a well-founded and easily implemented impr") — equivalence documented in CLAIM_ASSEMBLY.md |
| 4. pc | Lean 4 / Rust construction | **PASS** | 0 | 0 | 12 | `parallel_construction` | verdict=known_subsumed, lean=8 theorems, rust=4 tests (verified with lake+cargo) |

## Reference Findings

- `[4]` **DOI_DEAD** (`10.9999/synth.2025.00404`): DOI does not resolve at doi.org — likely fabricated or mistyped

## Forensic Statistics Findings

- **FAIL** `p_recalculation` (t(48) = 1.62): FAIL: t(48) = 1.62: recomputed two-tailed p range [0.1107, 0.1129] sits entirely on the other side of alpha = .05 from reported p = 0.012 — decision error
- **FAIL** `grim` (Table 1 pilot symptom score (0-20) / Pilot subgroup): FAIL: mean 11.43 x n=22 = 251.4600; nearest achievable means are 11.4091 and 11.4545 — impossible for integer-granular data at n=22 under round-half and truncation rounding
- **FAIL** `check_contingency_table` (Table 1 confusion matrix vs Abstract N): FAIL: Table 1 confusion matrix vs Abstract N: Row totals sum to 200, reported N = 210; Column totals sum to 200, reported N = 210

## Prior-Art Candidates

- #1 (score=2.092, 2017): Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers (`10.1214/17-EJS1338SI`)
- #2 (score=1.810, 2017): On Calibration of Modern Neural Networks (`arXiv:1706.04599`)
- #3 (score=1.513, 1999): Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods (`10.7551/mitpress/1113.003.0008`)

## Parallel Construction Summary

- **Triage verdict:** `known_subsumed`
- **Lean theorems:** `8` (closed-literal: `0`)
- **Rust tests:** `4`
- **Kernel summary:** AMS(p; k) is strictly order-equivalent to raw probabilities (identical ROC-AUC) and equals Platt/temperature scaling in log-odds space (T = 1/k); Theorem 2 is refuted by an explicit imbalanced 2-bin witness; Table 1 has N, precision, and sensitivity arithmetic discrepancies.

Verdict: FAIL (construction verdict: known_subsumed) — It stinks!
