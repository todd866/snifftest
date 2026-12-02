# Ethics, Confidentiality, and Scientific Integrity Policy

SniffTest is designed to support careful, reproducible, and ethical scholarly peer review. Every module and default setting reflects the following binding commitments.

## 1. Manuscript Confidentiality (Offline by Default)

- **Never upload confidential manuscripts.** Unpublished manuscripts, supplementary tables, author responses, and editorial correspondence must remain on local reviewer hardware unless explicitly authorized by the venue's confidentiality policy.
- **100% offline by default.** `snifftest sniff`, `snifftest stats`, and `snifftest pc` perform zero network traffic unless the user explicitly passes `--online`. Stages that need external bibliographic metadata (`refs`, `prior-art`) report `SKIPPED` by default when run offline without local fixtures.
- **Minimal outbound data under `--online`.** When `--online` is explicitly enabled:
  - `snifftest refs` isolates the bibliography section and transmits only extracted DOIs, arXiv IDs, or short reference strings — never manuscript body paragraphs.
  - `snifftest prior-art` transmits only concise, user-authored, de-identified method/equation search phrases (never raw manuscript prose).
- **Zero telemetry and zero cloud LLM clients.** SniffTest contains no analytics, no crash-reporting beacons, and no remote LLM upload hooks.

## 2. Open-Access Only & Polite Network Behavior

- **Open-access metadata only.** `snifftest refs`, `snifftest harvest`, and `snifftest prior-art` query public metadata APIs (Crossref, OpenAlex, arXiv, bioRxiv/medRxiv, Semantic Scholar).
- **Zero paywall circumvention.** SniffTest never uses institutional proxies, browser-cookie scraping, credential harvesting, or shadow libraries. Works without an open-access link are reported neutrally as metadata-only records.
- **Honest `User-Agent` and rate limiting.** Every HTTP request identifies itself honestly as `snifftest/<version> (+https://github.com/todd866/snifftest)` (appending `mailto:<contact>` only when explicitly configured via `--contact`, `SNIFFTEST_CONTACT`, or `snifftest.toml`). Browser `User-Agent` spoofing is explicitly blocked in code. Built-in per-host pacing floors and `Retry-After` exponential backoff protect upstream public APIs.

## 3. The Forensic Cardinal Rule

> **Never brand possible data impossible.**

Statistical and numerical summaries in published or submitted manuscripts are rounded, sometimes truncated, and occasionally derived from covariate-adjusted models or reduced effective sample sizes. Accordingly:

- Every statistical check models reported values as explicit rounding intervals (`±0.5 ulp`, plus toward-zero truncation where applicable).
- `FAIL` is reserved strictly for mathematical or arithmetic impossibilities (e.g., an integer mean outside all achievable `k / n` intervals, a recomputed p-value interval sitting completely on the opposite side of $\alpha = 0.05$, a contingency table whose cell counts disagree with its stated total, or a DOI returning 404 across Crossref, OpenAlex, and `doi.org`).
- Ambiguous, model-dependent, or budget-exhausted checks soften to `PASS`, `FLAG`, or `UNDETERMINED` — never `FAIL`.

## 4. Prompts for Questions — Never Accusations

- **Findings are verification prompts, not verdicts of misconduct.** Discrepancies routinely arise from transcription typos, copy-paste errors, software defaults (e.g., `ddof=0` vs `ddof=1`, Yates correction, pairwise deletion), unstated one-tailed tests, or preprint-to-journal updates.
- **No misconduct or AI-authorship accusations.** Reviewers using SniffTest should present concrete numerical, bibliographic, or mathematical facts neutrally (quoting the reported value, the recomputed value or Lean/Rust witness, and the underlying identity) and ask authors for clarification or raw data. Never allege fraud, fabrication, or AI authorship from automated check outputs.
- **Venue policies remain the reviewer's responsibility.** Publisher confidentiality and tool-use policies vary; each reviewer is responsible for complying with the terms of their review invitation.
