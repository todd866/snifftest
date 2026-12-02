# SniffTest

*Does this paper pass the sniff test?*

**SniffTest** is a deterministic, local-first scientific verification toolkit for scholarly peer review. Rather than relying on prose checklists or opaque heuristics, it runs reproducible mathematical, statistical, bibliographic, and open-access prior-art checks under one CLI (`snifftest`) — **100% offline by default**.

## Four Verification Pillars

| Pillar | CLI | Status in v0.3 | What it does |
| --- | --- | :---: | --- |
| **1. Parallel Construction** | `snifftest pc` | **Shipped** | Offline Lean 4 (`Init`-only) + pure-`std` Rust reconstruction of a paper's claims, asking the **known-method equivalence** question first and enforcing strict anti-padding lint rules. See [docs/pc.md](docs/pc.md). |
| **2. Forensic Statistics** | `snifftest stats` | **Shipped** | Interval-safe numerical and statistical checks: GRIM, GRIMMER, SPRITE, DEBIT, statcheck-style text recalculation (`t`, `F`, $\chi^2$, `r`, `z`), ANOVA/regression/OR/RR recomputation, SD/SE & correlation bounds, Carlisle-Stouffer-Fisher, STALT, raw-CSV verification, and exact rational column-transform forensics. See [docs/stats.md](docs/stats.md). |
| **3. References & OA Prior Art** | `snifftest refs`, `snifftest harvest`, `snifftest prior-art` | **Shipped** | Deterministic Crossref/arXiv/OpenAlex bibliography verification (dead DOIs, metadata mismatches, retractions, expressions of concern) and metadata-only open-access prior-art discovery with offline fixture replay. See [docs/refs.md](docs/refs.md). |
| **4. Layered Review Workflow** | `snifftest gate\|registry\|pages\|replay` | **Planned** | Decoupled review layers, append-only SHA-256 finding registry, pre-submission gates, static companion pages, and blind-replay calibration (planned for a future release; out of scope for v0.3). |

All shipped pillars compose in a single top-level runner: `snifftest sniff <manuscript-dir>` (see [docs/sniff.md](docs/sniff.md)).

## Installation

Requires Python 3.11+.

```bash
pip install -e .
```

For running the test suite:

```bash
pip install -e ".[dev]"
pytest -q
```

Optional toolchains for Pillar 1 (`snifftest pc build` and `snifftest pc verify`):
- **Lean 4.36.0** via [elan](https://github.com/leanprover/elan) (zero Mathlib required; `Init`-only)
- **Stable Rust** via [rustup](https://rustup.rs) (zero external crates required; pure `std`)

Optional system tool for PDF reference/text extraction: `pdftotext` (`poppler`).

## Quick Start (100% Offline)

Run `snifftest sniff` on the bundled synthetic worked example using its recorded offline fixtures (zero network calls):

```bash
snifftest sniff examples/01_synthetic__adaptive_margin_scoring \
  --refs-fixtures examples/01_synthetic__adaptive_margin_scoring/fixtures/refs_recorded.json \
  --prior-art-fixtures examples/01_synthetic__adaptive_margin_scoring/fixtures/prior_art_recorded.json
```

This single command detects all five planted synthetic defects — a fabricated non-resolving DOI (`DOI_DEAD`), a GRIM-impossible integer mean, a statcheck `t`/`p` significance decision error, a Table 1 cohort-size contradiction (`200 != 210`), and prior-art overlap with Platt/temperature scaling — alongside a verified Lean 4 + Rust parallel construction (`triage_verdict: known_subsumed`), and exits with code `1` (`"It stinks!"`, suppressible with `--quiet` or `--json`).

To verify the example's Lean 4 + Rust proofs directly (requires `lake` and `cargo`):

```bash
snifftest pc verify examples/01_synthetic__adaptive_margin_scoring
```

## Ethics & Confidentiality Summary

- **Manuscripts are confidential:** SniffTest runs **100% offline by default** and never uploads unpublished manuscript prose to external services.
- **Explicit network opt-in:** Only when `--online` is passed do extracted reference lines, DOIs, arXiv IDs, or user-authored de-identified queries leave the machine — strictly against open metadata APIs using an honest, polite `User-Agent`.
- **Forensic cardinal rule:** *Never brand possible data impossible.* Rounding-interval ambiguity always softens to `PASS`, `FLAG`, or `UNDETERMINED`.
- **Questions, never accusations:** Every finding is a neutral prompt for author clarification or editorial inspection — never an allegation of misconduct, fabrication, or AI authorship.

Read the full policy in [ETHICS_AND_CONFIDENTIALITY.md](ETHICS_AND_CONFIDENTIALITY.md).

## Documentation

- [Top-level `snifftest sniff` & Manuscript Directory Layout](docs/sniff.md)
- [Pillar 1 — Lean 4 & Rust Parallel Construction](docs/pc.md)
- [Pillar 2 — Forensic Statistics](docs/stats.md)
- [Pillar 3 — Reference Verification & OA Harvesting](docs/refs.md)
- [Ethics & Confidentiality Policy](ETHICS_AND_CONFIDENTIALITY.md)

## License

MIT — see [LICENSE](LICENSE).
