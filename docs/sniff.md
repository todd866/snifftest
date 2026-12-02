# Top-Level Orchestrator (`snifftest sniff`)

`snifftest sniff <manuscript-dir>` runs SniffTest's four verification stages in a fixed deterministic order and produces a unified Markdown and JSON report:

1. **`refs`** — Reference extraction, Crossref/arXiv/OpenAlex verification, dead-DOI checks, and retraction/concern screening.
2. **`stats`** — Text-mode statcheck (`t`, `F`, $\chi^2$, `r`, `z`), structured table forensics (`stats.yaml` / `stats.json` / summary `tables/*.csv`), and raw group CSV column-transform forensics.
3. **`prior-art`** — Open-access prior-art neighborhood ranking and known-method equivalence check.
4. **`pc`** — Lean 4 (`Init`-only) + pure-`std` Rust parallel construction static lint, `results.json` check, and (when `lake`/`cargo` are available) full compilation and test verification.

> **100% offline by default:** Stages requiring external APIs (`refs` and `prior-art`) report `SKIPPED` unless you pass `--online` or explicit recorded fixture files (`--refs-fixtures`, `--prior-art-fixtures`). Unpublished manuscript prose never leaves your machine.

## Manuscript Directory Layout

`snifftest sniff <manuscript-dir>` expects a plain directory with the following conventional files (all except the directory itself are optional; missing inputs cause only their corresponding stage to report `SKIPPED`):

```text
<manuscript-dir>/
├── manuscript.md            # or manuscript.txt (prosed text checked by `stats` text-mode; trailing
│                            # `## References` used by `refs` if `references.txt`/`.bib` is absent)
├── references.txt           # optional; numbered or line-delimited bibliography (or `references.bib`)
├── stats.yaml               # optional; structured table checks (`variables`, `contingency_tables`,
│                            # `tests`, `binary`, `pre_post`, `changes`, `rawcheck`, etc.; `.yml`/`.json` also supported)
├── tables/                  # optional directory of CSV/YAML/JSON tables
│   ├── summary_table.csv    # summary-stat columns auto-routed to table forensics
│   └── pilot_scores.csv     # raw per-observation group CSV auto-routed to exact column forensics
├── prior_art_query.txt      # optional; de-identified method keywords & plain-text equations (`.md`/`.json` also supported)
└── parallel_construction/   # optional; Lean 4 + Rust construction (see docs/pc.md)
    ├── CLAIM_ASSEMBLY.md
    ├── results.json
    ├── lean/
    └── rust/
```

## CLI Usage

```bash
snifftest sniff <manuscript-dir> \
  [--online] \
  [--refs-fixtures FILE_OR_DIR] \
  [--prior-art-fixtures FILE_OR_DIR] \
  [--out FILE_OR_DIR] \
  [--json] \
  [--quiet] \
  [--lenient] \
  [--contact EMAIL]
```

### Flags

| Flag | Effect |
| --- | --- |
| `--online` | Permit live metadata-only HTTP lookups for `refs` and `prior-art`. |
| `--refs-fixtures PATH` | Replay `refs` HTTP responses strictly offline from a recorded JSON fixture file or directory. |
| `--prior-art-fixtures PATH` | Replay `prior-art` HTTP responses strictly offline from a recorded JSON fixture file or directory. |
| `--out PATH` | Write both Markdown and sibling JSON reports (`report.md` + `report.json`, or `snifftest_report.{md,json}` when `PATH` is an existing directory). |
| `--json` | Emit the full JSON report to stdout (suppresses `"It stinks!"`). |
| `--quiet` | Suppress the `"It stinks!"` verdict line on `FAIL` or `dead_end`. |
| `--lenient` | Downgrade strict Pillar 1 anti-padding/equivalence rules to warnings. |
| `--contact EMAIL` | Optional contact email for Crossref/OpenAlex polite-pool `User-Agent` under `--online`. |

### Exit Codes & Verdict Flourish

| Exit code | Meaning |
| ---: | --- |
| `0` | Clean — no stage returned `FAIL` and any construction `triage_verdict` is not `dead_end`. |
| `1` | One or more stages returned `FAIL` **or** the construction `triage_verdict` is `dead_end`. Prints `"It stinks!"` unless `--quiet` or `--json` is passed. |
| `2` | Usage error (missing `<manuscript-dir>`, missing fixture path, or invalid CLI flags). |

## Worked Example

Inspect and run the bundled synthetic example (`SYNTHETIC EXAMPLE — NOT A REAL SUBMISSION`):

```bash
snifftest sniff examples/01_synthetic__adaptive_margin_scoring \
  --refs-fixtures examples/01_synthetic__adaptive_margin_scoring/fixtures/refs_recorded.json \
  --prior-art-fixtures examples/01_synthetic__adaptive_margin_scoring/fixtures/prior_art_recorded.json
```

Compare your output against the committed reference report in `examples/01_synthetic__adaptive_margin_scoring/expected_report.md`.
