# SniffTest Reference Verification & Open-Access Harvesting (`snifftest refs`, `harvest`, `prior-art`)

Deterministic bibliography verification against authoritative open registries (Crossref, arXiv, OpenAlex) and metadata-only open-access prior-art discovery.

> **License:** MIT — see [LICENSE](../LICENSE).

## CLI Quick Start

```bash
# Verify references extracted from a Markdown, plain-text, PDF, or BibTeX file
snifftest refs paper.md --json-out refs_report.json
snifftest refs references.txt --refs-lines --check
snifftest refs bibliography.bib --format markdown

# Harvest metadata-only open-access records into a local JSONL corpus
snifftest harvest "false discovery rate" "attention mechanism" --out corpus.jsonl

# Discover ranked prior-art candidates from a plain-text method/equation query file
snifftest prior-art method_query.txt --top 10 --corpus-out neighbourhood.jsonl
```

## Ethics, Confidentiality, and Open-Access Rules

Every networked operation in `snifftest.refs` and `snifftest.harvest` enforces five non-negotiable operating rules:

1. **Honest, configurable HTTP `User-Agent` (no spoofing):**
   - Default `User-Agent`: `snifftest/<version> (+https://github.com/todd866/snifftest)`.
   - Optional polite-pool contact: set `SNIFFTEST_CONTACT`, `--contact <email>`, or `[network] contact = "..."` in `snifftest.toml`. Only when configured does SniffTest append `mailto:<contact>` to the `User-Agent` and send the `mailto` query parameter to Crossref and OpenAlex polite pools.
   - Browser `User-Agent` spoofing is explicitly prohibited and blocked in `PoliteHttpClient`.
2. **Metadata-only by default:**
   - `snifftest refs`, `snifftest harvest`, and `snifftest prior-art` retrieve bibliographic metadata, abstracts, and open-access links only.
   - `snifftest prior-art` is strictly metadata-only: it outputs ranked candidate prior work (title, year, DOI/arXiv ID, OA URL, abstract snippet) to support known-method equivalence checks.
3. **Open-access only — zero paywall circumvention:**
   - SniffTest contains no institutional proxy routing, no browser-cookie scraping, and no paywall-bypass helpers.
   - Works without an open-access URL are reported with `oa_url: null` and `is_oa: false` rather than fetched through unauthorized channels.
4. **Respectful per-API rate limits and retry hygiene:**
   - Built-in per-host pacing floors: Crossref `0.4 s`, OpenAlex `0.15 s`, arXiv `3.0 s`, bioRxiv/medRxiv `1.0 s`, Semantic Scholar `3.5 s`, `doi.org` `0.25 s`.
   - Automatic retry with `Retry-After` compliance and capped exponential backoff on HTTP `429` and `5xx` responses.
5. **Document confidentiality:**
   - Never transmit unpublished body prose to external APIs.
   - `snifftest refs` isolates the trailing `References` / `Bibliography` / `Works Cited` section before querying, sending only extracted DOIs, arXiv IDs, or short bibliographic reference strings.
   - `snifftest prior-art` reads an explicit user-written de-identified query file of method keywords and plain-text equation descriptions, sending only concise search phrases (`<= 120` characters).

## Reference Verification Verdicts (`snifftest refs`)

Each extracted reference receives per-field match scores (`title_score`, `author_score`, `year_match`, `venue_score`, `overall_score`) and one of five verdicts:

| Verdict | Meaning | Triggers `--check` exit 1? |
| --- | --- | :---: |
| `RESOLVED` | Resolved to a real non-retracted record in Crossref, arXiv, or OpenAlex with consistent title, authors, year, and volume. | No |
| `MISMATCH` | Resolved to a real record, but one or more fields disagree (wrong/hallucinated authors, wrong title, wrong year, wrong volume, or an Expression of Concern). | Yes |
| `DOI_DEAD` | The cited DOI returned 404 from Crossref/OpenAlex and failed a `HEAD` check at `https://doi.org/` (`404`/`410`). | Yes |
| `RETRACTED` | Marked retracted via Crossref `update-to` / `updated-by` (including Crossref's embedded Retraction Watch records) / `relation`, OpenAlex `is_retracted`, or an opt-in local Retraction Watch CSV (`--retraction-watch` / `SNIFFTEST_RETRACTION_WATCH_CSV`). Dominates field mismatches. | Yes |
| `NOT_FOUND` | No DOI/arXiv ID and no high-confidence bibliographic match, unknown arXiv ID, malformed entry, DOI resolves at `doi.org` without Crossref/OpenAlex metadata, or lookup error. | No |

### False-Positive Discipline

- A `MISMATCH` verdict means **"open this citation and inspect it"**, not an allegation of misconduct. Consortium author lists, non-standard transliterations, and preprints later published in journals can legitimately trigger flags.
- Proper `et al.` and ellipsis (`...`) abbreviations are respected when the registered lead author matches.
- For arXiv citations that reference a later journal or conference publication year, the preprint's earlier posting year is not false-flagged unless the citation explicitly describes itself as an arXiv preprint.
- Non-retraction errata/corrigenda are recorded in `notes` without marking the citation `RETRACTED`.

## Disk Cache and Offline Record/Replay Fixtures

- **Disk cache:** Successful HTTP responses (`200`, `404`, `410`) are cached under `~/.cache/snifftest/http` (override with `--cache-dir` or `SNIFFTEST_CACHE_DIR`; disable with `--no-cache`). Cache keys canonicalize query strings and strip `mailto` so contact settings never fragment the cache.
- **Record/Replay fixtures:** Pass `--record-fixtures fixtures.json` during a live run to capture responses into a readable JSON fixture bundle, then pass `--fixture-file fixtures.json` to replay deterministically 100% offline (any missing URL raises `FixtureMissError`).

## Whole manuscripts are never sent

`snifftest refs` and `snifftest sniff` accept a whole manuscript only when it has a `References`, `Bibliography` or `Works cited` heading, and only the text after that heading is parsed. A file without one is refused unless its name marks it as a reference list (`references.txt`, `refs.md`, `*.bib`), so body paragraphs never reach a search API.
