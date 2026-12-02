"""Command-line interface for SniffTest (`snifftest`).

Subcommands:
    snifftest sniff <manuscript-dir> [--online] [--refs-fixtures DIR] [--prior-art-fixtures DIR]
    snifftest pc scaffold|build|lint|verify|prompt <dir>
    snifftest stats check <table.csv|table.json|text_file|inline_text>
    snifftest stats rawcheck <data.csv> <reported.yaml|reported.json>
    snifftest refs <document.md|.txt|.pdf|.bib|->
    snifftest harvest <query...> [--out corpus.jsonl]
    snifftest prior-art <query-file>

Produces structured JSON + Markdown reports, and sets a ``dead_end`` flag
(printing "It stinks!" on the CLI summary line unless suppressed via
``--quiet`` or ``--json``) when any hard issue is detected.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from .harvest.corpus import (
    append_jsonl,
    format_harvest_markdown,
    harvest_queries,
    write_jsonl,
)
from .harvest.http import FixtureStore, PoliteHttpClient
from .harvest.prior_art import format_prior_art_markdown, run_prior_art
from .harvest.sources import DEFAULT_SOURCES
from .pc.tool import add_pc_subparser, run_pc_command
from .refs.verify import (
    format_markdown_report,
    verify_file,
    verify_text,
)
from .sniff import format_sniff_markdown, run_sniff, write_sniff_outputs
from .stats.columns import check_columns_csv
from .stats.rawcheck import check_raw_data
from .stats.report import (
    csv_to_table_spec,
    format_markdown_table,
    has_hard_inconsistency,
    run_table_checks,
)
from .stats.text import check_reported_tests

_SUMMARY_CSV_COLS = {
    "mean",
    "sd",
    "percentage",
    "pct",
    "baseline",
    "end",
    "reported_change",
    "sd_pre",
    "sd_post",
    "sd_change",
    "median",
    "q1",
    "q3",
    "baseline_p",
    "ci_lower",
    "ci_upper",
    "claimed_change",
    "n_perm",
}


def _csv_looks_like_summary(path: Path) -> bool:
    """Return True if a CSV header matches summary-table columns rather than
    raw per-observation group-comparison columns.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
    if not header:
        return False
    lower = {h.strip().lower() for h in header}
    return bool(lower & _SUMMARY_CSV_COLS)


def _add_network_args(subparser: argparse.ArgumentParser) -> None:
    """Attach shared polite-HTTP, cache, and offline fixture CLI flags."""
    subparser.add_argument(
        "--contact",
        default=None,
        help="Optional contact email for polite-pool UA / mailto (else SNIFFTEST_CONTACT or unset)",
    )
    subparser.add_argument(
        "--cache-dir",
        default=None,
        help="Override disk cache directory (default: ~/.cache/snifftest/http)",
    )
    subparser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk caching for this invocation",
    )
    subparser.add_argument(
        "--fixture-file",
        default=None,
        help="Replay HTTP responses strictly offline from a recorded JSON fixture file or directory",
    )
    subparser.add_argument(
        "--record-fixtures",
        default=None,
        help="Record live HTTP responses into the given JSON fixture file",
    )


def _build_http_client(
    args: argparse.Namespace,
) -> Tuple[PoliteHttpClient, Optional[Tuple[FixtureStore, Path]]]:
    """Construct a :class:`PoliteHttpClient` from parsed CLI flags."""
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    use_cache = not bool(args.no_cache)

    record_target: Optional[Tuple[FixtureStore, Path]] = None
    fixture_store: Optional[FixtureStore] = None
    fixture_mode = "live"

    if args.fixture_file:
        fixture_store = FixtureStore.load(Path(args.fixture_file))
        fixture_mode = "replay"
    elif args.record_fixtures:
        rec_path = Path(args.record_fixtures)
        fixture_store = FixtureStore.load(rec_path) if rec_path.is_file() else FixtureStore()
        fixture_mode = "record"
        use_cache = False
        record_target = (fixture_store, rec_path)

    client = PoliteHttpClient(
        contact=args.contact,
        cache_dir=cache_dir,
        use_cache=use_cache,
        fixture_store=fixture_store,
        fixture_mode=fixture_mode,
    )
    return client, record_target


def _parse_sources_arg(raw: str) -> List[str]:
    return [s.strip() for s in raw.split(",") if s.strip()]


def _run_stats_check(args: argparse.Namespace) -> int:
    target_arg: str = args.target
    path = Path(target_arg)

    mode = args.mode
    if target_arg == "-":
        text = sys.stdin.read()
        report = check_reported_tests(text, source="<stdin>")
    elif path.is_file():
        suffix = path.suffix.lower()
        if mode == "text":
            report = check_reported_tests(
                path.read_text(encoding="utf-8"), source=str(path)
            )
        elif mode == "columns":
            report = check_columns_csv(path, group_col=args.group_col)
        elif mode == "table" or suffix == ".json":
            if suffix == ".json":
                table_spec = json.loads(path.read_text(encoding="utf-8"))
            else:
                table_spec = csv_to_table_spec(
                    path,
                    granularity=args.granularity,
                    lo=args.lo,
                    hi=args.hi,
                )
            report = run_table_checks(table_spec, source=str(path))
        elif suffix == ".csv":
            if args.group_col_explicit or not _csv_looks_like_summary(path):
                report = check_columns_csv(path, group_col=args.group_col)
            else:
                table_spec = csv_to_table_spec(
                    path,
                    granularity=args.granularity,
                    lo=args.lo,
                    hi=args.hi,
                )
                report = run_table_checks(table_spec, source=str(path))
        else:
            report = check_reported_tests(
                path.read_text(encoding="utf-8"), source=str(path)
            )
    else:
        # Treat non-existent path as raw inline text containing reported stats
        report = check_reported_tests(target_arg, source="<inline>")

    dead_end = has_hard_inconsistency(report)
    report["dead_end"] = dead_end

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(format_markdown_table(report))
        summary = f"\nSummary: {report['summary']}"
        if dead_end and not args.quiet:
            summary += " — It stinks!"
        print(summary)
    else:
        # Default "both": Markdown table + summary line + JSON payload
        print(format_markdown_table(report))
        summary = f"\nSummary: {report['summary']}"
        if dead_end and not args.quiet:
            summary += " — It stinks!"
        print(summary)
        print("\n```json")
        print(json.dumps(report, indent=2))
        print("```")

    if args.strict and dead_end:
        return 1
    return 0


def _run_stats_rawcheck(args: argparse.Namespace) -> int:
    csv_path = Path(args.data_csv)
    rep_path = Path(args.reported)
    if not csv_path.is_file():
        print(f"Error: data CSV not found: {csv_path}", file=sys.stderr)
        return 2
    if not rep_path.is_file():
        print(f"Error: reported spec not found: {rep_path}", file=sys.stderr)
        return 2

    report = check_raw_data(
        csv_path,
        rep_path,
        group_col=args.group_col,
        source=str(csv_path),
    )
    dead_end = has_hard_inconsistency(report)
    report["dead_end"] = dead_end

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(format_markdown_table(report))
        summary = f"\nSummary: {report['summary']}"
        if dead_end and not args.quiet:
            summary += " — It stinks!"
        print(summary)
    else:
        print(format_markdown_table(report))
        summary = f"\nSummary: {report['summary']}"
        if dead_end and not args.quiet:
            summary += " — It stinks!"
        print(summary)
        print("\n```json")
        print(json.dumps(report, indent=2))
        print("```")

    if args.strict and dead_end:
        return 1
    return 0


def _run_refs(args: argparse.Namespace) -> int:
    client, record_target = _build_http_client(args)
    target_arg: str = args.target
    mode = "lines" if args.refs_lines else args.mode

    if target_arg == "-":
        text = sys.stdin.read()
        report = verify_text(
            text,
            mode=mode,
            client=client,
            retraction_watch_csv=args.retraction_watch,
            bibliographic_fallback=not args.no_bib_search,
            openalex_fallback=not args.no_openalex_fallback,
            source="<stdin>",
        )
    else:
        path = Path(target_arg)
        if path.is_file():
            report = verify_file(
                path,
                mode=mode,
                client=client,
                retraction_watch_csv=args.retraction_watch,
                bibliographic_fallback=not args.no_bib_search,
                openalex_fallback=not args.no_openalex_fallback,
            )
        else:
            report = verify_text(
                target_arg,
                mode="lines" if mode == "auto" else mode,
                client=client,
                retraction_watch_csv=args.retraction_watch,
                bibliographic_fallback=not args.no_bib_search,
                openalex_fallback=not args.no_openalex_fallback,
                source="<inline>",
            )

    if record_target is not None:
        store, rec_path = record_target
        store.save(rec_path)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    dead_end = bool(report.get("dead_end"))
    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(format_markdown_report(report))
        if dead_end and not args.quiet:
            print("\nVerdict: hard citation issues detected — It stinks!")
    else:
        print(format_markdown_report(report))
        if dead_end and not args.quiet:
            print("\nVerdict: hard citation issues detected — It stinks!")
        print("\n```json")
        print(json.dumps(report, indent=2))
        print("```")

    if args.strict and dead_end:
        return 1
    return 0


def _run_harvest(args: argparse.Namespace) -> int:
    queries: List[str] = list(args.queries or [])
    if args.query_file:
        qf = Path(args.query_file)
        for line in qf.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                queries.append(s)
    if not queries:
        print("Error: supply at least one query or --query-file", file=sys.stderr)
        return 2

    client, record_target = _build_http_client(args)
    sources = _parse_sources_arg(args.sources)
    records, warnings = harvest_queries(
        queries,
        sources=sources,
        max_results=args.max_results,
        client=client,
        from_date=args.from_date,
        to_date=args.to_date,
    )

    if record_target is not None:
        store, rec_path = record_target
        store.save(rec_path)

    corpus_path: Optional[str] = None
    if args.out:
        out_path = Path(args.out)
        if args.append:
            append_jsonl(records, out_path)
        else:
            write_jsonl(records, out_path)
        corpus_path = str(out_path)

    payload = {
        "schema": "snifftest-harvest/1",
        "queries": queries,
        "sources": sources,
        "total": len(records),
        "corpus_out": corpus_path,
        "warnings": warnings,
        "records": [r.to_dict() for r in records],
    }

    if args.format == "json":
        print(json.dumps(payload, indent=2))
    elif args.format == "markdown":
        print(format_harvest_markdown(records, queries=queries, warnings=warnings))
    else:
        print(format_harvest_markdown(records, queries=queries, warnings=warnings))
        print("\n```json")
        print(json.dumps(payload, indent=2))
        print("```")
    return 0


def _run_prior_art(args: argparse.Namespace) -> int:
    query_path = Path(args.query_file)
    if not query_path.is_file():
        print(f"Error: query file not found: {query_path}", file=sys.stderr)
        return 2

    client, record_target = _build_http_client(args)
    sources = _parse_sources_arg(args.sources)
    corpus_out = Path(args.corpus_out) if args.corpus_out else None

    report = run_prior_art(
        query_path,
        sources=sources,
        max_results=args.max_results,
        top_k=args.top,
        client=client,
        corpus_out=corpus_out,
    )

    if record_target is not None:
        store, rec_path = record_target
        store.save(rec_path)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    if args.format == "json":
        print(json.dumps(report, indent=2))
    elif args.format == "markdown":
        print(format_prior_art_markdown(report))
    else:
        print(format_prior_art_markdown(report))
        print("\n```json")
        print(json.dumps(report, indent=2))
        print("```")
    return 0


def _run_sniff(args: argparse.Namespace) -> int:
    try:
        report = run_sniff(
            args.manuscript_dir,
            online=bool(args.online),
            refs_fixtures=args.refs_fixtures,
            prior_art_fixtures=args.prior_art_fixtures,
            contact=args.contact,
            strict=not bool(args.lenient),
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        write_sniff_outputs(report, Path(args.out), quiet=bool(args.quiet))

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_sniff_markdown(report, quiet=bool(args.quiet)), end="")

    return 1 if report.get("stinks") else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="snifftest",
        description="SniffTest — Does this paper pass the sniff test?",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- Top-level orchestrator: snifftest sniff ---
    sniff_p = sub.add_parser(
        "sniff",
        help="Run refs -> stats -> prior-art -> pc on a manuscript directory (100%% offline by default)",
    )
    sniff_p.add_argument(
        "manuscript_dir",
        help="Directory containing manuscript.md/.txt, optional stats.yaml/tables/*.csv, references.txt, parallel_construction/",
    )
    sniff_p.add_argument(
        "--online",
        action="store_true",
        help="Allow live metadata-only network lookups for refs and prior-art stages",
    )
    sniff_p.add_argument(
        "--refs-fixtures",
        default=None,
        help="Recorded JSON fixture file or directory for offline refs verification",
    )
    sniff_p.add_argument(
        "--prior-art-fixtures",
        default=None,
        help="Recorded JSON fixture file or directory for offline prior-art discovery",
    )
    sniff_p.add_argument(
        "--out",
        default=None,
        help="Write Markdown and sibling JSON report to FILE (or snifftest_report.{md,json} inside DIR)",
    )
    sniff_p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON report to stdout (suppresses 'It stinks!')",
    )
    sniff_p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' verdict flourish on FAIL / dead_end",
    )
    sniff_p.add_argument(
        "--lenient",
        action="store_true",
        help="Downgrade strict parallel-construction lint rules to warnings",
    )
    sniff_p.add_argument(
        "--contact",
        default=None,
        help="Optional contact email for polite-pool User-Agent when --online is enabled",
    )

    # --- Pillar 1: Parallel Construction ---
    add_pc_subparser(sub)

    # --- Pillar 2: Forensic statistics ---
    stats_parser = sub.add_parser(
        "stats", help="Forensic statistics checks (Pillar 2)"
    )
    stats_sub = stats_parser.add_subparsers(dest="stats_command", required=True)

    check_p = stats_sub.add_parser(
        "check",
        help="Run forensic statistics checks on a CSV table, JSON spec, or text",
    )
    check_p.add_argument(
        "target",
        help="Path to .csv / .json / .txt / .md file, '-' for stdin, or inline text",
    )
    check_p.add_argument(
        "--mode",
        choices=("auto", "table", "columns", "text"),
        default="auto",
        help="Input interpretation mode (default: auto)",
    )
    check_p.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Output format (default: both Markdown table and JSON)",
    )
    check_p.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Shortcut for --format json",
    )
    check_p.add_argument(
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Shortcut for --format markdown",
    )
    check_p.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the JSON report",
    )
    check_p.add_argument(
        "--group-col",
        default=None,
        help="Group column name for raw CSV column-transform forensics",
    )
    check_p.add_argument(
        "--granularity",
        type=float,
        default=None,
        help="Explicit item granularity (e.g. 1) for CSV summary tables",
    )
    check_p.add_argument(
        "--lo",
        type=float,
        default=None,
        help="Lower scale bound for CSV summary tables",
    )
    check_p.add_argument(
        "--hi",
        type=float,
        default=None,
        help="Upper scale bound for CSV summary tables",
    )
    check_p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' verdict flourish on hard inconsistencies",
    )
    check_p.add_argument(
        "--check",
        dest="strict",
        action="store_true",
        help="Exit with code 1 if any hard inconsistency (FAIL) is detected",
    )

    rawcheck_p = stats_sub.add_parser(
        "rawcheck",
        help="Verify reported summaries, correlations, and t-tests against a raw CSV",
    )
    rawcheck_p.add_argument(
        "data_csv",
        help="Path to raw per-observation .csv file",
    )
    rawcheck_p.add_argument(
        "reported",
        help="Path to reported summaries spec (.yaml, .yml, or .json)",
    )
    rawcheck_p.add_argument(
        "--group-col",
        default=None,
        help="Default group column name in the CSV (overrides spec / 'group')",
    )
    rawcheck_p.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Output format (default: both Markdown table and JSON)",
    )
    rawcheck_p.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Shortcut for --format json",
    )
    rawcheck_p.add_argument(
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Shortcut for --format markdown",
    )
    rawcheck_p.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the JSON report",
    )
    rawcheck_p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' verdict flourish on hard inconsistencies",
    )
    rawcheck_p.add_argument(
        "--check",
        dest="strict",
        action="store_true",
        help="Exit with code 1 if any hard inconsistency (FAIL) is detected",
    )

    # --- Pillar 3a: Reference verification ---
    refs_p = sub.add_parser(
        "refs",
        help="Deterministic reference extraction, verification, and retraction checks (Pillar 3)",
    )
    refs_p.add_argument(
        "target",
        help="Path to .txt / .md / .pdf / .bib file, '-' for stdin, or inline reference string",
    )
    refs_p.add_argument(
        "--mode",
        choices=("auto", "document", "lines", "bibtex"),
        default="auto",
        help="Reference extraction mode (default: auto)",
    )
    refs_p.add_argument(
        "--refs-lines",
        action="store_true",
        help="Shortcut for --mode lines (one reference per non-empty line)",
    )
    refs_p.add_argument(
        "--retraction-watch",
        default=None,
        help="Optional path to local Retraction Watch CSV (else SNIFFTEST_RETRACTION_WATCH_CSV)",
    )
    refs_p.add_argument(
        "--no-bib-search",
        action="store_true",
        help="Disable bibliographic search fallback for references lacking a DOI or arXiv ID",
    )
    refs_p.add_argument(
        "--no-openalex-fallback",
        action="store_true",
        help="Disable OpenAlex fallback when Crossref/arXiv has no record",
    )
    refs_p.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Output format (default: both Markdown table and JSON)",
    )
    refs_p.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Shortcut for --format json",
    )
    refs_p.add_argument(
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Shortcut for --format markdown",
    )
    refs_p.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the JSON report",
    )
    refs_p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' verdict flourish on hard issues",
    )
    refs_p.add_argument(
        "--check",
        dest="strict",
        action="store_true",
        help="Exit with code 1 if any DOI_DEAD, RETRACTED, or MISMATCH verdict is found",
    )
    _add_network_args(refs_p)

    # --- Pillar 3b: OA metadata harvesting ---
    harvest_p = sub.add_parser(
        "harvest",
        help="Metadata-only open-access literature discovery into a local JSONL corpus (Pillar 3)",
    )
    harvest_p.add_argument(
        "queries",
        nargs="*",
        help="One or more topical/method search queries",
    )
    harvest_p.add_argument(
        "--query-file",
        default=None,
        help="Optional text file with one query per line",
    )
    harvest_p.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help="Comma-separated sources: openalex,arxiv,semantic_scholar,biorxiv,medrxiv",
    )
    harvest_p.add_argument(
        "--max-results",
        type=int,
        default=20,
        help="Maximum records fetched per query per source (default: 20)",
    )
    harvest_p.add_argument(
        "--from-date",
        default=None,
        help="Optional earliest publication date (YYYY-MM-DD)",
    )
    harvest_p.add_argument(
        "--to-date",
        default=None,
        help="Optional latest publication date (YYYY-MM-DD)",
    )
    harvest_p.add_argument(
        "--out",
        default=None,
        help="Write deduplicated metadata records to this JSONL corpus file",
    )
    harvest_p.add_argument(
        "--append",
        action="store_true",
        help="Merge and deduplicate into an existing --out JSONL file instead of overwriting",
    )
    harvest_p.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Output format (default: both Markdown table and JSON)",
    )
    harvest_p.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Shortcut for --format json",
    )
    harvest_p.add_argument(
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Shortcut for --format markdown",
    )
    _add_network_args(harvest_p)

    # --- Pillar 3c: Prior-art candidate discovery ---
    prior_p = sub.add_parser(
        "prior-art",
        help="Rank candidate prior work from a plain-text method/equation query file (Pillar 3)",
    )
    prior_p.add_argument(
        "query_file",
        help="Path to plain-text, Markdown, or JSON file describing method keywords/equations",
    )
    prior_p.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help="Comma-separated sources: openalex,arxiv,semantic_scholar,biorxiv,medrxiv",
    )
    prior_p.add_argument(
        "--max-results",
        type=int,
        default=20,
        help="Maximum records fetched per query per source (default: 20)",
    )
    prior_p.add_argument(
        "--top",
        type=int,
        default=15,
        help="Number of top ranked prior-art candidates to return (default: 15)",
    )
    prior_p.add_argument(
        "--corpus-out",
        default=None,
        help="Optional JSONL file path to persist the harvested local metadata corpus",
    )
    prior_p.add_argument(
        "--format",
        choices=("both", "markdown", "json"),
        default="both",
        help="Output format (default: both Markdown table and JSON)",
    )
    prior_p.add_argument(
        "--json",
        dest="format",
        action="store_const",
        const="json",
        help="Shortcut for --format json",
    )
    prior_p.add_argument(
        "--markdown",
        dest="format",
        action="store_const",
        const="markdown",
        help="Shortcut for --format markdown",
    )
    prior_p.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the JSON report",
    )
    _add_network_args(prior_p)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sniff":
        return _run_sniff(args)
    if args.command == "pc":
        return run_pc_command(args)
    if args.command == "stats" and args.stats_command == "check":
        args.group_col_explicit = args.group_col is not None
        if args.group_col is None:
            args.group_col = "group"
        return _run_stats_check(args)
    if args.command == "stats" and args.stats_command == "rawcheck":
        return _run_stats_rawcheck(args)
    if args.command == "refs":
        return _run_refs(args)
    if args.command == "harvest":
        return _run_harvest(args)
    if args.command == "prior-art":
        return _run_prior_art(args)
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    sys.exit(main())
