"""Multi-source metadata harvesting and local JSONL corpus persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .http import HttpClientError, PoliteHttpClient
from .models import HarvestRecord
from .sources import DEFAULT_SOURCES, build_sources


def _merge_record(existing: HarvestRecord, incoming: HarvestRecord) -> HarvestRecord:
    """Merge richer metadata from ``incoming`` into ``existing`` in place."""
    if not existing.doi and incoming.doi:
        existing.doi = incoming.doi
    if not existing.arxiv_id and incoming.arxiv_id:
        existing.arxiv_id = incoming.arxiv_id
    if not existing.oa_url and incoming.oa_url:
        existing.oa_url = incoming.oa_url
        existing.is_oa = True
    if incoming.is_oa:
        existing.is_oa = True
    if len(incoming.abstract) > len(existing.abstract):
        existing.abstract = incoming.abstract
    if not existing.venue and incoming.venue:
        existing.venue = incoming.venue
    if existing.year is None and incoming.year is not None:
        existing.year = incoming.year
    if not existing.published_date and incoming.published_date:
        existing.published_date = incoming.published_date
    if len(incoming.authors) > len(existing.authors):
        existing.authors = list(incoming.authors)
    if incoming.citation_count is not None:
        if existing.citation_count is None or incoming.citation_count > existing.citation_count:
            existing.citation_count = incoming.citation_count
    for q in incoming.matched_queries:
        if q and q not in existing.matched_queries:
            existing.matched_queries.append(q)
    return existing


def deduplicate_records(records: Iterable[HarvestRecord]) -> List[HarvestRecord]:
    """Deduplicate records by canonical DOI / arXiv ID / normalized title."""
    by_key: Dict[str, HarvestRecord] = {}
    order: List[str] = []
    for rec in records:
        key = rec.dedupe_key()
        if key in by_key:
            _merge_record(by_key[key], rec)
        else:
            by_key[key] = rec
            order.append(key)
    return [by_key[k] for k in order]


def harvest_queries(
    queries: Sequence[str],
    *,
    sources: Sequence[str] = DEFAULT_SOURCES,
    max_results: int = 20,
    client: Optional[PoliteHttpClient] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
) -> Tuple[List[HarvestRecord], List[Dict[str, str]]]:
    """Query selected metadata sources and return deduplicated records + warnings.

    Metadata-only: never fetches paywalled content or full PDFs.
    """
    http_client = client or PoliteHttpClient()
    source_objs = build_sources(sources, http_client)

    raw_records: List[HarvestRecord] = []
    warnings: List[Dict[str, str]] = []

    cleaned_queries = [q.strip() for q in queries if q and q.strip()]
    for query in cleaned_queries:
        for src in source_objs:
            try:
                found = src.search(
                    query,
                    max_results=max_results,
                    from_date=from_date,
                    to_date=to_date,
                )
                raw_records.extend(found)
            except HttpClientError as exc:
                warnings.append(
                    {"source": src.name, "query": query, "error": str(exc)}
                )

    return deduplicate_records(raw_records), warnings


def write_jsonl(records: Iterable[HarvestRecord], path: Path) -> int:
    """Write ``records`` to a local JSONL corpus file (overwriting)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(p, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(records: Iterable[HarvestRecord], path: Path) -> int:
    """Append deduplicated ``records`` into an existing or new JSONL corpus file."""
    p = Path(path)
    existing = read_jsonl(p) if p.is_file() else []
    merged = deduplicate_records([*existing, *records])
    return write_jsonl(merged, p)


def read_jsonl(path: Path) -> List[HarvestRecord]:
    """Read :class:`HarvestRecord` objects from a local JSONL corpus file."""
    p = Path(path)
    records: List[HarvestRecord] = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            records.append(HarvestRecord.from_dict(json.loads(s)))
    return records


def format_harvest_markdown(
    records: Sequence[HarvestRecord],
    *,
    queries: Optional[Sequence[str]] = None,
    warnings: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Format harvested metadata records as a Markdown summary table."""
    lines = ["# SniffTest OA Metadata Harvest", ""]
    if queries:
        lines.append(f"Queries: {', '.join(f'`{q}`' for q in queries)}")
        lines.append("")
    lines.extend(
        [
            "| # | Year | Title | DOI / ID | Source | OA URL |",
            "| ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for idx, rec in enumerate(records, start=1):
        yr = str(rec.year) if rec.year is not None else "—"
        title = rec.title[:72].replace("|", "\\|")
        if len(rec.title) > 72:
            title += "…"
        ident = rec.doi or (f"arXiv:{rec.arxiv_id}" if rec.arxiv_id else rec.id)
        oa = f"[OA]({rec.oa_url})" if rec.oa_url else "—"
        lines.append(f"| {idx} | {yr} | {title} | `{ident}` | {rec.source} | {oa} |")
    lines.append("")
    lines.append(f"Total unique records: {len(records)}")
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in warnings:
            lines.append(f"- `{w['source']}` ({w['query']}): {w['error']}")
    return "\n".join(lines)
