"""Deterministic reference verification, field match scoring, and report generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..harvest.http import HttpClientError, PoliteHttpClient
from .extract import (
    ExtractedReference,
    deaccent,
    extract_references,
    extract_text_from_pdf,
    has_word,
    norm_space,
)
from .resolve import (
    WorkMetadata,
    arxiv_lookup_id,
    crossref_bibliographic_search,
    crossref_lookup_doi,
    doi_resolves,
    openalex_bibliographic_search,
    openalex_lookup_doi,
)
from .retraction import RetractionInfo, check_retraction, load_retraction_watch

VERDICT_RESOLVED = "RESOLVED"
VERDICT_MISMATCH = "MISMATCH"
VERDICT_DOI_DEAD = "DOI_DEAD"
VERDICT_NOT_FOUND = "NOT_FOUND"
VERDICT_RETRACTED = "RETRACTED"

ALL_VERDICTS = (
    VERDICT_RESOLVED,
    VERDICT_MISMATCH,
    VERDICT_DOI_DEAD,
    VERDICT_NOT_FOUND,
    VERDICT_RETRACTED,
)

HARD_ISSUE_VERDICTS = frozenset({VERDICT_DOI_DEAD, VERDICT_RETRACTED, VERDICT_MISMATCH})

_VENUE_STOPWORDS = frozenset(
    {
        "the",
        "of",
        "in",
        "on",
        "and",
        "for",
        "to",
        "a",
        "an",
        "journal",
        "proceedings",
        "international",
        "conference",
        "transactions",
        "letters",
        "annals",
        "bulletin",
        "society",
        "american",
        "royal",
        "academy",
        "sciences",
    }
)


@dataclass
class FieldScores:
    """Per-field similarity and consistency scores for a resolved reference."""

    title_score: Optional[float] = None
    author_score: Optional[float] = None
    year_match: Optional[bool] = None
    venue_score: Optional[float] = None
    overall_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title_score": round(self.title_score, 3) if self.title_score is not None else None,
            "author_score": round(self.author_score, 3) if self.author_score is not None else None,
            "year_match": self.year_match,
            "venue_score": round(self.venue_score, 3) if self.venue_score is not None else None,
            "overall_score": round(self.overall_score, 3),
        }


@dataclass
class RefVerificationResult:
    """Verification outcome for a single extracted reference."""

    index: int
    raw: str
    verdict: str
    resolved_id: Optional[str] = None
    resolver: Optional[str] = None
    extracted_doi: Optional[str] = None
    extracted_arxiv: Optional[str] = None
    scores: FieldScores = field(default_factory=FieldScores)
    flags: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    metadata: Optional[Dict[str, Any]] = None
    retraction: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "raw": self.raw,
            "verdict": self.verdict,
            "resolved_id": self.resolved_id,
            "resolver": self.resolver,
            "extracted_doi": self.extracted_doi,
            "extracted_arxiv": self.extracted_arxiv,
            "scores": self.scores.to_dict(),
            "flags": list(self.flags),
            "notes": list(self.notes),
            "metadata": self.metadata,
            "retraction": self.retraction,
        }


def _score_title(meta_title: str, entry: str) -> Optional[float]:
    if not meta_title:
        return None
    words = re.findall(r"[A-Za-z]{4,}", deaccent(meta_title))
    if words:
        word_cov = sum(has_word(w, entry) for w in words) / len(words)
    else:
        short_words = re.findall(r"[A-Za-z]{2,}", deaccent(meta_title))
        if not short_words:
            return None
        word_cov = sum(has_word(w, entry) for w in short_words) / len(short_words)

    clean_meta = norm_space(re.sub(r"[^A-Za-z0-9\s]", " ", deaccent(meta_title)).lower())
    clean_entry = norm_space(re.sub(r"[^A-Za-z0-9\s]", " ", deaccent(entry)).lower())
    if clean_meta and clean_meta in clean_entry:
        return 1.0
    # Blend token coverage with best sliding window SequenceMatcher similarity
    seq_sim = SequenceMatcher(None, clean_meta, clean_entry).ratio()
    return max(word_cov, min(1.0, 0.7 * word_cov + 0.3 * seq_sim))


def _score_venue(meta_venue: str, entry: str) -> Optional[float]:
    if not meta_venue:
        return None
    raw_words = re.findall(r"[A-Za-z]{2,}", deaccent(meta_venue))
    if not raw_words:
        return None
    # Check exact or whole-word overlap
    salient = [w for w in raw_words if w.lower() not in _VENUE_STOPWORDS] or raw_words
    hits = 0
    entry_deacc = deaccent(entry).lower()
    for w in salient:
        if has_word(w, entry):
            hits += 1
        elif len(w) >= 4 and re.search(r"\b" + re.escape(w[:3].lower()) + r"[a-z]*\.?", entry_deacc):
            # Tolerates standard journal abbreviations (e.g. "Nat.", "Biol.", "Stat.")
            hits += 1
    # Also check acronym match (e.g. PNAS, JMLR, ICML)
    acronym = "".join(w[0] for w in raw_words if w[0].isalpha())
    if len(acronym) >= 3 and has_word(acronym, entry):
        return 1.0
    return hits / len(salient)


def score_and_compare(
    entry: str,
    meta: WorkMetadata,
    *,
    resolved_id: str,
    matched_via_bib: bool = False,
) -> tuple[FieldScores, List[str], List[str]]:
    """Score title, authors, year, and venue of ``entry`` against ``meta``."""
    flags: List[str] = []
    notes: List[str] = []

    # 1. Authors
    real_authors = meta.authors
    author_score: Optional[float] = None
    if real_authors:
        present = [s for s in real_authors if has_word(s, entry)]
        coverage = len(present) / len(real_authors)
        missing = [s for s in real_authors if s not in present]

        has_et_al = bool(re.search(r"\bet\s+al\.?\b|\bothers\b", entry, re.I))
        has_ellipsis = bool(re.search(r"(?:\.\s*){3}|…", entry))
        abbreviated = has_et_al or has_ellipsis
        abbreviation_is_consistent = bool(
            real_authors[0] in present
            and (has_et_al or (has_ellipsis and len(present) >= min(2, len(real_authors))))
        )
        author_score = 1.0 if abbreviation_is_consistent else coverage

        if coverage < 0.5 and not abbreviation_is_consistent:
            flags.append(
                f"AUTHOR MISMATCH: only {len(present)}/{len(real_authors)} registered authors appear "
                f"in the citation (real first author: {real_authors[0]}; missing: {', '.join(missing[:4])})"
            )
        elif missing and not abbreviated:
            flags.append(
                f"partial author mismatch: {len(present)}/{len(real_authors)} registered authors present; "
                f"missing: {', '.join(missing[:4])}"
            )

    # 2. Year
    year_text = re.sub(
        r"(?:arxiv(?:\.org/(?:abs|pdf)/|[.:]?\s*)|10\.48550/arxiv\.)\d{4}\.\d{4,5}(?:v\d+)?",
        "",
        entry,
        flags=re.I,
    )
    years = {int(y) for y in re.findall(r"\b((?:18|19|20)\d{2})\b", year_text)}
    arxiv_later_pub = resolved_id.startswith("arXiv:") and not re.search(
        r"\barxiv\s+preprint\b", entry, re.I
    )
    year_match: Optional[bool] = None
    if meta.year and years:
        if meta.year in years:
            year_match = True
        elif arxiv_later_pub:
            year_match = True
            notes.append(
                f"arXiv preprint posted {meta.year}; citation lists {sorted(years)} (later publication year tolerated)"
            )
        elif matched_via_bib and any(abs(y - meta.year) <= 1 for y in years):
            year_match = True
        else:
            year_match = False
            flags.append(
                f"year mismatch: record is {meta.year}, citation says {sorted(years)}"
            )

    # 3. Volume & Venue
    venue_score = _score_venue(meta.venue, entry)
    if meta.volume and not re.search(
        r"\b" + re.escape(str(meta.volume)) + r"\b", entry
    ):
        flags.append(f"volume mismatch: record is vol {meta.volume}")
    if venue_score is not None and venue_score == 0.0 and meta.venue and meta.source != "arxiv":
        notes.append(f"venue not matched in citation (registered: {meta.venue})")

    # 4. Title
    title_score = _score_title(meta.title, entry)
    if title_score is not None and title_score < 0.4:
        flags.append(
            f"title mismatch: id resolves to \"{meta.title[:80]}\""
        )

    # Overall weighted score
    weighted_sum = 0.0
    weight_total = 0.0
    if title_score is not None:
        weighted_sum += 0.40 * title_score
        weight_total += 0.40
    if author_score is not None:
        weighted_sum += 0.35 * author_score
        weight_total += 0.35
    if year_match is not None:
        weighted_sum += 0.15 * (1.0 if year_match else 0.0)
        weight_total += 0.15
    if venue_score is not None:
        weighted_sum += 0.10 * venue_score
        weight_total += 0.10
    overall = (weighted_sum / weight_total) if weight_total > 0 else 0.0

    return (
        FieldScores(
            title_score=title_score,
            author_score=author_score,
            year_match=year_match,
            venue_score=venue_score,
            overall_score=overall,
        ),
        flags,
        notes,
    )


def verify_reference(
    ref: ExtractedReference | str,
    client: PoliteHttpClient,
    *,
    rw_index: Optional[Dict[str, Dict[str, str]]] = None,
    bibliographic_fallback: bool = True,
    openalex_fallback: bool = True,
) -> RefVerificationResult:
    """Verify a single reference against Crossref, arXiv, and optional OpenAlex fallback."""
    if isinstance(ref, str):
        extracted_list = extract_references(ref, mode="lines")
        if not extracted_list:
            return RefVerificationResult(
                index=1,
                raw=ref,
                verdict=VERDICT_NOT_FOUND,
                flags=["empty reference entry"],
            )
        entry_obj = extracted_list[0]
    else:
        entry_obj = ref

    if entry_obj.malformed:
        return RefVerificationResult(
            index=entry_obj.index,
            raw=entry_obj.raw,
            verdict=VERDICT_NOT_FOUND,
            extracted_doi=entry_obj.doi,
            extracted_arxiv=entry_obj.arxiv_id,
            flags=[f"malformed reference: {entry_obj.malformed_reason}"],
        )

    doi = entry_obj.doi
    aid = entry_obj.arxiv_id
    meta: Optional[WorkMetadata] = None
    resolved_id: Optional[str] = None
    matched_via_bib = False

    try:
        # Prefer primary arXiv registry when an arXiv ID is present (including 10.48550/arXiv.*).
        if aid:
            meta = arxiv_lookup_id(aid, client)
            if meta is None and openalex_fallback:
                base_aid = re.sub(r"v\d+$", "", aid)
                meta = openalex_lookup_doi(f"10.48550/arXiv.{base_aid}", client)
            if meta is None:
                return RefVerificationResult(
                    index=entry_obj.index,
                    raw=entry_obj.raw,
                    verdict=VERDICT_NOT_FOUND,
                    resolved_id=f"arXiv:{aid}",
                    resolver="arxiv",
                    extracted_doi=doi,
                    extracted_arxiv=aid,
                    flags=["arXiv id does not resolve to any record"],
                )
            resolved_id = f"arXiv:{meta.arxiv_id or aid}"
        elif doi:
            meta = crossref_lookup_doi(doi, client)
            if meta is None and openalex_fallback:
                meta = openalex_lookup_doi(doi, client)
            if meta is None:
                if not doi_resolves(doi, client):
                    return RefVerificationResult(
                        index=entry_obj.index,
                        raw=entry_obj.raw,
                        verdict=VERDICT_DOI_DEAD,
                        resolved_id=f"doi:{doi}",
                        resolver="doi.org",
                        extracted_doi=doi,
                        flags=[
                            "DOI does not resolve at doi.org — likely fabricated or mistyped"
                        ],
                    )
                return RefVerificationResult(
                    index=entry_obj.index,
                    raw=entry_obj.raw,
                    verdict=VERDICT_NOT_FOUND,
                    resolved_id=f"doi:{doi}",
                    resolver="doi.org",
                    extracted_doi=doi,
                    flags=[
                        "DOI resolves at doi.org but has no Crossref/OpenAlex metadata"
                    ],
                )
            resolved_id = f"doi:{meta.doi or doi}"
        elif bibliographic_fallback:
            meta = crossref_bibliographic_search(entry_obj.raw, client)
            if meta is None and openalex_fallback:
                meta = openalex_bibliographic_search(entry_obj.raw, client)
            if meta is None:
                return RefVerificationResult(
                    index=entry_obj.index,
                    raw=entry_obj.raw,
                    verdict=VERDICT_NOT_FOUND,
                    flags=[
                        "no DOI/arXiv id and no high-confidence Crossref/OpenAlex match"
                    ],
                )
            matched_via_bib = True
            resolved_id = f"bib->doi:{meta.doi}" if meta.doi else f"bib->{meta.source}"
        else:
            return RefVerificationResult(
                index=entry_obj.index,
                raw=entry_obj.raw,
                verdict=VERDICT_NOT_FOUND,
                flags=["no DOI or arXiv id to verify against"],
            )
    except HttpClientError as exc:
        return RefVerificationResult(
            index=entry_obj.index,
            raw=entry_obj.raw,
            verdict=VERDICT_NOT_FOUND,
            extracted_doi=doi,
            extracted_arxiv=aid,
            flags=[f"lookup error: {str(exc)[:140]}"],
        )

    assert meta is not None and resolved_id is not None

    scores, flags, notes = score_and_compare(
        entry_obj.raw,
        meta,
        resolved_id=resolved_id,
        matched_via_bib=matched_via_bib,
    )

    # Retraction / expression-of-concern / correction check
    retr: Optional[RetractionInfo] = check_retraction(
        meta.raw_crossref,
        rw_index=rw_index,
        doi=meta.doi or doi,
        openalex_retracted=meta.is_retracted,
    )
    retr_dict = retr.to_dict() if retr is not None else None

    if retr is not None and retr.status == "retracted":
        flags.insert(0, f"RETRACTED: {retr.detail}")
        verdict = VERDICT_RETRACTED
    elif retr is not None and retr.status == "concern":
        flags.insert(0, f"EXPRESSION OF CONCERN: {retr.detail}")
        verdict = VERDICT_MISMATCH
    else:
        if retr is not None and retr.status == "corrected":
            notes.append(f"correction/erratum recorded: {retr.detail}")
        verdict = VERDICT_MISMATCH if flags else VERDICT_RESOLVED

    return RefVerificationResult(
        index=entry_obj.index,
        raw=entry_obj.raw,
        verdict=verdict,
        resolved_id=resolved_id,
        resolver=meta.source,
        extracted_doi=doi,
        extracted_arxiv=aid,
        scores=scores,
        flags=flags,
        notes=notes,
        metadata=meta.to_public_dict(),
        retraction=retr_dict,
    )


def verify_references(
    entries: Sequence[ExtractedReference | str],
    *,
    client: Optional[PoliteHttpClient] = None,
    retraction_watch_csv: Optional[Path | str] = None,
    bibliographic_fallback: bool = True,
    openalex_fallback: bool = True,
    source: str = "",
) -> Dict[str, Any]:
    """Verify a list of references and return a structured JSON-ready report dict."""
    http_client = client or PoliteHttpClient()
    rw_index = load_retraction_watch(retraction_watch_csv)

    results: List[RefVerificationResult] = []
    counts: Dict[str, int] = {v: 0 for v in ALL_VERDICTS}

    for i, entry in enumerate(entries, start=1):
        if isinstance(entry, str):
            parsed = extract_references(entry, mode="lines")
            ref_obj = (
                parsed[0]
                if parsed
                else ExtractedReference(
                    index=i, raw=entry, malformed=True, malformed_reason="empty reference entry"
                )
            )
            ref_obj.index = i
        else:
            ref_obj = entry
        res = verify_reference(
            ref_obj,
            http_client,
            rw_index=rw_index,
            bibliographic_fallback=bibliographic_fallback,
            openalex_fallback=openalex_fallback,
        )
        results.append(res)
        counts[res.verdict] = counts.get(res.verdict, 0) + 1

    dead_end = any(r.verdict in HARD_ISSUE_VERDICTS for r in results)

    return {
        "schema": "snifftest-refs/1",
        "source": source,
        "total": len(results),
        "summary": counts,
        "dead_end": dead_end,
        "results": [r.to_dict() for r in results],
    }


def verify_text(
    text: str,
    *,
    mode: str = "auto",
    client: Optional[PoliteHttpClient] = None,
    retraction_watch_csv: Optional[Path | str] = None,
    bibliographic_fallback: bool = True,
    openalex_fallback: bool = True,
    source: str = "<text>",
) -> Dict[str, Any]:
    """Extract references from text and verify them."""
    entries = extract_references(text, mode=mode)
    return verify_references(
        entries,
        client=client,
        retraction_watch_csv=retraction_watch_csv,
        bibliographic_fallback=bibliographic_fallback,
        openalex_fallback=openalex_fallback,
        source=source,
    )


class NoReferencesSectionError(ValueError):
    """A whole document was given without a References heading."""


_REF_FILE_STEMS = frozenset(
    {"references", "refs", "bibliography", "citations", "reference_list", "works_cited"}
)


def looks_like_reference_list_file(path: Path) -> bool:
    """True only for exact reference-list file names (substring matches are not trusted)."""
    if path.suffix.lower() not in (".txt", ".md"):
        return False
    stem = path.stem.lower()
    return stem in _REF_FILE_STEMS or stem.endswith(("_references", "_refs", "_bibliography"))


def has_references_heading(text: str) -> bool:
    """True if the text has a References / Bibliography / Works cited heading."""
    return _REF_HEADING_RE.search(text) is not None


_REF_HEADING_RE = re.compile(
    r"(?im)^(?:#{1,6}\s*|\*{1,2}\s*)?(?:references|bibliography|works\s+cited)(?:\s*\*{1,2})?\s*:?\s*$"
)


def verify_file(
    path: Path,
    *,
    mode: str = "auto",
    client: Optional[PoliteHttpClient] = None,
    retraction_watch_csv: Optional[Path | str] = None,
    bibliographic_fallback: bool = True,
    openalex_fallback: bool = True,
) -> Dict[str, Any]:
    """Verify references from a .txt, .md, .bib, or .pdf file."""
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        text = extract_text_from_pdf(p)
    else:
        text = p.read_text(encoding="utf-8", errors="replace")
    eff_mode = "bibtex" if (mode == "auto" and p.suffix.lower() == ".bib") else mode
    if eff_mode != "bibtex" and not looks_like_reference_list_file(p) and not has_references_heading(text):
        # Confidentiality: a whole manuscript without a References heading would
        # otherwise be split into body paragraphs and sent to search APIs.
        raise NoReferencesSectionError(
            f"{p.name}: no References/Bibliography heading found; pass a references-only "
            "file (e.g. references.txt or .bib) so manuscript body text is never sent"
        )
    return verify_text(
        text,
        mode=eff_mode,
        client=client,
        retraction_watch_csv=retraction_watch_csv,
        bibliographic_fallback=bibliographic_fallback,
        openalex_fallback=openalex_fallback,
        source=str(p),
    )


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format a verification report dict as a clean Markdown table + summary."""
    lines = [
        f"# SniffTest Reference Verification (`{report.get('source', '')}`)",
        "",
        "| # | Verdict | Score | Resolved ID | Citation | Notes / Flags |",
        "| ---: | --- | ---: | --- | --- | --- |",
    ]
    for item in report.get("results", []):
        idx = item["index"]
        verdict = item["verdict"]
        score = item.get("scores", {}).get("overall_score", 0.0)
        rid = item.get("resolved_id") or "—"
        snippet = norm_space(item["raw"])[:64].replace("|", "\\|")
        if len(norm_space(item["raw"])) > 64:
            snippet += "…"
        details = "; ".join(item.get("flags") or item.get("notes") or ["ok"]).replace("|", "\\|")
        lines.append(f"| {idx} | **{verdict}** | {score:.2f} | `{rid}` | {snippet} | {details} |")

    summary = report.get("summary", {})
    summary_bits = ", ".join(f"{k}={summary.get(k, 0)}" for k in ALL_VERDICTS)
    lines.extend(["", f"Total: {report.get('total', 0)} ({summary_bits})"])
    return "\n".join(lines)
