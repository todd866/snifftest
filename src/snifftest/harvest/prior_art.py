"""Prior-art candidate discovery and ranking for known-method equivalence checks.

Given a plain-text, Markdown, or JSON query file describing method keywords
and/or equations in plain text, builds concise de-identified search queries
(never forwarding body text), gathers OA metadata from OpenAlex / arXiv /
Semantic Scholar, and ranks candidate prior work by methodological overlap.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .corpus import harvest_queries, write_jsonl
from .http import PoliteHttpClient
from .models import HarvestRecord
from .sources import DEFAULT_SOURCES

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "defined",
        "does", "each", "equation", "for", "from", "given", "has", "have",
        "in", "into", "is", "it", "its", "keywords", "let", "method", "model",
        "new", "not", "of", "on", "or", "our", "paper", "proposed", "query",
        "queries", "set", "shows", "such", "that", "the", "their", "then",
        "this", "to", "under", "using", "via", "we", "where", "which", "with",
    }
)

_MATH_TOKEN_EXPANSIONS: Dict[str, str] = {
    "\\ell_2": "L2 regularization",
    "\\ell_1": "L1 regularization",
    "l2": "L2",
    "l1": "L1",
    "\\nabla": "gradient",
    "\\sigma": "variance",
    "\\lambda": "regularization",
    "\\arg\\min": "optimization",
    "\\argmin": "optimization",
    "\\max": "maximization",
    "\\sum": "summation",
    "kl": "Kullback-Leibler divergence",
    "svd": "singular value decomposition",
    "pca": "principal component analysis",
    "svm": "support vector machine",
    "sgd": "stochastic gradient descent",
    "mcmc": "Markov chain Monte Carlo",
    "fdr": "false discovery rate",
    "auc": "area under curve",
}


@dataclass
class PriorArtQuery:
    """Structured query specification parsed from a query file."""

    search_queries: List[str]
    keywords: List[str]
    equation_terms: List[str] = field(default_factory=list)
    exclude_terms: List[str] = field(default_factory=list)
    source: str = ""


def _normalize_math_text(text: str) -> str:
    """Convert common LaTeX / plain-text math notation into searchable terms."""
    out = text
    for sym, expansion in _MATH_TOKEN_EXPANSIONS.items():
        if sym.startswith("\\"):
            out = out.replace(sym, f" {expansion} ")
    out = re.sub(r"\\[a-zA-Z]+", " ", out)
    out = re.sub(r"[$^{}()\[\]=+*/<>|~`]", " ", out)
    return re.sub(r"\s+", " ", out).strip()


def _extract_tokens(text: str) -> List[str]:
    norm = _normalize_math_text(text).lower()
    raw = re.findall(r"[a-z0-9][a-z0-9_-]{1,}", norm)
    tokens: List[str] = []
    for tok in raw:
        if tok in _STOPWORDS or tok.isdigit():
            continue
        if len(tok) < 2:
            continue
        tokens.append(tok)
    return tokens


def _unique_preserve(items: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        clean = re.sub(r"\s+", " ", item).strip()
        key = clean.lower()
        if clean and key not in seen:
            seen.add(key)
            out.append(clean)
    return out


def parse_query_text(text: str, *, source: str = "<text>") -> PriorArtQuery:
    """Parse a plain-text, Markdown, or JSON prior-art query specification.

    Accepted plain-text formats:
    - Keyed sections/lines: ``query: ...``, ``keywords: a, b, c``,
      ``equation: ...``, ``method: ...``, ``exclude: ...``
    - Markdown headings / bullet lists describing method keywords and equations
    - Unstructured short plain-text description (salient terms extracted into
      concise search queries <= 120 chars; body paragraphs are never sent verbatim).
    """
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                raw_queries = [str(q) for q in (data.get("queries") or []) if str(q).strip()]
                raw_kw = [str(k) for k in (data.get("keywords") or []) if str(k).strip()]
                raw_eq = [str(e) for e in (data.get("equations") or []) if str(e).strip()]
                raw_ex = [str(x) for x in (data.get("exclude") or []) if str(x).strip()]
                eq_terms = _unique_preserve(
                    [t for eq in raw_eq for t in _extract_tokens(eq)]
                )
                kw_list = _unique_preserve(raw_kw or eq_terms)
                if not raw_queries:
                    raw_queries = _synthesize_search_queries(kw_list, eq_terms)
                return PriorArtQuery(
                    search_queries=[q[:120] for q in _unique_preserve(raw_queries)[:6]],
                    keywords=kw_list,
                    equation_terms=eq_terms,
                    exclude_terms=_unique_preserve(raw_ex),
                    source=source,
                )
        except json.JSONDecodeError:
            pass

    explicit_queries: List[str] = []
    keywords: List[str] = []
    equation_lines: List[str] = []
    exclude_terms: List[str] = []
    free_lines: List[str] = []

    current_section: Optional[str] = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") and not re.match(r"^#+\s*(?:query|queries|keyword|keywords|method|equation|equations|exclude)", line, re.I):
            continue
        # Markdown section header
        sec_m = re.match(r"^#+\s*(query|queries|keywords?|methods?|equations?|exclude)\b", line, re.I)
        if sec_m:
            current_section = sec_m.group(1).lower().rstrip("s")
            continue

        # Key: value line
        kv_m = re.match(r"^(?:[-*]\s+)?(query|queries|keywords?|methods?|equations?|exclude)\s*:\s*(.+)$", line, re.I)
        if kv_m:
            key = kv_m.group(1).lower().rstrip("s")
            val = kv_m.group(2).strip()
            if key == "query":
                explicit_queries.append(val)
            elif key in ("keyword", "method"):
                parts = [p.strip() for p in re.split(r"[,;]", val) if p.strip()]
                keywords.extend(parts)
            elif key == "equation":
                equation_lines.append(val)
            elif key == "exclude":
                parts = [p.strip() for p in re.split(r"[,;]", val) if p.strip()]
                exclude_terms.extend(parts)
            continue

        bullet_val = re.sub(r"^[-*•]\s+", "", line).strip()
        if current_section == "query":
            explicit_queries.append(bullet_val)
        elif current_section in ("keyword", "method"):
            keywords.extend([p.strip() for p in re.split(r"[,;]", bullet_val) if p.strip()])
        elif current_section == "equation":
            equation_lines.append(bullet_val)
        elif current_section == "exclude":
            exclude_terms.extend([p.strip() for p in re.split(r"[,;]", bullet_val) if p.strip()])
        else:
            free_lines.append(bullet_val)

    eq_terms: List[str] = []
    for eq in equation_lines:
        eq_terms.extend(_extract_tokens(eq))
    for fl in free_lines:
        # Lines containing math operators/LaTeX count as equation descriptions too
        if re.search(r"[=∑∇λσ]|\\[a-zA-Z]+", fl):
            eq_terms.extend(_extract_tokens(fl))
        else:
            keywords.extend([p.strip() for p in re.split(r"[,;]", fl) if p.strip() and len(p.strip()) <= 80])

    # Expand abbreviated math terms into keywords as well
    all_kw = _unique_preserve(keywords)
    all_eq = _unique_preserve(eq_terms)
    if not all_kw:
        all_kw = _unique_preserve(
            [tok for ln in free_lines for tok in _extract_tokens(ln)] + all_eq
        )

    queries = _unique_preserve(explicit_queries)
    if not queries:
        queries = _synthesize_search_queries(all_kw, all_eq)

    return PriorArtQuery(
        search_queries=[q[:120] for q in queries[:6]],
        keywords=all_kw,
        equation_terms=all_eq,
        exclude_terms=_unique_preserve(exclude_terms),
        source=source,
    )


def _synthesize_search_queries(keywords: Sequence[str], eq_terms: Sequence[str]) -> List[str]:
    """Synthesize 1-3 short, de-identified search queries from keywords & equation terms."""
    phrases = [k for k in keywords if len(k.split()) >= 2 and len(k) <= 70]
    singles = [k for k in keywords if len(k.split()) == 1]
    queries: List[str] = []

    if phrases:
        queries.append(phrases[0])
        if len(phrases) >= 2:
            queries.append(phrases[1])
    if singles or eq_terms:
        combined = _unique_preserve(list(singles[:4]) + list(eq_terms[:4]))[:6]
        if combined:
            queries.append(" ".join(combined))
    if not queries and keywords:
        queries.append(" ".join(keywords[:5]))
    return _unique_preserve(queries)


def parse_query_file(path: Path) -> PriorArtQuery:
    """Read and parse a prior-art query file from disk."""
    p = Path(path)
    return parse_query_text(p.read_text(encoding="utf-8", errors="replace"), source=str(p))


def rank_prior_art(
    records: Sequence[HarvestRecord],
    query: PriorArtQuery,
    *,
    top_k: int = 15,
) -> List[Dict[str, Any]]:
    """Deterministically rank candidate prior work by keyword and equation overlap."""
    target_phrases = [p.lower() for p in query.keywords if len(p.split()) >= 2]
    target_tokens = _unique_preserve(
        [t for k in query.keywords for t in _extract_tokens(k)] + list(query.equation_terms)
    )
    target_tokens_l = [t.lower() for t in target_tokens]
    exclude_l = [e.lower() for e in query.exclude_terms]

    scored: List[tuple[float, HarvestRecord, List[str]]] = []

    for rec in records:
        title_l = rec.title.lower()
        abstract_l = rec.abstract.lower()
        haystack = f"{title_l} {abstract_l}"

        matched: List[str] = []
        title_hits = 0.0
        abstract_hits = 0.0
        phrase_bonus = 0.0

        for phrase in target_phrases:
            if phrase in title_l:
                phrase_bonus += 2.0
                matched.append(phrase)
            elif phrase in abstract_l:
                phrase_bonus += 1.0
                matched.append(phrase)

        for tok in target_tokens_l:
            pat = r"\b" + re.escape(tok) + r"\b"
            in_title = bool(re.search(pat, title_l))
            count_abs = len(re.findall(pat, abstract_l))
            if in_title:
                title_hits += 1.0
                if tok not in matched:
                    matched.append(tok)
            if count_abs > 0:
                # BM25-like saturation on abstract term frequency
                abstract_hits += count_abs / (count_abs + 1.5)
                if tok not in matched:
                    matched.append(tok)

        denom = max(1, len(target_tokens_l))
        token_score = (1.8 * title_hits + 1.0 * abstract_hits) / denom
        raw_score = token_score + 0.35 * phrase_bonus

        # Modest citation prior (only breaks ties / lifts canonical methods when relevant)
        if raw_score > 0 and rec.citation_count is not None and rec.citation_count > 0:
            raw_score += min(0.25, 0.03 * math.log1p(rec.citation_count))

        # Apply exclusion penalty
        for ex in exclude_l:
            if ex in haystack:
                raw_score -= 0.75

        scored.append((max(0.0, raw_score), rec, _unique_preserve(matched)))

    # Deterministic tie-breaking: score desc, citations desc, earlier year asc, title asc
    scored.sort(
        key=lambda item: (
            -round(item[0], 6),
            -(item[1].citation_count or 0),
            item[1].year if item[1].year is not None else 9999,
            item[1].title.lower(),
        )
    )

    ranked: List[Dict[str, Any]] = []
    for rank_idx, (score, rec, matched) in enumerate(scored[:top_k], start=1):
        snippet = rec.abstract[:220] + ("…" if len(rec.abstract) > 220 else "")
        ranked.append(
            {
                "rank": rank_idx,
                "score": round(score, 4),
                "title": rec.title,
                "year": rec.year,
                "doi": rec.doi,
                "arxiv_id": rec.arxiv_id,
                "oa_url": rec.oa_url,
                "is_oa": bool(rec.is_oa or rec.oa_url),
                "authors": rec.authors[:8],
                "venue": rec.venue,
                "source": rec.source,
                "citation_count": rec.citation_count,
                "matched_terms": matched,
                "abstract_snippet": snippet,
            }
        )
    return ranked


def run_prior_art(
    query_file: Path,
    *,
    sources: Sequence[str] = DEFAULT_SOURCES,
    max_results: int = 20,
    top_k: int = 15,
    client: Optional[PoliteHttpClient] = None,
    corpus_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """End-to-end metadata-only prior-art search and ranking from ``query_file``."""
    parsed = parse_query_file(query_file)
    records, warnings = harvest_queries(
        parsed.search_queries,
        sources=sources,
        max_results=max_results,
        client=client,
    )
    if corpus_out is not None:
        write_jsonl(records, corpus_out)
    candidates = rank_prior_art(records, parsed, top_k=top_k)

    return {
        "schema": "snifftest-prior-art/1",
        "query_file": str(query_file),
        "search_queries": parsed.search_queries,
        "keywords": parsed.keywords,
        "equation_terms": parsed.equation_terms,
        "total_harvested": len(records),
        "candidates": candidates,
        "warnings": warnings,
    }


def format_prior_art_markdown(report: Dict[str, Any]) -> str:
    """Format ranked prior-art candidates as a Markdown table."""
    lines = [
        f"# SniffTest Prior-Art Candidates (`{report.get('query_file', '')}`)",
        "",
        "Search queries: " + ", ".join(f"`{q}`" for q in report.get("search_queries", [])),
        "",
        "| Rank | Score | Year | Title | DOI | OA URL | Matched Terms |",
        "| ---: | ---: | ---: | --- | --- | --- | --- |",
    ]
    for cand in report.get("candidates", []):
        yr = str(cand["year"]) if cand.get("year") is not None else "—"
        title = str(cand["title"])[:64].replace("|", "\\|")
        if len(str(cand["title"])) > 64:
            title += "…"
        doi = cand.get("doi") or (f"arXiv:{cand['arxiv_id']}" if cand.get("arxiv_id") else "—")
        oa = f"[OA]({cand['oa_url']})" if cand.get("oa_url") else "—"
        terms = ", ".join(cand.get("matched_terms", [])[:5]).replace("|", "\\|") or "—"
        lines.append(
            f"| {cand['rank']} | {cand['score']:.3f} | {yr} | {title} | `{doi}` | {oa} | {terms} |"
        )
    lines.extend(
        [
            "",
            f"Harvested {report.get('total_harvested', 0)} unique works; showing top {len(report.get('candidates', []))}.",
        ]
    )
    return "\n".join(lines)
