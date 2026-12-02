"""Reference-list extraction from plain text, Markdown, pdftotext output, and BibTeX.

Confidentiality rule: when given a full document, extraction isolates the
trailing References / Bibliography section so document body text is never
forwarded to any external bibliographic API.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class ExtractedReference:
    """A single reference entry extracted from text or BibTeX."""

    index: int
    raw: str
    style: str = "plain"  # numbered | author-year | bibtex | plain
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    year_hints: List[int] = field(default_factory=list)
    cite_key: Optional[str] = None
    malformed: bool = False
    malformed_reason: Optional[str] = None


def deaccent(text: str) -> str:
    """Strip Unicode combining diacritics for accent-insensitive comparison."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def norm_space(text: str) -> str:
    """Collapse internal whitespace and strip surrounding whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def has_word(word: str, text: str) -> bool:
    """Return True if ``word`` occurs as a whole word in ``text`` (case/accent-insensitive)."""
    if not word:
        return False
    return (
        re.search(r"\b" + re.escape(deaccent(word)) + r"\b", deaccent(text), re.I)
        is not None
    )


def find_doi(text: str) -> Optional[str]:
    """Extract the first DOI from a reference string, handling PDF line-wrap artifacts."""
    cleaned = text.replace("%09", "")
    cleaned = re.sub(r"doi\.\s+org/\s*", "doi.org/", cleaned, flags=re.I)

    m_url = re.search(r"doi\.org/(10\.\d{4,9}/\S*(?:\s+\S+)?)", cleaned, re.I)
    if m_url:
        raw = m_url.group(1).strip()
        parts = raw.split()
        if len(parts) == 2 and (
            parts[0].endswith(("-", "/", ".", "_"))
            or (
                re.fullmatch(r"[0-9A-Za-z._/-]{1,24}\.?", parts[1])
                and not re.match(
                    r"^(?:URL|https?://|Accessed|Retrieved|In:|pp\.)",
                    parts[1],
                    re.I,
                )
            )
        ):
            if parts[0].endswith(("-", "/", ".", "_")) or re.fullmatch(
                r"\d+[A-Za-z0-9._-]*\.?", parts[1]
            ):
                return _trim_doi(parts[0] + parts[1])
        if parts and parts[0].endswith("/") and len(parts) < 2:
            return None
        return _trim_doi(parts[0])

    # Join a single line-wrap space immediately following a DOI slash or hyphen
    joined = re.sub(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]*[/-])\s+([A-Za-z0-9])", r"\1\2", cleaned)
    for cand in (cleaned, joined):
        m = re.search(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", cand)
        if m:
            return _trim_doi(m.group(0))
    return None


def _trim_doi(doi: str) -> str:
    """Trim trailing punctuation from an extracted DOI while keeping balanced parentheses."""
    s = doi.strip()
    while s and s[-1] in ".,;>]":
        s = s[:-1]
    while s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1]
    return s


def find_arxiv(text: str) -> Optional[str]:
    """Extract an arXiv identifier (modern YYMM.NNNNN[vN] or legacy archive/NNNNNNN)."""
    patterns = (
        r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)",
        r"10\.48550/arxiv\.(\d{4}\.\d{4,5}(?:v\d+)?)",
        r"arxiv[.:]?\s*(\d{4}\.\d{4,5}(?:v\d+)?)",
        r"arxiv\.org/(?:abs|pdf)/([a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)",
        r"arxiv[.:]?\s*([a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)",
    )
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            return m.group(1)
    return None


def extract_years(text: str) -> List[int]:
    """Extract plausible publication years (1800-2099), ignoring arXiv IDs."""
    scrubbed = re.sub(
        r"(?:arxiv(?:\.org/(?:abs|pdf)/|[.:]?\s*)|10\.48550/arxiv\.)\d{4}\.\d{4,5}(?:v\d+)?",
        "",
        text,
        flags=re.I,
    )
    return sorted({int(y) for y in re.findall(r"\b((?:18|19|20)\d{2})\b", scrubbed)})


def _detect_style(entry: str) -> str:
    if re.match(r"^(?:\[\d{1,4}\]|\d{1,4}[.)])\s+", entry):
        return "numbered"
    if re.match(
        r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+(?:,\s+[A-ZÀ-ÖØ-Þ]|\s+[A-Z]{1,3}(?:,|\s+\()).*?\((?:18|19|20)\d{2}",
        entry,
    ):
        return "author-year"
    return "plain"


def _isolate_references_section(text: str) -> str:
    """Return text after the last References / Bibliography heading, if present."""
    heading_re = re.compile(
        r"(?im)^(?:#{1,6}\s*|\*{1,2}\s*)?(?:references|bibliography|works\s+cited)(?:\s*\*{1,2})?\s*:?\s*$"
    )
    matches = list(heading_re.finditer(text))
    return text[matches[-1].end() :] if matches else text


def extract_entries(text: str) -> List[str]:
    """Extract individual reference strings from a document or bibliography block.

    Supports paragraph-separated lists, numbered lists (``[1]`` / ``1.`` / ``1)``),
    author-year bibliographies (APA / Springer), and wrapped ``pdftotext`` dumps
    with page numbers, form feeds, and glued DOI boundaries.
    """
    body = _isolate_references_section(text)
    chunks = re.split(r"\n\s*\n", body)
    paragraph_entries = [norm_space(c) for c in chunks if len(norm_space(c)) > 40]

    doi_or_year_hits = max(
        len(re.findall(r"10\.\d{4,9}/", body)),
        len(re.findall(r"\((?:18|19|20)\d{2}[a-z]?\)", body)),
        len(re.findall(r"(?m)^\s*(?:\[\d{1,4}\]|\d{1,4}[.)])\s+", body)),
    )
    if len(paragraph_entries) > 1 and (doi_or_year_hits <= len(paragraph_entries) * 1.5):
        return paragraph_entries

    # Split accidentally glued "DOI: 10.xxxx/yyySurname, A. (YYYY)" boundaries.
    body_clean = re.sub(
        r"(10\.\d{4,9}/\S*?[0-9a-z])([A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+,\s+[A-ZÀ-ÖØ-Þ]\..{0,180}?\((?:18|19|20)\d{2})",
        r"\1\n\2",
        body,
    )

    clean_lines: List[str] = []
    for raw_line in body_clean.splitlines():
        line = raw_line.strip().lstrip("\f").strip()
        line = re.sub(r"^\\\[(\d{1,4})\\\]", r"[\1]", line)
        if not line or re.fullmatch(r"\d{1,4}", line):
            continue
        clean_lines.append(line)

    # First check for explicit numbered starts ([1], 1., 1))
    numbered_re = re.compile(r"^(?:\[\d{1,4}\]|\d{1,4}[.)])\s+")
    numbered_hits = sum(1 for ln in clean_lines if numbered_re.match(ln))
    if numbered_hits >= 2:
        numbered_entries: List[str] = []
        cur_num: List[str] = []
        for ln in clean_lines:
            if numbered_re.match(ln):
                if cur_num:
                    entry = _join_wrapped_lines(cur_num)
                    if len(entry) > 25:
                        numbered_entries.append(entry)
                cur_num = [ln]
            elif cur_num:
                cur_num.append(ln)
        if cur_num:
            entry = _join_wrapped_lines(cur_num)
            if len(entry) > 25:
                numbered_entries.append(entry)
        if len(numbered_entries) >= len(paragraph_entries):
            return numbered_entries

    # Author-year multi-line recovery (APA & Springer styles) with continuation guard
    ay_head_re = re.compile(
        r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+(?:,\s+[A-ZÀ-ÖØ-Þ]|\s+[A-Z]{1,3}(?:,| \(|\b)).{0,240}?\((?:18|19|20)\d{2}(?:[a-z]|/(?:18|19|20)\d{2})?\)",
        flags=re.S,
    )
    continuation_tail_re = re.compile(
        r"(?:[,;:–—&-]|(?:\.\s*){3}|…|\band)\s*$", flags=re.I
    )
    ay_entries: List[str] = []
    cur_ay: List[str] = []
    for idx, line in enumerate(clean_lines):
        lookahead = "\n".join(clean_lines[idx : idx + 4])
        prev_continues = bool(cur_ay and continuation_tail_re.search(cur_ay[-1]))
        if ay_head_re.match(lookahead) and not prev_continues:
            if cur_ay:
                entry = _join_wrapped_lines(cur_ay)
                if len(entry) > 40:
                    ay_entries.append(entry)
            cur_ay = [line]
        else:
            cur_ay.append(line)
    if cur_ay:
        entry = _join_wrapped_lines(cur_ay)
        if len(entry) > 40:
            ay_entries.append(entry)
    if len(ay_entries) > len(paragraph_entries):
        return ay_entries

    # Generic fallback starter heuristic
    start_re = re.compile(
        r"^(?:\[\d{1,4}\]\s+|\d{1,4}[.)]\s+|[A-ZÀ-ÖØ-Þ][^\n]{0,220}\((?:18|19|20)\d{2}[a-z]?\)[\.\s])"
    )
    author_start_re = re.compile(r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’.-]+,\s+[A-ZÀ-ÖØ-Þ]")
    recovered: List[str] = []
    current: List[str] = []
    for line in clean_lines:
        if start_re.match(line) or author_start_re.match(line):
            if current:
                entry = _join_wrapped_lines(current)
                if len(entry) > 40:
                    recovered.append(entry)
            current = [line]
        elif current:
            current.append(line)
    if current:
        entry = _join_wrapped_lines(current)
        if len(entry) > 40:
            recovered.append(entry)

    return recovered if len(recovered) > len(paragraph_entries) else (paragraph_entries or recovered)


def _join_wrapped_lines(lines: List[str]) -> str:
    """Join wrapped lines while preserving DOI hyphens and joining simple text cleanly."""
    return norm_space(" ".join(lines))


def _extract_braced_body(text: str, start: int) -> Optional[str]:
    brace_pos = text.find("{", start)
    if brace_pos == -1:
        return None
    depth = 0
    for i in range(brace_pos, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[brace_pos + 1 : i]
    return None


def _clean_bib_val(val: str) -> str:
    s = val.strip().rstrip(",").strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1]
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\{([^}]*)\}", r"\1", s)
    return norm_space(s)


def _parse_bib_fields(body: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    # Skip cite key up to first comma
    comma = body.find(",")
    if comma == -1:
        return fields
    rest = body[comma + 1 :]
    pos = 0
    n = len(rest)
    while pos < n:
        m = re.match(r"[\s,]*([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*", rest[pos:])
        if not m:
            pos += 1
            continue
        key = m.group(1).lower()
        pos += m.end()
        if pos >= n:
            break
        ch = rest[pos]
        if ch == "{":
            depth = 0
            start = pos
            while pos < n:
                if rest[pos] == "{":
                    depth += 1
                elif rest[pos] == "}":
                    depth -= 1
                    if depth == 0:
                        pos += 1
                        break
                pos += 1
            fields[key] = _clean_bib_val(rest[start:pos])
        elif ch == '"':
            start = pos
            pos += 1
            while pos < n:
                if rest[pos] == '"' and rest[pos - 1] != "\\":
                    pos += 1
                    break
                pos += 1
            fields[key] = _clean_bib_val(rest[start:pos])
        else:
            start = pos
            while pos < n and rest[pos] not in ",\n\r":
                pos += 1
            fields[key] = _clean_bib_val(rest[start:pos])
    return fields


def extract_bibtex_references(text: str) -> List[ExtractedReference]:
    """Parse BibTeX entries into :class:`ExtractedReference` objects."""
    refs: List[ExtractedReference] = []
    for idx, match in enumerate(re.finditer(r"@(\w+)\s*\{([^,\s]+)\s*,", text), start=1):
        entry_type = match.group(1).lower()
        if entry_type in ("comment", "preamble", "string"):
            continue
        cite_key = match.group(2).strip()
        body = _extract_braced_body(text, match.start())
        if body is None:
            refs.append(
                ExtractedReference(
                    index=idx,
                    raw=text[match.start() : match.start() + 120].strip(),
                    style="bibtex",
                    cite_key=cite_key,
                    malformed=True,
                    malformed_reason="unclosed BibTeX braces",
                )
            )
            continue
        fields = _parse_bib_fields(body)
        parts = [
            fields.get("author", ""),
            f"({fields['year']})" if fields.get("year") else "",
            fields.get("title", ""),
            fields.get("journal") or fields.get("booktitle") or "",
            f"vol. {fields['volume']}" if fields.get("volume") else "",
            f"doi:{fields['doi']}" if fields.get("doi") else "",
            f"arXiv:{fields['eprint']}" if fields.get("eprint") else "",
        ]
        raw = norm_space(". ".join(p for p in parts if p))
        doi = find_doi(fields.get("doi", "") or fields.get("url", "") or raw)
        arxiv_id = find_arxiv(
            f"arXiv:{fields['eprint']}"
            if fields.get("eprint") and "arxiv" in fields.get("archiveprefix", "arxiv").lower()
            else (fields.get("note", "") + " " + fields.get("url", "") + " " + raw)
        )
        years = extract_years(fields.get("year", "") or raw)
        malformed = len(raw) < 15 and not doi and not arxiv_id
        refs.append(
            ExtractedReference(
                index=idx,
                raw=raw,
                style="bibtex",
                doi=doi,
                arxiv_id=arxiv_id,
                year_hints=years,
                cite_key=cite_key,
                malformed=malformed,
                malformed_reason="empty or incomplete BibTeX entry" if malformed else None,
            )
        )
    return refs


def _assess_malformed(raw: str, doi: Optional[str], arxiv_id: Optional[str]) -> Optional[str]:
    """Return a reason string if a reference line is clearly malformed/unverifiable."""
    stripped = norm_space(raw)
    if not stripped:
        return "empty reference entry"
    if doi or arxiv_id:
        return None
    alpha_words = re.findall(r"[A-Za-z]{2,}", deaccent(stripped))
    if len(stripped) < 18 or len(alpha_words) < 3:
        return "reference too short or missing bibliographic fields"
    return None


def extract_references(text: str, *, mode: str = "auto") -> List[ExtractedReference]:
    """Extract references from text, Markdown, pdftotext output, or BibTeX.

    Args:
        text: Input text.
        mode: ``"auto"``, ``"document"``, ``"lines"``, or ``"bibtex"``.
    """
    if mode == "bibtex" or (
        mode == "auto" and bool(re.search(r"(?m)^\s*@(?:article|inproceedings|book|misc|phdthesis|incollection)\s*\{", text))
    ):
        return extract_bibtex_references(text)

    if mode == "lines":
        raw_entries = [norm_space(line) for line in text.splitlines() if norm_space(line)]
    else:
        raw_entries = extract_entries(text)

    results: List[ExtractedReference] = []
    for idx, raw in enumerate(raw_entries, start=1):
        doi = find_doi(raw)
        arxiv_id = find_arxiv(raw)
        reason = _assess_malformed(raw, doi, arxiv_id)
        results.append(
            ExtractedReference(
                index=idx,
                raw=raw,
                style=_detect_style(raw),
                doi=doi,
                arxiv_id=arxiv_id,
                year_hints=extract_years(raw),
                malformed=reason is not None,
                malformed_reason=reason,
            )
        )
    return results


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file via ``pdftotext`` (poppler) without Python PDF deps."""
    exe = shutil.which("pdftotext")
    if not exe:
        raise RuntimeError(
            "pdftotext (poppler) is required to extract references directly from PDF files"
        )
    proc = subprocess.run(
        [exe, "-raw", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftotext failed on {pdf_path}: {proc.stderr.strip()}")
    return proc.stdout
