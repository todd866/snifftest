"""Metadata resolution via Crossref, arXiv, OpenAlex, and doi.org HEAD checks."""

from __future__ import annotations

import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..harvest.http import HttpClientError, PoliteHttpClient
from .extract import has_word, norm_space

CROSSREF_WORKS = "https://api.crossref.org/works"
ARXIV_QUERY = "https://export.arxiv.org/api/query"
OPENALEX_WORKS = "https://api.openalex.org/works"
DOI_RESOLVER = "https://doi.org/"

_ATOM_NS = "{http://www.w3.org/2005/Atom}"


@dataclass
class WorkMetadata:
    """Normalized bibliographic metadata returned by an authoritative registry."""

    title: str
    authors: List[str]  # family/surnames for comparison
    year: Optional[int] = None
    volume: Optional[str] = None
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    source: str = ""  # "crossref" | "arxiv" | "openalex"
    work_type: Optional[str] = None
    oa_url: Optional[str] = None
    is_retracted: bool = False
    raw_crossref: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "authors": self.authors[:12],
            "year": self.year,
            "volume": self.volume,
            "venue": self.venue,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "source": self.source,
            "oa_url": self.oa_url,
        }


def _parse_crossref_work(msg: Dict[str, Any]) -> WorkMetadata:
    authors: List[str] = []
    for a in msg.get("author") or []:
        if not isinstance(a, dict):
            continue
        fam = (a.get("family") or a.get("name") or "").strip()
        if fam:
            authors.append(fam)

    year: Optional[int] = None
    for key in ("published-print", "published-online", "published", "issued"):
        dp = (msg.get(key) or {}).get("date-parts", [[None]])
        if dp and dp[0] and dp[0][0]:
            try:
                year = int(dp[0][0])
                break
            except (TypeError, ValueError):
                pass

    raw_vol = str(msg.get("volume") or "").strip()
    vol = re.sub(r"^(?:volume|vol\.?)\s+", "", raw_vol, flags=re.I) or None
    titles = msg.get("title") or [""]
    containers = msg.get("container-title") or [""]

    return WorkMetadata(
        title=norm_space(str(titles[0])) if titles else "",
        authors=authors,
        year=year,
        volume=vol,
        venue=norm_space(str(containers[0])) if containers else "",
        doi=msg.get("DOI"),
        source="crossref",
        work_type=msg.get("type"),
        raw_crossref=msg,
    )


def _parse_openalex_work(work: Dict[str, Any]) -> WorkMetadata:
    authors: List[str] = []
    for auth in work.get("authorships") or []:
        display = ((auth.get("author") or {}).get("display_name") or "").strip()
        if display:
            authors.append(display.split()[-1])

    raw_doi = work.get("doi") or ""
    doi = raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "") or None
    year = work.get("publication_year")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None

    primary = work.get("primary_location") or {}
    source_obj = primary.get("source") or {}
    venue = norm_space(str(source_obj.get("display_name") or ""))
    biblio = work.get("biblio") or {}
    vol = str(biblio.get("volume") or "").strip() or None

    oa = work.get("open_access") or {}
    oa_url = oa.get("oa_url") if oa.get("is_oa") else None
    if not oa_url:
        best_oa = work.get("best_oa_location") or {}
        oa_url = best_oa.get("pdf_url") or best_oa.get("landing_page_url")

    return WorkMetadata(
        title=norm_space(str(work.get("title") or work.get("display_name") or "")),
        authors=authors,
        year=year,
        volume=vol,
        venue=venue,
        doi=doi,
        source="openalex",
        work_type=work.get("type"),
        oa_url=oa_url,
        is_retracted=bool(work.get("is_retracted", False)),
    )


def crossref_lookup_doi(doi: str, client: PoliteHttpClient) -> Optional[WorkMetadata]:
    """Resolve a DOI via Crossref ``/works/<doi>``. Returns ``None`` on 404."""
    url = f"{CROSSREF_WORKS}/{urllib.parse.quote(doi, safe='')}"
    resp = client.get(url)
    if resp.status == 404:
        return None
    if resp.status >= 400:
        raise HttpClientError(f"Crossref HTTP {resp.status} for DOI {doi}")
    data = json.loads(resp.body)
    msg = data.get("message")
    if not isinstance(msg, dict):
        return None
    return _parse_crossref_work(msg)


def doi_resolves(doi: str, client: PoliteHttpClient) -> bool:
    """HEAD ``https://doi.org/<doi>``. Returns False on 404/410 (dead DOI)."""
    url = DOI_RESOLVER + urllib.parse.quote(doi, safe="/")
    try:
        resp = client.head(url)
        return resp.status not in (404, 410)
    except HttpClientError:
        # Don't accuse a DOI of being fabricated on a transient network error.
        return True


def arxiv_lookup_id(arxiv_id: str, client: PoliteHttpClient) -> Optional[WorkMetadata]:
    """Resolve an arXiv identifier via the official Atom API."""
    clean_id = re.sub(r"v\d+$", "", arxiv_id.strip())
    resp = client.get(ARXIV_QUERY, params={"id_list": clean_id})
    if resp.status == 404:
        return None
    if resp.status >= 400:
        raise HttpClientError(f"arXiv HTTP {resp.status} for {clean_id}")

    try:
        root = ET.fromstring(resp.body)
    except ET.ParseError as exc:
        raise HttpClientError(f"Invalid arXiv XML for {clean_id}: {exc}") from exc

    entries = root.findall(f"{_ATOM_NS}entry")
    if not entries:
        return None
    entry = entries[0]
    title = norm_space(entry.findtext(f"{_ATOM_NS}title") or "")
    # arXiv returns a single synthetic error entry with title "Error" for invalid IDs.
    if not title or title.lower() == "error":
        return None

    authors: List[str] = []
    for auth in entry.findall(f"{_ATOM_NS}author"):
        name = norm_space(auth.findtext(f"{_ATOM_NS}name") or "")
        if name:
            authors.append(name.split()[-1])

    published = entry.findtext(f"{_ATOM_NS}published") or ""
    year_match = re.match(r"(\d{4})", published)
    year = int(year_match.group(1)) if year_match else None

    oa_url: Optional[str] = None
    for link in entry.findall(f"{_ATOM_NS}link"):
        if link.get("type") == "application/pdf":
            oa_url = link.get("href")
            break
    if not oa_url:
        oa_url = f"https://arxiv.org/pdf/{clean_id}.pdf"

    return WorkMetadata(
        title=title,
        authors=authors,
        year=year,
        volume=None,
        venue="arXiv",
        doi=None,
        arxiv_id=clean_id,
        source="arxiv",
        work_type="preprint",
        oa_url=oa_url,
    )


def openalex_lookup_doi(doi: str, client: PoliteHttpClient) -> Optional[WorkMetadata]:
    """Resolve a DOI via OpenAlex ``/works/https://doi.org/<doi>``."""
    url = f"{OPENALEX_WORKS}/https://doi.org/{urllib.parse.quote(doi, safe='/')}"
    resp = client.get(url)
    if resp.status == 404:
        return None
    if resp.status >= 400:
        raise HttpClientError(f"OpenAlex HTTP {resp.status} for DOI {doi}")
    data = json.loads(resp.body)
    if not isinstance(data, dict) or not data.get("id"):
        return None
    return _parse_openalex_work(data)


def _select_best_bib_candidate(
    candidates: List[WorkMetadata], entry: str
) -> Optional[WorkMetadata]:
    """Select the highest-confidence bibliographic candidate with anti-false-positive guards.

    Rejects book reviews, modern reprints with incompatible years, and weak title
    overlaps, while still catching fabricated author lists paired with a real
    journal paper (exact title + year + volume).
    """
    years = {int(y) for y in re.findall(r"\b((?:18|19|20)\d{2})\b", entry)}
    best: Optional[WorkMetadata] = None
    best_score = (-1, -1, 0.0, 0)

    for cand in candidates:
        if cand.work_type == "peer-review":
            continue
        twords = re.findall(r"[A-Za-z]{4,}", cand.title)
        n_twords = len(twords)
        if n_twords < 4:
            continue
        tcov = sum(has_word(w, entry) for w in twords) / n_twords
        auth_hit = int(bool(cand.authors and has_word(cand.authors[0], entry)))

        if auth_hit:
            if tcov < 0.65:
                continue
            if cand.year and years and not any(abs(y - cand.year) <= 2 for y in years):
                continue
        else:
            if n_twords < 5 or tcov < 0.80:
                continue
            if not (cand.year and years and cand.year in years):
                continue
            if not (
                cand.volume
                and re.search(r"\b" + re.escape(str(cand.volume)) + r"\b", entry)
            ):
                continue

        score = (int(tcov >= 0.85), auth_hit, round(tcov, 3), n_twords)
        if score > best_score:
            best, best_score = cand, score
    return best


def crossref_bibliographic_search(
    entry: str, client: PoliteHttpClient
) -> Optional[WorkMetadata]:
    """Search Crossref by bibliographic string for DOI-less reference entries."""
    clean = re.sub(r"^(?:\\?\[\d{1,4}\\?\]|\d{1,4}[.)])\s*", "", norm_space(entry))
    if len(clean) < 35:
        return None
    resp = client.get(
        CROSSREF_WORKS,
        params={"rows": "3", "query.bibliographic": clean[:300]},
    )
    if resp.status >= 400:
        raise HttpClientError(f"Crossref bibliographic search HTTP {resp.status}")
    items = json.loads(resp.body).get("message", {}).get("items", [])
    candidates = [_parse_crossref_work(item) for item in items if isinstance(item, dict)]
    return _select_best_bib_candidate(candidates, entry)


def openalex_bibliographic_search(
    entry: str, client: PoliteHttpClient
) -> Optional[WorkMetadata]:
    """Fallback bibliographic search via OpenAlex ``/works?search=...``."""
    clean = re.sub(r"^(?:\\?\[\d{1,4}\\?\]|\d{1,4}[.)])\s*", "", norm_space(entry))
    if len(clean) < 35:
        return None
    resp = client.get(
        OPENALEX_WORKS,
        params={"search": clean[:250], "per-page": "3"},
    )
    if resp.status >= 400:
        raise HttpClientError(f"OpenAlex search HTTP {resp.status}")
    results = json.loads(resp.body).get("results", [])
    candidates = [_parse_openalex_work(item) for item in results if isinstance(item, dict)]
    return _select_best_bib_candidate(candidates, entry)
