"""OpenAlex metadata-only discovery client."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Set

from ..http import HttpClientError, PoliteHttpClient
from ..models import HarvestRecord
from .base import DiscoverySource

OPENALEX_WORKS_URL = "https://api.openalex.org/works"

DEFAULT_SKIP_SOURCES: frozenset[str] = frozenset(
    {
        "zenodo",
        "ssrn",
        "osf preprints",
        "research square",
        "authorea",
        "preprints.org",
    }
)


def reconstruct_abstract(work: Dict[str, Any]) -> str:
    """Reconstruct plain abstract text from OpenAlex's ``abstract_inverted_index``."""
    inverted = work.get("abstract_inverted_index")
    if not isinstance(inverted, dict) or not inverted:
        return ""
    word_positions: List[tuple[int, str]] = []
    for word, positions in inverted.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            try:
                word_positions.append((int(pos), str(word)))
            except (TypeError, ValueError):
                continue
    word_positions.sort(key=lambda pair: pair[0])
    return " ".join(w for _, w in word_positions)


class OpenAlexSource(DiscoverySource):
    """Discover scholarly metadata via the open OpenAlex Works API."""

    def __init__(
        self,
        client: PoliteHttpClient,
        *,
        skip_sources: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__(client)
        self.skip_sources: Set[str] = (
            {s.lower() for s in skip_sources}
            if skip_sources is not None
            else set()
        )

    @property
    def name(self) -> str:
        return "openalex"

    def _is_skipped_source(self, work: Dict[str, Any]) -> bool:
        if not self.skip_sources:
            return False
        primary = work.get("primary_location") or {}
        source_obj = primary.get("source") or {}
        display = (source_obj.get("display_name") or "").lower()
        return any(skip in display for skip in self.skip_sources)

    def _parse_work(self, work: Dict[str, Any], query: str) -> Optional[HarvestRecord]:
        openalex_url = str(work.get("id") or "")
        openalex_id = openalex_url.rstrip("/").split("/")[-1] if openalex_url else ""
        raw_doi = work.get("doi") or ""
        doi = (
            raw_doi.replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
            or None
        )
        title = str(work.get("title") or work.get("display_name") or "").strip()
        if not title:
            return None

        authors: List[str] = []
        for auth in work.get("authorships") or []:
            display = ((auth.get("author") or {}).get("display_name") or "").strip()
            if display:
                authors.append(display)

        year = work.get("publication_year")
        try:
            year = int(year) if year is not None else None
        except (TypeError, ValueError):
            year = None

        pub_date = work.get("publication_date")
        primary = work.get("primary_location") or {}
        venue = str(((primary.get("source") or {}).get("display_name")) or "").strip()

        oa = work.get("open_access") or {}
        is_oa = bool(oa.get("is_oa", False))
        oa_url = oa.get("oa_url") if is_oa else None
        best_oa = work.get("best_oa_location") or {}
        if not oa_url and isinstance(best_oa, dict):
            oa_url = best_oa.get("pdf_url") or best_oa.get("landing_page_url")
            if oa_url:
                is_oa = True

        arxiv_id: Optional[str] = None
        if doi and doi.lower().startswith("10.48550/arxiv."):
            arxiv_id = doi.split("arxiv.", 1)[-1] if "arxiv." in doi.lower() else None

        citations = work.get("cited_by_count")
        try:
            citation_count = int(citations) if citations is not None else None
        except (TypeError, ValueError):
            citation_count = None

        record_id = f"doi:{doi}" if doi else f"openalex:{openalex_id or title[:32]}"
        return HarvestRecord(
            id=record_id,
            title=title,
            authors=authors,
            year=year,
            published_date=str(pub_date) if pub_date else None,
            venue=venue,
            doi=doi,
            arxiv_id=arxiv_id,
            abstract=reconstruct_abstract(work),
            source=self.name,
            source_url=openalex_url,
            oa_url=str(oa_url) if oa_url else None,
            is_oa=is_oa,
            citation_count=citation_count,
            matched_queries=[query] if query else [],
        )

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[HarvestRecord]:
        params: Dict[str, Any] = {
            "search": query,
            "per-page": str(min(max(1, max_results), 50)),
        }
        filters: List[str] = []
        if from_date:
            filters.append(f"from_publication_date:{from_date}")
        if to_date:
            filters.append(f"to_publication_date:{to_date}")
        if filters:
            params["filter"] = ",".join(filters)

        resp = self.client.get(OPENALEX_WORKS_URL, params=params)
        if resp.status >= 400:
            raise HttpClientError(f"OpenAlex search HTTP {resp.status}")
        data = json.loads(resp.body)
        records: List[HarvestRecord] = []
        for work in data.get("results") or []:
            if not isinstance(work, dict) or self._is_skipped_source(work):
                continue
            rec = self._parse_work(work, query)
            if rec is not None:
                records.append(rec)
            if len(records) >= max_results:
                break
        return records
