"""Semantic Scholar Graph v1 metadata-only discovery client."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..http import HttpClientError, PoliteHttpClient
from ..models import HarvestRecord
from .base import DiscoverySource

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = (
    "paperId,title,authors,abstract,year,publicationDate,venue,"
    "citationCount,openAccessPdf,externalIds,url"
)


class SemanticScholarSource(DiscoverySource):
    """Discover scholarly metadata via Semantic Scholar's public Graph v1 API."""

    def __init__(self, client: PoliteHttpClient) -> None:
        super().__init__(client)

    @property
    def name(self) -> str:
        return "semantic_scholar"

    def _parse_paper(self, item: Dict[str, Any], query: str) -> Optional[HarvestRecord]:
        title = str(item.get("title") or "").strip()
        paper_id = str(item.get("paperId") or "").strip()
        if not title or not paper_id:
            return None

        ext = item.get("externalIds") or {}
        doi = ext.get("DOI") if isinstance(ext, dict) else None
        arxiv_id = ext.get("ArXiv") if isinstance(ext, dict) else None

        authors = [
            str(a.get("name") or "").strip()
            for a in (item.get("authors") or [])
            if isinstance(a, dict) and a.get("name")
        ]

        year = item.get("year")
        try:
            year = int(year) if year is not None else None
        except (TypeError, ValueError):
            year = None

        oa_pdf = item.get("openAccessPdf")
        oa_url = oa_pdf.get("url") if isinstance(oa_pdf, dict) else None
        if not oa_url and arxiv_id:
            oa_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        citations = item.get("citationCount")
        try:
            citation_count = int(citations) if citations is not None else None
        except (TypeError, ValueError):
            citation_count = None

        canonical_id = (
            f"doi:{doi}"
            if doi
            else (f"arXiv:{arxiv_id}" if arxiv_id else f"s2:{paper_id}")
        )
        return HarvestRecord(
            id=canonical_id,
            title=title,
            authors=authors,
            year=year,
            published_date=item.get("publicationDate"),
            venue=str(item.get("venue") or "").strip(),
            doi=str(doi) if doi else None,
            arxiv_id=str(arxiv_id) if arxiv_id else None,
            abstract=str(item.get("abstract") or "").strip(),
            source=self.name,
            source_url=str(item.get("url") or ""),
            oa_url=str(oa_url) if oa_url else None,
            is_oa=bool(oa_url),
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
        resp = self.client.get(
            S2_SEARCH_URL,
            params={
                "query": query,
                "limit": str(min(max(1, max_results), 50)),
                "fields": S2_FIELDS,
            },
        )
        if resp.status >= 400:
            raise HttpClientError(f"Semantic Scholar search HTTP {resp.status}")
        data = json.loads(resp.body)
        records: List[HarvestRecord] = []
        for item in data.get("data") or []:
            if not isinstance(item, dict):
                continue
            rec = self._parse_paper(item, query)
            if rec is None:
                continue
            if from_date and rec.published_date and rec.published_date < from_date:
                continue
            if to_date and rec.published_date and rec.published_date > to_date:
                continue
            records.append(rec)
            if len(records) >= max_results:
                break
        return records
