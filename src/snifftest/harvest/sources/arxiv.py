"""arXiv HTTPS Atom API metadata-only discovery client."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import List, Optional

from ..http import HttpClientError, PoliteHttpClient
from ..models import HarvestRecord
from .base import DiscoverySource

ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class ArxivSource(DiscoverySource):
    """Discover preprints via the official HTTPS arXiv Atom API."""

    def __init__(self, client: PoliteHttpClient) -> None:
        super().__init__(client)

    @property
    def name(self) -> str:
        return "arxiv"

    def _parse_feed(self, xml_text: str, query: str) -> List[HarvestRecord]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise HttpClientError(f"Invalid arXiv XML: {exc}") from exc

        records: List[HarvestRecord] = []
        for entry in root.findall(f"{_ATOM_NS}entry"):
            entry_id = _clean_ws(entry.findtext(f"{_ATOM_NS}id") or "")
            arxiv_id = entry_id.split("/abs/")[-1] if "/abs/" in entry_id else ""
            arxiv_id_clean = re.sub(r"v\d+$", "", arxiv_id)

            title = _clean_ws(entry.findtext(f"{_ATOM_NS}title") or "")
            if not title or title.lower() == "error":
                continue

            abstract = _clean_ws(entry.findtext(f"{_ATOM_NS}summary") or "")
            authors = [
                _clean_ws(a.findtext(f"{_ATOM_NS}name") or "")
                for a in entry.findall(f"{_ATOM_NS}author")
            ]
            authors = [a for a in authors if a]

            published = _clean_ws(entry.findtext(f"{_ATOM_NS}published") or "")
            pub_date = published[:10] if len(published) >= 10 else None
            year = int(pub_date[:4]) if pub_date and pub_date[:4].isdigit() else None

            doi_el = entry.findtext(f"{_ARXIV_NS}doi")
            doi = _clean_ws(doi_el) if doi_el else None

            oa_url: Optional[str] = None
            for link in entry.findall(f"{_ATOM_NS}link"):
                if link.get("type") == "application/pdf" and link.get("href"):
                    oa_url = link.get("href")
                    break
            if not oa_url and arxiv_id_clean:
                oa_url = f"https://arxiv.org/pdf/{arxiv_id_clean}.pdf"

            records.append(
                HarvestRecord(
                    id=f"arXiv:{arxiv_id_clean}" if arxiv_id_clean else entry_id,
                    title=title,
                    authors=authors,
                    year=year,
                    published_date=pub_date,
                    venue="arXiv",
                    doi=doi,
                    arxiv_id=arxiv_id_clean or None,
                    abstract=abstract,
                    source=self.name,
                    source_url=entry_id or (f"https://arxiv.org/abs/{arxiv_id_clean}" if arxiv_id_clean else ""),
                    oa_url=oa_url,
                    is_oa=True,
                    citation_count=None,
                    matched_queries=[query] if query else [],
                )
            )
        return records

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[HarvestRecord]:
        cleaned = _clean_ws(query)
        search_expr = f"all:{cleaned}" if ":" not in cleaned else cleaned
        resp = self.client.get(
            ARXIV_API_URL,
            params={
                "search_query": search_expr,
                "start": "0",
                "max_results": str(min(max(1, max_results), 50)),
                "sortBy": "relevance",
                "sortOrder": "descending",
            },
        )
        if resp.status >= 400:
            raise HttpClientError(f"arXiv search HTTP {resp.status}")
        records = self._parse_feed(resp.body, query)
        if from_date:
            records = [r for r in records if not r.published_date or r.published_date >= from_date]
        if to_date:
            records = [r for r in records if not r.published_date or r.published_date <= to_date]
        return records[:max_results]
