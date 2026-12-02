"""bioRxiv / medRxiv metadata-only discovery client."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from ..http import HttpClientError, PoliteHttpClient
from ..models import HarvestRecord
from .base import DiscoverySource

BIORXIV_API_BASE = "https://api.biorxiv.org/details"


class BiorxivSource(DiscoverySource):
    """Discover preprints via the open bioRxiv / medRxiv details API."""

    def __init__(self, client: PoliteHttpClient, *, server: str = "biorxiv") -> None:
        super().__init__(client)
        if server not in ("biorxiv", "medrxiv"):
            raise ValueError(f"Unsupported server: {server!r}")
        self.server = server

    @property
    def name(self) -> str:
        return self.server

    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[HarvestRecord]:
        now = datetime.now(timezone.utc)
        to_str = to_date or now.strftime("%Y-%m-%d")
        from_str = from_date or (now - timedelta(days=30)).strftime("%Y-%m-%d")

        url = f"{BIORXIV_API_BASE}/{self.server}/{from_str}/{to_str}/0"
        resp = self.client.get(url)
        if resp.status >= 400:
            raise HttpClientError(f"{self.server} API HTTP {resp.status}")
        data = json.loads(resp.body)
        collection = data.get("collection") or []

        terms = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query)]
        records: List[HarvestRecord] = []
        seen_dois: set[str] = set()
        for item in collection:
            if not isinstance(item, dict):
                continue
            doi = str(item.get("doi") or "").strip()
            if not doi or doi in seen_dois:
                continue
            title = str(item.get("title") or "").strip()
            abstract = str(item.get("abstract") or "").strip()
            haystack = f"{title} {abstract}".lower()
            if terms and not any(t in haystack for t in terms):
                continue
            seen_dois.add(doi)

            authors = [
                a.strip()
                for a in str(item.get("authors") or "").split(";")
                if a.strip()
            ]
            date_str = str(item.get("date") or "").strip() or None
            year = int(date_str[:4]) if date_str and date_str[:4].isdigit() else None
            records.append(
                HarvestRecord(
                    id=f"doi:{doi}",
                    title=title,
                    authors=authors,
                    year=year,
                    published_date=date_str,
                    venue=self.server,
                    doi=doi,
                    arxiv_id=None,
                    abstract=abstract,
                    source=self.name,
                    source_url=f"https://www.{self.server}.org/content/{doi}",
                    oa_url=f"https://www.{self.server}.org/content/{doi}.full.pdf",
                    is_oa=True,
                    citation_count=None,
                    matched_queries=[query] if query else [],
                )
            )
            if len(records) >= max_results:
                break
        return records
