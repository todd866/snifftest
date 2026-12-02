"""Data models for metadata-only open-access literature harvesting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HarvestRecord:
    """Normalized bibliographic metadata record (metadata-only, OA-aware)."""

    id: str
    title: str
    authors: List[str] = field(default_factory=list)
    year: Optional[int] = None
    published_date: Optional[str] = None  # YYYY-MM-DD when known
    venue: str = ""
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    abstract: str = ""
    source: str = ""
    source_url: str = ""
    oa_url: Optional[str] = None
    is_oa: bool = False
    citation_count: Optional[int] = None
    matched_queries: List[str] = field(default_factory=list)

    def dedupe_key(self) -> str:
        """Return a canonical deduplication key across sources."""
        if self.doi:
            clean_doi = (
                self.doi.strip()
                .lower()
                .replace("https://doi.org/", "")
                .replace("http://doi.org/", "")
            )
            if clean_doi:
                return f"doi:{clean_doi}"
        if self.arxiv_id:
            clean_aid = re.sub(r"v\d+$", "", self.arxiv_id.strip().lower())
            if clean_aid:
                return f"arxiv:{clean_aid}"
        norm_title = re.sub(r"[^a-z0-9]+", "", self.title.lower())
        if norm_title:
            return f"title:{norm_title[:120]}"
        return f"id:{self.id.lower()}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "published_date": self.published_date,
            "venue": self.venue,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "abstract": self.abstract,
            "source": self.source,
            "source_url": self.source_url,
            "oa_url": self.oa_url,
            "is_oa": bool(self.is_oa or self.oa_url),
            "citation_count": self.citation_count,
            "matched_queries": list(self.matched_queries),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarvestRecord":
        return cls(
            id=str(data.get("id", "")),
            title=str(data.get("title", "")),
            authors=list(data.get("authors") or []),
            year=int(data["year"]) if data.get("year") is not None else None,
            published_date=data.get("published_date"),
            venue=str(data.get("venue") or ""),
            doi=data.get("doi"),
            arxiv_id=data.get("arxiv_id"),
            abstract=str(data.get("abstract") or ""),
            source=str(data.get("source") or ""),
            source_url=str(data.get("source_url") or ""),
            oa_url=data.get("oa_url"),
            is_oa=bool(data.get("is_oa", False)),
            citation_count=(
                int(data["citation_count"])
                if data.get("citation_count") is not None
                else None
            ),
            matched_queries=list(data.get("matched_queries") or []),
        )
