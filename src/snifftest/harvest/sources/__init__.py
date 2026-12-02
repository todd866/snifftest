"""Open-access discovery source registry."""

from __future__ import annotations

from typing import List, Sequence

from ..http import PoliteHttpClient
from .arxiv import ArxivSource
from .base import DiscoverySource
from .biorxiv import BiorxivSource
from .openalex import OpenAlexSource
from .semantic_scholar import SemanticScholarSource

DEFAULT_SOURCES = ("openalex", "arxiv", "semantic_scholar")
AVAILABLE_SOURCES = ("openalex", "arxiv", "semantic_scholar", "biorxiv", "medrxiv")

_ALIASES = {
    "oa": "openalex",
    "openalex": "openalex",
    "arxiv": "arxiv",
    "s2": "semantic_scholar",
    "semanticscholar": "semantic_scholar",
    "semantic_scholar": "semantic_scholar",
    "biorxiv": "biorxiv",
    "medrxiv": "medrxiv",
}


def build_sources(
    names: Sequence[str],
    client: PoliteHttpClient,
) -> List[DiscoverySource]:
    """Instantiate requested discovery sources sharing one :class:`PoliteHttpClient`."""
    instances: List[DiscoverySource] = []
    seen: set[str] = set()
    for raw in names:
        key = _ALIASES.get(raw.strip().lower())
        if not key:
            raise ValueError(
                f"Unknown harvest source {raw!r}; choose from {', '.join(AVAILABLE_SOURCES)}"
            )
        if key in seen:
            continue
        seen.add(key)
        if key == "openalex":
            instances.append(OpenAlexSource(client))
        elif key == "arxiv":
            instances.append(ArxivSource(client))
        elif key == "semantic_scholar":
            instances.append(SemanticScholarSource(client))
        elif key == "biorxiv":
            instances.append(BiorxivSource(client, server="biorxiv"))
        elif key == "medrxiv":
            instances.append(BiorxivSource(client, server="medrxiv"))
    return instances


__all__ = [
    "AVAILABLE_SOURCES",
    "ArxivSource",
    "BiorxivSource",
    "DEFAULT_SOURCES",
    "DiscoverySource",
    "OpenAlexSource",
    "SemanticScholarSource",
    "build_sources",
]
