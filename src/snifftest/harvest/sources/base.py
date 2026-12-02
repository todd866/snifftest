"""Abstract base class for metadata-only open-access discovery sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from ..http import PoliteHttpClient
from ..models import HarvestRecord


class DiscoverySource(ABC):
    """Metadata-only discovery client backed by :class:`PoliteHttpClient`."""

    def __init__(self, client: PoliteHttpClient) -> None:
        self.client = client

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical lowercase source identifier."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        max_results: int = 20,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
    ) -> List[HarvestRecord]:
        """Search this source by query string and return metadata records."""
