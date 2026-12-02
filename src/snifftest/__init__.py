"""SniffTest — Does this paper pass the sniff test?

Deterministic, local-first scientific integrity, parallel construction,
forensic statistics, reference verification, and metadata-only open-access
prior-art toolkit.
"""

from __future__ import annotations

__version__ = "0.3.0"

from . import harvest, pc, refs, sniff, stats

__all__ = ["__version__", "harvest", "pc", "refs", "sniff", "stats"]
