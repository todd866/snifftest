"""Retraction, expression-of-concern, and correction checks.

Combines Crossref ``update-to``, ``updated-by`` (including Crossref's embedded
Retraction Watch records), ``relation``, OpenAlex ``is_retracted``, and an
optional local Retraction Watch CSV index (``SNIFFTEST_RETRACTION_WATCH_CSV``).
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

_RETRACT_TYPES = frozenset(
    {
        "retraction",
        "retracted",
        "partial_retraction",
        "partial-retraction",
        "withdrawal",
        "removal",
    }
)
_CONCERN_TYPES = frozenset(
    {
        "expression_of_concern",
        "expression-of-concern",
        "expression of concern",
    }
)
_CORRECTION_TYPES = frozenset(
    {
        "correction",
        "corrigendum",
        "erratum",
        "addendum",
        "clarification",
    }
)


@dataclass
class RetractionInfo:
    """Classified retraction / concern / correction status for a work."""

    status: str  # "retracted" | "concern" | "corrected"
    detail: str
    source: str
    notice_doi: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.detail,
            "source": self.source,
            "notice_doi": self.notice_doi,
        }


def load_retraction_watch(
    csv_path: Optional[Path | str] = None,
) -> Optional[Dict[str, Dict[str, str]]]:
    """Load an opt-in Retraction Watch CSV into a ``{doi_lower: info}`` index.

    Reads ``csv_path`` or ``SNIFFTEST_RETRACTION_WATCH_CSV``. Returns ``None``
    when unset or missing so callers degrade gracefully to Crossref metadata.
    """
    raw_path = str(csv_path) if csv_path is not None else os.environ.get("SNIFFTEST_RETRACTION_WATCH_CSV", "")
    if not raw_path or not Path(raw_path).is_file():
        return None

    index: Dict[str, Dict[str, str]] = {}
    with open(raw_path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            doi = (row.get("OriginalPaperDOI") or "").strip().lower()
            nature = (row.get("RetractionNature") or "").strip()
            if doi and doi != "unavailable":
                index[doi] = {
                    "nature": nature,
                    "reason": (row.get("Reason") or "").strip(),
                    "retraction_doi": (row.get("RetractionDOI") or "").strip(),
                    "retraction_date": (row.get("RetractionDate") or "").strip(),
                }
    return index


def _classify_update_type(raw_type: str, label: str = "") -> Optional[str]:
    t = raw_type.strip().lower()
    lbl = label.strip().lower()
    if t in _RETRACT_TYPES or "retract" in t or "withdraw" in t or "retract" in lbl:
        return "retracted"
    if t in _CONCERN_TYPES or "concern" in t or "concern" in lbl:
        return "concern"
    if t in _CORRECTION_TYPES or "correct" in t or "erratum" in t or "corrigend" in t:
        return "corrected"
    return None


def check_retraction(
    crossref_item: Optional[Dict[str, Any]] = None,
    *,
    rw_index: Optional[Dict[str, Dict[str, str]]] = None,
    doi: Optional[str] = None,
    openalex_retracted: bool = False,
) -> Optional[RetractionInfo]:
    """Inspect Crossref metadata, OpenAlex flag, and optional Retraction Watch CSV.

    Priority order: ``retracted`` > ``concern`` > ``corrected`` > ``None``.
    """
    found: Dict[str, RetractionInfo] = {}
    item = crossref_item or {}

    # 1. Crossref `updated-by` (includes Crossref-hosted Retraction Watch records)
    #    and `update-to` (present on notice/updated records).
    for field_name in ("updated-by", "update-to"):
        updates = item.get(field_name) or []
        if not isinstance(updates, list):
            continue
        for upd in updates:
            if not isinstance(upd, dict):
                continue
            raw_type = str(upd.get("type") or "")
            label = str(upd.get("label") or "")
            kind = _classify_update_type(raw_type, label)
            if not kind:
                continue
            src = str(upd.get("source") or f"crossref:{field_name}")
            notice_doi = upd.get("DOI")
            desc = label or raw_type
            found.setdefault(
                kind,
                RetractionInfo(
                    status=kind,
                    detail=f"{desc} ({src})",
                    source=src,
                    notice_doi=str(notice_doi) if notice_doi else None,
                ),
            )

    # 2. Crossref `relation` links (e.g. `is-retracted-by` / `has-retraction`)
    relation = item.get("relation")
    if isinstance(relation, dict):
        for rel_key, rel_items in relation.items():
            key_l = rel_key.lower()
            if not isinstance(rel_items, list) or not rel_items:
                continue
            first_id = rel_items[0].get("id") if isinstance(rel_items[0], dict) else None
            if "retract" in key_l:
                found.setdefault(
                    "retracted",
                    RetractionInfo(
                        status="retracted",
                        detail=f"Crossref relation {rel_key}",
                        source="crossref:relation",
                        notice_doi=str(first_id) if first_id else None,
                    ),
                )
            elif "concern" in key_l:
                found.setdefault(
                    "concern",
                    RetractionInfo(
                        status="concern",
                        detail=f"Crossref relation {rel_key}",
                        source="crossref:relation",
                        notice_doi=str(first_id) if first_id else None,
                    ),
                )

    # 3. OpenAlex boolean `is_retracted`
    if openalex_retracted:
        found.setdefault(
            "retracted",
            RetractionInfo(
                status="retracted",
                detail="OpenAlex is_retracted=true",
                source="openalex",
            ),
        )

    # 4. Optional local Retraction Watch CSV index
    lookup_doi = (doi or item.get("DOI") or "").strip().lower()
    if rw_index is not None and lookup_doi:
        rw_entry = rw_index.get(lookup_doi)
        if rw_entry:
            nature = rw_entry.get("nature", "")
            kind = _classify_update_type(nature, nature)
            if kind:
                reason = rw_entry.get("reason", "")
                detail = f"Retraction Watch: {nature}" + (f" [{reason}]" if reason else "")
                found[kind] = RetractionInfo(
                    status=kind,
                    detail=detail,
                    source="retraction-watch-csv",
                    notice_doi=rw_entry.get("retraction_doi") or None,
                )

    for priority in ("retracted", "concern", "corrected"):
        if priority in found:
            return found[priority]
    return None
