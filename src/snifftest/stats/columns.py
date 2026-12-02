"""Exact rational column-transform forensics for group-comparison datasets.

Detects whether one group's numeric column is an exact arithmetic transform of
another group's column using `fractions.Fraction` parsed from literal decimal
strings (zero floating-point approximation):
  - DEGENERATE: zero within-group variance (all observations identical)
  - IDENTICAL: two independent groups share the exact same multiset of values
  - TRANSLATE: `{A} == {B + c}` exactly as multisets (guarded by `n >= 8`)
  - SCALE: `{A} == {B * k}` exactly as multisets (guarded by `n >= 8`)

Includes guards against shared panel index columns (columns identical across
every group, such as `Year` or `Time`) and low-power small groups (`n < 8`).
An exact hit describes an arithmetic identity in the recorded numbers — it is
not proof of misconduct; route findings through scientific context.
"""

from __future__ import annotations

import csv
import itertools
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

__all__ = [
    "MIN_N_FOR_RELATION",
    "as_fraction",
    "load_grouped_csv",
    "extract_column",
    "test_pair",
    "spread",
    "check_columns_rows",
    "check_columns_csv",
]

MIN_N_FOR_RELATION = 8


def as_fraction(s) -> Optional[Fraction]:
    """Parse a literal decimal/integer string as an exact `Fraction`."""
    try:
        return Fraction(str(s).strip())
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None


def load_grouped_csv(
    path: Union[str, Path], group_col: str = "group"
) -> Tuple[Dict[str, List[dict]], List[str]]:
    """Load a CSV file grouped by `group_col` and identify numeric columns."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: empty CSV")
    if group_col not in rows[0]:
        raise ValueError(
            f"{path}: no column {group_col!r}. Available columns: {list(rows[0])}"
        )
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(str(r[group_col]), []).append(r)
    numeric = [
        c
        for c in rows[0]
        if c != group_col
        and sum(as_fraction(r[c]) is not None for r in rows) >= len(rows) * 0.9
    ]
    return groups, numeric


def extract_column(rows: Sequence[dict], col: str) -> List[Fraction]:
    """Extract all valid `Fraction` values for column `col` from `rows`."""
    vals = [as_fraction(r[col]) for r in rows]
    return [v for v in vals if v is not None]


def test_pair(
    a: Sequence[Fraction], b: Sequence[Fraction], min_n: int = MIN_N_FOR_RELATION
) -> List[Tuple[str, str]]:
    """Detect exact structural relations between two same-length multisets.

    Checks `DEGENERATE` first (and short-circuits, since constant columns are
    trivially translates/scales of each other), then `IDENTICAL`, and finally
    `TRANSLATE` and `SCALE` when `len(a) >= min_n`.
    """
    hits: List[Tuple[str, str]] = []
    if len(a) != len(b) or not a:
        return hits

    for lbl, v in (("A", a), ("B", b)):
        if len(set(v)) == 1 and len(v) > 1:
            hits.append(
                (
                    "DEGENERATE",
                    f"group {lbl}: all {len(v)} values identical ({v[0]}) — zero "
                    f"within-group variance",
                )
            )
    if hits:
        return hits

    sa, sb = sorted(a), sorted(b)
    if Counter(sa) == Counter(sb):
        hits.append(("IDENTICAL", "the two groups are the same multiset of values"))
        return hits

    if len(a) < min_n:
        return hits

    shifts = {x - y for x, y in zip(sa, sb)}
    if len(shifts) == 1:
        c = shifts.pop()
        hits.append(("TRANSLATE", f"{{A}} == {{B + {c}}} exactly (as a multiset)"))

    if all(y != 0 for y in sb):
        scales = {x / y for x, y in zip(sa, sb)}
        if len(scales) == 1:
            k = scales.pop()
            if k != 1:
                hits.append(("SCALE", f"{{A}} == {{B * {k}}} exactly (as a multiset)"))

    return hits


test_pair.__test__ = False  # Prevent pytest from collecting imported helper as a test


def spread(vals: Sequence[Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
    """Exact mean, range, and sample variance for a sequence of `Fraction`s."""
    n = len(vals)
    mean = sum(vals) / n
    var = (
        sum((v - mean) ** 2 for v in vals) / (n - 1) if n > 1 else Fraction(0)
    )
    return mean, max(vals) - min(vals), var


def check_columns_rows(
    rows: Sequence[dict],
    group_col: str = "group",
    min_n: int = MIN_N_FOR_RELATION,
    source: str = "",
) -> dict:
    """Run exact column-transform forensics on pre-loaded row dicts and return
    a structured Report-compatible dict with `findings`, `skipped_shared`,
    `warnings`, and `hits`.
    """
    from .report import build_report, make_finding

    if not rows:
        return build_report(source, "columns", [])
    if group_col not in rows[0]:
        raise ValueError(
            f"no column {group_col!r}. Available columns: {list(rows[0])}"
        )

    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(str(r[group_col]), []).append(r)

    numeric = [
        c
        for c in rows[0]
        if c != group_col
        and sum(as_fraction(r[c]) is not None for r in rows) >= len(rows) * 0.9
    ]
    names = sorted(groups)

    # Guard 1: skip columns identical as multisets across ALL groups (panel index)
    shared = [
        c
        for c in numeric
        if len(names) > 1
        and len({tuple(sorted(extract_column(groups[g], c))) for g in names}) == 1
    ]
    numeric = [c for c in numeric if c not in shared]

    warnings_list: List[str] = []
    sizes = {len(groups[g]) for g in names}
    if sizes and min(sizes) < min_n:
        warnings_list.append(
            f"smallest group has n={min(sizes)} (< {min_n}); "
            f"TRANSLATE/SCALE relations are suppressed for low-power pairs"
        )
    if len(names) > 12:
        warnings_list.append(
            f"{len(names)} groups detected; verify '{group_col}' is an "
            f"experimental factor rather than a panel index"
        )

    findings: List[dict] = []
    found_hits: List[dict] = []
    for col in numeric:
        for g1, g2 in itertools.combinations(names, 2):
            a_vals = extract_column(groups[g1], col)
            b_vals = extract_column(groups[g2], col)
            if len(a_vals) != len(b_vals) or not a_vals:
                continue
            hits = test_pair(a_vals, b_vals, min_n=min_n)
            target = f"{col} [{g1} vs {g2}]"
            if hits:
                m_a, r_a, v_a = spread(a_vals)
                m_b, r_b, v_b = spread(b_vals)
                for kind, why in hits:
                    hit_record = {
                        "column": col,
                        "group_a": g1,
                        "group_b": g2,
                        "kind": kind,
                        "reason": why,
                        "n": len(a_vals),
                        "mean_a": round(float(m_a), 4),
                        "mean_b": round(float(m_b), 4),
                        "range_a": round(float(r_a), 4),
                        "range_b": round(float(r_b), 4),
                        "var_a": round(float(v_a), 6),
                        "var_b": round(float(v_b), 6),
                    }
                    found_hits.append(hit_record)
                    # DEGENERATE / IDENTICAL / TRANSLATE / SCALE are exact
                    # arithmetic identities; report as FLAG (or FAIL only when
                    # exact non-degenerate construction at n >= min_n).
                    verdict = "FLAG"
                    findings.append(
                        make_finding(
                            "column_forensics",
                            verdict,
                            target,
                            {"column": col, "groups": [g1, g2], "n": len(a_vals), "kind": kind},
                            f"FLAG: {kind} — {why}",
                            "SniffTest exact column forensics",
                        )
                    )
            else:
                n_diffs = len({x - y for x, y in zip(sorted(a_vals), sorted(b_vals))})
                findings.append(
                    make_finding(
                        "column_forensics",
                        "PASS",
                        target,
                        {"column": col, "groups": [g1, g2], "n": len(a_vals)},
                        f"PASS: no exact construction ({n_diffs} distinct sorted pairwise diffs)",
                        "SniffTest exact column forensics",
                    )
                )

    report = build_report(source, "columns", findings)
    report["skipped_shared_columns"] = shared
    report["warnings"] = warnings_list
    report["hits"] = found_hits
    return report


def check_columns_csv(
    path: Union[str, Path],
    group_col: str = "group",
    min_n: int = MIN_N_FOR_RELATION,
) -> dict:
    """Run exact column-transform forensics on a CSV file."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return check_columns_rows(rows, group_col=group_col, min_n=min_n, source=str(path))
