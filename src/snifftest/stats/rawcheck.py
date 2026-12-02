"""Raw-data verification against deposited CSV datasets (`snifftest stats rawcheck`).

Given a raw per-observation CSV file and a YAML/JSON specification of reported
summary statistics, recomputes:
  - Group (or overall) `n`, `mean`, `SD` (sample `ddof=1`, with `ddof=0`
    soft-flag rescue), and `SE`
  - Pairwise Pearson and Spearman correlations (`n`, `r`/`rho`, `p`), with
    Pearson/Spearman cross-rescue and one-tailed p-value rescue
  - Independent-samples (Welch & Student), paired, and one-sample t-tests
    (`t`, `df`, `p`, and group `n`s)

Compares recomputed values against reported values with per-cell rounding
tolerance (and toward-zero truncation flagging) following the forensic cardinal
rule: never brand possible data impossible.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats as sp

from ._helpers import (
    _EPS,
    _dp_from_str,
    _int,
    _truncation_consistent,
    evaluate_p_range_verdict,
    parse_reported_p,
)
from .report import build_report, make_finding

__all__ = [
    "load_reported_spec",
    "check_raw_rows",
    "check_raw_data",
]

_REF = "SniffTest raw-data verification"
_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", ".", "-"}


# ═══════════════════════════════════════════════════════════════════════════════
# Built-in YAML / JSON spec loader (no external PyYAML dependency required)
# ═══════════════════════════════════════════════════════════════════════════════


def _strip_yaml_comment(line: str) -> str:
    """Strip an unquoted `# ...` comment from a YAML line."""
    in_single = False
    in_double = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or line[i - 1].isspace():
                return line[:i].rstrip()
    return line.rstrip()


def _split_flow_items(inner: str) -> List[str]:
    """Split comma-separated YAML flow items respecting quotes and nesting."""
    items: List[str] = []
    buf: List[str] = []
    depth = 0
    in_s = False
    in_d = False
    esc = False
    for ch in inner:
        if esc:
            buf.append(ch)
            esc = False
            continue
        if ch == "\\" and in_d:
            buf.append(ch)
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
            buf.append(ch)
        elif ch == '"' and not in_s:
            in_d = not in_d
            buf.append(ch)
        elif not in_s and not in_d:
            if ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                items.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_unquoted_colon(s: str) -> int:
    """Return the index of the first YAML mapping separator ':' outside quotes/brackets."""
    in_s = False
    in_d = False
    esc = False
    depth = 0
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_d:
            esc = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif not in_s and not in_d:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                if i + 1 == len(s) or s[i + 1].isspace():
                    return i
    return -1


def _parse_yaml_scalar(raw: str) -> Any:
    """Parse a YAML scalar or inline flow collection."""
    s = raw.strip()
    if not s:
        return None
    if (s.startswith('"') and s.endswith('"')) and len(s) >= 2:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if (s.startswith("'") and s.endswith("'")) and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_flow_items(inner)]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: Dict[str, Any] = {}
        for item in _split_flow_items(inner):
            cidx = _find_unquoted_colon(item)
            if cidx == -1:
                raise ValueError(f"Invalid YAML flow mapping item: {item!r}")
            k = str(_parse_yaml_scalar(item[:cidx]))
            v = _parse_yaml_scalar(item[cidx + 1 :])
            out[k] = v
        return out
    low = s.lower()
    if low in ("null", "~", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    # Try int then float
    try:
        if s.startswith(("+", "-")):
            digits = s[1:]
        else:
            digits = s
        if digits.isdigit():
            return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _parse_simple_yaml(text: str) -> Any:
    """Parse a clean subset of YAML (mappings, sequences, flow collections, scalars)."""
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped[0] in "{[":
        return json.loads(stripped)

    tokens: List[Tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((indent, cleaned.lstrip(" ")))

    if not tokens:
        return {}

    def _parse_block(idx: int, min_indent: int) -> Tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        indent, content = tokens[idx]
        if indent < min_indent:
            return None, idx
        if content == "-" or content.startswith("- "):
            return _parse_seq(idx, indent)
        return _parse_map(idx, indent)

    def _parse_seq(idx: int, seq_indent: int) -> Tuple[List[Any], int]:
        out: List[Any] = []
        while idx < len(tokens):
            indent, content = tokens[idx]
            if indent < seq_indent:
                break
            if indent > seq_indent or not (content == "-" or content.startswith("- ")):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            if not rest:
                idx += 1
                if idx < len(tokens) and tokens[idx][0] > seq_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    out.append(val)
                else:
                    out.append(None)
                continue

            cidx = _find_unquoted_colon(rest)
            if cidx != -1:
                # Inline mapping start inside sequence item: `- key: val`
                item_indent = seq_indent + 2
                k = str(_parse_yaml_scalar(rest[:cidx]))
                v_raw = rest[cidx + 1 :].strip()
                item_map: Dict[str, Any] = {}
                idx += 1
                if v_raw:
                    item_map[k] = _parse_yaml_scalar(v_raw)
                elif idx < len(tokens) and tokens[idx][0] > item_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    item_map[k] = val
                else:
                    item_map[k] = None
                # Parse remaining sibling keys at item_indent
                while idx < len(tokens) and tokens[idx][0] >= item_indent:
                    sub_ind, sub_content = tokens[idx]
                    if sub_ind > item_indent:
                        break
                    if sub_content == "-" or sub_content.startswith("- "):
                        break
                    sc = _find_unquoted_colon(sub_content)
                    if sc == -1:
                        break
                    sk = str(_parse_yaml_scalar(sub_content[:sc]))
                    sv_raw = sub_content[sc + 1 :].strip()
                    idx += 1
                    if sv_raw:
                        item_map[sk] = _parse_yaml_scalar(sv_raw)
                    elif idx < len(tokens) and tokens[idx][0] > item_indent:
                        sval, idx = _parse_block(idx, tokens[idx][0])
                        item_map[sk] = sval
                    else:
                        item_map[sk] = None
                out.append(item_map)
            else:
                out.append(_parse_yaml_scalar(rest))
                idx += 1
        return out, idx

    def _parse_map(idx: int, map_indent: int) -> Tuple[Dict[str, Any], int]:
        out: Dict[str, Any] = {}
        while idx < len(tokens):
            indent, content = tokens[idx]
            if indent < map_indent:
                break
            if indent > map_indent:
                break
            if content == "-" or content.startswith("- "):
                break
            cidx = _find_unquoted_colon(content)
            if cidx == -1:
                raise ValueError(f"Invalid YAML mapping line: {content!r}")
            k = str(_parse_yaml_scalar(content[:cidx]))
            v_raw = content[cidx + 1 :].strip()
            idx += 1
            if v_raw:
                out[k] = _parse_yaml_scalar(v_raw)
            elif idx < len(tokens) and tokens[idx][0] > map_indent:
                val, idx = _parse_block(idx, tokens[idx][0])
                out[k] = val
            else:
                out[k] = None
        return out, idx

    result, _ = _parse_block(0, tokens[0][0])
    return result


def load_reported_spec(path: Union[str, Path]) -> dict:
    """Load a reported-statistics spec from `.yaml`, `.yml`, or `.json`.

    Uses `yaml.safe_load` if PyYAML is installed, otherwise falls back to the
    built-in stdlib YAML subset parser.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text)
        except ImportError:
            data = _parse_simple_yaml(text)
    if not isinstance(data, dict):
        raise ValueError(f"Reported spec must be a mapping (got {type(data).__name__})")
    return data


# ═══════════════════════════════════════════════════════════════════════════════
# Numeric & rounding helpers for raw-data comparison
# ═══════════════════════════════════════════════════════════════════════════════


def _parse_cell_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        f = float(raw)
        return None if (math.isnan(f) or not math.isfinite(f)) else f
    s = str(raw).strip()
    if s.lower() in _MISSING_TOKENS:
        return None
    try:
        f = float(s.replace("\u2212", "-"))
        return None if (math.isnan(f) or not math.isfinite(f)) else f
    except ValueError:
        return None


def _reported_val_dp(raw: Any, explicit_dp: Optional[int] = None) -> Tuple[float, int, float]:
    s = raw.strip() if isinstance(raw, str) else f"{raw}"
    dp = explicit_dp if explicit_dp is not None else _dp_from_str(s)
    val = float(s.replace("\u2212", "-"))
    return val, dp, 0.5 * (10.0 ** -dp)


def _compare_scalar(
    calc: float,
    reported: Any,
    explicit_dp: Optional[int] = None,
) -> Tuple[str, float, float]:
    """Compare exact recomputed `calc` to `reported` value.

    Returns `(status, rep_val, half_ulp)` where `status` is one of:
      - `"match"`: within round-half rounding `± 0.5 ulp`
      - `"trunc"`: matches toward-zero truncation only
      - `"mismatch"`: outside both rounding and truncation
    """
    rep_val, dp, half_ulp = _reported_val_dp(reported, explicit_dp)
    if abs(calc - rep_val) <= half_ulp + 1e-9:
        return "match", rep_val, half_ulp
    ulp = 10.0 ** -dp
    if _truncation_consistent(calc, rep_val, ulp, eps=1e-9):
        return "trunc", rep_val, half_ulp
    return "mismatch", rep_val, half_ulp


def _filter_rows(
    rows: Sequence[Dict[str, Any]],
    group: Optional[Any],
    group_col: Optional[str],
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if group is None:
        return list(rows), None
    if not group_col:
        return [], "no group_col specified for group filter"
    if rows and group_col not in rows[0]:
        return [], f"group column {group_col!r} not found in CSV"
    g_str = str(group).strip()
    matched = [r for r in rows if str(r.get(group_col, "")).strip() == g_str]
    return matched, None


# ═══════════════════════════════════════════════════════════════════════════════
# Core raw-data verifier
# ═══════════════════════════════════════════════════════════════════════════════


def check_raw_rows(
    rows: Sequence[Dict[str, Any]],
    reported: dict,
    group_col: Optional[str] = None,
    source: str = "",
) -> dict:
    """Verify reported group summaries, correlations, and t-tests against raw
    per-observation row dicts and return a standard SniffTest Report dict.
    """
    if not isinstance(reported, dict):
        raise ValueError("`reported` must be a dict")

    default_group_col = group_col or reported.get("group_col") or "group"
    findings: List[dict] = []

    # ── 1. Group / overall descriptive summaries (n, mean, SD, SE) ────────────
    summary_items = (
        reported.get("summaries")
        or reported.get("groups")
        or reported.get("descriptives")
        or []
    )
    for idx, item in enumerate(summary_items):
        if not isinstance(item, dict):
            continue
        col = item.get("column") or item.get("variable") or item.get("col")
        grp = item.get("group")
        gcol = item.get("group_col") or default_group_col
        target = str(
            item.get("label")
            or item.get("name")
            or (f"{col} / {grp}" if grp is not None else f"{col or f'summary_{idx + 1}'}")
        )
        explicit_dp = _int(item.get("dp"))
        ddof_explicit = item.get("ddof") is not None
        ddof = int(item.get("ddof", 1))

        if not col:
            findings.append(
                make_finding(
                    "raw_summary",
                    "UNDETERMINED",
                    target,
                    item,
                    f"UNDETERMINED: {target}: missing column name in reported spec",
                    _REF,
                )
            )
            continue
        if rows and col not in rows[0]:
            findings.append(
                make_finding(
                    "raw_summary",
                    "UNDETERMINED",
                    target,
                    {"column": col, "group": grp},
                    f"UNDETERMINED: {target}: column {col!r} not found in raw CSV",
                    _REF,
                )
            )
            continue

        subset, err = _filter_rows(rows, grp, gcol)
        if err is not None:
            findings.append(
                make_finding(
                    "raw_summary",
                    "UNDETERMINED",
                    target,
                    {"column": col, "group": grp},
                    f"UNDETERMINED: {target}: {err}",
                    _REF,
                )
            )
            continue

        vals = [v for r in subset if (v := _parse_cell_float(r.get(col))) is not None]
        n_calc = len(vals)
        if n_calc == 0:
            findings.append(
                make_finding(
                    "raw_summary",
                    "UNDETERMINED",
                    target,
                    {"column": col, "group": grp, "n_calc": 0},
                    f"UNDETERMINED: {target}: no numeric observations found",
                    _REF,
                )
            )
            continue

        arr = np.asarray(vals, dtype=float)
        mean_calc = float(np.mean(arr))
        sd_sample = float(np.std(arr, ddof=1)) if n_calc >= 2 else None
        sd_pop = float(np.std(arr, ddof=0))
        sd_calc = sd_sample if ddof == 1 else sd_pop
        se_calc = (sd_calc / math.sqrt(n_calc)) if sd_calc is not None else None
        se_pop = sd_pop / math.sqrt(n_calc)

        hard_fails: List[str] = []
        soft_flags: List[str] = []
        checked_any = False

        if item.get("n") is not None:
            checked_any = True
            n_rep = _int(item.get("n"))
            if n_rep is None:
                soft_flags.append(f"n ({item.get('n')!r}) could not be parsed as integer")
            elif n_rep != n_calc:
                hard_fails.append(f"n: raw data has {n_calc}, reported {n_rep}")

        if item.get("mean") is not None:
            checked_any = True
            st, rep_m, _ = _compare_scalar(mean_calc, item["mean"], explicit_dp)
            if st == "trunc":
                soft_flags.append(
                    f"mean: raw {mean_calc:.4f} matches reported {rep_m} only under truncation"
                )
            elif st == "mismatch":
                hard_fails.append(
                    f"mean: raw {mean_calc:.4f}, reported {rep_m}"
                )

        if item.get("sd") is not None:
            checked_any = True
            if sd_calc is None:
                soft_flags.append("SD undefined for n=1")
            else:
                st, rep_sd, _ = _compare_scalar(sd_calc, item["sd"], explicit_dp)
                if st == "trunc":
                    soft_flags.append(
                        f"SD: raw {sd_calc:.4f} matches reported {rep_sd} only under truncation"
                    )
                elif st == "mismatch":
                    # Check population SD rescue when ddof was not explicitly locked
                    if not ddof_explicit and ddof == 1:
                        st_pop, _, _ = _compare_scalar(sd_pop, item["sd"], explicit_dp)
                        if st_pop in ("match", "trunc"):
                            soft_flags.append(
                                f"SD: raw sample SD (ddof=1) is {sd_calc:.4f}, but reported "
                                f"{rep_sd} matches population SD (ddof=0: {sd_pop:.4f})"
                            )
                        else:
                            hard_fails.append(f"SD: raw {sd_calc:.4f}, reported {rep_sd}")
                    else:
                        hard_fails.append(f"SD: raw {sd_calc:.4f}, reported {rep_sd}")

        if item.get("se") is not None:
            checked_any = True
            if se_calc is None:
                soft_flags.append("SE undefined for n=1")
            else:
                st, rep_se, _ = _compare_scalar(se_calc, item["se"], explicit_dp)
                if st == "trunc":
                    soft_flags.append(
                        f"SE: raw {se_calc:.4f} matches reported {rep_se} only under truncation"
                    )
                elif st == "mismatch":
                    if not ddof_explicit and ddof == 1:
                        st_pop, _, _ = _compare_scalar(se_pop, item["se"], explicit_dp)
                        if st_pop in ("match", "trunc"):
                            soft_flags.append(
                                f"SE: raw sample SE is {se_calc:.4f}, but reported {rep_se} "
                                f"matches ddof=0 SE ({se_pop:.4f})"
                            )
                        else:
                            hard_fails.append(f"SE: raw {se_calc:.4f}, reported {rep_se}")
                    else:
                        hard_fails.append(f"SE: raw {se_calc:.4f}, reported {rep_se}")

        inputs = {
            "column": col,
            "group": grp,
            "n_calculated": n_calc,
            "mean_calculated": round(mean_calc, 6),
            "sd_calculated": round(sd_calc, 6) if sd_calc is not None else None,
            "se_calculated": round(se_calc, 6) if se_calc is not None else None,
            "reported": {
                k: item[k] for k in ("n", "mean", "sd", "se") if k in item
            },
        }
        if not checked_any:
            findings.append(
                make_finding(
                    "raw_summary",
                    "UNDETERMINED",
                    target,
                    inputs,
                    f"UNDETERMINED: {target}: no reported n/mean/sd/se values to compare",
                    _REF,
                )
            )
        elif hard_fails:
            all_notes = hard_fails + soft_flags
            findings.append(
                make_finding(
                    "raw_summary",
                    "FAIL",
                    target,
                    inputs,
                    f"FAIL: {target}: {'; '.join(all_notes)}",
                    _REF,
                )
            )
        elif soft_flags:
            findings.append(
                make_finding(
                    "raw_summary",
                    "FLAG",
                    target,
                    inputs,
                    f"FLAG: {target}: {'; '.join(soft_flags)}",
                    _REF,
                )
            )
        else:
            findings.append(
                make_finding(
                    "raw_summary",
                    "PASS",
                    target,
                    inputs,
                    (
                        f"PASS: {target}: raw n={n_calc}, mean={mean_calc:.4f}"
                        + (f", SD={sd_calc:.4f}, SE={se_calc:.4f}" if sd_calc is not None else "")
                        + " match reported summaries within rounding"
                    ),
                    _REF,
                )
            )

    # ── 2. Correlations (Pearson & Spearman) ──────────────────────────────────
    for idx, item in enumerate(reported.get("correlations") or []):
        if not isinstance(item, dict):
            continue
        cols = item.get("cols")
        if isinstance(cols, (list, tuple)) and len(cols) == 2:
            col_x, col_y = cols[0], cols[1]
        else:
            col_x = item.get("x") or item.get("col1")
            col_y = item.get("y") or item.get("col2")
        grp = item.get("group")
        gcol = item.get("group_col") or default_group_col
        method = str(item.get("method", "pearson")).strip().lower()
        target = str(
            item.get("label")
            or item.get("name")
            or f"corr({col_x}, {col_y})"
            + (f" [{grp}]" if grp is not None else "")
        )
        explicit_dp = _int(item.get("dp"))

        if not col_x or not col_y:
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    item,
                    f"UNDETERMINED: {target}: missing x/y column names",
                    _REF,
                )
            )
            continue
        if rows and (col_x not in rows[0] or col_y not in rows[0]):
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    {"x": col_x, "y": col_y, "group": grp},
                    f"UNDETERMINED: {target}: column {col_x!r} or {col_y!r} not in CSV",
                    _REF,
                )
            )
            continue

        subset, err = _filter_rows(rows, grp, gcol)
        if err is not None:
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    {"x": col_x, "y": col_y, "group": grp},
                    f"UNDETERMINED: {target}: {err}",
                    _REF,
                )
            )
            continue

        pairs = [
            (vx, vy)
            for r in subset
            if (vx := _parse_cell_float(r.get(col_x))) is not None
            and (vy := _parse_cell_float(r.get(col_y))) is not None
        ]
        n_calc = len(pairs)
        if n_calc < 3:
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    {"x": col_x, "y": col_y, "n_calc": n_calc},
                    f"UNDETERMINED: {target}: need >= 3 complete pairs (found {n_calc})",
                    _REF,
                )
            )
            continue

        xs = np.array([p[0] for p in pairs], dtype=float)
        ys = np.array([p[1] for p in pairs], dtype=float)
        if float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    {"x": col_x, "y": col_y, "n_calc": n_calc},
                    f"UNDETERMINED: {target}: constant column (zero variance) — correlation undefined",
                    _REF,
                )
            )
            continue

        r_pearson, p_pearson = sp.pearsonr(xs, ys)
        r_spearman, p_spearman = sp.spearmanr(xs, ys)
        r_pearson, p_pearson = float(r_pearson), float(p_pearson)
        r_spearman, p_spearman = float(r_spearman), float(p_spearman)

        if method == "spearman":
            r_calc, p_calc = r_spearman, p_spearman
            alt_name, r_alt, p_alt = "Pearson", r_pearson, p_pearson
        elif method == "pearson":
            r_calc, p_calc = r_pearson, p_pearson
            alt_name, r_alt, p_alt = "Spearman", r_spearman, p_spearman
        else:
            findings.append(
                make_finding(
                    "raw_correlation",
                    "UNDETERMINED",
                    target,
                    {"method": method},
                    f"UNDETERMINED: {target}: unknown correlation method {method!r}",
                    _REF,
                )
            )
            continue

        hard_fails = []
        soft_flags = []
        checked_any = False

        if item.get("n") is not None:
            checked_any = True
            n_rep = _int(item.get("n"))
            if n_rep is None:
                soft_flags.append(f"n ({item.get('n')!r}) non-integer")
            elif n_rep != n_calc:
                hard_fails.append(f"n: raw pairwise n={n_calc}, reported {n_rep}")

        rep_r_raw = item.get("r") if item.get("r") is not None else item.get("rho")
        if rep_r_raw is not None:
            checked_any = True
            st, rep_r, _ = _compare_scalar(r_calc, rep_r_raw, explicit_dp)
            if st == "trunc":
                soft_flags.append(
                    f"{method} r: raw {r_calc:.4f} matches reported {rep_r} only under truncation"
                )
            elif st == "mismatch":
                st_alt, _, _ = _compare_scalar(r_alt, rep_r_raw, explicit_dp)
                if st_alt in ("match", "trunc"):
                    soft_flags.append(
                        f"r: raw {method} is {r_calc:.4f}, but reported {rep_r} "
                        f"matches {alt_name} ({r_alt:.4f})"
                    )
                else:
                    hard_fails.append(
                        f"{method} r: raw {r_calc:.4f}, reported {rep_r}"
                    )

        rep_p_raw = item.get("p") if item.get("p") is not None else item.get("reported_p")
        if rep_p_raw is not None:
            checked_any = True
            op, p_val, p_str = parse_reported_p(rep_p_raw)
            ev = evaluate_p_range_verdict(
                p_calc, p_calc, op, p_val, p_str, allow_one_tailed=True
            )
            if ev["verdict"] == "UNDETERMINED":
                soft_flags.append(f"could not parse reported p ({rep_p_raw!r})")
            elif ev["reason"] == "one_tailed":
                soft_flags.append(
                    f"p: raw two-tailed {p_calc:.4g} disagrees with reported "
                    f"{rep_p_raw}, but matches one-tailed ({p_calc / 2.0:.4g})"
                )
            elif ev["verdict"] in ("FAIL", "FLAG"):
                ev_alt = evaluate_p_range_verdict(
                    p_alt, p_alt, op, p_val, p_str, allow_one_tailed=True
                )
                if ev_alt["verdict"] == "PASS":
                    soft_flags.append(
                        f"p: raw {method} p={p_calc:.4g} disagrees with reported "
                        f"{rep_p_raw}, but matches {alt_name} p={p_alt:.4g}"
                    )
                elif ev["verdict"] == "FAIL":
                    hard_fails.append(
                        f"p: raw {method} p={p_calc:.4g} sits on the opposite side "
                        f"of alpha=.05 from reported {rep_p_raw} (decision error)"
                    )
                else:
                    soft_flags.append(
                        f"p: raw {method} p={p_calc:.4g}, reported {rep_p_raw}"
                    )

        inputs = {
            "x": col_x,
            "y": col_y,
            "group": grp,
            "method": method,
            "n_calculated": n_calc,
            "r_calculated": round(r_calc, 6),
            "p_calculated": p_calc,
        }
        if not checked_any:
            verdict = "UNDETERMINED"
            detail = f"UNDETERMINED: {target}: no reported n/r/p values to compare"
        elif hard_fails:
            verdict = "FAIL"
            detail = f"FAIL: {target}: {'; '.join(hard_fails + soft_flags)}"
        elif soft_flags:
            verdict = "FLAG"
            detail = f"FLAG: {target}: {'; '.join(soft_flags)}"
        else:
            verdict = "PASS"
            detail = (
                f"PASS: {target}: raw {method} r={r_calc:.4f}, p={p_calc:.4g} "
                f"(n={n_calc}) matches reported values within rounding"
            )
        findings.append(make_finding("raw_correlation", verdict, target, inputs, detail, _REF))

    # ── 3. t-tests (independent, paired, one-sample) ──────────────────────────
    ttest_items = reported.get("ttests") or reported.get("t_tests") or []
    for idx, item in enumerate(ttest_items):
        if not isinstance(item, dict):
            continue
        kind = str(
            item.get("kind")
            or item.get("type")
            or (
                "paired"
                if (item.get("col1") or item.get("post") or item.get("x"))
                and (item.get("col2") or item.get("pre") or item.get("y"))
                else ("one_sample" if "popmean" in item else "independent")
            )
        ).strip().lower()
        target = str(
            item.get("label")
            or item.get("name")
            or f"ttest({kind}) #{idx + 1}"
        )
        gcol = item.get("group_col") or default_group_col
        explicit_dp = _int(item.get("dp"))

        candidates: List[Tuple[str, float, float, float]] = []  # (label, t, df, p)
        meta_inputs: Dict[str, Any] = {"kind": kind}
        hard_fails = []
        soft_flags = []
        checked_any = False

        if kind == "independent":
            col = item.get("column") or item.get("variable") or item.get("col")
            g1 = item.get("group1")
            g2 = item.get("group2")
            if not col or g1 is None or g2 is None:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        item,
                        f"UNDETERMINED: {target}: independent t-test requires column, group1, group2",
                        _REF,
                    )
                )
                continue
            if rows and (col not in rows[0] or gcol not in rows[0]):
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        {"column": col, "group_col": gcol},
                        f"UNDETERMINED: {target}: column {col!r} or group_col {gcol!r} not in CSV",
                        _REF,
                    )
                )
                continue
            r1, _ = _filter_rows(rows, g1, gcol)
            r2, _ = _filter_rows(rows, g2, gcol)
            v1 = np.array([v for r in r1 if (v := _parse_cell_float(r.get(col))) is not None], dtype=float)
            v2 = np.array([v for r in r2 if (v := _parse_cell_float(r.get(col))) is not None], dtype=float)
            n1_c, n2_c = len(v1), len(v2)
            meta_inputs.update({"column": col, "group1": g1, "group2": g2, "n1_calculated": n1_c, "n2_calculated": n2_c})
            if n1_c < 2 or n2_c < 2:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        meta_inputs,
                        f"UNDETERMINED: {target}: need >= 2 observations per group (n1={n1_c}, n2={n2_c})",
                        _REF,
                    )
                )
                continue
            if item.get("n1") is not None:
                checked_any = True
                if _int(item["n1"]) != n1_c:
                    hard_fails.append(f"n1: raw {n1_c}, reported {item['n1']}")
            if item.get("n2") is not None:
                checked_any = True
                if _int(item["n2"]) != n2_c:
                    hard_fails.append(f"n2: raw {n2_c}, reported {item['n2']}")

            var1 = float(np.var(v1, ddof=1))
            var2 = float(np.var(v2, ddof=1))
            if var1 == 0.0 and var2 == 0.0:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        meta_inputs,
                        f"UNDETERMINED: {target}: both groups have zero variance",
                        _REF,
                    )
                )
                continue

            equal_var = item.get("equal_var")
            if equal_var in (None, False):
                res_w = sp.ttest_ind(v1, v2, equal_var=False)
                df_w = float(res_w.df)
                candidates.append(("Welch", float(res_w.statistic), df_w, float(res_w.pvalue)))
            if equal_var in (None, True):
                res_s = sp.ttest_ind(v1, v2, equal_var=True)
                df_s = float(n1_c + n2_c - 2)
                candidates.append(("Student", float(res_s.statistic), df_s, float(res_s.pvalue)))

        elif kind == "paired":
            c1 = item.get("col1") or item.get("post") or item.get("x")
            c2 = item.get("col2") or item.get("pre") or item.get("y")
            grp = item.get("group")
            if not c1 or not c2:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        item,
                        f"UNDETERMINED: {target}: paired t-test requires col1/col2 (or post/pre)",
                        _REF,
                    )
                )
                continue
            if rows and (c1 not in rows[0] or c2 not in rows[0]):
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        {"col1": c1, "col2": c2},
                        f"UNDETERMINED: {target}: column {c1!r} or {c2!r} not in CSV",
                        _REF,
                    )
                )
                continue
            subset, err = _filter_rows(rows, grp, gcol)
            if err is not None:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        {"col1": c1, "col2": c2, "group": grp},
                        f"UNDETERMINED: {target}: {err}",
                        _REF,
                    )
                )
                continue
            pairs = [
                (v1, v2)
                for r in subset
                if (v1 := _parse_cell_float(r.get(c1))) is not None
                and (v2 := _parse_cell_float(r.get(c2))) is not None
            ]
            n_p = len(pairs)
            meta_inputs.update({"col1": c1, "col2": c2, "group": grp, "n_calculated": n_p})
            if n_p < 2:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        meta_inputs,
                        f"UNDETERMINED: {target}: paired t-test requires >= 2 complete pairs (found {n_p})",
                        _REF,
                    )
                )
                continue
            if item.get("n") is not None:
                checked_any = True
                if _int(item["n"]) != n_p:
                    hard_fails.append(f"n: raw {n_p}, reported {item['n']}")
            a1 = np.array([p[0] for p in pairs], dtype=float)
            a2 = np.array([p[1] for p in pairs], dtype=float)
            if float(np.std(a1 - a2, ddof=1)) == 0.0:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        meta_inputs,
                        f"UNDETERMINED: {target}: paired differences have zero variance",
                        _REF,
                    )
                )
                continue
            res_p = sp.ttest_rel(a1, a2)
            candidates.append(("paired", float(res_p.statistic), float(n_p - 1), float(res_p.pvalue)))

        elif kind in ("one_sample", "onesample", "1sample"):
            col = item.get("column") or item.get("variable") or item.get("col")
            grp = item.get("group")
            popmean = float(item.get("popmean", 0.0))
            if not col or (rows and col not in rows[0]):
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        {"column": col},
                        f"UNDETERMINED: {target}: column {col!r} missing or not in CSV",
                        _REF,
                    )
                )
                continue
            subset, err = _filter_rows(rows, grp, gcol)
            if err is not None:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        {"column": col, "group": grp},
                        f"UNDETERMINED: {target}: {err}",
                        _REF,
                    )
                )
                continue
            vals = np.array([v for r in subset if (v := _parse_cell_float(r.get(col))) is not None], dtype=float)
            n_o = len(vals)
            meta_inputs.update({"column": col, "group": grp, "popmean": popmean, "n_calculated": n_o})
            if n_o < 2 or float(np.std(vals, ddof=1)) == 0.0:
                findings.append(
                    make_finding(
                        "raw_ttest",
                        "UNDETERMINED",
                        target,
                        meta_inputs,
                        f"UNDETERMINED: {target}: need >= 2 non-constant observations (found {n_o})",
                        _REF,
                    )
                )
                continue
            if item.get("n") is not None:
                checked_any = True
                if _int(item["n"]) != n_o:
                    hard_fails.append(f"n: raw {n_o}, reported {item['n']}")
            res_o = sp.ttest_1samp(vals, popmean)
            candidates.append(("one-sample", float(res_o.statistic), float(n_o - 1), float(res_o.pvalue)))

        else:
            findings.append(
                make_finding(
                    "raw_ttest",
                    "UNDETERMINED",
                    target,
                    meta_inputs,
                    f"UNDETERMINED: {target}: unknown t-test kind {kind!r}",
                    _REF,
                )
            )
            continue

        rep_t_raw = item.get("t") if item.get("t") is not None else item.get("reported_t")
        rep_df_raw = item.get("df") if item.get("df") is not None else item.get("reported_df")
        rep_p_raw = item.get("p") if item.get("p") is not None else item.get("reported_p")

        meta_inputs["calculated"] = [
            {"variant": name, "t": round(tv, 6), "df": round(dfv, 4), "p": pv}
            for name, tv, dfv, pv in candidates
        ]

        if rep_t_raw is not None:
            checked_any = True
            allow_sign_flip = kind in ("independent", "paired")
            statuses = []
            for _, tv, _, _ in candidates:
                st1, rep_t_val, _ = _compare_scalar(tv, rep_t_raw, explicit_dp)
                statuses.append(st1)
                if allow_sign_flip:
                    st2, _, _ = _compare_scalar(-tv, rep_t_raw, explicit_dp)
                    statuses.append(st2)
            if "match" not in statuses:
                if "trunc" in statuses:
                    soft_flags.append(
                        f"t: raw {candidates[0][1]:.4f} matches reported {rep_t_val} only under truncation"
                    )
                else:
                    calc_disp = " / ".join(f"{n}={tv:.4f}" for n, tv, _, _ in candidates)
                    hard_fails.append(f"t: raw ({calc_disp}), reported {rep_t_val}")

        if rep_df_raw is not None:
            checked_any = True
            df_statuses = [_compare_scalar(dfv, rep_df_raw, explicit_dp)[0] for _, _, dfv, _ in candidates]
            if "match" not in df_statuses:
                if "trunc" in df_statuses:
                    soft_flags.append(f"df: matches reported {rep_df_raw} only under truncation")
                else:
                    calc_disp = " / ".join(f"{n}={dfv:.2f}" for n, _, dfv, _ in candidates)
                    hard_fails.append(f"df: raw ({calc_disp}), reported {rep_df_raw}")

        if rep_p_raw is not None:
            checked_any = True
            op, p_val, p_str = parse_reported_p(rep_p_raw)
            evs = [
                evaluate_p_range_verdict(pv, pv, op, p_val, p_str, allow_one_tailed=True)
                for _, _, _, pv in candidates
            ]
            if any(ev["verdict"] == "PASS" for ev in evs):
                pass
            elif any(ev["reason"] == "one_tailed" for ev in evs):
                soft_flags.append(
                    f"p: raw two-tailed {candidates[0][3]:.4g} disagrees with reported "
                    f"{rep_p_raw}, but matches one-tailed ({candidates[0][3] / 2.0:.4g})"
                )
            elif all(ev["verdict"] == "UNDETERMINED" for ev in evs):
                soft_flags.append(f"could not parse reported p ({rep_p_raw!r})")
            elif all(ev["verdict"] == "FAIL" for ev in evs):
                calc_disp = " / ".join(f"{n}={pv:.4g}" for n, _, _, pv in candidates)
                hard_fails.append(
                    f"p: raw ({calc_disp}) sits on opposite side of alpha=.05 "
                    f"from reported {rep_p_raw} (decision error)"
                )
            else:
                calc_disp = " / ".join(f"{n}={pv:.4g}" for n, _, _, pv in candidates)
                soft_flags.append(f"p: raw ({calc_disp}), reported {rep_p_raw}")

        if not checked_any:
            verdict = "UNDETERMINED"
            detail = f"UNDETERMINED: {target}: no reported t/df/p/n values to compare"
        elif hard_fails:
            verdict = "FAIL"
            detail = f"FAIL: {target}: {'; '.join(hard_fails + soft_flags)}"
        elif soft_flags:
            verdict = "FLAG"
            detail = f"FLAG: {target}: {'; '.join(soft_flags)}"
        else:
            primary = candidates[0]
            verdict = "PASS"
            detail = (
                f"PASS: {target}: raw {primary[0]} t({primary[2]:.1f}) = {primary[1]:.4f}, "
                f"p = {primary[3]:.4g} matches reported values within rounding"
            )
        findings.append(make_finding("raw_ttest", verdict, target, meta_inputs, detail, _REF))

    return build_report(source, "rawcheck", findings)


def check_raw_data(
    csv_path: Union[str, Path],
    reported: Union[str, Path, dict],
    group_col: Optional[str] = None,
    source: Optional[str] = None,
) -> dict:
    """Load a raw per-observation CSV and a reported-statistics spec (path to
    `.yaml`/`.yml`/`.json` or dict) and run `check_raw_rows`.
    """
    csv_p = Path(csv_path)
    with open(csv_p, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [
            {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k is not None}
            for row in reader
        ]
    spec = reported if isinstance(reported, dict) else load_reported_spec(reported)
    src = source if source is not None else str(csv_p)
    return check_raw_rows(rows, spec, group_col=group_col, source=src)
