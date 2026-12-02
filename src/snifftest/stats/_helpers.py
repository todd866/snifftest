"""Internal shared numeric, precision, and p-value comparison helpers.

All forensic checks share these rounding-interval primitives so that honest
rounding never produces a false impossibility verdict (the forensic cardinal
rule: never brand possible data impossible).
"""

from __future__ import annotations

import math
import re
from typing import Optional, Sequence, Tuple, Union

ALPHA = 0.05
_EPS = 1e-12


def _dp_from_str(s: str) -> int:
    """Extract decimal places from a string representation of a number."""
    s = s.strip()
    if "." in s:
        return len(s.split(".")[-1])
    return 0


def _p_half_ulp(p: Union[str, float, int]) -> float:
    """Half a unit of the last printed digit of a reported p-value.

    Handles scientific notation (e.g., '1e-05' -> 5e-6) and bare integers
    ('1', '0' treated as conventional 2-dp table precision, half-ulp 0.005).
    """
    s = (p if isinstance(p, str) else f"{p}").strip().lower()
    if "e" in s:
        try:
            mantissa, exponent = s.split("e", 1)
            dp = max(0, _dp_from_str(mantissa) - int(exponent))
        except ValueError:
            dp = 2
    elif "." in s:
        dp = _dp_from_str(s)
    else:
        dp = 2
    return 0.5 * (10.0 ** -dp)


def _truncation_interval(
    reported: float, ulp: float
) -> Tuple[float, float, bool, bool]:
    """Interval of true values whose toward-zero truncation prints as `reported`.

    Returns (lo, hi, lo_inclusive, hi_inclusive):
      reported > 0:  [reported, reported + ulp)
      reported < 0:  (reported - ulp, reported]
      reported == 0: (-ulp, +ulp)
    """
    if reported > 0:
        return reported, reported + ulp, True, False
    if reported < 0:
        return reported - ulp, reported, False, True
    return -ulp, ulp, False, False


def _truncation_consistent(
    true_val: float, reported: float, ulp: float, eps: float = 1e-9
) -> bool:
    """Check whether `true_val` lies in the toward-zero truncation preimage."""
    lo, hi, lo_inc, hi_inc = _truncation_interval(reported, ulp)
    lo_ok = true_val >= lo - eps if lo_inc else true_val > lo + eps
    hi_ok = true_val <= hi + eps if hi_inc else true_val < hi - eps
    return lo_ok and hi_ok


def infer_column_dp(values: Sequence[Union[str, float, int]]) -> int:
    """Infer decimal-place precision for a column of reported values.

    Tables frequently drop trailing zeros (e.g., "14.2" alongside "12.47").
    The effective precision is the maximum decimal places across the column.
    Pass strings to preserve printed trailing zeros.
    """
    max_dp = 0
    for v in values:
        s = v if isinstance(v, str) else f"{v}"
        max_dp = max(max_dp, _dp_from_str(s))
    return max_dp


def _as_str(v) -> str:
    """Preserve strings (including trailing zeros); format numbers consistently."""
    return v if isinstance(v, str) else f"{v}"


def _num(v) -> Optional[float]:
    """Coerce a value to float, returning None for non-numeric or bool values."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        val = float(str(v).strip().replace("\u2212", "-"))
        return None if math.isnan(val) else val
    except (TypeError, ValueError):
        return None


def _int(v) -> Optional[int]:
    """Coerce exact integer values (including numeric strings like '22') to int."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v.is_integer() else None
    if isinstance(v, str):
        try:
            f = float(v.strip())
        except (ValueError, AttributeError):
            return None
        return int(f) if math.isfinite(f) and f.is_integer() else None
    return None


def _reported_claims_significance(
    p_op: str, p: Optional[float]
) -> Optional[bool]:
    """Return True if reported p claims significance at alpha = 0.05, False if
    non-significant, or None when ambiguous (e.g., 'p = 0.05', 'p < 0.10').
    """
    if p_op == "ns":
        return False
    if p is None:
        return None
    if p_op in ("<", "<="):
        return True if p <= ALPHA + _EPS else None
    if p_op in (">", ">="):
        return False if p >= ALPHA - _EPS else None
    if p < ALPHA - _EPS:
        return True
    if p > ALPHA + _EPS:
        return False
    return None


def parse_reported_p(reported_p) -> Tuple[str, Optional[float], str]:
    """Parse a reported p-value into (operator, float_value, printed_digits).

    Accepts floats or strings with optional comparison operators, optional
    leading 'p', unicode minus/inequalities, and trailing significance markers
    (*, **, dagger). Returns (op, value_or_None, printed_str) where op is one
    of '=', '<', '>', '<=', '>=', 'ns'.
    """
    if reported_p is None:
        return "=", None, ""
    if isinstance(reported_p, bool):
        return "=", None, str(reported_p)
    if isinstance(reported_p, (int, float)):
        s = f"{reported_p}"
        return "=", float(reported_p), s
    s = str(reported_p).strip()
    s = re.sub(r"[\s]*[*†‡]+$", "", s)
    low = s.lower().replace(".", "").replace(" ", "")
    if low in ("ns", "pns"):
        return "ns", None, s
    m = re.match(
        r"^[pP]?\s*(?P<op><=|>=|[=<>≈≤≥])?\s*(?P<num>[-−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
        s,
    )
    if not m:
        return "=", None, s
    op = m.group("op") or "="
    op = {"≈": "=", "≤": "<=", "≥": ">="}.get(op, op)
    num = m.group("num")
    try:
        val = float(num.replace("−", "-"))
    except ValueError:
        return op, None, num
    return op, val, num


def reported_p_verdict(p_calc: float, reported_p) -> dict:
    """Compare a recomputed point p-value against a reported p-value claim.

    Shared p-consistency judgement for table-mode recalculation checks.
    Honours comparison operators ('<0.001', 'ns', '=0.03') and detects
    significance decision flips across alpha = 0.05.
    """

    def _undetermined(note: str) -> dict:
        return {
            "verdict": "UNDETERMINED",
            "reported_op": None,
            "reported_p": None,
            "consistent": None,
            "decision_flip": False,
            "note": note,
        }

    try:
        p_calc = float(p_calc)
    except (TypeError, ValueError):
        return _undetermined(
            f"could not interpret the recomputed p ({p_calc!r}) — cannot check"
        )
    if math.isnan(p_calc):
        return _undetermined("recomputed p is NaN — cannot check")

    op, pval, pstr = parse_reported_p(reported_p)
    if op != "ns" and pval is None and str(pstr).strip():
        return _undetermined(
            f"could not parse the reported p ({reported_p!r}) — cannot check"
        )
    if pval is not None and not (0.0 <= pval <= 1.0):
        return _undetermined(
            f"reported p ({reported_p!r}) is outside [0, 1] — cannot check"
        )

    half = _p_half_ulp(pstr) if pstr else 0.0

    if op == "ns":
        consistent = p_calc > ALPHA - _EPS
    elif op in ("<", "<="):
        consistent = pval is None or p_calc <= pval + half + _EPS
    elif op in (">", ">="):
        consistent = pval is None or p_calc >= pval - half - _EPS
    else:
        if pval is None:
            consistent = True
        elif pval - half <= 0.0:
            consistent = 0.0 <= p_calc < pval + half + _EPS
        else:
            ratio = max(p_calc, 1e-20) / max(pval, 1e-20)
            consistent = 0.1 < ratio < 10.0

    claims_sig = _reported_claims_significance(op, pval)
    if p_calc < ALPHA - half - _EPS:
        calc_sig: Optional[bool] = True
    elif p_calc > ALPHA + half + _EPS:
        calc_sig = False
    else:
        calc_sig = None
    decision_flip = (
        claims_sig is not None
        and calc_sig is not None
        and claims_sig != calc_sig
    )

    if consistent and not decision_flip:
        verdict, note = "PASS", "consistent within rounding"
    elif decision_flip:
        verdict = "FLAG"
        note = "significance decision at alpha = .05 flips (reported vs recomputed)"
    else:
        verdict, note = "FLAG", "inconsistent (reporting error)"

    return {
        "verdict": verdict,
        "reported_op": op,
        "reported_p": pval,
        "consistent": consistent,
        "decision_flip": decision_flip,
        "note": note,
    }


def _p_range_consistent(
    p_lo: float, p_hi: float, p_op: str, p: Optional[float], p_str: str
) -> bool:
    """Return True if a reported p claim is consistent with the recomputed range [p_lo, p_hi]."""
    if p_op == "ns":
        return p_hi > ALPHA - _EPS
    if p is None:
        return True
    if p_op == "=":
        if "e" in p_str.lower():
            half_ulp = _p_half_ulp(p_str)
        else:
            half_ulp = 0.5 * (10.0 ** -_dp_from_str(p_str)) if p_str else 0.0
        return p_lo <= p + half_ulp + _EPS and p_hi >= max(0.0, p - half_ulp) - _EPS
    if p_op in ("<", "<="):
        return p_lo <= p + _EPS
    if p_op in (">", ">="):
        return p_hi >= p - _EPS
    return True


def evaluate_p_range_verdict(
    p_lo: float,
    p_hi: float,
    p_op: str,
    p_val: Optional[float],
    p_str: str,
    allow_one_tailed: bool = True,
) -> dict:
    """Evaluate a reported p claim against a recomputed two-tailed p-value interval
    `[p_lo, p_hi]`, matching Nuijten et al. (2016) statcheck semantics.

    Returns a dict with:
      - `verdict`: "PASS" | "FLAG" | "FAIL" | "UNDETERMINED"
      - `reason`: "two_tailed" | "one_tailed" | "decision_error" | "reporting_error" | "invalid_p"
      - `one_tailed_range`: [p_lo / 2, p_hi / 2] (when `allow_one_tailed`)
    """
    if p_op != "ns" and (p_val is None or not (0.0 <= p_val <= 1.0)):
        return {
            "verdict": "UNDETERMINED",
            "reason": "invalid_p",
            "one_tailed_range": [p_lo / 2.0, p_hi / 2.0] if allow_one_tailed else None,
        }

    if _p_range_consistent(p_lo, p_hi, p_op, p_val, p_str):
        return {
            "verdict": "PASS",
            "reason": "two_tailed",
            "one_tailed_range": [p_lo / 2.0, p_hi / 2.0] if allow_one_tailed else None,
        }

    if allow_one_tailed:
        ot_lo, ot_hi = p_lo / 2.0, p_hi / 2.0
        if _p_range_consistent(ot_lo, ot_hi, p_op, p_val, p_str):
            return {
                "verdict": "FLAG",
                "reason": "one_tailed",
                "one_tailed_range": [ot_lo, ot_hi],
            }

    claims_sig = _reported_claims_significance(p_op, p_val)
    if p_lo > ALPHA + _EPS:
        recomputed_side: Optional[bool] = False
    elif p_hi < ALPHA - _EPS:
        recomputed_side = True
    else:
        recomputed_side = None

    if (
        claims_sig is not None
        and recomputed_side is not None
        and claims_sig != recomputed_side
    ):
        return {
            "verdict": "FAIL",
            "reason": "decision_error",
            "one_tailed_range": [p_lo / 2.0, p_hi / 2.0] if allow_one_tailed else None,
        }

    return {
        "verdict": "FLAG",
        "reason": "reporting_error",
        "one_tailed_range": [p_lo / 2.0, p_hi / 2.0] if allow_one_tailed else None,
    }
