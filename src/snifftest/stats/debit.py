"""DEBIT: DEscriptive BInary Test (Heathers & Brown 2019).

For binary data taking values in {0, 1} (or any two-point coding {lo, hi}),
the sample mean uniquely determines the count of successes `k`, which in turn
uniquely determines the sample standard deviation:

    s = (hi - lo) * sqrt(k * (n - k) / (n * (n - 1)))

DEBIT checks whether ANY integer count `k` in `0..n` simultaneously produces
both the reported mean and the reported standard deviation within their
rounding intervals.

Ref: Heathers & Brown (2019) "DEBIT: A simple test for binary data granularity",
     OSF Preprints, https://osf.io/pm825
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

from ._helpers import _dp_from_str, _truncation_interval

__all__ = ["debit"]


def debit(
    mean: Union[str, float],
    sd: Union[str, float],
    n: int,
    dp_mean: Optional[int] = None,
    dp_sd: Optional[int] = None,
    values: Tuple[float, float] = (0.0, 1.0),
    ddof: int = 1,
    convention: str = "both",
) -> dict:
    """DEBIT test: check whether a reported mean and SD are consistent for `n`
    binary observations taking values in `values` (default `(0.0, 1.0)`).

    Args:
        mean: Reported mean (pass string to preserve trailing zeros, e.g. "0.50").
        sd: Reported standard deviation (pass string to preserve trailing zeros).
        n: Sample size.
        dp_mean: Decimal places of reported mean (inferred if None).
        dp_sd: Decimal places of reported SD (inferred if None).
        values: Two-point binary coding `(lo, hi)` (default `(0.0, 1.0)`).
        ddof: Delta degrees of freedom: `1` for sample SD (default, standard),
            `0` for population SD.
        convention: Rounding convention: `"both"` (accepts round-half or
            toward-zero truncation, default) or `"round"` (strict round-half).

    Returns:
        dict with 'possible', 'reported_mean', 'reported_sd', 'n',
        'candidate_ks', 'matching_ks', 'expected_sds', and 'detail'.
    """
    if isinstance(mean, str):
        if dp_mean is None:
            dp_mean = _dp_from_str(mean)
        mean_val = float(mean)
    else:
        if dp_mean is None:
            dp_mean = _dp_from_str(f"{mean}")
        mean_val = float(mean)

    if isinstance(sd, str):
        if dp_sd is None:
            dp_sd = _dp_from_str(sd)
        sd_val = float(sd)
    else:
        if dp_sd is None:
            dp_sd = _dp_from_str(f"{sd}")
        sd_val = float(sd)

    lo_v, hi_v = float(values[0]), float(values[1])
    span = hi_v - lo_v
    if n <= ddof or n <= 0 or span <= 0:
        return {
            "possible": None,
            "reported_mean": mean_val,
            "reported_sd": sd_val,
            "n": n,
            "detail": (
                f"UNDETERMINED: invalid sample size n={n} (ddof={ddof}) or "
                f"binary coding {values} — cannot test"
            ),
        }
    if sd_val < 0:
        return {
            "possible": False,
            "reported_mean": mean_val,
            "reported_sd": sd_val,
            "n": n,
            "candidate_ks": [],
            "matching_ks": [],
            "expected_sds": [],
            "detail": f"FAIL: SD ({sd_val}) is negative — impossible",
        }

    eps = 1e-9
    trunc_allowed = convention in ("both", "truncate")

    half_m = 0.5 * (10.0 ** -dp_mean)
    ulp_m = 10.0 ** -dp_mean
    m_lo = mean_val - half_m
    m_hi = mean_val + half_m
    if trunc_allowed:
        tm_lo, tm_hi, _, _ = _truncation_interval(mean_val, ulp_m)
        m_lo = min(m_lo, tm_lo)
        m_hi = max(m_hi, tm_hi)

    half_s = 0.5 * (10.0 ** -dp_sd)
    ulp_s = 10.0 ** -dp_sd
    s_lo = max(0.0, sd_val - half_s)
    s_hi = sd_val + half_s
    if trunc_allowed:
        ts_lo, ts_hi, _, _ = _truncation_interval(sd_val, ulp_s)
        s_lo = min(s_lo, max(0.0, ts_lo))
        s_hi = max(s_hi, ts_hi)

    if m_hi < lo_v - eps or m_lo > hi_v + eps:
        return {
            "possible": False,
            "reported_mean": mean_val,
            "reported_sd": sd_val,
            "n": n,
            "candidate_ks": [],
            "matching_ks": [],
            "expected_sds": [],
            "detail": (
                f"FAIL: mean {mean_val} lies outside binary coding range "
                f"[{lo_v}, {hi_v}] — impossible"
            ),
        }

    # Candidate counts k of `hi_v` observations: mean(k) = lo_v + (k / n) * span
    k_lo = max(0, math.ceil(((m_lo - lo_v) / span) * n - eps))
    k_hi = min(n, math.floor(((m_hi - lo_v) / span) * n + eps))

    candidate_ks: List[int] = []
    matching_ks: List[int] = []
    expected_sds: List[float] = []

    for k in range(k_lo, k_hi + 1):
        m_k = lo_v + (k / n) * span
        # Check exact rounding/truncation membership for mean
        m_round_ok = abs(m_k - mean_val) <= half_m + eps
        m_trunc_ok = False
        if trunc_allowed:
            tm_lo, tm_hi, lo_inc, hi_inc = _truncation_interval(mean_val, ulp_m)
            m_trunc_ok = (
                (m_k >= tm_lo - eps if lo_inc else m_k > tm_lo + eps)
                and (m_k <= tm_hi + eps if hi_inc else m_k < tm_hi - eps)
            )
        if not (m_round_ok or m_trunc_ok):
            continue

        candidate_ks.append(k)
        # Exact binary variance: span^2 * k * (n - k) / (n * (n - ddof))
        sd_k = span * math.sqrt((k * (n - k)) / (n * (n - ddof)))
        expected_sds.append(round(sd_k, dp_sd + 3))

        s_round_ok = abs(sd_k - sd_val) <= half_s + eps
        s_trunc_ok = False
        if trunc_allowed:
            ts_lo, ts_hi, lo_inc, hi_inc = _truncation_interval(sd_val, ulp_s)
            s_trunc_ok = (
                (sd_k >= ts_lo - eps if lo_inc else sd_k > ts_lo + eps)
                and (sd_k <= ts_hi + eps if hi_inc else sd_k < ts_hi - eps)
            )
        if s_round_ok or s_trunc_ok:
            matching_ks.append(k)

    possible = len(matching_ks) > 0
    result = {
        "possible": possible,
        "reported_mean": mean_val,
        "reported_sd": sd_val,
        "n": n,
        "ddof": ddof,
        "values": list(values),
        "candidate_ks": candidate_ks,
        "matching_ks": matching_ks,
        "expected_sds": expected_sds,
    }
    if possible:
        k0 = matching_ks[0]
        sd0 = span * math.sqrt((k0 * (n - k0)) / (n * (n - ddof)))
        result["detail"] = (
            f"PASS: binary mean={mean_val}, SD={sd_val} achievable at n={n} "
            f"(e.g. k={k0}/{n} -> exact SD={sd0:.{dp_sd + 2}f})"
        )
    elif not candidate_ks:
        result["detail"] = (
            f"FAIL: binary mean={mean_val} is impossible at n={n} "
            f"(no integer count k in 0..{n} reproduces mean within rounding)"
        )
    else:
        lo_exp = min(expected_sds)
        hi_exp = max(expected_sds)
        result["detail"] = (
            f"FAIL: binary mean={mean_val}, SD={sd_val} mutually impossible at "
            f"n={n}. Candidate counts k={candidate_ks} require SD in "
            f"[{lo_exp:.{dp_sd + 2}f}, {hi_exp:.{dp_sd + 2}f}]"
        )
    return result
