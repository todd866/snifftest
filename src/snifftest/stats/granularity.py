"""Granularity-based forensic statistics: GRIM, GRIM-percentage, and GRIMMER.

Implements integer-granularity checks for means, proportions/percentages, and
standard deviations derived from discrete/integer-valued scales.

References:
    Brown & Heathers (2017) "The GRIM Test: A Simple Technique Detects Numerous
        Anomalies in the Reporting of Results in Psychology", Social
        Psychological and Personality Science, doi:10.1177/1948550616673876
    Anaya (2016) "The GRIMMER test: A method for testing the validity of
        reported measures of variability", PeerJ Preprints,
        doi:10.7287/peerj.preprints.2400v1
    Heathers & Brown (2019) "GRIMMER", OSF Preprints, doi:10.31234/osf.io/6cn2h
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Union

from ._helpers import (
    _dp_from_str,
    _truncation_consistent,
    _truncation_interval,
    infer_column_dp,
)

__all__ = [
    "infer_column_dp",
    "grim",
    "grim_column",
    "grim_row",
    "grim_percentage",
    "grimmer",
]


def grim(
    mean: Union[str, float],
    n: int,
    scale: float = 1,
    dp: Optional[int] = None,
    convention: str = "both",
) -> dict:
    """GRIM test: check whether a reported mean is possible for `n` integer-valued
    (or fixed-granularity) observations.

    Tests both round-half and toward-zero truncation by default (`convention="both"`)
    per Brown & Heathers (2017): a mean is declared impossible (`possible=False`)
    only when neither rounding convention can produce it.

    Args:
        mean: Reported mean. Pass as a string (e.g. "5.20") to preserve trailing
            zeros for decimal-place inference.
        n: Sample size.
        scale: Granularity step (1 for integers, 0.5 for half-points, etc.).
        dp: Decimal places reported (inferred from `mean` when None).
        convention: "both" (default), "round" (strict round-half), or "truncate".

    Returns:
        dict with 'possible', 'reported_mean', 'n', 'implied_sum',
        'nearest_achievable', 'convention', 'round_half_consistent',
        'truncation_consistent', and 'detail'.
    """
    if isinstance(mean, str):
        if dp is None:
            dp = _dp_from_str(mean)
        mean_val = float(mean)
    else:
        if dp is None:
            dp = _dp_from_str(f"{mean}")
        mean_val = float(mean)

    if n <= 0 or scale <= 0:
        return {
            "possible": None,
            "reported_mean": mean_val,
            "n": n,
            "detail": f"UNDETERMINED: invalid sample size n={n} or scale={scale} — cannot test",
        }

    implied_sum = mean_val * n
    granularity = float(scale)

    half_ulp = 0.5 * (10.0 ** -dp)
    ulp = 10.0 ** -dp
    eps = 1e-9

    lower = math.floor(implied_sum / granularity + eps) * granularity / n
    upper = math.ceil(implied_sum / granularity - eps) * granularity / n
    # Also check strict floor/ceil in case implied_sum sits right on a boundary
    candidates = {
        math.floor(implied_sum / granularity) * granularity / n,
        math.ceil(implied_sum / granularity) * granularity / n,
        lower,
        upper,
    }

    def _round_ok(m: float) -> bool:
        return abs(m - mean_val) <= half_ulp + eps

    def _trunc_ok(m: float) -> bool:
        return _truncation_consistent(m, mean_val, ulp, eps)

    round_consistent = any(_round_ok(m) for m in candidates)
    trunc_consistent = any(_trunc_ok(m) for m in candidates)

    trunc_accepted = convention in ("both", "truncate")
    if convention == "round":
        possible = round_consistent
    else:
        possible = round_consistent or trunc_consistent

    disp_lo = math.floor(implied_sum / granularity) * granularity / n
    disp_hi = math.ceil(implied_sum / granularity) * granularity / n

    result = {
        "possible": possible,
        "reported_mean": mean_val,
        "n": n,
        "implied_sum": round(implied_sum, dp + 2),
        "nearest_achievable": [round(disp_lo, dp + 2), round(disp_hi, dp + 2)],
        "convention": convention,
        "round_half_consistent": round_consistent,
        "truncation_consistent": trunc_consistent,
    }
    if possible:
        if round_consistent:
            result["detail"] = f"PASS: mean {mean_val} is achievable with n={n}"
        else:
            result["detail"] = (
                f"FLAG: mean {mean_val} is achievable with n={n} only under truncation "
                f"(round-down); inconsistent with round-half rounding "
                f"(nearest achievable {disp_lo:.{dp+2}f}/{disp_hi:.{dp+2}f}) but "
                f"not impossible"
            )
    else:
        tried = "round-half and truncation" if trunc_accepted else "round-half"
        result["detail"] = (
            f"FAIL: mean {mean_val} x n={n} = {implied_sum:.4f}; nearest achievable "
            f"means are {disp_lo:.{dp+2}f} and {disp_hi:.{dp+2}f} — impossible for "
            f"integer-granular data at n={n} under {tried} rounding"
        )
    return result


def grim_column(
    means: Sequence[Union[str, float]],
    ns: Union[int, Sequence[int]],
    labels: Optional[Sequence[Optional[str]]] = None,
    scale: float = 1,
    convention: str = "both",
) -> List[dict]:
    """Run GRIM on a column of reported means with automatic column-level dp.

    Infers precision as the maximum decimal places across the column so that
    dropped trailing zeros (e.g., "14.2" alongside "12.47") are handled
    consistently.
    """
    dp = infer_column_dp(means)
    ns_list = [ns] * len(means) if isinstance(ns, int) else list(ns)
    label_list = [None] * len(means) if labels is None else list(labels)

    results = []
    for mean, n, label in zip(means, ns_list, label_list):
        r = grim(mean, n, scale=scale, dp=dp, convention=convention)
        r["column_dp"] = dp
        if label:
            r["label"] = label
        results.append(r)
    return results


def grim_row(
    baseline: Union[str, float],
    end: Union[str, float],
    change: Union[str, float],
    n: int,
    scale: float = 1,
    label: str = "",
    convention: str = "both",
) -> dict:
    """Cross-cell GRIM across baseline, end, and change values in the same row.

    Enforces row-level maximum decimal precision across all three cells and
    checks whether `end - baseline == change` (or `baseline - end == change`)
    within rounding tolerance.
    """
    strs = [
        baseline if isinstance(baseline, str) else f"{baseline}",
        end if isinstance(end, str) else f"{end}",
        change if isinstance(change, str) else f"{change}",
    ]
    row_dp = max(_dp_from_str(s) for s in strs)

    b_val = float(baseline)
    e_val = float(end)
    c_val = float(change)

    r_base = grim(b_val, n, scale=scale, dp=row_dp, convention=convention)
    r_end = grim(e_val, n, scale=scale, dp=row_dp, convention=convention)
    r_change = grim(c_val, n, scale=scale, dp=row_dp, convention=convention)

    diff = e_val - b_val
    tolerance = 1.5 * (10.0 ** -row_dp) + 1e-9
    arith_ok = abs(diff - c_val) <= tolerance or abs(-diff - c_val) <= tolerance

    flags = []
    if r_base["possible"] is False:
        flags.append(f"baseline {b_val} fails GRIM at {row_dp}dp")
    if r_end["possible"] is False:
        flags.append(f"end {e_val} fails GRIM at {row_dp}dp")
    if r_change["possible"] is False:
        flags.append(f"change {c_val} fails GRIM at {row_dp}dp")
    if not arith_ok:
        flags.append(
            f"arithmetic: end-baseline={diff:.{row_dp}f}, reported change={c_val}"
        )

    prefix = f"{label}: " if label else ""
    if flags:
        detail = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        detail = f"PASS: {prefix}all row values consistent at {row_dp}dp"

    return {
        "baseline_grim": r_base,
        "end_grim": r_end,
        "change_grim": r_change,
        "row_dp": row_dp,
        "arithmetic_ok": arith_ok,
        "flags": flags,
        "detail": detail,
    }


def grim_percentage(
    percentage: Union[str, float],
    n: int,
    dp: Optional[int] = None,
    convention: str = "both",
) -> dict:
    """GRIM applied to percentages/proportions derived from discrete counts.

    For `n` participants, a reported percentage must correspond to an integer
    count `k` in `0..n` such that `100 * k / n` rounds (or truncates, under
    `convention="both"`) to the reported percentage.

    Ref: Brown & Heathers (2017) doi:10.1177/1948550616673876
    """
    if isinstance(percentage, str):
        if dp is None:
            dp = _dp_from_str(percentage)
        pct_val = float(percentage)
    else:
        if dp is None:
            dp = 1
        pct_val = float(percentage)

    if n <= 0:
        return {
            "possible": None,
            "reported_percentage": pct_val,
            "n": n,
            "detail": f"UNDETERMINED: invalid sample size n={n} — cannot test",
        }
    if pct_val < 0 or pct_val > 100:
        return {
            "possible": False,
            "reported_percentage": pct_val,
            "n": n,
            "detail": f"FAIL: percentage {pct_val}% is outside [0, 100] — impossible",
        }

    implied_count = (pct_val / 100.0) * n
    half_ulp = 0.5 * (10.0 ** -dp)
    ulp = 10.0 ** -dp
    eps = 1e-9

    lower_count = max(0, math.floor(implied_count))
    upper_count = min(n, math.ceil(implied_count))
    candidates = {lower_count, upper_count}
    if lower_count + 1 <= n:
        candidates.add(lower_count + 1)

    round_ok = any(
        abs((k / n * 100.0) - pct_val) <= half_ulp + eps for k in candidates
    )
    trunc_ok = any(
        _truncation_consistent(k / n * 100.0, pct_val, ulp, eps)
        for k in candidates
    )
    possible = round_ok if convention == "round" else (round_ok or trunc_ok)

    lower_pct = round(lower_count / n * 100.0, dp + 2)
    upper_pct = round(upper_count / n * 100.0, dp + 2)

    result = {
        "possible": possible,
        "reported_percentage": pct_val,
        "n": n,
        "implied_count": round(implied_count, 4),
        "nearest_achievable_pcts": [lower_pct, upper_pct],
        "nearest_achievable_counts": [lower_count, upper_count],
        "round_half_consistent": round_ok,
        "truncation_consistent": trunc_ok,
    }
    if possible:
        result["detail"] = (
            f"PASS: {pct_val}% of {n} = {implied_count:.2f} "
            f"(achievable integer count)"
        )
    else:
        result["detail"] = (
            f"FAIL: {pct_val}% of {n} = {implied_count:.4f} — "
            f"not an integer count. Nearest achievable: "
            f"{lower_pct}% ({lower_count}/{n}) or "
            f"{upper_pct}% ({upper_count}/{n})"
        )
    return result


_DATASET_EXISTS_BUDGET = 200_000


def _integer_dataset_exists(
    k: int, s: int, q: int, lo: int, hi: int, memo: dict
) -> Optional[bool]:
    """Exact memoized DFS testing whether `k` integers in `[lo, hi]` exist with
    sum `s` and sum-of-squares `q`.

    Returns True/False, or None if the memo/recursion budget is exhausted.
    """
    if k > 500:
        return None
    if k == 0:
        return s == 0 and q == 0
    if s < k * lo or s > k * hi:
        return False
    if q * k < s * s:
        return False
    if q > (lo + hi) * s - k * lo * hi:
        return False
    key = (k, s, q)
    if key in memo:
        return memo[key]
    if len(memo) >= _DATASET_EXISTS_BUDGET:
        return None
    found = False
    for v in range(hi, lo - 1, -1):
        sub = _integer_dataset_exists(k - 1, s - v, q - v * v, lo, hi, memo)
        if sub is None:
            return None
        if sub:
            found = True
            break
    memo[key] = found
    return found


def grimmer(
    mean: Union[str, float],
    sd: Union[str, float],
    n: int,
    scale: float = 1,
    dp_mean: Optional[int] = None,
    dp_sd: Optional[int] = None,
    convention: str = "both",
) -> dict:
    """GRIMMER test: check whether a reported SD is possible for `n` integer-valued
    observations with the given mean.

    Applies the GRIM gate, checks parity (`sum(x^2) == sum(x) mod 2`), and for
    `scale == 1` verifies exact representability with a bounded integer DP.
    Exhausted search budgets return `possible=None` (UNDETERMINED), never FAIL.

    Ref: Anaya (2016) doi:10.7287/peerj.preprints.2400v1;
         Heathers & Brown (2019) doi:10.31234/osf.io/6cn2h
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

    if n <= 1 or scale <= 0:
        return {
            "possible": None,
            "n": n,
            "detail": f"UNDETERMINED: invalid sample size n={n} or scale={scale} — cannot test",
        }
    if sd_val < 0:
        return {
            "possible": False,
            "grim_pass": None,
            "detail": f"FAIL: SD ({sd_val}) is negative — impossible",
        }

    eps = 1e-9
    half_mean = 0.5 * (10.0 ** -dp_mean)
    ulp_mean = 10.0 ** -dp_mean
    trunc_allowed = convention in ("both", "truncate")

    lo_round = math.ceil((mean_val - half_mean) * n / scale - eps)
    hi_round = math.floor((mean_val + half_mean) * n / scale + eps)
    round_sums = [k * scale for k in range(lo_round, hi_round + 1)]
    round_sum_set = set(round_sums)
    mean_round_half_consistent = bool(round_sums)

    if trunc_allowed:
        t_lo, t_hi, t_lo_inc, t_hi_inc = _truncation_interval(mean_val, ulp_mean)
        lo_trunc = math.ceil(t_lo * n / scale - (eps if t_lo_inc else -eps))
        hi_trunc = math.floor(t_hi * n / scale + (eps if t_hi_inc else -eps))
        lo_sum = min(lo_round, lo_trunc)
        hi_sum = max(hi_round, hi_trunc)
    else:
        lo_sum, hi_sum = lo_round, hi_round

    candidate_sums = [k * scale for k in range(lo_sum, hi_sum + 1)]
    implied_sum = round(mean_val * n)

    if not candidate_sums:
        return {
            "possible": False,
            "grim_pass": False,
            "round_half_consistent": False,
            "truncation_only": False,
            "detail": (
                f"FAIL: GRIM fails first — mean {mean_val} is impossible for "
                f"integer-granular data at n={n}"
            ),
        }

    half_sd = 0.5 * (10.0 ** -dp_sd)
    ulp_sd = 10.0 ** -dp_sd
    sd_lo = max(0.0, sd_val - half_sd)
    sd_hi = sd_val + half_sd
    if trunc_allowed:
        st_lo, st_hi, _, _ = _truncation_interval(sd_val, ulp_sd)
        sd_lo = min(sd_lo, max(0.0, st_lo))
        sd_hi = max(sd_hi, st_hi)

    valid_sums = []
    per_sum = []
    sumsq_targets = {}
    n_valid_sumsq = 0
    for ts in candidate_sums:
        lo_sumsq = (sd_lo ** 2) * (n - 1) + (ts ** 2) / n
        hi_sumsq = (sd_hi ** 2) * (n - 1) + (ts ** 2) / n
        lo_int = math.ceil(lo_sumsq - eps)
        hi_int = math.floor(hi_sumsq + eps)
        n_ints = max(0, hi_int - lo_int + 1)
        if n_ints and scale == 1:
            ts_int = int(round(ts))
            parity = ts_int % 2
            first = lo_int if lo_int % 2 == parity else lo_int + 1
            if first > hi_int:
                n_ints = 0
            else:
                n_ints = (hi_int - first) // 2 + 1
                sumsq_targets[ts_int] = list(range(first, hi_int + 1, 2))
        per_sum.append(
            {
                "sum": ts,
                "sumsq_range": [round(lo_sumsq, 4), round(hi_sumsq, 4)],
                "n_valid_sumsq": n_ints,
            }
        )
        if n_ints:
            valid_sums.append(ts)
            n_valid_sumsq += n_ints

    # Order valid_sums with round-half-consistent sums first so we know whether
    # representability requires truncation of the mean.
    ordered_valid_sums = [ts for ts in valid_sums if ts in round_sum_set] + [
        ts for ts in valid_sums if ts not in round_sum_set
    ]

    representable: Optional[bool] = None
    matched_round_half_sum = False
    if ordered_valid_sums and scale == 1:
        representable = False
        checked = 0
        for ts in ordered_valid_sums:
            ts_int = int(round(ts))
            dev = sd_hi * (n - 1) / math.sqrt(n)
            lo_b = math.floor(ts_int / n - dev)
            hi_b = math.ceil(ts_int / n + dev)
            memo: dict = {}
            for q in sumsq_targets.get(ts_int, []):
                checked += 1
                if checked > 200:
                    representable = None
                    break
                exists = _integer_dataset_exists(n, ts_int, q, lo_b, hi_b, memo)
                if exists is None:
                    representable = None
                elif exists:
                    representable = True
                    if ts in round_sum_set:
                        matched_round_half_sum = True
                    break
            if representable is True or checked > 200:
                break
        if checked > 200 and representable is not True:
            representable = None
    elif ordered_valid_sums and scale != 1:
        matched_round_half_sum = any(ts in round_sum_set for ts in ordered_valid_sums)

    if not valid_sums:
        possible: Optional[bool] = False
    elif scale != 1:
        possible = True
    else:
        possible = representable

    truncation_only = bool(possible) and (
        not mean_round_half_consistent or not matched_round_half_sum
    )

    result = {
        "possible": possible,
        "grim_pass": True,
        "round_half_consistent": mean_round_half_consistent,
        "truncation_only": truncation_only,
        "reported_mean": mean_val,
        "reported_sd": sd_val,
        "n": n,
        "implied_sum": implied_sum,
        "candidate_sums": candidate_sums,
        "valid_sums": valid_sums,
        "per_sum": per_sum,
        "n_valid_sumsq": n_valid_sumsq,
    }
    if possible:
        if truncation_only:
            result["detail"] = (
                f"FLAG: SD={sd_val} with mean={mean_val}, n={n} is achievable "
                f"only under truncation (round-down) for the mean; inconsistent "
                f"with round-half rounding (valid sum(s): {valid_sums}; "
                f"{n_valid_sumsq} sum-of-squares target(s))."
            )
        else:
            result["detail"] = (
                f"PASS: SD={sd_val} is achievable with mean={mean_val}, n={n} "
                f"(valid sum(s): {valid_sums}; {n_valid_sumsq} sum-of-squares target(s))."
            )
    elif possible is None:
        result["detail"] = (
            f"UNDETERMINED: SD={sd_val} with mean={mean_val}, n={n} could not be "
            f"resolved — the integer-dataset search exceeded its budget before "
            f"proving or refuting existence; cannot test."
        )
    else:
        result["detail"] = (
            f"FAIL: SD={sd_val} is impossible with mean={mean_val}, n={n} — no "
            f"integer dataset achieves the reported mean and SD for any "
            f"GRIM-consistent sum {candidate_sums}."
        )
    return result
