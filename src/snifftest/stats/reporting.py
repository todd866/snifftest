"""Descriptive and structural reporting-integrity checks.

Covers:
  - SD/SE confusion (`check_sd_se_confusion`)
  - Quick SD range bound (`quick_sd_check`) and SD sign check (`check_sd_positive`)
  - Frozen longitudinal SDs (`check_frozen_sds`)
  - Variance-ratio homogeneity/similarity (`variance_ratio_test`)
  - Effect-size / Cohen's d / CI / p consistency (`effect_size_consistency`)
  - Change-score arithmetic (`check_change_arithmetic`)
  - Pre/post/change SD correlation bound (`correlation_bound`)
  - Contingency table marginal consistency (`check_contingency_table`)
  - Mean/SD vs Median/IQR consistency (`check_mean_median_consistency`)
  - Correlation-matrix positive semi-definiteness feasibility under rounding
    (`check_correlation_matrix_psd`)

References:
    Heathers (2025) "An Introduction to Forensic Metascience",
        doi:10.5281/zenodo.14871843
    Jane (2024) Correlation bound method
    Hozo, Djulbegovic & Hozo (2005) doi:10.1186/1471-2288-5-13
    Wan, Wang, Liu & Tong (2014) doi:10.1186/1471-2288-14-135
    Luo, Wan, Liu & Tong (2018) doi:10.1177/0962280216669183
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats as sp

from ._helpers import _EPS, _dp_from_str, reported_p_verdict

__all__ = [
    "check_sd_se_confusion",
    "quick_sd_check",
    "check_sd_positive",
    "check_frozen_sds",
    "variance_ratio_test",
    "effect_size_consistency",
    "check_change_arithmetic",
    "correlation_bound",
    "check_contingency_table",
    "check_mean_median_consistency",
    "check_correlation_matrix_psd",
    "check_subgroup_aggregate",
    "parse_relative_change_claim",
    "check_relative_change",
    "check_mean_sd_ci",
    "check_pre_post_column_swap",
]


def check_sd_positive(sd: float, label: str = "") -> dict:
    """Standard deviations cannot be negative."""
    ok = sd >= 0
    prefix = f"{label}: " if label else ""
    return {
        "possible": ok,
        "sd": sd,
        "detail": (
            f"{'PASS' if ok else 'FAIL'}: {prefix}SD = {sd}"
            f"{'' if ok else ' — IMPOSSIBLE: standard deviation cannot be negative'}"
        ),
    }


def check_sd_se_confusion(
    reported_sd: float,
    n: int,
    label: str = "",
    known_range: Optional[Tuple[float, float]] = None,
) -> dict:
    """Check whether a reported SD might actually be a standard error (SE) or
    exceeds the plausible variable range.

    Ref: Heathers (2025) ch. "Confusing SD and SE"
    """
    if n <= 0:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: invalid sample size n={n} — cannot test",
        }
    if reported_sd < 0:
        return {
            "possible": False,
            "reported_sd": reported_sd,
            "n": n,
            "detail": f"FAIL: reported SD ({reported_sd}) is negative — impossible",
        }

    implied_se = reported_sd / math.sqrt(n)
    implied_sd_from_se = reported_sd * math.sqrt(n)

    flags: List[str] = []
    if known_range is not None:
        data_range = known_range[1] - known_range[0]
        if data_range > 0:
            if reported_sd > data_range:
                flags.append(
                    f"reported SD ({reported_sd}) exceeds data range "
                    f"({data_range}) — may be mislabeled"
                )
            if n > 10 and reported_sd < data_range * 0.05:
                flags.append(
                    f"reported SD ({reported_sd}) is very small relative to "
                    f"range ({data_range}) — might be SE. "
                    f"If SE, true SD ~ {implied_sd_from_se:.2f}"
                )

    prefix = f"{label}: " if label else ""
    result = {
        "reported_sd": reported_sd,
        "n": n,
        "implied_se_if_sd": round(implied_se, 4),
        "implied_sd_if_se": round(implied_sd_from_se, 4),
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {prefix}SD={reported_sd} (implies SE={implied_se:.4f} for n={n})"
        )
    return result


def quick_sd_check(
    sd: Union[str, float],
    n: Optional[int],
    lo: float,
    hi: float,
    label: str = "",
    dp_sd: Optional[int] = None,
) -> dict:
    """Check whether a reported SD is possible/plausible given variable bounds
    `[lo, hi]`.

    Uses the exact finite-sample maximum SD
    `range * sqrt(floor(n/2) * ceil(n/2) / (n * (n - 1)))` when `n >= 2` and
    compares the lower rounding edge `sd - 0.5 ulp` against that bound.

    Ref: Heathers (2025) ch. "The 'quick' SD check"
    """
    if dp_sd is None:
        dp_sd = _dp_from_str(sd if isinstance(sd, str) else f"{sd}")
    sd_val = float(sd)
    data_range = hi - lo
    if data_range <= 0:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: invalid bounds [{lo}, {hi}] — cannot test",
        }
    if sd_val < 0:
        return {
            "possible": False,
            "sd": sd_val,
            "detail": f"FAIL: SD ({sd_val}) is negative — impossible",
        }

    if n is not None and n >= 2:
        k_lo = n // 2
        k_hi = n - k_lo
        max_possible_sd = data_range * math.sqrt(k_lo * k_hi / (n * (n - 1)))
    else:
        max_possible_sd = data_range / 2.0

    uniform_sd = data_range / math.sqrt(12.0)
    half_ulp_sd = 0.5 * (10.0 ** -dp_sd)

    flags: List[str] = []
    if sd_val - half_ulp_sd > max_possible_sd + 1e-9:
        flags.append(
            f"SD ({sd_val}) exceeds the maximum achievable SD "
            f"({max_possible_sd:.2f}) for data confined to [{lo}, {hi}]"
            f"{'' if n is None else f' at n={n}'} even allowing for rounding "
            f"— IMPOSSIBLE (assumes values stay within the stated range)"
        )
    if sd_val > uniform_sd * 1.5:
        flags.append(
            f"SD ({sd_val}) exceeds 1.5x uniform SD ({uniform_sd:.2f}) "
            f"— data must be heavily bimodal or contain outliers"
        )

    prefix = f"{label}: " if label else ""
    result = {
        "sd": sd_val,
        "data_range": data_range,
        "max_possible_sd": round(max_possible_sd, 4),
        "uniform_sd": round(uniform_sd, 4),
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {prefix}SD={sd_val} within plausible range for [{lo}, {hi}]"
        )
    return result


def check_frozen_sds(
    sds: Sequence[Sequence[float]],
    labels: Optional[Sequence[str]] = None,
    group_labels: Optional[Sequence[str]] = None,
) -> dict:
    """Check whether standard deviations are suspiciously identical across
    multiple measurement occasions (longitudinal timepoints).
    """
    if not sds:
        return {
            "sufficient_data": False,
            "detail": "UNDETERMINED: no SD series provided — cannot test",
        }
    label_list = (
        list(labels)
        if labels is not None
        else [f"series_{i}" for i in range(len(sds))]
    )

    frozen = []
    for sd_series, lbl in zip(sds, label_list):
        if len(sd_series) >= 2 and len(set(sd_series)) == 1:
            frozen.append(lbl)

    n_frozen = len(frozen)
    n_total = len(sds)
    frac = n_frozen / n_total if n_total > 0 else 0.0

    flags: List[str] = []
    if frac > 0.5:
        flags.append(
            f"{n_frozen}/{n_total} ({frac:.0%}) SD series are perfectly "
            f"constant across all timepoints"
        )
    if n_frozen >= 5:
        flags.append(
            "5+ frozen SD series is unlikely in real longitudinal data"
        )

    result = {
        "n_frozen": n_frozen,
        "n_total": n_total,
        "frozen_fraction": round(frac, 4),
        "frozen_series": frozen,
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {n_frozen}/{n_total} SD series are constant "
            f"({frac:.0%}) — within normal range"
        )
    return result


def variance_ratio_test(
    sds: Sequence[float],
    ns: Sequence[int],
    labels: Optional[Sequence[str]] = None,
) -> dict:
    """Check whether group SDs are implausibly uniform or strongly heterogeneous."""
    if len(sds) < 2 or len(ns) != len(sds):
        return {
            "detail": "UNDETERMINED: need at least 2 groups for variance ratio test"
        }
    if any(sd < 0 for sd in sds):
        return {
            "possible": False,
            "detail": "FAIL: a negative SD is impossible",
        }
    if any(n <= 1 for n in ns):
        return {
            "detail": "UNDETERMINED: all groups must have n >= 2 for variance ratio test"
        }

    label_list = (
        list(labels)
        if labels is not None
        else [f"Group {i + 1}" for i in range(len(sds))]
    )

    variances = [sd ** 2 for sd in sds]
    max_var = max(variances)
    min_var = min(variances)

    if min_var == 0:
        return {
            "f_ratio": None,
            "suspiciously_similar": False,
            "sds": dict(zip(label_list, [round(s, 4) for s in sds])),
            "flags": [
                "at least one group has SD = 0 (constant group) — variance ratio undefined"
            ],
            "detail": (
                "FLAG: at least one group has SD = 0 (constant group); "
                "variance ratio is undefined — not evidence of error"
            ),
        }

    f_ratio = max_var / min_var
    max_idx = variances.index(max_var)
    min_idx = variances.index(min_var)

    df1 = ns[max_idx] - 1
    df2 = ns[min_idx] - 1
    p_value = float(min(1.0, sp.f.sf(f_ratio, df1, df2) * 2))

    total_n = sum(ns)
    suspiciously_similar = f_ratio < 1.05 and total_n < 100 and len(sds) >= 3

    flags: List[str] = []
    if suspiciously_similar:
        flags.append(
            f"SDs are suspiciously similar (F={f_ratio:.4f}) for "
            f"small samples (total n={total_n})"
        )
    if p_value < 0.01:
        flags.append(
            f"Significant variance heterogeneity (F={f_ratio:.2f}, p={p_value:.4f})"
        )

    result = {
        "f_ratio": round(f_ratio, 4),
        "p_value": round(p_value, 6),
        "suspiciously_similar": suspiciously_similar,
        "sds": dict(zip(label_list, [round(s, 4) for s in sds])),
        "max_group": label_list[max_idx],
        "min_group": label_list[min_idx],
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: variance ratio F={f_ratio:.2f} between "
            f"{label_list[max_idx]} and {label_list[min_idx]} (p={p_value:.4f})"
        )
    return result


def effect_size_consistency(
    mean1: float,
    sd1: float,
    n1: int,
    mean2: float,
    sd2: float,
    n2: int,
    reported_d: Optional[float] = None,
    reported_p: Union[str, float, None] = None,
    reported_ci_lower: Optional[float] = None,
    reported_ci_upper: Optional[float] = None,
) -> dict:
    """Check mutual consistency of reported Cohen's d, p-value, and 95% CI
    against group means, SDs, and sample sizes (RIVETS-style check).
    """
    if sd1 < 0 or sd2 < 0:
        return {
            "possible": False,
            "consistent": False,
            "detail": "FAIL: a negative SD is impossible",
        }
    if n1 <= 1 or n2 <= 1:
        return {
            "possible": None,
            "detail": (
                f"UNDETERMINED: invalid sample sizes (n1={n1}, n2={n2}) — cannot test"
            ),
        }

    pooled_sd = math.sqrt(((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2) / (n1 + n2 - 2))
    if pooled_sd == 0:
        return {
            "possible": None,
            "detail": (
                "UNDETERMINED: degenerate: cannot compute the effect size "
                "(pooled SD is 0 / zero variance); not evidence of error"
            ),
        }

    calc_d = (mean1 - mean2) / pooled_sd
    # Also compute Hedges' g so a small-sample bias-corrected effect size isn't
    # falsely flagged as inconsistent with Cohen's d.
    df_pool = n1 + n2 - 2
    j_corr = 1.0 - 3.0 / (4.0 * df_pool - 1.0)
    calc_g = calc_d * j_corr

    se = math.sqrt(sd1 ** 2 / n1 + sd2 ** 2 / n2)
    t_val = (mean1 - mean2) / se if se > 0 else float("inf")
    num = (sd1 ** 2 / n1 + sd2 ** 2 / n2) ** 2
    den = (sd1 ** 2 / n1) ** 2 / (n1 - 1) + (sd2 ** 2 / n2) ** 2 / (n2 - 1)
    df = num / den if den > 0 else 1.0
    calc_p = float(sp.t.sf(abs(t_val), df) * 2)

    diff = mean1 - mean2
    t_crit = float(sp.t.ppf(0.975, df))
    ci_lower = float(diff - t_crit * se)
    ci_upper = float(diff + t_crit * se)

    flags: List[str] = []
    if reported_d is not None:
        # Compare magnitude-aware (sign convention may swap group1 - group2 vs group2 - group1)
        d_diff = min(
            abs(calc_d - reported_d),
            abs(-calc_d - reported_d),
            abs(calc_g - reported_d),
            abs(-calc_g - reported_d),
        )
        if d_diff > 0.1:
            flags.append(
                f"Cohen's d: calculated {calc_d:.3f} (Hedges' g {calc_g:.3f}), "
                f"reported {reported_d:.3f} (diff {d_diff:.3f})"
            )

    if reported_p is not None:
        cmp = reported_p_verdict(calc_p, reported_p)
        if cmp["verdict"] == "FLAG":
            flags.append(
                f"p-value: calculated {calc_p:.2e}, reported {reported_p} "
                f"({cmp['note']})"
            )

    if reported_ci_lower is not None and reported_ci_upper is not None:
        ci_lower_diff = abs(ci_lower - reported_ci_lower)
        ci_upper_diff = abs(ci_upper - reported_ci_upper)
        # Also allow reversed sign convention (group2 - group1)
        rev_lower_diff = abs(-ci_upper - reported_ci_lower)
        rev_upper_diff = abs(-ci_lower - reported_ci_upper)
        tol_ci = max(0.5, 0.1 * abs(ci_upper - ci_lower))
        if (ci_lower_diff > tol_ci or ci_upper_diff > tol_ci) and (
            rev_lower_diff > tol_ci or rev_upper_diff > tol_ci
        ):
            flags.append(
                f"95% CI: calculated [{ci_lower:.2f}, {ci_upper:.2f}], "
                f"reported [{reported_ci_lower}, {reported_ci_upper}]"
            )

    consistent = len(flags) == 0
    result = {
        "consistent": consistent,
        "calculated_d": round(calc_d, 4),
        "calculated_g": round(calc_g, 4),
        "calculated_p": calc_p,
        "calculated_ci": [round(ci_lower, 4), round(ci_upper, 4)],
        "calculated_t": round(t_val, 4),
        "df": round(df, 2),
        "flags": flags,
    }
    if consistent:
        result["detail"] = (
            f"PASS: effect sizes internally consistent. "
            f"d={calc_d:.3f}, p={calc_p:.2e}, 95% CI [{ci_lower:.2f}, {ci_upper:.2f}]"
        )
    else:
        result["detail"] = (
            f"FLAG: {len(flags)} inconsistenc{'y' if len(flags) == 1 else 'ies'} "
            f"detected: {'; '.join(flags)}"
        )
    return result


def check_change_arithmetic(
    baseline: Union[str, float],
    end: Union[str, float],
    reported_change: Union[str, float],
    label: str = "",
    tolerance: Optional[float] = None,
) -> dict:
    """Check whether `end - baseline == reported_change` within per-cell
    rounding intervals.

    Uses `0.5 * 10^-dp_baseline + 0.5 * 10^-dp_end + 0.5 * 10^-dp_change` so
    mixed-precision rows never trigger false failures.
    """
    if tolerance is None:
        tolerance = sum(
            0.5 * (10.0 ** -_dp_from_str(v if isinstance(v, str) else f"{v}"))
            for v in (baseline, end, reported_change)
        )

    b_val = float(baseline)
    e_val = float(end)
    c_val = float(reported_change)
    expected = round(e_val - b_val, 4)
    diff = abs(expected - c_val)
    ok = diff <= tolerance + 1e-9

    prefix = f"{label}: " if label else ""
    return {
        "consistent": ok,
        "expected_change": expected,
        "reported_change": c_val,
        "discrepancy": round(diff, 4),
        "tolerance": round(tolerance, 6),
        "detail": (
            f"{'PASS' if ok else 'FAIL'}: {prefix}"
            f"End ({e_val}) - Baseline ({b_val}) = {expected}, "
            f"reported as {c_val}"
            f"{'' if ok else f' [discrepancy: {diff:.4f} > tol {tolerance:.4f}]'}"
        ),
    }


def correlation_bound(
    sd_pre: Union[str, float],
    sd_post: Union[str, float],
    sd_change: Union[str, float],
    dp: Optional[int] = None,
) -> dict:
    """Check the implied pre-post Pearson correlation from pre, post, and
    change SDs:

        r = (SD_pre^2 + SD_post^2 - SD_change^2) / (2 * SD_pre * SD_post)

    Fails only when `|r| > 1` across the entire rounding box of all three SDs.

    Ref: Jane (2024)
    """

    def _half_ulp(v: Union[str, float]) -> float:
        d = dp if dp is not None else _dp_from_str(v if isinstance(v, str) else f"{v}")
        return 0.5 * (10.0 ** -d)

    h_pre = _half_ulp(sd_pre)
    h_post = _half_ulp(sd_post)
    h_chg = _half_ulp(sd_change)
    pre_v = float(sd_pre)
    post_v = float(sd_post)
    chg_v = float(sd_change)

    if pre_v < 0 or post_v < 0 or chg_v < 0:
        return {
            "possible": False,
            "implied_r": None,
            "detail": "FAIL: a negative SD is impossible",
        }

    numerator = pre_v ** 2 + post_v ** 2 - chg_v ** 2
    denominator = 2.0 * pre_v * post_v
    if denominator == 0:
        return {
            "possible": None,
            "implied_r": None,
            "detail": (
                "UNDETERMINED: pre or post SD is 0 — the correlation is "
                "undefined for constant data; cannot test (not evidence of error)"
            ),
        }

    implied_r = numerator / denominator
    min_sd_change = abs(pre_v - post_v)
    max_sd_change = pre_v + post_v

    eps = 1e-9
    pre_lo, pre_hi = max(0.0, pre_v - h_pre), pre_v + h_pre
    post_lo, post_hi = max(0.0, post_v - h_post), post_v + h_post
    chg_lo, chg_hi = max(0.0, chg_v - h_chg), chg_v + h_chg

    min_gap = max(pre_lo - post_hi, post_lo - pre_hi, 0.0)
    possible = chg_hi >= min_gap - eps and chg_lo <= pre_hi + post_hi + eps

    result = {
        "possible": possible,
        "implied_r": round(implied_r, 4),
        "sd_pre": pre_v,
        "sd_post": post_v,
        "sd_change": chg_v,
        "min_possible_sd_change": round(min_sd_change, 4),
        "max_possible_sd_change": round(max_sd_change, 4),
    }
    if possible:
        result["detail"] = (
            f"PASS: implied r = {implied_r:.4f} is achievable within SD "
            f"rounding. Plausible SD(change) range: "
            f"[{min_sd_change:.4f}, {max_sd_change:.4f}]"
        )
    else:
        result["detail"] = (
            f"FAIL: implied r = {implied_r:.4f} — IMPOSSIBLE (|r| > 1 across "
            f"the entire SD rounding interval). Reported SD(change) = "
            f"{chg_v}, but valid range is "
            f"[{min_sd_change:.4f}, {max_sd_change:.4f}]"
        )
    return result


def check_contingency_table(
    row_totals: Sequence[int],
    col_totals: Sequence[int],
    reported_total: Optional[int] = None,
    label: str = "",
) -> dict:
    """Check whether reported row and column marginal totals of a contingency
    table agree with each other and with the stated grand total N.
    """
    row_sum = sum(row_totals)
    col_sum = sum(col_totals)

    flags: List[str] = []
    if row_sum != col_sum:
        flags.append(
            f"Row totals sum to {row_sum}, column totals sum to {col_sum} "
            f"— must be equal"
        )
    if reported_total is not None:
        if row_sum != reported_total:
            flags.append(
                f"Row totals sum to {row_sum}, reported N = {reported_total}"
            )
        if col_sum != reported_total:
            flags.append(
                f"Column totals sum to {col_sum}, reported N = {reported_total}"
            )

    prefix = f"{label}: " if label else ""
    result = {
        "consistent": len(flags) == 0,
        "row_sum": row_sum,
        "col_sum": col_sum,
        "reported_total": reported_total,
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FAIL: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = f"PASS: {prefix}marginals consistent (N={row_sum})"
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# NEW: Mean/SD vs Median/IQR consistency (Wan / Luo / Hozo + hard bounds)
# ═══════════════════════════════════════════════════════════════════════════════


def check_mean_median_consistency(
    mean: Union[str, float],
    sd: Union[str, float],
    median: Union[str, float],
    q1: Union[str, float],
    q3: Union[str, float],
    n: int,
    min_val: Union[str, float, None] = None,
    max_val: Union[str, float, None] = None,
    label: str = "",
) -> dict:
    """Check consistency between reported Mean (SD) and Median (Q1, Q3)
    (and optional min, max) for the same sample of size `n`.

    Applies two layers:
      1. Hard deterministic inequalities (FAIL if violated beyond rounding):
         - Order constraints: `min <= q1 <= median <= q3 <= max`, `min <= mean <= max`
         - Hotelling-Solomons inequality: `|mean - median| <= SD * sqrt((n - 1) / n)`
         - Finite-sample IQR-to-SD lower bound: for `n >= 4`, at least
           `k = floor(n / 4)` points lie <= Q1 and >= Q3, forcing
           `SD >= IQR * sqrt(k / (2 * (n - 1)))` under any quartile convention.
      2. Distributional estimation comparison (FLAG only — skewed/heavy-tailed
         data can legitimately diverge):
         - Luo et al. (2018) mean estimator from `(q1, median, q3, n)`
         - Wan et al. (2014) mean & SD estimators from `(q1, median, q3, n)`
         - Hozo et al. (2005) / Wan (2014) range-based estimators when
           `(min_val, max_val)` are supplied.

    Refs:
        Hozo, Djulbegovic & Hozo (2005) doi:10.1186/1471-2288-5-13
        Wan, Wang, Liu & Tong (2014) doi:10.1186/1471-2288-14-135
        Luo, Wan, Liu & Tong (2018) doi:10.1177/0962280216669183
    """
    if n <= 1:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: invalid sample size n={n} — cannot test",
        }

    def _val_half(x: Union[str, float]) -> Tuple[float, float]:
        dp = _dp_from_str(x if isinstance(x, str) else f"{x}")
        return float(x), 0.5 * (10.0 ** -dp)

    mean_v, h_mean = _val_half(mean)
    sd_v, h_sd = _val_half(sd)
    med_v, h_med = _val_half(median)
    q1_v, h_q1 = _val_half(q1)
    q3_v, h_q3 = _val_half(q3)
    eps = 1e-9

    hard_flags: List[str] = []
    soft_flags: List[str] = []

    if sd_v < 0:
        hard_flags.append(f"SD ({sd_v}) cannot be negative")
    if q1_v - h_q1 > med_v + h_med + eps:
        hard_flags.append(f"Q1 ({q1_v}) > median ({med_v}) — impossible ordering")
    if med_v - h_med > q3_v + h_q3 + eps:
        hard_flags.append(f"median ({med_v}) > Q3 ({q3_v}) — impossible ordering")
    if q1_v - h_q1 > q3_v + h_q3 + eps:
        hard_flags.append(f"Q1 ({q1_v}) > Q3 ({q3_v}) — impossible ordering")

    min_v = max_v = None
    h_min = h_max = 0.0
    if min_val is not None:
        min_v, h_min = _val_half(min_val)
        if min_v - h_min > q1_v + h_q1 + eps:
            hard_flags.append(f"min ({min_v}) > Q1 ({q1_v}) — impossible")
        if min_v - h_min > mean_v + h_mean + eps:
            hard_flags.append(f"min ({min_v}) > mean ({mean_v}) — impossible")
    if max_val is not None:
        max_v, h_max = _val_half(max_val)
        if q3_v - h_q3 > max_v + h_max + eps:
            hard_flags.append(f"Q3 ({q3_v}) > max ({max_v}) — impossible")
        if mean_v - h_mean > max_v + h_max + eps:
            hard_flags.append(f"mean ({mean_v}) > max ({max_v}) — impossible")
    if min_v is not None and max_v is not None:
        if min_v - h_min > max_v + h_max + eps:
            hard_flags.append(f"min ({min_v}) > max ({max_v}) — impossible")
        else:
            # Sample SD upper bound from range [min, max]
            k_lo = n // 2
            k_hi = n - k_lo
            max_sd = (
                (max_v + h_max) - (min_v - h_min)
            ) * math.sqrt(k_lo * k_hi / (n * (n - 1)))
            if sd_v - h_sd > max_sd + eps:
                hard_flags.append(
                    f"SD ({sd_v}) exceeds maximum possible SD ({max_sd:.3f}) "
                    f"for range [{min_v}, {max_v}] at n={n}"
                )

    # Hard bound 1: Hotelling-Solomons inequality |mean - median| <= SD * sqrt((n-1)/n)
    max_gap = (sd_v + h_sd) * math.sqrt((n - 1) / n)
    min_observed_gap = max(0.0, abs(mean_v - med_v) - (h_mean + h_med))
    if sd_v >= 0 and min_observed_gap > max_gap + eps:
        hard_flags.append(
            f"|mean - median| = {abs(mean_v - med_v):.4f} exceeds the exact "
            f"Hotelling-Solomons bound SD*sqrt((n-1)/n) = {max_gap:.4f} — impossible"
        )

    # Hard bound 2: exact finite-sample IQR-to-SD lower bound
    iqr = max(0.0, q3_v - q1_v)
    iqr_min = max(0.0, (q3_v - h_q3) - (q1_v + h_q1))
    if n >= 4 and iqr_min > 0:
        k_tail = n // 4
        min_sd_from_iqr = iqr_min * math.sqrt(k_tail / (2.0 * (n - 1)))
        if sd_v >= 0 and sd_v + h_sd < min_sd_from_iqr - eps:
            hard_flags.append(
                f"SD ({sd_v}) is smaller than the mathematical lower bound "
                f"({min_sd_from_iqr:.4f}) implied by IQR={iqr:.4f} at n={n} — impossible"
            )

    # Wan (2014) & Luo (2018) estimators
    w_luo = min(1.0, max(0.0, 0.7 + 0.39 / n))
    est_mean_luo = w_luo * ((q1_v + q3_v) / 2.0) + (1.0 - w_luo) * med_v
    est_mean_wan = (q1_v + med_v + q3_v) / 3.0

    z_q = float(sp.norm.ppf((0.75 * n - 0.125) / (n + 0.25)))
    est_sd_wan = iqr / (2.0 * z_q) if z_q > 0 else 0.0

    est_mean_hozo = None
    if min_v is not None and max_v is not None:
        # Hozo et al. (2005) eq. (4) for small n, median for large n
        est_mean_hozo = (
            (min_v + 2.0 * med_v + max_v) / 4.0 if n <= 25 else med_v
        )

    if not hard_flags and est_sd_wan > 0 and sd_v > 0:
        sd_ratio = sd_v / est_sd_wan
        if sd_ratio < 0.35 or sd_ratio > 3.5:
            soft_flags.append(
                f"SD ({sd_v}) diverges strongly from Wan (2014) IQR estimate "
                f"({est_sd_wan:.3f}, ratio {sd_ratio:.2f}x) — check for skewness, "
                f"outliers, or SD/SE/IQR confusion"
            )
    if not hard_flags and sd_v > 0:
        mean_shift = abs(mean_v - est_mean_luo)
        if mean_shift > 0.75 * sd_v + h_mean + h_med + max(h_q1, h_q3):
            soft_flags.append(
                f"mean ({mean_v}) differs from Luo (2018) estimate "
                f"({est_mean_luo:.3f}) by {mean_shift:.3f} (>0.75 SD) — "
                f"possible strong skewness or reporting error"
            )

    prefix = f"{label}: " if label else ""
    all_flags = hard_flags + soft_flags
    result = {
        "possible": False if hard_flags else True,
        "plausible": False if all_flags else True,
        "reported_mean": mean_v,
        "reported_sd": sd_v,
        "reported_median": med_v,
        "iqr": round(iqr, 4),
        "n": n,
        "estimated_mean_luo": round(est_mean_luo, 4),
        "estimated_mean_wan": round(est_mean_wan, 4),
        "estimated_sd_wan": round(est_sd_wan, 4),
        "estimated_mean_hozo": round(est_mean_hozo, 4) if est_mean_hozo is not None else None,
        "flags": all_flags,
    }
    if hard_flags:
        result["detail"] = f"FAIL: {prefix}{'; '.join(hard_flags)}"
    elif soft_flags:
        result["possible"] = True  # never harden a distributional flag to FAIL
        result["plausible"] = False
        result["detail"] = f"FLAG: {prefix}{'; '.join(soft_flags)}"
        # Remove 'possible' so verdict_of maps soft distributional divergence to FLAG
        result.pop("possible")
    else:
        result["detail"] = (
            f"PASS: {prefix}mean={mean_v} (SD={sd_v}) consistent with "
            f"median={med_v} (IQR={q1_v}-{q3_v}; Luo mean={est_mean_luo:.2f}, "
            f"Wan SD={est_sd_wan:.2f})"
        )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# NEW: Correlation-matrix PSD feasibility under rounding
# ═══════════════════════════════════════════════════════════════════════════════


def check_correlation_matrix_psd(
    matrix: Sequence[Sequence[Union[str, float]]],
    dp: Optional[int] = None,
    max_iter: int = 500,
    label: str = "",
) -> dict:
    """Check whether a reported correlation matrix is positive semi-definite
    (PSD), accounting for per-entry rounding intervals `+/- 0.5 * 10^-dp`.

    Uses alternating projections between the PSD cone and the symmetric
    rounding box `[R_ij - h_ij, R_ij + h_ij]` with unit diagonal:
      - If a valid PSD matrix exists inside the rounding box -> PASS
        (constructive witness).
      - If a separating dual PSD certificate `Z >= 0` proves
        `max_{X in box} tr(Z X) < 0` -> FAIL (mathematically non-PSD across the
        entire rounding box for complete-case data; note that pairwise deletion
        with missing data can produce non-PSD correlation matrices).
      - If neither witness is found within `max_iter` -> UNDETERMINED.

    Ref: Heathers (2025) ch. "Reconstructing correlation table using MVRNORM"
    """
    prefix = f"{label}: " if label else ""
    try:
        m = len(matrix)
        if m < 2 or any(len(row) != m for row in matrix):
            return {
                "possible": None,
                "detail": f"UNDETERMINED: {prefix}correlation matrix must be square with dimension >= 2",
            }
        R = np.zeros((m, m), dtype=float)
        H = np.zeros((m, m), dtype=float)
        for i in range(m):
            for j in range(m):
                raw = matrix[i][j]
                R[i, j] = float(raw)
                d_ij = (
                    dp
                    if dp is not None
                    else _dp_from_str(raw if isinstance(raw, str) else f"{raw}")
                )
                H[i, j] = 0.5 * (10.0 ** -d_ij)
    except (TypeError, ValueError) as exc:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}could not parse correlation matrix ({exc})",
        }

    eps = 1e-9
    # Structural checks: diagonal == 1, symmetry, |r| <= 1 within rounding
    for i in range(m):
        if abs(R[i, i] - 1.0) > H[i, i] + eps:
            return {
                "possible": False,
                "detail": (
                    f"FAIL: {prefix}diagonal entry ({i},{i}) = {R[i, i]} != 1 "
                    f"— impossible for a correlation matrix"
                ),
            }
        for j in range(i + 1, m):
            if abs(R[i, j] - R[j, i]) > H[i, j] + H[j, i] + eps:
                return {
                    "possible": False,
                    "detail": (
                        f"FAIL: {prefix}matrix is asymmetric at ({i},{j})="
                        f"{R[i, j]} vs ({j},{i})={R[j, i]} — impossible"
                    ),
                }
            if max(abs(R[i, j]) - H[i, j], abs(R[j, i]) - H[j, i]) > 1.0 + eps:
                return {
                    "possible": False,
                    "detail": (
                        f"FAIL: {prefix}entry ({i},{j}) = {R[i, j]} has |r| > 1 "
                        f"even allowing for rounding — impossible"
                    ),
                }

    # Symmetrize center and intersection box
    R_sym = 0.5 * (R + R.T)
    np.fill_diagonal(R_sym, 1.0)
    L = np.maximum(-1.0, np.maximum(R - H, (R - H).T))
    U = np.minimum(1.0, np.minimum(R + H, (R + H).T))
    np.fill_diagonal(L, 1.0)
    np.fill_diagonal(U, 1.0)

    # Half-widths around center C = (L + U) / 2
    C = 0.5 * (L + U)
    HW = 0.5 * (U - L)
    np.fill_diagonal(HW, 0.0)

    eigvals = np.linalg.eigvalsh(R_sym)
    min_eig_raw = float(eigvals[0])

    if min_eig_raw >= -eps:
        return {
            "possible": True,
            "psd_exact": True,
            "psd_within_rounding": True,
            "min_eigenvalue": round(min_eig_raw, 6),
            "dimension": m,
            "detail": (
                f"PASS: {prefix}{m}x{m} correlation matrix is positive "
                f"semi-definite (min eigenvalue = {min_eig_raw:.6f})"
            ),
        }

    def _dual_certificate_proves_infeasible(mat: np.ndarray) -> Optional[float]:
        """Check if the negative eigenspace of `mat` separates the rounding box
        from the PSD cone: if max_{X in box} <Z, X> < -eps for Z >= 0, impossible.
        """
        evals, evecs = np.linalg.eigh(mat)
        neg_mask = evals < -eps
        if not np.any(neg_mask):
            return None
        # Test individual most-negative eigenvector first, then full negative sum
        v0 = evecs[:, 0]
        Z_candidates = [np.outer(v0, v0)]
        if int(np.sum(neg_mask)) > 1:
            V_neg = evecs[:, neg_mask]
            w_neg = -evals[neg_mask]
            Z_sum = (V_neg * w_neg) @ V_neg.T
            Z_candidates.append(Z_sum)
        for Z in Z_candidates:
            max_inner = float(np.sum(Z * C) + np.sum(np.abs(Z) * HW))
            if max_inner < -eps:
                return max_inner
        return None

    # Fast dual check on R_sym itself
    cert = _dual_certificate_proves_infeasible(R_sym)
    if cert is not None:
        return {
            "possible": False,
            "psd_exact": False,
            "psd_within_rounding": False,
            "min_eigenvalue": round(min_eig_raw, 6),
            "dual_margin": round(cert, 6),
            "dimension": m,
            "detail": (
                f"FAIL: {prefix}{m}x{m} correlation matrix is NOT positive "
                f"semi-definite (min eigenvalue = {min_eig_raw:.6f}), and no "
                f"matrix within the rounding box is PSD (dual certificate "
                f"margin = {cert:.6f}) — impossible for complete-case data "
                f"(note: pairwise deletion on missing data can be non-PSD)"
            ),
        }

    # Dykstra's alternating projection between PSD cone and rounding box
    X = C.copy()
    P_psd = np.zeros_like(X)
    P_box = np.zeros_like(X)
    best_min_eig = min_eig_raw

    for _ in range(max_iter):
        # Project onto PSD cone
        Y = X + P_psd
        Y = 0.5 * (Y + Y.T)
        evals, evecs = np.linalg.eigh(Y)
        Y_psd = (evecs * np.maximum(evals, 0.0)) @ evecs.T
        P_psd = Y - Y_psd

        # Project onto symmetric rounding box with unit diagonal
        Z_in = Y_psd + P_box
        Z_in = 0.5 * (Z_in + Z_in.T)
        X = np.clip(Z_in, L, U)
        np.fill_diagonal(X, 1.0)
        P_box = Z_in - X

        cur_min_eig = float(np.linalg.eigvalsh(X)[0])
        if cur_min_eig > best_min_eig:
            best_min_eig = cur_min_eig
        if cur_min_eig >= -eps:
            return {
                "possible": True,
                "psd_exact": False,
                "psd_within_rounding": True,
                "min_eigenvalue": round(min_eig_raw, 6),
                "repaired_min_eigenvalue": round(cur_min_eig, 6),
                "dimension": m,
                "detail": (
                    f"PASS: {prefix}{m}x{m} correlation matrix has slightly "
                    f"negative raw min eigenvalue ({min_eig_raw:.6f}) but a "
                    f"valid PSD matrix exists within the rounding box "
                    f"(min eigenvalue {cur_min_eig:.6f})"
                ),
            }

        # Check dual separation using the current negative residual P_psd
        cert_iter = _dual_certificate_proves_infeasible(X)
        if cert_iter is not None:
            return {
                "possible": False,
                "psd_exact": False,
                "psd_within_rounding": False,
                "min_eigenvalue": round(min_eig_raw, 6),
                "best_box_min_eigenvalue": round(best_min_eig, 6),
                "dual_margin": round(cert_iter, 6),
                "dimension": m,
                "detail": (
                    f"FAIL: {prefix}{m}x{m} correlation matrix is NOT positive "
                    f"semi-definite (min eigenvalue = {min_eig_raw:.6f}), and no "
                    f"matrix within the rounding box is PSD (dual certificate "
                    f"margin = {cert_iter:.6f}) — impossible for complete-case "
                    f"data (note: pairwise deletion on missing data can be non-PSD)"
                ),
            }
        # Also test separating normal from Dykstra dual accumulator -P_psd (which is PSD)
        neg_p = 0.5 * (P_psd + P_psd.T)
        ev_p, evec_p = np.linalg.eigh(neg_p)
        if np.any(ev_p < -eps):
            Z_sep = (evec_p[:, ev_p < -eps] * (-ev_p[ev_p < -eps])) @ evec_p[:, ev_p < -eps].T
            max_inner = float(np.sum(Z_sep * C) + np.sum(np.abs(Z_sep) * HW))
            if max_inner < -eps:
                return {
                    "possible": False,
                    "psd_exact": False,
                    "psd_within_rounding": False,
                    "min_eigenvalue": round(min_eig_raw, 6),
                    "best_box_min_eigenvalue": round(best_min_eig, 6),
                    "dual_margin": round(max_inner, 6),
                    "dimension": m,
                    "detail": (
                        f"FAIL: {prefix}{m}x{m} correlation matrix is NOT positive "
                        f"semi-definite (min eigenvalue = {min_eig_raw:.6f}), and no "
                        f"matrix within the rounding box is PSD (dual certificate "
                        f"margin = {max_inner:.6f}) — impossible for complete-case "
                        f"data (note: pairwise deletion on missing data can be non-PSD)"
                    ),
                }

    return {
        "possible": None,
        "psd_exact": False,
        "psd_within_rounding": None,
        "min_eigenvalue": round(min_eig_raw, 6),
        "best_box_min_eigenvalue": round(best_min_eig, 6),
        "dimension": m,
        "detail": (
            f"UNDETERMINED: {prefix}{m}x{m} correlation matrix sits near the "
            f"PSD boundary (raw min eigenvalue = {min_eig_raw:.6f}, best in "
            f"rounding box = {best_min_eig:.6f}); neither feasibility nor "
            f"infeasibility was proved within {max_iter} iterations"
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Subgroup-to-overall aggregate consistency
# ═══════════════════════════════════════════════════════════════════════════════


def _val_half(x: Union[str, float, int], dp: Optional[int] = None) -> Tuple[float, float]:
    s = x.strip() if isinstance(x, str) else f"{x}"
    d = dp if dp is not None else _dp_from_str(s)
    return float(s.replace("\u2212", "-")), 0.5 * (10.0 ** -d)


def _weighted_mean_interval(
    s_lo: Sequence[float],
    s_hi: Sequence[float],
    w_lo: Sequence[float],
    w_hi: Sequence[float],
) -> Tuple[float, float]:
    """Exact min and max of sum(w_i * x_i) / sum(w_i) over x_i in [s_lo_i, s_hi_i]
    and nonnegative w_i in [w_lo_i, w_hi_i].
    """
    k = len(s_lo)

    # Minimum: set x_i = s_lo_i; optimal weights put w_hi on smallest s_lo_i
    # and w_lo on largest s_lo_i across all threshold splits.
    order_min = sorted(range(k), key=lambda i: s_lo[i])
    best_min = float("inf")
    for split in range(k + 1):
        num = 0.0
        den = 0.0
        for pos, idx in enumerate(order_min):
            w = w_hi[idx] if pos < split else w_lo[idx]
            num += w * s_lo[idx]
            den += w
        if den > 0:
            best_min = min(best_min, num / den)

    # Maximum: set x_i = s_hi_i; optimal weights put w_lo on smallest s_hi_i
    # and w_hi on largest s_hi_i across all threshold splits.
    order_max = sorted(range(k), key=lambda i: s_hi[i])
    best_max = float("-inf")
    for split in range(k + 1):
        num = 0.0
        den = 0.0
        for pos, idx in enumerate(order_max):
            w = w_lo[idx] if pos < split else w_hi[idx]
            num += w * s_hi[idx]
            den += w
        if den > 0:
            best_max = max(best_max, num / den)

    return best_min, best_max


def check_subgroup_aggregate(
    overall: Union[str, float],
    subgroups: Sequence[Union[str, float]],
    weights: Optional[Sequence[Union[str, float, int]]] = None,
    ns: Optional[Sequence[int]] = None,
    dp: Optional[int] = None,
    label: str = "",
) -> dict:
    """Check whether a reported overall summary value is consistent with
    reported subgroup values.

    Two invariants are checked (accounting for per-cell rounding):
      1. Convex-hull bound (always holds under any nonnegative weights summing
         to > 0): `overall` must lie within `[min(subgroups), max(subgroups)]`.
      2. Exact weighted mean (when `weights` or `ns` are supplied): `overall`
         must equal `sum(w_i * sub_i) / sum(w_i)` within rounding.

    Caveat: applies to linear aggregates (means, proportions, rates on a common
    denominator); non-linear statistics (medians, SDs, odds ratios) need not
    satisfy linear weighted averaging.
    """
    prefix = f"{label}: " if label else ""
    if len(subgroups) < 2:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}need at least 2 subgroups to check aggregate consistency",
        }
    if weights is not None and ns is not None:
        if list(weights) != list(ns):
            raise ValueError("Pass either `weights` or `ns`, not conflicting values for both")
    eff_weights = weights if weights is not None else ns

    ov_v, h_ov = _val_half(overall, dp=dp)
    sub_pairs = [_val_half(s, dp=dp) for s in subgroups]
    sub_vals = [p[0] for p in sub_pairs]
    s_lo = [v - h for v, h in sub_pairs]
    s_hi = [v + h for v, h in sub_pairs]

    sub_min = min(sub_vals)
    sub_max = max(sub_vals)
    hull_lo = min(s_lo)
    hull_hi = max(s_hi)
    in_hull = (ov_v + h_ov >= hull_lo - _EPS) and (ov_v - h_ov <= hull_hi + _EPS)

    if eff_weights is None:
        result = {
            "possible": in_hull,
            "overall": ov_v,
            "subgroups": sub_vals,
            "subgroup_min": sub_min,
            "subgroup_max": sub_max,
            "weighted_mean": None,
            "weighted_range": None,
        }
        if in_hull:
            result["detail"] = (
                f"PASS: {prefix}overall ({ov_v}) lies within subgroup range "
                f"[{sub_min}, {sub_max}] (allowing for rounding)"
            )
        else:
            result["detail"] = (
                f"FAIL: {prefix}overall ({ov_v}) lies strictly outside subgroup "
                f"range [{sub_min}, {sub_max}] even allowing for rounding — "
                f"impossible under any nonnegative weights"
            )
        return result

    if len(eff_weights) != len(subgroups):
        return {
            "possible": None,
            "detail": (
                f"UNDETERMINED: {prefix}weights/ns length ({len(eff_weights)}) "
                f"does not match subgroups length ({len(subgroups)})"
            ),
        }

    w_vals: List[float] = []
    w_lo: List[float] = []
    w_hi: List[float] = []
    for raw_w in eff_weights:
        if isinstance(raw_w, int) and not isinstance(raw_w, bool):
            wv = float(raw_w)
            hw = 0.0
        else:
            ws = raw_w.strip() if isinstance(raw_w, str) else f"{raw_w}"
            wv = float(ws.replace("\u2212", "-"))
            # Integer-valued counts (e.g. ns or integer weights) are exact;
            # decimal weights carry half-ulp rounding uncertainty.
            dp_w = _dp_from_str(ws)
            hw = 0.0 if (dp_w == 0 or (isinstance(raw_w, float) and raw_w.is_integer())) else 0.5 * (10.0 ** -dp_w)
        if wv < 0:
            return {
                "possible": False,
                "overall": ov_v,
                "subgroups": sub_vals,
                "detail": f"FAIL: {prefix}negative subgroup weight ({wv}) is impossible",
            }
        w_vals.append(wv)
        w_lo.append(max(0.0, wv - hw))
        w_hi.append(wv + hw)

    total_w = sum(w_vals)
    if total_w <= 0:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}subgroup weights sum to 0 — cannot compute weighted mean",
        }

    active = [i for i, w in enumerate(w_vals) if w > 0]
    active_hull_lo = min(s_lo[i] for i in active)
    active_hull_hi = max(s_hi[i] for i in active)
    in_active_hull = (ov_v + h_ov >= active_hull_lo - _EPS) and (
        ov_v - h_ov <= active_hull_hi + _EPS
    )

    wm_calc = sum(w * v for w, v in zip(w_vals, sub_vals)) / total_w
    wm_lo, wm_hi = _weighted_mean_interval(s_lo, s_hi, w_lo, w_hi)
    in_weighted = (ov_v + h_ov >= wm_lo - _EPS) and (ov_v - h_ov <= wm_hi + _EPS)

    result = {
        "possible": in_weighted,
        "overall": ov_v,
        "subgroups": sub_vals,
        "weights": w_vals,
        "subgroup_min": min(sub_vals[i] for i in active),
        "subgroup_max": max(sub_vals[i] for i in active),
        "weighted_mean": round(wm_calc, 6),
        "weighted_range": [round(wm_lo, 6), round(wm_hi, 6)],
        "discrepancy": round(abs(ov_v - wm_calc), 6),
    }
    if in_weighted:
        result["detail"] = (
            f"PASS: {prefix}overall ({ov_v}) is consistent with weighted mean "
            f"{wm_calc:.4f} (rounding range [{wm_lo:.4f}, {wm_hi:.4f}])"
        )
    elif not in_active_hull:
        result["detail"] = (
            f"FAIL: {prefix}overall ({ov_v}) lies outside active subgroup range "
            f"[{result['subgroup_min']}, {result['subgroup_max']}] and disagrees "
            f"with weighted mean {wm_calc:.4f} ([{wm_lo:.4f}, {wm_hi:.4f}]) — impossible"
        )
    else:
        result["detail"] = (
            f"FAIL: {prefix}overall ({ov_v}) disagrees with weighted mean "
            f"{wm_calc:.4f} (rounding range [{wm_lo:.4f}, {wm_hi:.4f}]) beyond "
            f"per-cell rounding — impossible for exact subgroup weights"
        )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Relative change claim verifier
# ═══════════════════════════════════════════════════════════════════════════════

_APPROX_RE = re.compile(
    r"(?:[~≈]|(?:\b(?:approx(?:imately)?|about|around|roughly|nearly|circa)\b\.?))",
    re.IGNORECASE,
)
_INC_RE = re.compile(
    r"\b(?:gain|gains|increase|increased|increasing|higher|more|rise|risen|growth|up|above|greater|improvement|improved)\b",
    re.IGNORECASE,
)
_DEC_RE = re.compile(
    r"\b(?:reduction|reduced|reduce|decrease|decreased|decreasing|drop|dropped|decline|declined|lower|less|down|below|loss|fewer|smaller)\b",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    r"(?P<lo>[+\-\u2212]?\s*(?:\d+(?:\.\d+)?|\.\d+))\s*%?\s*(?:[-–—]|\bto\b)\s*"
    r"(?P<hi>[+\-\u2212]?\s*(?:\d+(?:\.\d+)?|\.\d+))\s*%?",
    re.IGNORECASE,
)
_POINT_RE = re.compile(r"(?P<val>[+\-\u2212]?\s*(?:\d+(?:\.\d+)?|\.\d+))\s*%?")


def parse_relative_change_claim(
    claimed: Union[str, float, int, Sequence[Union[str, float, int]]],
) -> dict:
    """Parse a claimed percentage change (point or range, exact or approximate).

    Examples: `"~24%"`, `"6-10%"`, `"6% to 10% reduction"`, `"+15.2%"`,
    `"-12%"`, `24.0`, `(6, 10)`.
    """
    if isinstance(claimed, (int, float)) and not isinstance(claimed, bool):
        val = float(claimed)
        s = f"{claimed}"
        half = 0.5 * (10.0 ** -_dp_from_str(s))
        direction = "decrease" if val < 0 else None
        return {
            "valid": True,
            "lo": val,
            "hi": val,
            "half_lo": half,
            "half_hi": half,
            "is_range": False,
            "approx": False,
            "direction": direction,
            "raw": str(claimed),
        }
    if isinstance(claimed, (tuple, list)) and len(claimed) == 2:
        v1, h1 = _val_half(claimed[0])
        v2, h2 = _val_half(claimed[1])
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        h_lo, h_hi = (h1, h2) if v1 <= v2 else (h2, h1)
        direction = "decrease" if hi < 0 else None
        return {
            "valid": True,
            "lo": lo,
            "hi": hi,
            "half_lo": h_lo,
            "half_hi": h_hi,
            "is_range": True,
            "approx": False,
            "direction": direction,
            "raw": str(claimed),
        }
    if not isinstance(claimed, str) or not claimed.strip():
        return {"valid": False, "raw": str(claimed)}

    raw = claimed.strip()
    approx = bool(_APPROX_RE.search(raw))
    has_inc = bool(_INC_RE.search(raw))
    has_dec = bool(_DEC_RE.search(raw))
    word_dir: Optional[str] = None
    if has_dec and not has_inc:
        word_dir = "decrease"
    elif has_inc and not has_dec:
        word_dir = "increase"

    m_range = _RANGE_RE.search(raw)
    if m_range:
        lo_s = re.sub(r"\s+", "", m_range.group("lo")).replace("\u2212", "-")
        hi_s = re.sub(r"\s+", "", m_range.group("hi")).replace("\u2212", "-")
        v1, h1 = float(lo_s), 0.5 * (10.0 ** -_dp_from_str(lo_s.lstrip("+-")))
        v2, h2 = float(hi_s), 0.5 * (10.0 ** -_dp_from_str(hi_s.lstrip("+-")))
        explicit_sign_dir: Optional[str] = None
        if lo_s.startswith("-") and hi_s.startswith("-"):
            explicit_sign_dir = "decrease"
        elif lo_s.startswith("+"):
            explicit_sign_dir = "increase"
        lo, hi = (v1, v2) if v1 <= v2 else (v2, v1)
        h_lo, h_hi = (h1, h2) if v1 <= v2 else (h2, h1)
        direction = word_dir or explicit_sign_dir
        if direction == "decrease" and lo >= 0 and hi >= 0:
            lo, hi = -hi, -lo
            h_lo, h_hi = h_hi, h_lo
        return {
            "valid": True,
            "lo": lo,
            "hi": hi,
            "half_lo": h_lo,
            "half_hi": h_hi,
            "is_range": True,
            "approx": approx,
            "direction": direction,
            "raw": raw,
        }

    m_pt = _POINT_RE.search(raw)
    if m_pt:
        val_s = re.sub(r"\s+", "", m_pt.group("val")).replace("\u2212", "-")
        val = float(val_s)
        half = 0.5 * (10.0 ** -_dp_from_str(val_s.lstrip("+-")))
        explicit_sign_dir = None
        if val_s.startswith("-"):
            explicit_sign_dir = "decrease"
        elif val_s.startswith("+"):
            explicit_sign_dir = "increase"
        direction = word_dir or explicit_sign_dir
        if direction == "decrease" and val > 0:
            val = -val
        return {
            "valid": True,
            "lo": val,
            "hi": val,
            "half_lo": half,
            "half_hi": half,
            "is_range": False,
            "approx": approx,
            "direction": direction,
            "raw": raw,
        }

    return {"valid": False, "raw": raw}


def check_relative_change(
    claimed: Union[str, float, int, Sequence[Union[str, float, int]]],
    before: Union[str, float, None] = None,
    after: Union[str, float, None] = None,
    pairs: Optional[Sequence[Tuple[Union[str, float], Union[str, float]]]] = None,
    direction: str = "auto",
    approx_tol: Optional[float] = None,
    label: str = "",
) -> dict:
    """Verify a claimed percentage gain or reduction (point or range, e.g.,
    `"~24%"`, `"6-10%"`, `"15% reduction"`) against values recomputed from
    reported `(before, after)` cell(s).

    Computes `(after - before) / before * 100` over the per-cell rounding box.
    If the primary formula disagrees, also checks the alternate denominator
    `(after - before) / after * 100` and downgrades a match to `FLAG` rather
    than `FAIL`.
    """
    prefix = f"{label}: " if label else ""
    parsed = parse_relative_change_claim(claimed)
    if not parsed.get("valid"):
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}could not parse claimed relative change {claimed!r}",
        }

    cell_pairs: List[Tuple[Union[str, float], Union[str, float]]] = []
    if pairs is not None:
        cell_pairs = list(pairs)
    elif before is not None and after is not None:
        cell_pairs = [(before, after)]
    else:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}provide (before, after) or pairs to verify relative change",
        }

    if not cell_pairs:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}no (before, after) pairs supplied",
        }

    eff_dir = direction.strip().lower() if direction else "auto"
    if eff_dir == "auto":
        eff_dir = parsed["direction"] or "auto"

    c_lo = parsed["lo"]
    c_hi = parsed["hi"]
    h_lo = parsed["half_lo"]
    h_hi = parsed["half_hi"]
    if eff_dir == "decrease" and c_lo >= 0 and c_hi >= 0:
        c_lo, c_hi = -c_hi, -c_lo
        h_lo, h_hi = h_hi, h_lo
    elif eff_dir == "increase" and c_lo < 0 and c_hi < 0:
        c_lo, c_hi = -c_hi, -c_lo
        h_lo, h_hi = h_hi, h_lo

    slack = 0.0
    if parsed["approx"]:
        slack = (
            float(approx_tol)
            if approx_tol is not None
            else max(1.0, 0.05 * max(abs(c_lo), abs(c_hi)))
        )

    claim_min = c_lo - h_lo - slack
    claim_max = c_hi + h_hi + slack

    def _matches(lo_p: float, hi_p: float) -> bool:
        direct = (lo_p <= claim_max + _EPS) and (hi_p >= claim_min - _EPS)
        if direct:
            return True
        # Unsigned claim with no direction word (e.g. "24%" or "6-10%"):
        # also accept a matching magnitude on a decrease.
        if eff_dir == "auto" and c_lo >= 0:
            neg_lo, neg_hi = -hi_p, -lo_p
            return (neg_lo <= claim_max + _EPS) and (neg_hi >= claim_min - _EPS)
        return False

    recomputed: List[dict] = []
    all_primary_ok = True
    all_alt_or_primary_ok = True
    any_alt_used = False

    for b_raw, a_raw in cell_pairs:
        b_v, h_b = _val_half(b_raw)
        a_v, h_a = _val_half(a_raw)
        b_lo, b_hi = b_v - h_b, b_v + h_b
        a_lo, a_hi = a_v - h_a, a_v + h_a
        if b_lo <= 0.0 <= b_hi:
            return {
                "possible": None,
                "detail": (
                    f"UNDETERMINED: {prefix}baseline cell {b_raw!r} rounding "
                    f"interval crosses 0 — relative change undefined"
                ),
            }
        corners = [
            (av - bv) / bv * 100.0 for bv in (b_lo, b_hi) for av in (a_lo, a_hi)
        ]
        pct_calc = (a_v - b_v) / b_v * 100.0
        pct_lo, pct_hi = min(corners), max(corners)
        ok_primary = _matches(pct_lo, pct_hi)

        ok_alt = False
        alt_calc: Optional[float] = None
        if not ok_primary and not (a_lo <= 0.0 <= a_hi):
            alt_corners = [
                (av - bv) / av * 100.0 for bv in (b_lo, b_hi) for av in (a_lo, a_hi)
            ]
            alt_calc = (a_v - b_v) / a_v * 100.0
            ok_alt = _matches(min(alt_corners), max(alt_corners))
            if ok_alt:
                any_alt_used = True

        if not ok_primary:
            all_primary_ok = False
        if not (ok_primary or ok_alt):
            all_alt_or_primary_ok = False

        recomputed.append(
            {
                "before": b_v,
                "after": a_v,
                "pct_calculated": round(pct_calc, 4),
                "pct_range": [round(pct_lo, 4), round(pct_hi, 4)],
                "matches": ok_primary,
                "alt_denominator_pct": round(alt_calc, 4) if alt_calc is not None else None,
                "matches_alt_denominator": ok_alt,
            }
        )

    pct_summary = ", ".join(f"{r['pct_calculated']:+.2f}%" for r in recomputed)
    claim_disp = parsed["raw"]

    if all_primary_ok:
        return {
            "possible": True,
            "consistent": True,
            "claimed": claim_disp,
            "claimed_interval": [round(claim_min, 4), round(claim_max, 4)],
            "recomputed": recomputed,
            "detail": (
                f"PASS: {prefix}claimed relative change ({claim_disp}) is "
                f"consistent with recomputed {pct_summary}"
            ),
        }
    if all_alt_or_primary_ok and any_alt_used:
        return {
            "consistent": False,
            "claimed": claim_disp,
            "claimed_interval": [round(claim_min, 4), round(claim_max, 4)],
            "recomputed": recomputed,
            "detail": (
                f"FLAG: {prefix}claimed relative change ({claim_disp}) disagrees "
                f"with (after-before)/before ({pct_summary}), but matches "
                f"alternate denominator (after-before)/after"
            ),
        }
    return {
        "possible": False,
        "consistent": False,
        "claimed": claim_disp,
        "claimed_interval": [round(claim_min, 4), round(claim_max, 4)],
        "recomputed": recomputed,
        "detail": (
            f"FAIL: {prefix}claimed relative change ({claim_disp}) is "
            f"inconsistent with recomputed {pct_summary} even allowing for "
            f"rounding{' and approximation slack' if parsed['approx'] else ''}"
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Mean +/- SD vs reported 95% CI consistency
# ═══════════════════════════════════════════════════════════════════════════════


def _solve_implied_n_t(target_ratio: float, level: float) -> Optional[float]:
    """Solve `t_{1 - (1-level)/2, nu - 1} / sqrt(nu) = target_ratio` for `nu > 1`."""
    if target_ratio <= 0 or not math.isfinite(target_ratio):
        return None
    q = 1.0 - (1.0 - level) / 2.0

    def _ratio(nu: float) -> float:
        return float(sp.t.ppf(q, nu - 1.0)) / math.sqrt(nu)

    lo = 1.0001
    hi = 2.0
    while _ratio(hi) > target_ratio and hi < 1e9:
        hi *= 2.0
    if _ratio(hi) > target_ratio:
        return None
    if _ratio(lo) < target_ratio:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _ratio(mid) > target_ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def check_mean_sd_ci(
    mean: Union[str, float],
    sd: Union[str, float],
    ci_lower: Union[str, float],
    ci_upper: Union[str, float],
    n: Optional[int] = None,
    level: float = 0.95,
    label: str = "",
) -> dict:
    """Check consistency between reported `mean ± SD` and a reported confidence
    interval `[ci_lower, ci_upper]` (default 95% CI), with optional `n`.

    Detects:
      - Structural impossibilities: `SD < 0`, `ci_lower > ci_upper`, `mean`
        outside `[ci_lower, ci_upper]`, or `SD = 0` with nonzero CI width (FAIL).
      - `[mean - SD, mean + SD]` misreported as a 95% CI (implies non-integer
        `n ~ 3.84` under normal CI and `n ~ 6.37` under t-CI -> FAIL when
        incompatible with `n` or with every integer `n >= 2`).
      - `[mean - z*SD, mean + z*SD]` (95% reference/prediction interval missing
        `/sqrt(n)`) reported as a 95% CI of the mean (FAIL).
      - General `n` vs CI half-width mismatch (FLAG when `n` is given; FAIL
        when symmetric unadjusted CI implies no integer `n >= 2`).
    """
    prefix = f"{label}: " if label else ""
    if not (0.0 < level < 1.0):
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}CI level ({level}) must be in (0, 1)",
        }
    if n is not None and n <= 1:
        return {
            "possible": None,
            "detail": f"UNDETERMINED: {prefix}invalid sample size n={n} — cannot test",
        }

    m_v, h_m = _val_half(mean)
    sd_v, h_sd = _val_half(sd)
    lo_v, h_lo = _val_half(ci_lower)
    hi_v, h_hi = _val_half(ci_upper)

    if sd_v < 0:
        return {
            "possible": False,
            "detail": f"FAIL: {prefix}SD ({sd_v}) is negative — impossible",
        }
    if lo_v - h_lo > hi_v + h_hi + _EPS:
        return {
            "possible": False,
            "detail": (
                f"FAIL: {prefix}CI lower ({lo_v}) exceeds CI upper ({hi_v}) — impossible"
            ),
        }
    if m_v + h_m < lo_v - h_lo - _EPS or m_v - h_m > hi_v + h_hi + _EPS:
        return {
            "possible": False,
            "detail": (
                f"FAIL: {prefix}mean ({m_v}) lies outside reported CI "
                f"[{lo_v}, {hi_v}] — impossible"
            ),
        }

    hw = 0.5 * (hi_v - lo_v)
    h_hw = 0.5 * (h_lo + h_hi)
    q = 1.0 - (1.0 - level) / 2.0
    z_crit = float(sp.norm.ppf(q))

    if sd_v <= _EPS:
        # True SD is at most h_sd (exact 0 when h_sd == 0).
        if h_sd <= _EPS:
            if hw - h_hw > _EPS:
                return {
                    "possible": False,
                    "detail": (
                        f"FAIL: {prefix}SD is 0 but reported CI [{lo_v}, {hi_v}] "
                        f"has positive width — impossible"
                    ),
                }
            return {
                "possible": True,
                "sd_as_ci_detected": False,
                "detail": f"PASS: {prefix}zero SD matches degenerate CI [{lo_v}, {hi_v}]",
            }
        # Printed 0.00 etc.: check max achievable half-width from SD <= h_sd
        max_crit = (
            max(float(sp.t.ppf(q, n - 1)), z_crit) / math.sqrt(n)
            if n is not None
            else float(sp.t.ppf(q, 1)) / math.sqrt(2.0)
        )
        max_hw = max_crit * h_sd
        if hw - h_hw > max_hw + _EPS:
            return {
                "possible": False,
                "detail": (
                    f"FAIL: {prefix}SD={sd_v} (at most {h_sd:g} under rounding) "
                    f"cannot produce CI [{lo_v}, {hi_v}] (half-width {hw:.4f} > "
                    f"max {max_hw:.4f}) — impossible"
                ),
            }
        return {
            "possible": True,
            "sd_as_ci_detected": False,
            "detail": (
                f"PASS: {prefix}SD={sd_v} (rounding up to {h_sd:g}) is "
                f"consistent with CI [{lo_v}, {hi_v}]"
            ),
        }

    # Diagnostic: [mean - SD, mean + SD] reported as a CI
    sd_as_ci = (
        sd_v > 0
        and level >= 0.85
        and abs(lo_v - (m_v - sd_v)) <= h_lo + h_m + h_sd + _EPS
        and abs(hi_v - (m_v + sd_v)) <= h_hi + h_m + h_sd + _EPS
    )

    # Diagnostic: [mean - z*SD, mean + z*SD] (reference range missing /sqrt(n))
    pred_as_ci = (
        sd_v > 0
        and abs(lo_v - (m_v - z_crit * sd_v)) <= h_lo + h_m + z_crit * h_sd + _EPS
        and abs(hi_v - (m_v + z_crit * sd_v)) <= h_hi + h_m + z_crit * h_sd + _EPS
        and (n is None or n >= 2)
    )

    implied_n_z = (z_crit * sd_v / hw) ** 2 if (hw > 0 and sd_v > 0) else None
    implied_n_t = _solve_implied_n_t(hw / sd_v, level) if (hw > 0 and sd_v > 0) else None

    m_lo, m_hi = m_v - h_m, m_v + h_m
    sd_lo, sd_hi = max(0.0, sd_v - h_sd), sd_v + h_sd

    def _ci_matches_n(k: int) -> Tuple[bool, bool, Tuple[float, float], Tuple[float, float]]:
        t_c = float(sp.t.ppf(q, k - 1))
        hw_t_lo = t_c * sd_lo / math.sqrt(k)
        hw_t_hi = t_c * sd_hi / math.sqrt(k)
        ok_t = (
            (lo_v + h_lo >= m_lo - hw_t_hi - _EPS)
            and (lo_v - h_lo <= m_hi - hw_t_lo + _EPS)
            and (hi_v + h_hi >= m_lo + hw_t_lo - _EPS)
            and (hi_v - h_hi <= m_hi + hw_t_hi + _EPS)
            and (hw + h_hw >= hw_t_lo - _EPS)
            and (hw - h_hw <= hw_t_hi + _EPS)
        )
        hw_z_lo = z_crit * sd_lo / math.sqrt(k)
        hw_z_hi = z_crit * sd_hi / math.sqrt(k)
        ok_z = (
            (lo_v + h_lo >= m_lo - hw_z_hi - _EPS)
            and (lo_v - h_lo <= m_hi - hw_z_lo + _EPS)
            and (hi_v + h_hi >= m_lo + hw_z_lo - _EPS)
            and (hi_v - h_hi <= m_hi + hw_z_hi + _EPS)
            and (hw + h_hw >= hw_z_lo - _EPS)
            and (hw - h_hw <= hw_z_hi + _EPS)
        )
        exp_t = (m_v - t_c * sd_v / math.sqrt(k), m_v + t_c * sd_v / math.sqrt(k))
        exp_z = (m_v - z_crit * sd_v / math.sqrt(k), m_v + z_crit * sd_v / math.sqrt(k))
        return ok_t, ok_z, exp_t, exp_z

    base = {
        "mean": m_v,
        "sd": sd_v,
        "ci_lower": lo_v,
        "ci_upper": hi_v,
        "half_width": round(hw, 6),
        "level": level,
        "n": n,
        "implied_n_z": round(implied_n_z, 3) if implied_n_z is not None else None,
        "implied_n_t": round(implied_n_t, 3) if implied_n_t is not None else None,
        "sd_as_ci_detected": sd_as_ci,
        "prediction_interval_as_ci": pred_as_ci,
    }

    if n is not None:
        ok_t, ok_z, exp_t, exp_z = _ci_matches_n(n)
        base["expected_t_ci"] = [round(exp_t[0], 4), round(exp_t[1], 4)]
        base["expected_z_ci"] = [round(exp_z[0], 4), round(exp_z[1], 4)]
        if ok_t or ok_z:
            base["possible"] = True
            base["consistent"] = True
            base["detail"] = (
                f"PASS: {prefix}mean={m_v} (SD={sd_v}, n={n}) is consistent with "
                f"{int(round(level * 100))}% CI [{lo_v}, {hi_v}] "
                f"(expected t-CI [{exp_t[0]:.3f}, {exp_t[1]:.3f}])"
            )
            return base
        if sd_as_ci:
            base["possible"] = False
            base["consistent"] = False
            base["detail"] = (
                f"FAIL: {prefix}reported {int(round(level * 100))}% CI "
                f"[{lo_v}, {hi_v}] matches [mean - SD, mean + SD] rather than "
                f"a CI for n={n} (expected [{exp_t[0]:.3f}, {exp_t[1]:.3f}]; "
                f"implied n = {implied_n_z:.2f} z / {implied_n_t:.2f} t)"
            )
            return base
        if pred_as_ci:
            base["possible"] = False
            base["consistent"] = False
            base["detail"] = (
                f"FAIL: {prefix}reported {int(round(level * 100))}% CI "
                f"[{lo_v}, {hi_v}] matches [mean - {z_crit:.2f}*SD, mean + {z_crit:.2f}*SD] "
                f"(reference interval missing /sqrt(n)) rather than CI for n={n} "
                f"(expected [{exp_t[0]:.3f}, {exp_t[1]:.3f}])"
            )
            return base
        base["consistent"] = False
        imp_str = (
            f"implied n ~ {implied_n_t:.1f} (t) / {implied_n_z:.1f} (z)"
            if implied_n_t is not None and implied_n_z is not None
            else "implied n unavailable"
        )
        base["detail"] = (
            f"FLAG: {prefix}reported {int(round(level * 100))}% CI [{lo_v}, {hi_v}] "
            f"disagrees with mean={m_v}, SD={sd_v}, n={n} "
            f"(expected t-CI [{exp_t[0]:.3f}, {exp_t[1]:.3f}]; {imp_str})"
        )
        return base

    # n not supplied: determine whether any integer n >= 2 is consistent
    hw_lo = max(0.0, hw - h_hw)
    hw_hi = hw + h_hw
    ratio_lo = hw_lo / sd_hi if sd_hi > 0 else 0.0
    ratio_hi = hw_hi / max(1e-12, sd_lo)

    candidate_ns: set[int] = set()
    if ratio_hi > 0:
        kz_lo = max(2, math.floor((z_crit / ratio_hi) ** 2))
        kz_hi = (
            min(100_000, math.ceil((z_crit / ratio_lo) ** 2))
            if ratio_lo > 0
            else min(100_000, kz_lo + 50)
        )
        if kz_hi - kz_lo <= 500:
            candidate_ns.update(range(kz_lo, kz_hi + 1))
        else:
            candidate_ns.update([kz_lo, kz_hi, max(2, round(implied_n_z or 2))])

        nt_lo = _solve_implied_n_t(ratio_hi, level)
        nt_hi = _solve_implied_n_t(ratio_lo, level) if ratio_lo > 0 else None
        if nt_lo is not None:
            kt_lo = max(2, math.floor(nt_lo))
            kt_hi = (
                min(100_000, math.ceil(nt_hi))
                if nt_hi is not None
                else min(100_000, kt_lo + 50)
            )
            if kt_hi - kt_lo <= 500:
                candidate_ns.update(range(kt_lo, kt_hi + 1))
            else:
                candidate_ns.update([kt_lo, kt_hi, max(2, round(implied_n_t or 2))])

    matching_ns = sorted(
        k for k in candidate_ns if k >= 2 and any(_ci_matches_n(k)[:2])
    )
    base["consistent_n_range"] = (
        [matching_ns[0], matching_ns[-1]] if matching_ns else None
    )

    if sd_as_ci:
        if not matching_ns:
            base["possible"] = False
            base["consistent"] = False
            base["detail"] = (
                f"FAIL: {prefix}reported {int(round(level * 100))}% CI "
                f"[{lo_v}, {hi_v}] matches [mean - SD, mean + SD]; implied n is "
                f"non-integer ({implied_n_z:.2f} z / {implied_n_t:.2f} t) — no "
                f"integer n >= 2 produces this CI"
            )
            return base
        base["consistent"] = False
        base["detail"] = (
            f"FLAG: {prefix}reported {int(round(level * 100))}% CI [{lo_v}, {hi_v}] "
            f"matches [mean - SD, mean + SD] (implied n ~ {implied_n_z:.2f} z / "
            f"{implied_n_t:.2f} t; coarse rounding overlaps n={matching_ns})"
        )
        return base

    if pred_as_ci and not matching_ns:
        base["possible"] = False
        base["consistent"] = False
        base["detail"] = (
            f"FAIL: {prefix}reported {int(round(level * 100))}% CI [{lo_v}, {hi_v}] "
            f"matches [mean - {z_crit:.2f}*SD, mean + {z_crit:.2f}*SD] "
            f"(implies n ~ 1.0 z / {implied_n_t:.2f} t — no integer n >= 2)"
        )
        return base

    if matching_ns:
        base["possible"] = True
        base["consistent"] = True
        base["detail"] = (
            f"PASS: {prefix}mean={m_v} (SD={sd_v}) and {int(round(level * 100))}% CI "
            f"[{lo_v}, {hi_v}] are consistent with integer n in "
            f"[{matching_ns[0]}, {matching_ns[-1]}]"
        )
        return base

    # Check if failure is due to strong asymmetry (e.g. bootstrap/log-transformed CI)
    asym = abs((hi_v - m_v) - (m_v - lo_v))
    if asym > h_lo + h_hi + 2.0 * h_m + _EPS:
        base["consistent"] = False
        base["detail"] = (
            f"FLAG: {prefix}reported CI [{lo_v}, {hi_v}] is asymmetric around "
            f"mean={m_v} (may be bootstrap or transformed CI rather than mean +/- t*SE)"
        )
        return base

    base["possible"] = False
    base["consistent"] = False
    base["detail"] = (
        f"FAIL: {prefix}symmetric {int(round(level * 100))}% CI [{lo_v}, {hi_v}] "
        f"with mean={m_v}, SD={sd_v} implies non-integer or invalid sample size "
        f"(implied n = {implied_n_z:.2f} z / {implied_n_t:.2f} t; no integer n >= 2 matches)"
    )
    return base


# ═══════════════════════════════════════════════════════════════════════════════
# Mean/SD column-swap diagnostic across pre/post/change rows
# ═══════════════════════════════════════════════════════════════════════════════


def _pick_field(row: dict, keys: Sequence[str]):
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            return row[k]
    return None


def _arith_match(b_raw, e_raw, c_raw) -> bool:
    b_v, h_b = _val_half(b_raw)
    e_v, h_e = _val_half(e_raw)
    c_v, h_c = _val_half(c_raw)
    tol = h_b + h_e + h_c + 1e-9
    diff = e_v - b_v
    return abs(diff - c_v) <= tol or abs(-diff - c_v) <= tol


def _corr_match(sp_raw, spo_raw, sc_raw) -> bool:
    sp_v, _ = _val_half(sp_raw)
    spo_v, _ = _val_half(spo_raw)
    sc_v, _ = _val_half(sc_raw)
    if sp_v < 0 or spo_v < 0 or sc_v < 0:
        return False
    res = correlation_bound(sp_raw, spo_raw, sc_raw)
    return res.get("possible") is not False


def check_pre_post_column_swap(
    rows: Sequence[dict],
    label: str = "",
) -> dict:
    """Detect systematic Mean/SD column swaps or shifts across pre/post/change
    rows (e.g., printed `change_sd == End - Baseline` while `change_mean` holds
    the change SD, or `change_sd == SD_end - SD_baseline`), reporting ONE
    layout defect instead of N independent numerical impossibilities.

    Each row dict may provide baseline, end/post, and change means and SDs
    under standard names (`baseline_mean`/`baseline`, `baseline_sd`/`sd_pre`,
    `end_mean`/`end`/`post_mean`, `end_sd`/`sd_post`,
    `change_mean`/`reported_change`/`change`, `change_sd`/`sd_change`).
    """
    prefix = f"{label}: " if label else ""
    parsed_rows = []
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        bm = _pick_field(r, ("baseline_mean", "baseline", "pre_mean", "mean_pre"))
        bs = _pick_field(r, ("baseline_sd", "sd_pre", "pre_sd"))
        em = _pick_field(r, ("end_mean", "end", "post_mean", "mean_post"))
        es = _pick_field(r, ("end_sd", "sd_post", "post_sd"))
        cm = _pick_field(r, ("change_mean", "reported_change", "change", "mean_change"))
        cs = _pick_field(r, ("change_sd", "sd_change"))
        if any(v is None for v in (bm, bs, em, es, cm, cs)):
            continue
        name = str(r.get("name") or r.get("label") or r.get("variable") or f"row_{idx + 1}")
        parsed_rows.append((name, bm, bs, em, es, cm, cs))

    n_rows = len(parsed_rows)
    if n_rows == 0:
        return {
            "swap_detected": None,
            "consistent": None,
            "n_rows": 0,
            "detail": (
                f"UNDETERMINED: {prefix}no complete pre/post/change mean+SD rows supplied"
            ),
        }

    broken_indices: List[int] = []
    for i, (_, bm, bs, em, es, cm, cs) in enumerate(parsed_rows):
        if not (_arith_match(bm, em, cm) and _corr_match(bs, es, cs)):
            broken_indices.append(i)

    if not broken_indices:
        return {
            "swap_detected": False,
            "consistent": True,
            "pattern": None,
            "n_rows": n_rows,
            "n_broken": 0,
            "affected_rows": [],
            "unexplained_rows": [],
            "detail": (
                f"PASS: {prefix}all {n_rows} pre/post/change row(s) are consistent "
                f"under the printed column layout"
            ),
        }

    hypotheses = [
        (
            "change_mean_sd_swap",
            True,
            "printed change SD equals End - Baseline while printed change mean satisfies the SD correlation bound (change mean & SD columns swapped)",
            lambda bm, bs, em, es, cm, cs: _arith_match(bm, em, cs) and _corr_match(bs, es, cm),
        ),
        (
            "baseline_mean_sd_swap",
            True,
            "baseline mean and SD columns appear swapped",
            lambda bm, bs, em, es, cm, cs: _arith_match(bs, em, cm) and _corr_match(bm, es, cs),
        ),
        (
            "end_mean_sd_swap",
            True,
            "end/post mean and SD columns appear swapped",
            lambda bm, bs, em, es, cm, cs: _arith_match(bm, es, cm) and _corr_match(bs, em, cs),
        ),
        (
            "baseline_and_end_mean_sd_swap",
            True,
            "both baseline and end mean/SD column pairs appear swapped",
            lambda bm, bs, em, es, cm, cs: _arith_match(bs, es, cm) and _corr_match(bm, em, cs),
        ),
        (
            "all_mean_sd_swap",
            True,
            "mean and SD columns appear swapped across baseline, end, and change",
            lambda bm, bs, em, es, cm, cs: _arith_match(bs, es, cs) and _corr_match(bm, em, cm),
        ),
        (
            "change_sd_equals_mean_diff",
            False,
            "printed change SD equals End - Baseline (likely a shifted column)",
            lambda bm, bs, em, es, cm, cs: _arith_match(bm, em, cs),
        ),
        (
            "change_sd_equals_sd_diff",
            False,
            "printed change SD equals SD_end - SD_baseline (difference formula applied to SD column)",
            lambda bm, bs, em, es, cm, cs: _arith_match(bs, es, cs),
        ),
    ]

    best = None
    best_key = (-1, -1, -1)
    for h_name, is_full, desc, pred in hypotheses:
        explained = [
            i for i in broken_indices if pred(*parsed_rows[i][1:])
        ]
        total_match = sum(1 for row in parsed_rows if pred(*row[1:]))
        if not explained:
            continue
        # Trigger threshold: avoids single-row accidental matches in multi-row tables
        if n_rows == 1:
            qualifies = is_full or (
                h_name == "change_sd_equals_mean_diff"
                and not _arith_match(parsed_rows[0][1], parsed_rows[0][3], parsed_rows[0][5])
            ) or (
                h_name == "change_sd_equals_sd_diff"
                and _val_half(parsed_rows[0][6])[0] < 0
            )
        else:
            qualifies = (len(explained) >= 2) or (
                len(explained) == len(broken_indices)
                and total_match >= max(2, math.ceil(0.5 * n_rows))
            )
        if not qualifies:
            continue
        score = (len(explained), 1 if is_full else 0, total_match)
        if score > best_key:
            best_key = score
            best = (h_name, desc, explained)

    if best is None:
        broken_names = [parsed_rows[i][0] for i in broken_indices]
        return {
            "swap_detected": False,
            "consistent": True,
            "pattern": None,
            "n_rows": n_rows,
            "n_broken": len(broken_indices),
            "affected_rows": [],
            "unexplained_rows": broken_names,
            "detail": (
                f"PASS: {prefix}no systematic mean/SD column-swap layout defect "
                f"detected ({len(broken_indices)}/{n_rows} row(s) have "
                f"unexplained arithmetic/SD discrepancies — check individually)"
            ),
        }

    h_name, desc, explained_idx = best
    explained_set = set(explained_idx)
    affected_names = [parsed_rows[i][0] for i in explained_idx]
    unexplained_names = [
        parsed_rows[i][0] for i in broken_indices if i not in explained_set
    ]
    return {
        "swap_detected": True,
        "consistent": False,
        "pattern": h_name,
        "pattern_description": desc,
        "n_rows": n_rows,
        "n_broken": len(broken_indices),
        "n_explained": len(affected_names),
        "affected_rows": affected_names,
        "unexplained_rows": unexplained_names,
        "detail": (
            f"FLAG: {prefix}layout defect ({h_name}) across "
            f"{len(affected_names)}/{n_rows} pre/post/change row(s): {desc} — "
            f"single layout defect rather than {len(affected_names)} "
            f"independent numerical impossibilities"
        ),
    }
