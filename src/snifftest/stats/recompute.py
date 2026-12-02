"""Inferential test recalculation checks from reported summary statistics.

Covers:
  - Paired and independent-samples t-tests (`check_ttest_paired`,
    `check_ttest_independent`) and sample-size consistency (`sample_size_from_t`)
  - One-way ANOVA (`check_anova_oneway`) and two-way factorial ANOVA
    (`check_anova_twoway`, exact Type III SS plus Type II/I cross-check for
    unbalanced designs)
  - Chi-squared tests of independence (`check_chi_squared`, Pearson & Yates)
  - Correlation statistics (`check_correlation_stat`: r, n, t, p, Fisher-z CI)
  - Linear regression summary and coefficient consistency (`check_regression_stats`)
  - 2x2 Odds Ratio and Risk Ratio with Wald CIs (`check_odds_risk_ratio`)

Ref: Heathers (2025) "An Introduction to Forensic Metascience",
     doi:10.5281/zenodo.14871843
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats as sp

from ._helpers import (
    ALPHA,
    _EPS,
    _dp_from_str,
    _p_half_ulp,
    evaluate_p_range_verdict,
    parse_reported_p,
    reported_p_verdict,
)


def _val_and_half(x: Union[str, float]) -> Tuple[float, float]:
    """Return (float_value, half_ulp) for a numeric or string value."""
    s = x.strip() if isinstance(x, str) else f"{x}"
    dp = _dp_from_str(s)
    return float(s.replace("\u2212", "-")), 0.5 * (10.0 ** -dp)


def _ss_between_bounds(
    lo_list: Sequence[float],
    hi_list: Sequence[float],
    ns: Sequence[int],
) -> Tuple[float, float]:
    """Compute exact (min, max) of weighted sum of squares sum_i n_i (m_i - m_bar)^2
    over the box m_i in [lo_i, hi_i].
    """
    k = len(ns)

    # Exact minimum: min_c sum_i n_i * dist(c, [lo_i, hi_i])^2
    def _g(c: float) -> float:
        total = 0.0
        for lo_i, hi_i, n_i in zip(lo_list, hi_list, ns):
            if c < lo_i:
                d = lo_i - c
            elif c > hi_i:
                d = c - hi_i
            else:
                d = 0.0
            total += n_i * d * d
        return total

    pts = sorted(set(lo_list) | set(hi_list))
    c_candidates: List[float] = list(pts)
    for a, b in zip(pts, pts[1:]):
        mid = 0.5 * (a + b)
        num = 0.0
        den = 0.0
        for lo_i, hi_i, n_i in zip(lo_list, hi_list, ns):
            if hi_i <= mid:
                num += n_i * hi_i
                den += n_i
            elif lo_i >= mid:
                num += n_i * lo_i
                den += n_i
        if den == 0.0:
            c_candidates.append(mid)
        else:
            c_star = num / den
            if a <= c_star <= b:
                c_candidates.append(c_star)
    ss_min = min(_g(c) for c in c_candidates)

    # Exact maximum: maximizing vertex separates intervals by midpoint threshold
    order = sorted(range(k), key=lambda i: 0.5 * (lo_list[i] + hi_list[i]))
    total_n = float(sum(ns))
    ss_max = 0.0
    for split in range(k + 1):
        vals = [0.0] * k
        for pos, idx in enumerate(order):
            vals[idx] = lo_list[idx] if pos < split else hi_list[idx]
        gm = sum(n_i * v for n_i, v in zip(ns, vals)) / total_n
        ss = sum(n_i * (v - gm) ** 2 for n_i, v in zip(ns, vals))
        if ss > ss_max:
            ss_max = ss

    return ss_min, ss_max

__all__ = [
    "check_ttest_paired",
    "check_ttest_independent",
    "sample_size_from_t",
    "check_anova_oneway",
    "check_anova_twoway",
    "check_chi_squared",
    "check_correlation_stat",
    "check_regression_stats",
    "check_odds_risk_ratio",
    "check_permutation_p_floor",
]


# ═══════════════════════════════════════════════════════════════════════════════
# 1. t-tests & sample size consistency
# ═══════════════════════════════════════════════════════════════════════════════


def check_ttest_paired(
    mean_change: Union[str, float],
    sd_change: Union[str, float],
    n: int,
    reported_p: Union[str, float, None] = None,
    reported_t: Union[str, float, None] = None,
) -> dict:
    """Recalculate a paired/one-sample t-test statistic and p-value from change
    summary stats, comparing against optional `reported_p` and/or `reported_t`.
    """
    m_val, h_m = _val_and_half(mean_change)
    sd_val, h_sd = _val_and_half(sd_change)
    if sd_val < 0:
        return {
            "plausible": False,
            "detail": f"FAIL: SD of change ({sd_val}) is negative — impossible",
        }
    if n <= 1:
        return {
            "plausible": None,
            "detail": f"UNDETERMINED: invalid sample size n={n} — cannot test",
        }
    if sd_val == 0:
        return {
            "plausible": None,
            "detail": (
                "UNDETERMINED: degenerate: cannot recompute the test "
                "statistic (zero variance); not evidence of error"
            ),
        }

    sqrt_n = math.sqrt(n)
    se = sd_val / sqrt_n
    t_val = m_val / se
    df = n - 1
    p_calc = float(sp.t.sf(abs(t_val), df) * 2)

    # Rounding-interval bounds on t
    sd_lo = max(1e-12, sd_val - h_sd)
    sd_hi = sd_val + h_sd
    t_corners = [
        mv / (sv / sqrt_n)
        for mv in (m_val - h_m, m_val + h_m)
        for sv in (sd_lo, sd_hi)
    ]
    t_lo, t_hi = min(t_corners), max(t_corners)

    flags: List[str] = []
    t_consistent: Optional[bool] = None
    rt_val: Optional[float] = None
    if reported_t is not None:
        rt_val, h_t = _val_and_half(reported_t)
        t_consistent = (
            (t_lo - h_t - _EPS <= rt_val <= t_hi + h_t + _EPS)
            or (t_lo - h_t - _EPS <= -rt_val <= t_hi + h_t + _EPS)
        )
        if not t_consistent:
            flags.append(
                f"t: calculated {t_val:.4f} (interval [{t_lo:.4f}, {t_hi:.4f}]), "
                f"reported {rt_val}"
            )

    ratio: Optional[float] = None
    cmp: Optional[dict] = None
    p_ref_str = ""
    if reported_p is not None:
        cmp = reported_p_verdict(p_calc, reported_p)
        _, p_ref, p_ref_str = parse_reported_p(reported_p)
        ratio = (
            round(max(p_calc, 1e-20) / max(p_ref, 1e-20), 2)
            if p_ref is not None
            else None
        )
        if cmp["verdict"] == "UNDETERMINED" and not flags:
            return {
                "plausible": None,
                "t_calculated": round(t_val, 4),
                "t_range": [round(t_lo, 4), round(t_hi, 4)],
                "t_reported": rt_val,
                "t_consistent": t_consistent,
                "df": df,
                "p_calculated": p_calc,
                "p_reported": reported_p,
                "ratio": ratio,
                "flags": flags,
                "detail": (
                    f"UNDETERMINED: t({df}) = {t_val:.4f}, calculated "
                    f"p = {p_calc:.2e}; {cmp['note']}"
                ),
            }
        if cmp["verdict"] == "FLAG":
            flags.append(
                f"p: calculated {p_calc:.2e}, reported "
                f"{cmp['reported_op']} {p_ref_str or reported_p} — {cmp['note']}"
            )

    plausible = len(flags) == 0
    if plausible:
        extra = ""
        if reported_t is not None:
            extra += f", reported t = {rt_val}"
        if cmp is not None:
            extra += (
                f", reported p {cmp['reported_op']} {p_ref_str or reported_p} "
                f"— {cmp['note']}"
            )
        detail = f"PASS: t({df}) = {t_val:.4f}, calculated p = {p_calc:.2e}{extra}."
    else:
        detail = f"FLAG: t({df}) = {t_val:.4f}, calculated p = {p_calc:.2e} — {'; '.join(flags)}."

    return {
        "plausible": plausible,
        "t_calculated": round(t_val, 4),
        "t_range": [round(t_lo, 4), round(t_hi, 4)],
        "t_reported": rt_val,
        "t_consistent": t_consistent,
        "df": df,
        "p_calculated": p_calc,
        "p_reported": reported_p,
        "ratio": ratio,
        "flags": flags,
        "detail": detail,
    }


def check_ttest_independent(
    mean1: Union[str, float],
    sd1: Union[str, float],
    n1: int,
    mean2: Union[str, float],
    sd2: Union[str, float],
    n2: int,
    reported_p: Union[str, float, None] = None,
    reported_t: Union[str, float, None] = None,
) -> dict:
    """Recalculate an independent-samples t-test from group summary stats.

    Computes both Welch's and Student's (pooled) t-tests and accepts a reported
    `p` or `t` consistent with either, avoiding false flags from unstated
    equal-variance assumptions or arm-subtraction order.
    """
    m1_val, h_m1 = _val_and_half(mean1)
    sd1_val, h_sd1 = _val_and_half(sd1)
    m2_val, h_m2 = _val_and_half(mean2)
    sd2_val, h_sd2 = _val_and_half(sd2)

    if sd1_val < 0 or sd2_val < 0:
        return {
            "plausible": False,
            "detail": "FAIL: a negative SD is impossible",
        }
    if n1 <= 1 or n2 <= 1:
        return {
            "plausible": None,
            "detail": (
                f"UNDETERMINED: invalid sample sizes "
                f"(n1={n1}, n2={n2}) — cannot test"
            ),
        }
    se_welch = math.sqrt(sd1_val ** 2 / n1 + sd2_val ** 2 / n2)
    if se_welch == 0:
        return {
            "plausible": None,
            "detail": (
                "UNDETERMINED: degenerate: cannot recompute the test "
                "statistic (zero variance); not evidence of error"
            ),
        }

    diff = m1_val - m2_val
    t_val = diff / se_welch
    num = (sd1_val ** 2 / n1 + sd2_val ** 2 / n2) ** 2
    den = (sd1_val ** 2 / n1) ** 2 / (n1 - 1) + (sd2_val ** 2 / n2) ** 2 / (n2 - 1)
    df = num / den
    p_calc = float(sp.t.sf(abs(t_val), df) * 2)

    # Also compute Student pooled t-test so equal-variance reporting is accepted
    sp2 = ((n1 - 1) * sd1_val ** 2 + (n2 - 1) * sd2_val ** 2) / (n1 + n2 - 2)
    se_student = math.sqrt(sp2 * (1.0 / n1 + 1.0 / n2))
    t_student = diff / se_student if se_student > 0 else float("inf")
    df_student = n1 + n2 - 2
    p_student = float(sp.t.sf(abs(t_student), df_student) * 2)

    # Exact rounding intervals for Welch and Student t
    diff_lo = diff - (h_m1 + h_m2)
    diff_hi = diff + (h_m1 + h_m2)
    s1_lo, s1_hi = max(1e-12, sd1_val - h_sd1), sd1_val + h_sd1
    s2_lo, s2_hi = max(1e-12, sd2_val - h_sd2), sd2_val + h_sd2

    se_w_lo = math.sqrt(s1_lo ** 2 / n1 + s2_lo ** 2 / n2)
    se_w_hi = math.sqrt(s1_hi ** 2 / n1 + s2_hi ** 2 / n2)
    tw_corners = [d / s for d in (diff_lo, diff_hi) for s in (se_w_lo, se_w_hi)]
    t_w_lo, t_w_hi = min(tw_corners), max(tw_corners)

    sp2_lo = ((n1 - 1) * s1_lo ** 2 + (n2 - 1) * s2_lo ** 2) / (n1 + n2 - 2)
    sp2_hi = ((n1 - 1) * s1_hi ** 2 + (n2 - 1) * s2_hi ** 2) / (n1 + n2 - 2)
    se_s_lo = math.sqrt(sp2_lo * (1.0 / n1 + 1.0 / n2))
    se_s_hi = math.sqrt(sp2_hi * (1.0 / n1 + 1.0 / n2))
    ts_corners = [d / s for d in (diff_lo, diff_hi) for s in (se_s_lo, se_s_hi)]
    t_s_lo, t_s_hi = min(ts_corners), max(ts_corners)

    flags: List[str] = []
    t_consistent: Optional[bool] = None
    rt_val: Optional[float] = None
    if reported_t is not None:
        rt_val, h_t = _val_and_half(reported_t)
        ok_w = (t_w_lo - h_t - _EPS <= rt_val <= t_w_hi + h_t + _EPS) or (
            t_w_lo - h_t - _EPS <= -rt_val <= t_w_hi + h_t + _EPS
        )
        ok_s = (t_s_lo - h_t - _EPS <= rt_val <= t_s_hi + h_t + _EPS) or (
            t_s_lo - h_t - _EPS <= -rt_val <= t_s_hi + h_t + _EPS
        )
        t_consistent = ok_w or ok_s
        if not t_consistent:
            flags.append(
                f"t: calculated Welch {t_val:.4f} ([{t_w_lo:.4f}, {t_w_hi:.4f}]), "
                f"Student {t_student:.4f} ([{t_s_lo:.4f}, {t_s_hi:.4f}]), "
                f"reported {rt_val}"
            )

    ratio: Optional[float] = None
    active_cmp: Optional[dict] = None
    p_ref_str = ""
    if reported_p is not None:
        cmp = reported_p_verdict(p_calc, reported_p)
        cmp_student = reported_p_verdict(p_student, reported_p)
        _, p_ref, p_ref_str = parse_reported_p(reported_p)
        ratio = (
            round(max(p_calc, 1e-20) / max(p_ref, 1e-20), 2)
            if p_ref is not None
            else None
        )
        if cmp["verdict"] == "UNDETERMINED" and not flags:
            return {
                "plausible": None,
                "t_calculated": round(t_val, 4),
                "t_student": round(t_student, 4),
                "t_welch_range": [round(t_w_lo, 4), round(t_w_hi, 4)],
                "t_student_range": [round(t_s_lo, 4), round(t_s_hi, 4)],
                "t_reported": rt_val,
                "t_consistent": t_consistent,
                "df": round(df, 2),
                "df_student": df_student,
                "p_calculated": p_calc,
                "p_student": p_student,
                "p_reported": reported_p,
                "ratio": ratio,
                "flags": flags,
                "detail": (
                    f"UNDETERMINED: t({df:.1f}) = {t_val:.4f}, calculated "
                    f"p = {p_calc:.2e}; {cmp['note']}"
                ),
            }
        p_ok = cmp["verdict"] == "PASS" or cmp_student["verdict"] == "PASS"
        active_cmp = (
            cmp
            if cmp["verdict"] == "PASS"
            else (cmp_student if cmp_student["verdict"] == "PASS" else cmp)
        )
        if not p_ok:
            flags.append(
                f"p: calculated {p_calc:.2e} (Student {p_student:.2e}), "
                f"reported {active_cmp['reported_op']} {p_ref_str or reported_p} "
                f"— {active_cmp['note']}"
            )

    plausible = len(flags) == 0
    if plausible:
        extra = ""
        if reported_t is not None:
            extra += f", reported t = {rt_val}"
        if active_cmp is not None:
            extra += (
                f", reported p {active_cmp['reported_op']} "
                f"{p_ref_str or reported_p} — {active_cmp['note']}"
            )
        detail = (
            f"PASS: t({df:.1f}) = {t_val:.4f}, calculated p = {p_calc:.2e} "
            f"(Student t({df_student}) = {t_student:.4f}, p = {p_student:.2e}){extra}."
        )
    else:
        detail = (
            f"FLAG: t({df:.1f}) = {t_val:.4f}, calculated p = {p_calc:.2e} "
            f"(Student p = {p_student:.2e}) — {'; '.join(flags)}."
        )

    return {
        "plausible": plausible,
        "t_calculated": round(t_val, 4),
        "t_student": round(t_student, 4),
        "t_welch_range": [round(t_w_lo, 4), round(t_w_hi, 4)],
        "t_student_range": [round(t_s_lo, 4), round(t_s_hi, 4)],
        "t_reported": rt_val,
        "t_consistent": t_consistent,
        "df": round(df, 2),
        "df_student": df_student,
        "p_calculated": p_calc,
        "p_student": p_student,
        "p_reported": reported_p,
        "ratio": ratio,
        "flags": flags,
        "detail": detail,
    }


def sample_size_from_t(
    t_val: float,
    p_reported: Union[str, float],
    reported_n: int,
    two_tailed: bool = True,
    dp: Optional[int] = None,
) -> dict:
    """Check whether a reported t-statistic and p-value are consistent with `n`.

    Tests whether the exact p at `df = reported_n - 1` rounds to `p_reported`
    at its printed precision, and reports the range of `n` values consistent
    with `p_reported`.
    """
    if reported_n <= 1:
        return {
            "plausible": None,
            "reported_n": reported_n,
            "detail": (
                f"UNDETERMINED: invalid sample size n={reported_n} — cannot test"
            ),
        }

    op, p_val, p_str = parse_reported_p(p_reported)
    if op != "ns" and p_val is None:
        return {
            "plausible": None,
            "reported_n": reported_n,
            "detail": (
                f"UNDETERMINED: could not parse reported p ({p_reported!r}) — cannot test"
            ),
        }
    if p_val is not None and not (0.0 <= p_val <= 1.0):
        return {
            "plausible": None,
            "reported_n": reported_n,
            "detail": (
                f"UNDETERMINED: reported p ({p_reported!r}) is outside [0, 1] — cannot test"
            ),
        }

    if dp is None:
        dp = _dp_from_str(p_str) if p_str else 2

    half_ulp = 0.5 * (10.0 ** -dp)
    eps = 1e-12
    tails = 2 if two_tailed else 1

    stated_df = reported_n - 1
    p_at_stated = float(sp.t.sf(abs(t_val), stated_df)) * tails

    dfs = np.arange(1, 10001)
    p_all = sp.t.sf(abs(t_val), dfs) * tails

    if op == "ns":
        match = p_at_stated > ALPHA - eps
        idx = np.nonzero(p_all > ALPHA - eps)[0]
        p_disp = "ns"
    elif op in ("<", "<="):
        assert p_val is not None
        p_hi = p_val + half_ulp + eps
        match = p_at_stated <= p_hi
        idx = np.nonzero(p_all <= p_hi)[0]
        p_disp = f"{op} {p_str}"
    elif op in (">", ">="):
        assert p_val is not None
        p_lo = max(0.0, p_val - half_ulp) - eps
        match = p_at_stated >= p_lo
        idx = np.nonzero(p_all >= p_lo)[0]
        p_disp = f"{op} {p_str}"
    else:
        assert p_val is not None
        p_lo = max(0.0, p_val - half_ulp) - eps
        p_hi = p_val + half_ulp + eps
        match = p_lo <= p_at_stated <= p_hi
        idx = np.nonzero((p_all >= p_lo) & (p_all <= p_hi))[0]
        p_disp = f"= {p_val}"

    implied_n_range = (
        [int(dfs[idx[0]]) + 1, int(dfs[idx[-1]]) + 1] if idx.size else None
    )

    return {
        "plausible": match,
        "p_at_stated_n": p_at_stated,
        "implied_n_range": implied_n_range,
        "reported_n": reported_n,
        "detail": (
            f"{'PASS' if match else 'FLAG'}: "
            f"t={t_val} at stated n={reported_n} (df={stated_df}) gives "
            f"p={p_at_stated:.4g}, which "
            f"{'is consistent with' if match else 'is inconsistent with'} reported "
            f"p {p_disp}. "
            + (
                f"n consistent with reported p: "
                f"{implied_n_range[0]}-{implied_n_range[1]}"
                if implied_n_range
                else "no n in 2-10001 reproduces the reported p"
            )
        ),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. One-way & Two-way ANOVA
# ═══════════════════════════════════════════════════════════════════════════════


def check_anova_oneway(
    means: Sequence[Union[str, float]],
    sds: Sequence[Union[str, float]],
    ns: Sequence[int],
    reported_f: Union[str, float, None] = None,
    reported_p: Union[str, float, None] = None,
    labels: Optional[Sequence[str]] = None,
    *,
    reported_F: Union[str, float, None] = None,
) -> dict:
    """Recalculate a one-way ANOVA F-statistic and p-value from group stats.

    Accepts either `reported_f` or `reported_F` (alias) and evaluates F over
    the exact rounding interval of `means` and `sds`.
    """
    if reported_F is not None:
        if reported_f is not None and float(reported_f) != float(reported_F):
            raise ValueError("Conflicting values passed for reported_f and reported_F")
        reported_f = reported_F

    k = len(means)
    if k < 2 or len(sds) != k or len(ns) != k:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: need at least 2 groups with matching means/sds/ns",
        }
    m_pairs = [_val_and_half(m) for m in means]
    sd_pairs = [_val_and_half(s) for s in sds]
    m_vals = [p[0] for p in m_pairs]
    sd_vals = [p[0] for p in sd_pairs]

    if any(sd < 0 for sd in sd_vals):
        return {
            "consistent": False,
            "detail": "FAIL: a negative SD is impossible",
        }
    if any(n <= 0 for n in ns):
        return {
            "consistent": None,
            "detail": "UNDETERMINED: all group sample sizes must be positive",
        }
    if labels is None:
        labels = [f"Group {i + 1}" for i in range(k)]

    total_n = sum(ns)
    df_between = k - 1
    df_within = total_n - k
    if df_within <= 0:
        return {
            "consistent": None,
            "detail": f"UNDETERMINED: insufficient total N ({total_n}) for {k} groups",
        }

    grand_mean = sum(m * n for m, n in zip(m_vals, ns)) / total_n
    ss_between = sum(n * (m - grand_mean) ** 2 for m, n in zip(m_vals, ns))
    ms_between = ss_between / df_between

    ss_within = sum((n - 1) * (sd ** 2) for n, sd in zip(ns, sd_vals))
    ms_within = ss_within / df_within

    if ms_within == 0:
        return {
            "consistent": None,
            "detail": (
                "UNDETERMINED: degenerate: cannot recompute the test "
                "statistic (zero within-group variance); not evidence of error"
            ),
        }

    f_calc = ms_between / ms_within
    p_calc = float(sp.f.sf(f_calc, df_between, df_within))

    # Exact rounding-interval bounds on F
    m_lo = [v - h for v, h in m_pairs]
    m_hi = [v + h for v, h in m_pairs]
    ss_b_min, ss_b_max = _ss_between_bounds(m_lo, m_hi, ns)
    ss_w_min = sum((n - 1) * (max(0.0, v - h) ** 2) for n, (v, h) in zip(ns, sd_pairs))
    ss_w_max = sum((n - 1) * ((v + h) ** 2) for n, (v, h) in zip(ns, sd_pairs))
    f_lo = (ss_b_min / df_between) / (ss_w_max / df_within)
    f_hi = (
        (ss_b_max / df_between) / (ss_w_min / df_within)
        if ss_w_min > 0
        else float("inf")
    )

    flags = []
    f_consistent: Optional[bool] = None
    rf_val: Optional[float] = None
    if reported_f is not None:
        rf_val, h_f = _val_and_half(reported_f)
        if rf_val < 0:
            return {
                "consistent": False,
                "detail": f"FAIL: reported F ({rf_val}) cannot be negative",
            }
        f_consistent = (f_lo - h_f - _EPS <= rf_val <= f_hi + h_f + _EPS) or (
            abs(f_calc - rf_val) <= max(h_f, 0.05) + _EPS
        )
        if not f_consistent:
            f_hi_str = f"{f_hi:.3f}" if math.isfinite(f_hi) else "inf"
            flags.append(
                f"F: calculated {f_calc:.3f} (interval [{f_lo:.3f}, {f_hi_str}]), "
                f"reported {rf_val}"
            )

    if reported_p is not None:
        cmp = reported_p_verdict(p_calc, reported_p)
        if cmp["verdict"] == "FLAG":
            _, _, p_ref_str = parse_reported_p(reported_p)
            flags.append(
                f"p: calculated {p_calc:.2e}, reported "
                f"{cmp['reported_op']} {p_ref_str} — {cmp['note']}"
            )

    result = {
        "consistent": len(flags) == 0,
        "f_calculated": round(f_calc, 4),
        "f_range": [round(f_lo, 4), round(f_hi, 4) if math.isfinite(f_hi) else None],
        "f_reported": rf_val,
        "f_consistent": f_consistent,
        "p_calculated": p_calc,
        "df_between": df_between,
        "df_within": df_within,
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: F({df_between},{df_within}) = {f_calc:.3f}, p = {p_calc:.2e}"
        )
    return result



def _sum_to_zero_basis(k: int) -> np.ndarray:
    """Return a k x (k - 1) sum-to-zero (effects coding) contrast basis."""
    basis = np.zeros((k, k - 1), dtype=float)
    for j in range(k - 1):
        basis[j, j] = 1.0
        basis[k - 1, j] = -1.0
    return basis


def _wls_rss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted residual sum of squares min_b sum w_i (y_i - X_i b)^2."""
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw
    coef, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ coef
    return float(np.dot(resid, resid))


def check_anova_twoway(
    means: Sequence[Sequence[float]],
    sds: Sequence[Sequence[float]],
    ns: Sequence[Sequence[int]],
    reported_f_a: Union[str, float, None] = None,
    reported_p_a: Union[str, float, None] = None,
    reported_f_b: Union[str, float, None] = None,
    reported_p_b: Union[str, float, None] = None,
    reported_f_ab: Union[str, float, None] = None,
    reported_p_ab: Union[str, float, None] = None,
    factor_names: Tuple[str, str] = ("A", "B"),
    *,
    reported_F_a: Union[str, float, None] = None,
    reported_F_b: Union[str, float, None] = None,
    reported_F_ab: Union[str, float, None] = None,
) -> dict:
    """Recalculate a two-way factorial ANOVA (main effects A, B and A x B
    interaction) from cell means, SDs, and cell sample sizes.

    Uses exact weighted least squares with sum-to-zero coding to recover Type
    III sums of squares (matching SPSS / R `car::Anova(..., type=3)`), which
    coincides identically with Type I and Type II for balanced designs. For
    unbalanced designs, also checks Type II and both Type I orderings before
    flagging a reported main effect, obeying the forensic cardinal rule.

    Args:
        means: 2D array-like of shape (A, B) with cell means.
        sds:   2D array-like of shape (A, B) with cell SDs.
        ns:    2D array-like of shape (A, B) with cell sample sizes.
        reported_f_a, reported_p_a: optional reported F and p for factor A.
        reported_f_b, reported_p_b: optional reported F and p for factor B.
        reported_f_ab, reported_p_ab: optional reported F and p for A x B.
        factor_names: display names `(name_a, name_b)`.
        reported_F_a, reported_F_b, reported_F_ab: uppercase aliases for reported F.
    """
    if reported_F_a is not None:
        if reported_f_a is not None and float(reported_f_a) != float(reported_F_a):
            raise ValueError("Conflicting values passed for reported_f_a and reported_F_a")
        reported_f_a = reported_F_a
    if reported_F_b is not None:
        if reported_f_b is not None and float(reported_f_b) != float(reported_F_b):
            raise ValueError("Conflicting values passed for reported_f_b and reported_F_b")
        reported_f_b = reported_F_b
    if reported_F_ab is not None:
        if reported_f_ab is not None and float(reported_f_ab) != float(reported_F_ab):
            raise ValueError("Conflicting values passed for reported_f_ab and reported_F_ab")
        reported_f_ab = reported_F_ab
    try:
        M = np.asarray(means, dtype=float)
        S = np.asarray(sds, dtype=float)
        N_mat = np.asarray(ns, dtype=float)
    except (TypeError, ValueError) as exc:
        return {
            "consistent": None,
            "detail": f"UNDETERMINED: invalid 2D cell arrays ({exc}) — cannot test",
        }

    if M.ndim != 2 or S.shape != M.shape or N_mat.shape != M.shape:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: means, sds, and ns must be matching 2D matrices",
        }
    a_levels, b_levels = M.shape
    if a_levels < 2 or b_levels < 2:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: two-way ANOVA requires at least a 2x2 design",
        }
    if np.any(S < 0):
        return {
            "consistent": False,
            "detail": "FAIL: a negative cell SD is impossible",
        }
    if np.any(N_mat < 1):
        return {
            "consistent": None,
            "detail": "UNDETERMINED: every cell must have n >= 1",
        }

    total_n = int(round(float(np.sum(N_mat))))
    n_cells = a_levels * b_levels
    df_error = total_n - n_cells
    if df_error <= 0:
        return {
            "consistent": None,
            "detail": f"UNDETERMINED: no error df (N={total_n}, cells={n_cells})",
        }

    ss_error = float(np.sum((N_mat - 1.0) * (S ** 2)))
    ms_error = ss_error / df_error
    if ms_error <= 0:
        return {
            "consistent": None,
            "detail": (
                "UNDETERMINED: degenerate: zero within-cell variance — "
                "cannot recompute F statistics"
            ),
        }

    # Build sum-to-zero design matrix over the A*B cells
    basis_a = _sum_to_zero_basis(a_levels)
    basis_b = _sum_to_zero_basis(b_levels)
    df_a = a_levels - 1
    df_b = b_levels - 1
    df_ab = df_a * df_b

    rows_intercept = np.ones((n_cells, 1), dtype=float)
    rows_a = np.zeros((n_cells, df_a), dtype=float)
    rows_b = np.zeros((n_cells, df_b), dtype=float)
    rows_ab = np.zeros((n_cells, df_ab), dtype=float)

    y_vec = np.zeros(n_cells, dtype=float)
    w_vec = np.zeros(n_cells, dtype=float)

    idx = 0
    for i in range(a_levels):
        for j in range(b_levels):
            y_vec[idx] = M[i, j]
            w_vec[idx] = N_mat[i, j]
            rows_a[idx] = basis_a[i]
            rows_b[idx] = basis_b[j]
            rows_ab[idx] = np.outer(basis_a[i], basis_b[j]).ravel()
            idx += 1

    X_full = np.hstack([rows_intercept, rows_a, rows_b, rows_ab])
    xtwx = X_full.T @ (w_vec[:, None] * X_full)
    xtwx_inv = np.linalg.inv(xtwx)
    theta = xtwx_inv @ (X_full.T @ (w_vec * y_vec))

    def _type3_ss(start: int, width: int) -> float:
        sub_theta = theta[start : start + width]
        sub_cov = xtwx_inv[start : start + width, start : start + width]
        return float(sub_theta @ np.linalg.solve(sub_cov, sub_theta))

    ss_a_t3 = max(0.0, _type3_ss(1, df_a))
    ss_b_t3 = max(0.0, _type3_ss(1 + df_a, df_b))
    ss_ab = max(0.0, _type3_ss(1 + df_a + df_b, df_ab))

    balanced = bool(np.all(N_mat == N_mat[0, 0]))

    # Alternative SS types for unbalanced designs (Type II and Type I orderings)
    alt_ss_a = [ss_a_t3]
    alt_ss_b = [ss_b_t3]
    if not balanced:
        rss_0 = _wls_rss(rows_intercept, y_vec, w_vec)
        rss_a = _wls_rss(np.hstack([rows_intercept, rows_a]), y_vec, w_vec)
        rss_b = _wls_rss(np.hstack([rows_intercept, rows_b]), y_vec, w_vec)
        rss_add = _wls_rss(
            np.hstack([rows_intercept, rows_a, rows_b]), y_vec, w_vec
        )
        # Type II: A|B and B|A
        alt_ss_a.append(max(0.0, rss_b - rss_add))
        alt_ss_b.append(max(0.0, rss_a - rss_add))
        # Type I (A first, then B; and B first, then A)
        alt_ss_a.append(max(0.0, rss_0 - rss_a))
        alt_ss_b.append(max(0.0, rss_0 - rss_b))

    def _eval_effect(
        label: str,
        primary_ss: float,
        candidate_ss_list: List[float],
        df_eff: int,
        rep_f: Optional[float],
        rep_p: Union[str, float, None],
    ) -> Tuple[dict, List[str], bool]:
        f_primary = (primary_ss / df_eff) / ms_error
        p_primary = float(sp.f.sf(f_primary, df_eff, df_error))
        cand_fs = [(ss / df_eff) / ms_error for ss in candidate_ss_list]
        cand_ps = [float(sp.f.sf(fv, df_eff, df_error)) for fv in cand_fs]

        eff_flags: List[str] = []
        hard_fail = False
        if rep_f is not None:
            rep_f_val, h_f = _val_and_half(rep_f)
            if rep_f_val < 0:
                hard_fail = True
                eff_flags.append(f"{label} F ({rep_f_val}) cannot be negative")
            else:
                tol = max(h_f, 0.1, 0.05 * abs(rep_f_val))
                if not any(abs(fv - rep_f_val) <= tol for fv in cand_fs):
                    eff_flags.append(
                        f"{label} F: calculated {f_primary:.3f}, reported {rep_f_val}"
                    )
        if rep_p is not None:
            cmps = [reported_p_verdict(pv, rep_p) for pv in cand_ps]
            if not any(c["verdict"] in ("PASS", "UNDETERMINED") for c in cmps):
                _, _, p_ref_str = parse_reported_p(rep_p)
                eff_flags.append(
                    f"{label} p: calculated {p_primary:.2e}, reported "
                    f"{cmps[0]['reported_op']} {p_ref_str} — {cmps[0]['note']}"
                )
        info = {
            "ss": round(primary_ss, 4),
            "df": df_eff,
            "f_calculated": round(f_primary, 4),
            "p_calculated": p_primary,
        }
        return info, eff_flags, hard_fail

    name_a, name_b = factor_names
    eff_a, flags_a, fail_a = _eval_effect(
        name_a, ss_a_t3, alt_ss_a, df_a, reported_f_a, reported_p_a
    )
    eff_b, flags_b, fail_b = _eval_effect(
        name_b, ss_b_t3, alt_ss_b, df_b, reported_f_b, reported_p_b
    )
    eff_ab, flags_ab, fail_ab = _eval_effect(
        f"{name_a}x{name_b}",
        ss_ab,
        [ss_ab],
        df_ab,
        reported_f_ab,
        reported_p_ab,
    )

    flags = flags_a + flags_b + flags_ab
    hard_fail = fail_a or fail_b or fail_ab

    result = {
        "consistent": len(flags) == 0,
        "balanced": balanced,
        "df_error": df_error,
        "ms_error": round(ms_error, 4),
        "effects": {
            name_a: eff_a,
            name_b: eff_b,
            f"{name_a}x{name_b}": eff_ab,
        },
        "flags": flags,
    }
    if hard_fail:
        result["detail"] = f"FAIL: {'; '.join(flags)}"
    elif flags:
        result["detail"] = f"FLAG: {'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {name_a} F({df_a},{df_error})={eff_a['f_calculated']:.3f} "
            f"(p={eff_a['p_calculated']:.2e}); "
            f"{name_b} F({df_b},{df_error})={eff_b['f_calculated']:.3f} "
            f"(p={eff_b['p_calculated']:.2e}); "
            f"{name_a}x{name_b} F({df_ab},{df_error})={eff_ab['f_calculated']:.3f} "
            f"(p={eff_ab['p_calculated']:.2e})"
        )
    return result



# ═══════════════════════════════════════════════════════════════════════════════
# 3. Chi-squared recalculation
# ═══════════════════════════════════════════════════════════════════════════════


def check_chi_squared(
    observed: Sequence[Sequence[int]],
    reported_chi2: Optional[float] = None,
    reported_p: Union[str, float, None] = None,
    label: str = "",
) -> dict:
    """Recalculate chi-squared (Pearson, plus Yates for 2x2) from cell counts."""
    obs = np.asarray(observed, dtype=float)
    if obs.ndim != 2 or obs.shape[0] < 2 or obs.shape[1] < 2:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: contingency table must be at least 2x2",
        }
    if np.any(obs < 0):
        return {
            "consistent": False,
            "detail": "FAIL: contingency table contains negative counts",
        }
    row_totals = obs.sum(axis=1)
    col_totals = obs.sum(axis=0)
    n_total = float(obs.sum())

    if n_total == 0:
        return {"consistent": False, "detail": "FAIL: table sums to 0"}
    if np.any(row_totals == 0) or np.any(col_totals == 0):
        return {
            "consistent": None,
            "detail": "UNDETERMINED: table has a zero marginal row or column",
        }

    expected = np.outer(row_totals, col_totals) / n_total
    chi2_calc = float(np.sum(((obs - expected) ** 2) / expected))
    df = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    p_calc = float(sp.chi2.sf(chi2_calc, df))

    chi2_yates = None
    p_yates = None
    if obs.shape == (2, 2):
        chi2_yates = float(
            np.sum((np.maximum(np.abs(obs - expected) - 0.5, 0.0) ** 2) / expected)
        )
        p_yates = float(sp.chi2.sf(chi2_yates, df))

    flags = []
    chi2_matched = None
    if reported_chi2 is not None:
        if reported_chi2 < 0:
            return {
                "consistent": False,
                "detail": f"FAIL: reported chi2 ({reported_chi2}) cannot be negative",
            }

        def _chi2_close(calc: float) -> bool:
            return abs(calc - reported_chi2) <= max(0.1, 0.05 * abs(reported_chi2))

        if _chi2_close(chi2_calc):
            chi2_matched = "pearson"
        elif chi2_yates is not None and _chi2_close(chi2_yates):
            chi2_matched = "yates"
        else:
            flags.append(
                f"chi2: calculated {chi2_calc:.3f} (Pearson)"
                + (f" / {chi2_yates:.3f} (Yates)" if chi2_yates is not None else "")
                + f", reported {reported_chi2}"
            )

    if reported_p is not None:
        cmp_pearson = reported_p_verdict(p_calc, reported_p)
        cmp_ok = cmp_pearson["verdict"] in ("PASS", "UNDETERMINED")
        if p_yates is not None and not cmp_ok:
            cmp_ok = reported_p_verdict(p_yates, reported_p)["verdict"] == "PASS"
        if not cmp_ok:
            _, _, p_ref_str = parse_reported_p(reported_p)
            flags.append(
                f"p: calculated {p_calc:.2e}"
                + (
                    f" (Pearson) / {p_yates:.2e} (Yates)"
                    if p_yates is not None
                    else ""
                )
                + f", reported {cmp_pearson['reported_op']} {p_ref_str} "
                + f"— {cmp_pearson['note']}"
            )

    result = {
        "consistent": len(flags) == 0,
        "chi2_calculated": round(chi2_calc, 4),
        "chi2_yates": round(chi2_yates, 4) if chi2_yates is not None else None,
        "chi2_matched": chi2_matched,
        "p_calculated": p_calc,
        "p_yates": p_yates,
        "df": df,
        "flags": flags,
    }
    prefix = f"{label}: " if label else ""
    if flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        matched_note = (
            f" (reported value matches the "
            f"{'Yates-corrected' if chi2_matched == 'yates' else 'uncorrected Pearson'}"
            f" statistic)"
            if chi2_matched
            else ""
        )
        result["detail"] = (
            f"PASS: {prefix}chi2({df}) = {chi2_calc:.3f}, "
            f"p = {p_calc:.2e}{matched_note}"
        )
    return result



# ═══════════════════════════════════════════════════════════════════════════════
# 4. Correlation r / n / p / CI recomputation
# ═══════════════════════════════════════════════════════════════════════════════


def check_correlation_stat(
    r: Union[str, float],
    n: int,
    reported_p: Union[str, float, None] = None,
    reported_t: Optional[float] = None,
    reported_ci_lower: Optional[float] = None,
    reported_ci_upper: Optional[float] = None,
    alpha: float = 0.05,
    dp_r: Optional[int] = None,
    label: str = "",
) -> dict:
    """Recalculate t-statistic, two-tailed p-value, and Fisher-z confidence
    interval for a reported Pearson correlation `r` and sample size `n`.

    Checks consistency over the rounding interval `r +/- 0.5 ulp` so honest
    rounding of `r` never triggers a false flag.
    """
    if isinstance(r, str):
        if dp_r is None:
            dp_r = _dp_from_str(r)
        r_val = float(r)
    else:
        if dp_r is None:
            dp_r = _dp_from_str(f"{r}")
        r_val = float(r)

    half_r = 0.5 * (10.0 ** -dp_r)
    eps = 1e-9

    if abs(r_val) - half_r >= 1.0 - _EPS:
        return {
            "possible": False,
            "consistent": False,
            "r": r_val,
            "n": n,
            "detail": f"FAIL: |r| = {abs(r_val)} >= 1 even allowing for rounding — impossible",
        }
    if n <= 2:
        return {
            "consistent": None,
            "r": r_val,
            "n": n,
            "detail": f"UNDETERMINED: correlation t-test requires n >= 3 (got n={n})",
        }

    df = n - 2
    r_clamped = max(-1.0 + 1e-9, min(1.0 - 1e-9, r_val))
    t_calc = r_clamped * math.sqrt(df / (1.0 - r_clamped ** 2))
    p_calc = float(sp.t.sf(abs(t_calc), df) * 2) if abs(r_val) < 1.0 else 0.0

    # Rounding interval corners for r (matching text.py _value_corners)
    r_lo = max(-1.0 + 1e-9, r_val - half_r)
    r_hi = min(1.0 - 1e-9, r_val + half_r)
    r_corners = [r_lo, r_hi]
    if r_lo <= 0.0 <= r_hi:
        r_corners.append(0.0)
    t_corners = [rv * math.sqrt(df / (1.0 - rv ** 2)) for rv in r_corners]
    p_corners = [float(sp.t.sf(abs(tv), df) * 2) for tv in t_corners]
    t_min, t_max = min(t_corners), max(t_corners)
    p_min, p_max = min(p_corners), max(p_corners)

    ci_calc: Optional[List[float]] = None
    if n >= 4 and abs(r_val) < 1.0:
        zr = math.atanh(r_clamped)
        se_z = 1.0 / math.sqrt(n - 3)
        z_crit = float(sp.norm.ppf(1.0 - alpha / 2.0))
        ci_calc = [
            round(math.tanh(zr - z_crit * se_z), 4),
            round(math.tanh(zr + z_crit * se_z), 4),
        ]

    flags: List[str] = []
    hard_fail = False
    p_undetermined = False

    if reported_t is not None:
        tol_t = max(0.05, 0.02 * abs(reported_t))
        if not (t_min - tol_t <= reported_t <= t_max + tol_t):
            flags.append(
                f"t: calculated {t_calc:.3f} (interval [{t_min:.3f}, {t_max:.3f}]), "
                f"reported {reported_t}"
            )

    if reported_p is not None:
        op, p_ref, p_ref_str = parse_reported_p(reported_p)
        ev = evaluate_p_range_verdict(
            p_min, p_max, op, p_ref, p_ref_str, allow_one_tailed=True
        )
        rep_disp = "ns (p > .05)" if op == "ns" else f"p {op} {p_ref_str or reported_p}"
        if ev["verdict"] == "UNDETERMINED":
            p_undetermined = True
        elif ev["reason"] == "one_tailed":
            ot_lo, ot_hi = ev["one_tailed_range"]
            flags.append(
                f"p: two-tailed range [{p_min:.4g}, {p_max:.4g}] is inconsistent "
                f"with reported {rep_disp}, but matches one-tailed "
                f"([{ot_lo:.4g}, {ot_hi:.4g}])"
            )
        elif ev["verdict"] == "FAIL":
            hard_fail = True
            flags.append(
                f"p: two-tailed range [{p_min:.4g}, {p_max:.4g}] sits on the "
                f"opposite side of alpha = .05 from reported {rep_disp} — decision error"
            )
        elif ev["verdict"] == "FLAG":
            flags.append(
                f"p: two-tailed range [{p_min:.4g}, {p_max:.4g}] is inconsistent "
                f"with reported {rep_disp} — reporting error"
            )

    if reported_ci_lower is not None and reported_ci_upper is not None:
        if reported_ci_lower > reported_ci_upper + eps:
            hard_fail = True
            flags.append(
                f"CI lower ({reported_ci_lower}) > CI upper ({reported_ci_upper}) — impossible"
            )
        elif not (
            reported_ci_lower - half_r - 0.01
            <= r_val
            <= reported_ci_upper + half_r + 0.01
        ):
            hard_fail = True
            flags.append(
                f"r ({r_val}) lies outside reported CI [{reported_ci_lower}, {reported_ci_upper}]"
            )
        elif ci_calc is not None:
            # Check CI bounds across the r rounding interval
            z_crit = float(sp.norm.ppf(1.0 - alpha / 2.0))
            se_z = 1.0 / math.sqrt(n - 3)
            lo_lo = math.tanh(math.atanh(r_lo) - z_crit * se_z)
            lo_hi = math.tanh(math.atanh(r_hi) - z_crit * se_z)
            hi_lo = math.tanh(math.atanh(r_lo) + z_crit * se_z)
            hi_hi = math.tanh(math.atanh(r_hi) + z_crit * se_z)
            tol_ci = 0.03  # absorbs exact/bootstrap vs Fisher-z differences
            if not (lo_lo - tol_ci <= reported_ci_lower <= lo_hi + tol_ci) or not (
                hi_lo - tol_ci <= reported_ci_upper <= hi_hi + tol_ci
            ):
                flags.append(
                    f"CI: calculated Fisher-z [{ci_calc[0]:.3f}, {ci_calc[1]:.3f}], "
                    f"reported [{reported_ci_lower}, {reported_ci_upper}]"
                )

    prefix = f"{label}: " if label else ""
    if p_undetermined and not flags and not hard_fail:
        return {
            "consistent": None,
            "r": r_val,
            "n": n,
            "df": df,
            "t_calculated": round(t_calc, 4),
            "p_calculated": p_calc,
            "p_range": [p_min, p_max],
            "ci_calculated": ci_calc,
            "flags": flags,
            "detail": (
                f"UNDETERMINED: {prefix}reported p ({reported_p!r}) is invalid "
                f"or outside [0, 1] — cannot check"
            ),
        }

    result = {
        "consistent": len(flags) == 0,
        "r": r_val,
        "n": n,
        "df": df,
        "t_calculated": round(t_calc, 4),
        "p_calculated": p_calc,
        "p_range": [p_min, p_max],
        "ci_calculated": ci_calc,
        "flags": flags,
    }
    if hard_fail:
        result["possible"] = False
        result["detail"] = f"FAIL: {prefix}{'; '.join(flags)}"
    elif flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        ci_str = f", CI {ci_calc}" if ci_calc else ""
        result["detail"] = (
            f"PASS: {prefix}r({df}) = {r_val}, t = {t_calc:.3f}, "
            f"p = {p_calc:.2e}{ci_str}"
        )
    return result



# ═══════════════════════════════════════════════════════════════════════════════
# 5. Linear Regression Recomputation (R^2, adj R^2, F, beta/SE/t/p/CI)
# ═══════════════════════════════════════════════════════════════════════════════


def check_regression_stats(
    n: Optional[int] = None,
    k: Optional[int] = None,
    r2: Union[str, float, None] = None,
    adj_r2: Union[str, float, None] = None,
    f_stat: Union[str, float, None] = None,
    reported_p: Union[str, float, None] = None,
    coefficients: Optional[Sequence[dict]] = None,
    label: str = "",
) -> dict:
    """Check internal consistency of OLS regression summary and coefficient stats.

    Verifies exact algebraic identities:
      - `adj_R^2 = 1 - (1 - R^2) * (n - 1) / (n - k - 1)`
      - `F = (R^2 / k) / ((1 - R^2) / (n - k - 1))` with `df = (k, n - k - 1)`
      - Omnibus p-value from `F(k, n - k - 1)`
      - Coefficient-level `t = beta / SE`, two-tailed `p`, and 95% CI
        (`beta +/- t_crit * SE` or large-sample `1.96 * SE`).

    Hard algebraic impossibilities (`R^2` outside [0, 1], `adj_R^2 > R^2` beyond
    rounding, negative `F` or `SE`) return `FAIL`; discrepancies beyond rounding
    return `FLAG`.
    """
    eps = 1e-9
    flags: List[str] = []
    hard_fail = False
    calc: dict[str, Any] = {}

    df_resid: Optional[int] = None
    if n is not None and k is not None:
        if k <= 0 or n <= k + 1:
            return {
                "consistent": None,
                "detail": (
                    f"UNDETERMINED: regression requires k >= 1 and n > k + 1 "
                    f"(got n={n}, k={k})"
                ),
            }
        df_resid = n - k - 1
        calc["df1"] = k
        calc["df2"] = df_resid

    r2_val: Optional[float] = None
    half_r2 = 0.0
    if r2 is not None:
        dp_r2 = _dp_from_str(r2 if isinstance(r2, str) else f"{r2}")
        half_r2 = 0.5 * (10.0 ** -dp_r2)
        r2_val = float(r2)
        if r2_val + half_r2 < -eps or r2_val - half_r2 > 1.0 + eps:
            hard_fail = True
            flags.append(f"R^2 = {r2_val} is outside [0, 1] — impossible")

    adj_val: Optional[float] = None
    half_adj = 0.0
    if adj_r2 is not None:
        dp_adj = _dp_from_str(adj_r2 if isinstance(adj_r2, str) else f"{adj_r2}")
        half_adj = 0.5 * (10.0 ** -dp_adj)
        adj_val = float(adj_r2)
        if adj_val - half_adj > 1.0 + eps:
            hard_fail = True
            flags.append(f"adjusted R^2 = {adj_val} exceeds 1 — impossible")

    if r2_val is not None and adj_val is not None:
        if adj_val - half_adj > r2_val + half_r2 + eps:
            hard_fail = True
            flags.append(
                f"adjusted R^2 ({adj_val}) exceeds R^2 ({r2_val}) even "
                f"allowing for rounding — impossible"
            )

    if f_stat is not None:
        f_val = float(f_stat)
        if f_val < -eps:
            hard_fail = True
            flags.append(f"omnibus F ({f_val}) cannot be negative — impossible")
    else:
        f_val = None

    # Model-level identity checks from R^2, n, k
    if r2_val is not None and n is not None and k is not None and df_resid is not None and not hard_fail:
        r2_lo = max(0.0, r2_val - half_r2)
        r2_hi = min(1.0, r2_val + half_r2)

        def _adj(r2_x: float) -> float:
            return 1.0 - (1.0 - r2_x) * (n - 1) / df_resid

        adj_calc = _adj(min(1.0, max(0.0, r2_val)))
        adj_lo, adj_hi = _adj(r2_lo), _adj(r2_hi)
        calc["adj_r2_calculated"] = round(adj_calc, 4)

        if adj_val is not None:
            if not (adj_lo - half_adj - eps <= adj_val <= adj_hi + half_adj + eps):
                flags.append(
                    f"adjusted R^2: calculated {adj_calc:.4f} "
                    f"(range [{adj_lo:.4f}, {adj_hi:.4f}]), reported {adj_val}"
                )

        if r2_hi < 1.0 - eps:
            def _f_from_r2(r2_x: float) -> float:
                return (r2_x / k) / ((1.0 - r2_x) / df_resid)

            f_calc = _f_from_r2(max(0.0, r2_val))
            f_lo, f_hi = _f_from_r2(r2_lo), _f_from_r2(r2_hi)
            p_calc = float(sp.f.sf(f_calc, k, df_resid))
            p_hi = float(sp.f.sf(f_lo, k, df_resid))
            p_lo = float(sp.f.sf(f_hi, k, df_resid))
            calc["f_calculated"] = round(f_calc, 4)
            calc["p_calculated"] = p_calc

            if f_val is not None:
                dp_f = _dp_from_str(f_stat if isinstance(f_stat, str) else f"{f_stat}")
                half_f = 0.5 * (10.0 ** -dp_f)
                tol_f = max(half_f, 0.05, 0.02 * abs(f_val))
                if not (f_lo - tol_f <= f_val <= f_hi + tol_f):
                    flags.append(
                        f"omnibus F: calculated {f_calc:.3f} "
                        f"(range [{f_lo:.3f}, {f_hi:.3f}]), reported {f_val}"
                    )

            if reported_p is not None:
                verdicts = [
                    reported_p_verdict(pv, reported_p)
                    for pv in (p_calc, p_lo, p_hi)
                ]
                op, p_ref, p_ref_str = parse_reported_p(reported_p)
                inside = False
                if op == "=" and p_ref is not None:
                    half_p = (
                        0.5 * (10.0 ** -_dp_from_str(p_ref_str))
                        if p_ref_str
                        else 0.0
                    )
                    inside = (p_lo <= p_ref + half_p + eps) and (
                        p_hi >= max(0.0, p_ref - half_p) - eps
                    )
                if not inside and not any(
                    v["verdict"] in ("PASS", "UNDETERMINED") for v in verdicts
                ):
                    flags.append(
                        f"omnibus p: calculated {p_calc:.2e} "
                        f"(range [{p_lo:.2e}, {p_hi:.2e}]), reported "
                        f"{verdicts[0]['reported_op']} {p_ref_str} — {verdicts[0]['note']}"
                    )
    elif f_val is not None and reported_p is not None and n is not None and k is not None and df_resid is not None and not hard_fail:
        p_calc = float(sp.f.sf(f_val, k, df_resid))
        calc["p_calculated"] = p_calc
        cmp = reported_p_verdict(p_calc, reported_p)
        if cmp["verdict"] == "FLAG":
            _, _, p_ref_str = parse_reported_p(reported_p)
            flags.append(
                f"omnibus p from F={f_val}: calculated {p_calc:.2e}, "
                f"reported {cmp['reported_op']} {p_ref_str} — {cmp['note']}"
            )

    # Coefficient-level checks: beta / SE = t -> p, CI
    coef_results: List[dict] = []
    for idx_c, c in enumerate(coefficients or []):
        cname = str(c.get("name", f"coef_{idx_c + 1}"))
        beta_raw = c.get("beta")
        se_raw = c.get("se")
        t_raw = c.get("t")
        p_raw = c.get("p")
        ci_lo_raw = c.get("ci_lower")
        ci_hi_raw = c.get("ci_upper")

        if beta_raw is None or se_raw is None:
            continue
        dp_b = _dp_from_str(beta_raw if isinstance(beta_raw, str) else f"{beta_raw}")
        dp_se = _dp_from_str(se_raw if isinstance(se_raw, str) else f"{se_raw}")
        half_b = 0.5 * (10.0 ** -dp_b)
        half_se = 0.5 * (10.0 ** -dp_se)
        b_val = float(beta_raw)
        se_val = float(se_raw)

        if se_val < 0:
            hard_fail = True
            flags.append(f"{cname}: SE ({se_val}) cannot be negative — impossible")
            continue
        if se_val == 0:
            continue

        se_lo = max(1e-12, se_val - half_se)
        se_hi = se_val + half_se
        b_corners = [b_val - half_b, b_val + half_b]
        se_corners = [se_lo, se_hi]
        t_corners = [bv / sv for bv in b_corners for sv in se_corners]
        t_calc = b_val / se_val
        t_lo, t_hi = min(t_corners), max(t_corners)

        if df_resid is not None:
            p_calc_c = float(sp.t.sf(abs(t_calc), df_resid) * 2)
            p_corners = [float(sp.t.sf(abs(tv), df_resid) * 2) for tv in t_corners]
            if t_lo <= 0.0 <= t_hi:
                p_corners.append(1.0)
            crit = float(sp.t.ppf(0.975, df_resid))
        else:
            p_calc_c = float(sp.norm.sf(abs(t_calc)) * 2)
            p_corners = [float(sp.norm.sf(abs(tv)) * 2) for tv in t_corners]
            if t_lo <= 0.0 <= t_hi:
                p_corners.append(1.0)
            crit = float(sp.norm.ppf(0.975))

        p_lo_c, p_hi_c = min(p_corners), max(p_corners)
        c_flags: List[str] = []

        if t_raw is not None:
            dp_t = _dp_from_str(t_raw if isinstance(t_raw, str) else f"{t_raw}")
            half_t = 0.5 * (10.0 ** -dp_t)
            t_rep = float(t_raw)
            if not (t_lo - half_t - 0.02 <= t_rep <= t_hi + half_t + 0.02):
                c_flags.append(
                    f"{cname} t: beta/SE = {t_calc:.3f} (interval [{t_lo:.3f}, {t_hi:.3f}]), "
                    f"reported t = {t_rep}"
                )

        if p_raw is not None:
            # Also allow normal approx if df_resid was large or Wald z used
            p_cands = [p_calc_c, p_lo_c, p_hi_c, float(sp.norm.sf(abs(t_calc)) * 2)]
            verdicts = [reported_p_verdict(pv, p_raw) for pv in p_cands]
            op, p_ref, p_ref_str = parse_reported_p(p_raw)
            inside = False
            if op == "=" and p_ref is not None:
                half_p = 0.5 * (10.0 ** -_dp_from_str(p_ref_str)) if p_ref_str else 0.0
                inside = (p_lo_c <= p_ref + half_p + eps) and (
                    p_hi_c >= max(0.0, p_ref - half_p) - eps
                )
            if not inside and not any(
                v["verdict"] in ("PASS", "UNDETERMINED") for v in verdicts
            ):
                c_flags.append(
                    f"{cname} p: calculated {p_calc_c:.2e}, reported "
                    f"{verdicts[0]['reported_op']} {p_ref_str} — {verdicts[0]['note']}"
                )

        if ci_lo_raw is not None and ci_hi_raw is not None:
            ci_lo_rep = float(ci_lo_raw)
            ci_hi_rep = float(ci_hi_raw)
            if ci_lo_rep > ci_hi_rep + eps:
                hard_fail = True
                c_flags.append(
                    f"{cname} CI: lower ({ci_lo_rep}) > upper ({ci_hi_rep}) — impossible"
                )
            else:
                z_crit = 1.959964
                exp_lo_t = b_val - crit * se_val
                exp_hi_t = b_val + crit * se_val
                exp_lo_z = b_val - z_crit * se_val
                exp_hi_z = b_val + z_crit * se_val
                margin = half_b + crit * half_se + max(0.02, 0.05 * se_val)
                ok_t = (
                    abs(ci_lo_rep - exp_lo_t) <= margin
                    and abs(ci_hi_rep - exp_hi_t) <= margin
                )
                ok_z = (
                    abs(ci_lo_rep - exp_lo_z) <= margin
                    and abs(ci_hi_rep - exp_hi_z) <= margin
                )
                if not (ok_t or ok_z):
                    c_flags.append(
                        f"{cname} 95% CI: calculated [{exp_lo_t:.3f}, {exp_hi_t:.3f}], "
                        f"reported [{ci_lo_rep}, {ci_hi_rep}]"
                    )

        flags.extend(c_flags)
        coef_results.append(
            {
                "name": cname,
                "t_calculated": round(t_calc, 4),
                "p_calculated": p_calc_c,
                "flags": c_flags,
            }
        )

    if not calc and not coef_results and not hard_fail:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: insufficient regression inputs to check",
        }

    prefix = f"{label}: " if label else ""
    result = {
        "consistent": len(flags) == 0,
        "model": calc,
        "coefficients": coef_results,
        "flags": flags,
    }
    if hard_fail:
        result["possible"] = False
        result["detail"] = f"FAIL: {prefix}{'; '.join(flags)}"
    elif flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = f"PASS: {prefix}regression statistics internally consistent"
    return result



# ═══════════════════════════════════════════════════════════════════════════════
# 6. 2x2 Odds Ratio & Risk Ratio with CIs
# ═══════════════════════════════════════════════════════════════════════════════


def check_odds_risk_ratio(
    table: Sequence[Sequence[int]],
    reported_or: Optional[float] = None,
    reported_or_ci: Optional[Tuple[float, float]] = None,
    reported_rr: Optional[float] = None,
    reported_rr_ci: Optional[Tuple[float, float]] = None,
    reported_p: Union[str, float, None] = None,
    alpha: float = 0.05,
    label: str = "",
) -> dict:
    """Recalculate 2x2 Odds Ratio (OR), Risk Ratio (RR), and Wald 95% CIs from
    cell counts `[[a, b], [c, d]]` (row 0 = exposed/treated `[event, non-event]`,
    row 1 = unexposed/control `[event, non-event]`).

    Compares reported point estimates, confidence intervals, and optional
    p-value (checking Pearson chi-squared, Yates chi-squared, and Fisher exact
    two-sided p so no standard 2x2 test is falsely flagged).
    """
    arr = np.asarray(table, dtype=float)
    if arr.shape != (2, 2):
        return {
            "consistent": None,
            "detail": f"UNDETERMINED: expected a 2x2 count table (got shape {arr.shape})",
        }
    if np.any(arr < 0):
        return {
            "possible": False,
            "consistent": False,
            "detail": "FAIL: 2x2 contingency table contains negative counts",
        }

    a, b = float(arr[0, 0]), float(arr[0, 1])
    c, d = float(arr[1, 0]), float(arr[1, 1])
    n1 = a + b
    n0 = c + d
    if n1 == 0 or n0 == 0:
        return {
            "consistent": None,
            "detail": "UNDETERMINED: 2x2 table has an empty exposure row",
        }

    z_crit = float(sp.norm.ppf(1.0 - alpha / 2.0))
    eps = 1e-9

    # Odds Ratio (use raw counts if all > 0; Haldane-Anscombe +0.5 if any zero)
    haldane = a == 0 or b == 0 or c == 0 or d == 0
    if haldane:
        a_h, b_h, c_h, d_h = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_calc = (a_h * d_h) / (b_h * c_h)
        se_log_or = math.sqrt(1 / a_h + 1 / b_h + 1 / c_h + 1 / d_h)
    else:
        or_calc = (a * d) / (b * c)
        se_log_or = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_ci = [
        round(math.exp(math.log(or_calc) - z_crit * se_log_or), 4),
        round(math.exp(math.log(or_calc) + z_crit * se_log_or), 4),
    ]

    # Risk Ratio
    if a == 0 or c == 0:
        a_r, n1_r, c_r, n0_r = a + 0.5, n1 + 1.0, c + 0.5, n0 + 1.0
        rr_calc = (a_r / n1_r) / (c_r / n0_r)
        se_log_rr = math.sqrt(1 / a_r - 1 / n1_r + 1 / c_r - 1 / n0_r)
    else:
        rr_calc = (a / n1) / (c / n0)
        se_log_rr = math.sqrt(max(0.0, 1 / a - 1 / n1 + 1 / c - 1 / n0))
    rr_ci = [
        round(math.exp(math.log(rr_calc) - z_crit * se_log_rr), 4),
        round(math.exp(math.log(rr_calc) + z_crit * se_log_rr), 4),
    ]

    flags: List[str] = []
    hard_fail = False

    if reported_or is not None:
        if reported_or < 0:
            hard_fail = True
            flags.append(f"OR ({reported_or}) cannot be negative — impossible")
        elif abs(or_calc - reported_or) > max(0.05, 0.05 * max(or_calc, reported_or)):
            flags.append(f"OR: calculated {or_calc:.3f}, reported {reported_or}")

    if reported_or_ci is not None:
        lo_rep, hi_rep = float(reported_or_ci[0]), float(reported_or_ci[1])
        if lo_rep < 0 or hi_rep < 0 or lo_rep > hi_rep + eps:
            hard_fail = True
            flags.append(f"OR CI [{lo_rep}, {hi_rep}] is invalid — impossible")
        elif reported_or is not None and not (lo_rep - 0.02 <= reported_or <= hi_rep + 0.02):
            hard_fail = True
            flags.append(f"reported OR ({reported_or}) lies outside its CI [{lo_rep}, {hi_rep}]")
        else:
            # Allow 12% relative slack to absorb exact/mid-P vs Woolf Wald differences
            lo_ok = abs(lo_rep - or_ci[0]) <= max(0.08, 0.12 * max(or_ci[0], lo_rep))
            hi_ok = abs(hi_rep - or_ci[1]) <= max(0.08, 0.12 * max(or_ci[1], hi_rep))
            if not (lo_ok and hi_ok):
                flags.append(
                    f"OR CI: calculated Woolf [{or_ci[0]:.3f}, {or_ci[1]:.3f}], "
                    f"reported [{lo_rep}, {hi_rep}]"
                )

    if reported_rr is not None:
        if reported_rr < 0:
            hard_fail = True
            flags.append(f"RR ({reported_rr}) cannot be negative — impossible")
        elif abs(rr_calc - reported_rr) > max(0.05, 0.05 * max(rr_calc, reported_rr)):
            flags.append(f"RR: calculated {rr_calc:.3f}, reported {reported_rr}")

    if reported_rr_ci is not None:
        lo_rep, hi_rep = float(reported_rr_ci[0]), float(reported_rr_ci[1])
        if lo_rep < 0 or hi_rep < 0 or lo_rep > hi_rep + eps:
            hard_fail = True
            flags.append(f"RR CI [{lo_rep}, {hi_rep}] is invalid — impossible")
        elif reported_rr is not None and not (lo_rep - 0.02 <= reported_rr <= hi_rep + 0.02):
            hard_fail = True
            flags.append(f"reported RR ({reported_rr}) lies outside its CI [{lo_rep}, {hi_rep}]")
        else:
            lo_ok = abs(lo_rep - rr_ci[0]) <= max(0.08, 0.12 * max(rr_ci[0], lo_rep))
            hi_ok = abs(hi_rep - rr_ci[1]) <= max(0.08, 0.12 * max(rr_ci[1], hi_rep))
            if not (lo_ok and hi_ok):
                flags.append(
                    f"RR CI: calculated Wald [{rr_ci[0]:.3f}, {rr_ci[1]:.3f}], "
                    f"reported [{lo_rep}, {hi_rep}]"
                )

    p_fisher = float(sp.fisher_exact(arr.astype(int)).pvalue)
    chi_res = check_chi_squared(table)
    p_pearson = chi_res.get("p_calculated")
    p_yates = chi_res.get("p_yates")

    if reported_p is not None:
        p_candidates = [p_fisher]
        if p_pearson is not None:
            p_candidates.append(p_pearson)
        if p_yates is not None:
            p_candidates.append(p_yates)
        verdicts = [reported_p_verdict(pv, reported_p) for pv in p_candidates]
        if not any(v["verdict"] in ("PASS", "UNDETERMINED") for v in verdicts):
            _, _, p_ref_str = parse_reported_p(reported_p)
            flags.append(
                f"p: calculated Fisher={p_fisher:.2e}"
                + (f", Pearson={p_pearson:.2e}" if p_pearson is not None else "")
                + f", reported {verdicts[0]['reported_op']} {p_ref_str} — {verdicts[0]['note']}"
            )

    prefix = f"{label}: " if label else ""
    result = {
        "consistent": len(flags) == 0,
        "or_calculated": round(or_calc, 4),
        "or_ci_calculated": or_ci,
        "rr_calculated": round(rr_calc, 4),
        "rr_ci_calculated": rr_ci,
        "p_fisher": p_fisher,
        "p_pearson": p_pearson,
        "haldane_correction": haldane,
        "flags": flags,
    }
    if hard_fail:
        result["possible"] = False
        result["detail"] = f"FAIL: {prefix}{'; '.join(flags)}"
    elif flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {prefix}OR={or_calc:.3f} (95% CI {or_ci}), "
            f"RR={rr_calc:.3f} (95% CI {rr_ci}), Fisher p={p_fisher:.2e}"
        )
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Monte Carlo / Permutation p-value floor (Phipson & Smyth 2010)
# ═══════════════════════════════════════════════════════════════════════════════


def check_permutation_p_floor(
    reported_p: Union[str, float],
    n_perm: int,
    n_tests: int = 1,
    correction: Optional[str] = None,
    label: str = "",
) -> dict:
    """Check whether a reported Monte Carlo / permutation p-value violates the
    exact finite-resample floor `1 / (n_perm + 1)` (optionally scaled for
    Bonferroni or Holm multiple-testing correction).

    Under Phipson & Smyth (2010), an exact Monte Carlo permutation p-value with
    `B = n_perm` random permutations is `(b + 1) / (B + 1) >= 1 / (B + 1)`.
    Under both Bonferroni (`m * p`) and Holm step-down
    (`p_holm_(i) = max_{j <= i} (m - j + 1) * p_(j) >= m * p_(1)`), every
    adjusted p-value in a family of `m = n_tests` tests satisfies
    `p_adj >= min(1, m / (B + 1))`.

    Args:
        reported_p: Reported p-value (float or string such as "< .0001", "0.0005").
        n_perm: Number of Monte Carlo permutations / resamples (`B >= 1`).
        n_tests: Number of tests in a multiple-testing family (default 1).
        correction: None (scales by `n_tests` if `n_tests > 1`), "none",
            "bonferroni", "holm", or "bh"/"fdr" (floor remains `1 / (n_perm + 1)`).
        label: Optional label for the detail message.

    Ref: Phipson & Smyth (2010), Stat. Appl. Genet. Mol. Biol.,
         doi:10.2202/1544-6115.1585
    """
    prefix = f"{label}: " if label else ""
    if n_perm <= 0:
        return {
            "possible": None,
            "n_perm": n_perm,
            "detail": f"UNDETERMINED: {prefix}n_perm must be >= 1 (got {n_perm})",
        }
    if n_tests <= 0:
        return {
            "possible": None,
            "n_perm": n_perm,
            "n_tests": n_tests,
            "detail": f"UNDETERMINED: {prefix}n_tests must be >= 1 (got {n_tests})",
        }

    corr_norm = (correction or "").strip().lower()
    if correction is None:
        if n_tests > 1:
            multiplier = n_tests
            corr_label = "bonferroni/holm"
        else:
            multiplier = 1
            corr_label = "none"
    elif corr_norm in ("none", "unadjusted"):
        multiplier = 1
        corr_label = "none"
    elif corr_norm in ("bonferroni", "bonf"):
        multiplier = n_tests
        corr_label = "bonferroni"
    elif corr_norm in ("holm", "holm-bonferroni", "holm_bonferroni"):
        multiplier = n_tests
        corr_label = "holm"
    elif corr_norm in ("bh", "fdr", "benjamini-hochberg", "benjamini_hochberg"):
        multiplier = 1
        corr_label = "bh"
    else:
        return {
            "possible": None,
            "n_perm": n_perm,
            "n_tests": n_tests,
            "detail": (
                f"UNDETERMINED: {prefix}unknown correction {correction!r} — "
                f"expected none, bonferroni, holm, or bh"
            ),
        }

    raw_floor = 1.0 / (n_perm + 1)
    p_floor = min(1.0, multiplier * raw_floor)

    op, p_val, p_str = parse_reported_p(reported_p)
    if op == "ns":
        return {
            "possible": True,
            "n_perm": n_perm,
            "n_tests": n_tests,
            "correction": corr_label,
            "raw_floor": raw_floor,
            "p_floor": p_floor,
            "reported_p": reported_p,
            "detail": (
                f"PASS: {prefix}reported ns (p > .05) is consistent with "
                f"permutation floor {p_floor:.6g} (n_perm={n_perm})"
            ),
        }

    if p_val is None or not (0.0 <= p_val <= 1.0):
        return {
            "possible": None,
            "n_perm": n_perm,
            "n_tests": n_tests,
            "correction": corr_label,
            "raw_floor": raw_floor,
            "p_floor": p_floor,
            "reported_p": reported_p,
            "detail": (
                f"UNDETERMINED: {prefix}could not parse valid reported p "
                f"({reported_p!r}) in [0, 1] — cannot test"
            ),
        }

    # Exact zero without printed decimal precision (e.g. "0" or float 0.0) cannot
    # absorb a positive permutation floor via 2-dp default rounding.
    if isinstance(reported_p, (int, float)) and float(reported_p) == 0.0:
        half_p = 0.0
    elif p_str.strip() in ("0", "-0", "+0"):
        half_p = 0.0
    else:
        half_p = _p_half_ulp(p_str) if p_str else 0.0

    if op == "=":
        possible = p_val + half_p >= p_floor - _EPS
    elif op == "<":
        possible = p_val > p_floor + _EPS
    elif op == "<=":
        possible = p_val >= p_floor - _EPS
    elif op in (">", ">="):
        possible = True
    else:
        possible = True

    scale_note = (
        f", {corr_label} x{multiplier}" if multiplier > 1 else ""
    )
    rep_disp = f"p {op} {p_str or reported_p}"
    result = {
        "possible": possible,
        "n_perm": n_perm,
        "n_tests": n_tests,
        "correction": corr_label,
        "raw_floor": raw_floor,
        "p_floor": p_floor,
        "reported_op": op,
        "reported_p": p_val,
    }
    if possible:
        result["detail"] = (
            f"PASS: {prefix}{rep_disp} is achievable with n_perm={n_perm}"
            f"{scale_note} (floor = {p_floor:.6g})"
        )
    else:
        result["detail"] = (
            f"FAIL: {prefix}{rep_disp} is below the exact permutation p-value "
            f"floor {p_floor:.6g} for n_perm={n_perm}{scale_note} "
            f"(1/({n_perm}+1){f' x {multiplier}' if multiplier > 1 else ''}) — impossible"
        )
    return result
