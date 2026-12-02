"""Tests for reporting checks, digit tests (STALT, Benford), and baseline
randomization (Carlisle-Stouffer-Fisher).
"""

from __future__ import annotations

import numpy as np

from snifftest.stats import (
    benfords_law,
    carlisle_stouffer_fisher,
    check_change_arithmetic,
    check_contingency_table,
    check_correlation_matrix_psd,
    check_frozen_sds,
    check_mean_median_consistency,
    check_sd_positive,
    check_sd_se_confusion,
    correlation_bound,
    effect_size_consistency,
    quick_sd_check,
    stalt,
    variance_ratio_test,
)


# ── Reporting checks ──────────────────────────────────────────────────────────


def test_sd_se_confusion_pass_and_flag():
    assert check_sd_se_confusion(12.0, n=40, known_range=(0, 100))["flags"] == []
    r_flag = check_sd_se_confusion(1.5, n=40, known_range=(0, 100))
    assert len(r_flag["flags"]) == 1
    assert r_flag["detail"].startswith("FLAG")


def test_quick_sd_check_pass_boundary_and_impossible():
    assert quick_sd_check("1.20", n=30, lo=1, hi=7)["flags"] == []
    # [1, 1, 7, 7] has sample SD 3.4641 -> printed "3.5" must NOT be stamped IMPOSSIBLE
    r_edge = quick_sd_check("3.5", n=4, lo=1, hi=7)
    assert not any("IMPOSSIBLE" in f for f in r_edge["flags"])
    # SD=5.0 on [1, 7] at n=30 is impossible (max ~3.05)
    r_imp = quick_sd_check("5.00", n=30, lo=1, hi=7)
    assert any("IMPOSSIBLE" in f for f in r_imp["flags"])


def test_sd_positive():
    assert check_sd_positive(2.5)["possible"] is True
    assert check_sd_positive(-0.5)["possible"] is False


def test_frozen_sds_pass_and_flag():
    varying = [[2.1, 2.4, 2.3], [3.5, 3.2, 3.8], [1.9, 2.0, 1.7]]
    assert check_frozen_sds(varying)["flags"] == []

    frozen = [[2.1, 2.1, 2.1], [3.5, 3.5, 3.5], [1.9, 1.9, 1.9]]
    r_flag = check_frozen_sds(frozen)
    assert r_flag["n_frozen"] == 3
    assert r_flag["detail"].startswith("FLAG")


def test_variance_ratio_test():
    assert variance_ratio_test([2.5, 2.9, 2.1], [20, 20, 20])["flags"] == []
    r_flag = variance_ratio_test([2.50, 2.51, 2.50], [20, 20, 20])
    assert r_flag["suspiciously_similar"] is True
    assert r_flag["detail"].startswith("FLAG")


def test_effect_size_consistency():
    # Mean diff 2.0, pooled SD 4.0 -> d = 0.50
    r_pass = effect_size_consistency(12.0, 4.0, 30, 10.0, 4.0, 30, reported_d=0.50, reported_p="0.058")
    assert r_pass["consistent"] is True

    r_flag = effect_size_consistency(12.0, 4.0, 30, 10.0, 4.0, 30, reported_d=1.80, reported_p="0.001")
    assert r_flag["consistent"] is False
    assert len(r_flag["flags"]) == 2


def test_change_arithmetic_pass_mixed_precision_and_fail():
    assert check_change_arithmetic("20.0", "15.5", "-4.5")["consistent"] is True
    # Mixed precision: true 26.4 -> "26", 11.6 -> "11.6", -14.8 -> "-15"
    assert check_change_arithmetic("26", "11.6", "-15")["consistent"] is True
    assert check_change_arithmetic("20.0", "15.5", "-10.0")["consistent"] is False


def test_correlation_bound_pass_and_fail():
    # Valid: pre=4, post=4, change=4 -> r=0.5
    assert correlation_bound("4.00", "4.00", "4.00")["possible"] is True
    # Impossible: pre=1.0, post=3.0 -> change SD must be in [2.0, 4.0], 0.5 fails
    r_fail = correlation_bound("1.00", "3.00", "0.50")
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")


def test_contingency_table():
    assert check_contingency_table([25, 25], [20, 30], reported_total=50)["consistent"] is True
    assert check_contingency_table([25, 25], [20, 28], reported_total=50)["consistent"] is False


# ── NEW: Mean/SD vs Median/IQR consistency (Wan / Luo / Hozo) ────────────────


def test_mean_median_consistency_pass_flag_and_fail():
    """Verify Wan (2014) / Luo (2018) / Hozo (2005) checks and hard bounds."""
    rng = np.random.default_rng(77)
    x = rng.normal(loc=50.0, scale=10.0, size=100)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    r_pass = check_mean_median_consistency(
        mean=f"{x.mean():.2f}",
        sd=f"{x.std(ddof=1):.2f}",
        median=f"{med:.2f}",
        q1=f"{q1:.2f}",
        q3=f"{q3:.2f}",
        n=100,
        min_val=f"{x.min():.2f}",
        max_val=f"{x.max():.2f}",
    )
    assert r_pass["possible"] is True
    assert r_pass["plausible"] is True

    # Hard FAIL 1: Hotelling-Solomons violation |mean - median| = 15 > SD = 5
    r_hs_fail = check_mean_median_consistency(
        mean="65.0", sd="5.0", median="50.0", q1="47.0", q3="53.0", n=50
    )
    assert r_hs_fail["possible"] is False
    assert r_hs_fail["detail"].startswith("FAIL")

    # Hard FAIL 2: SD smaller than exact finite-sample IQR lower bound
    r_iqr_fail = check_mean_median_consistency(
        mean="50.0", sd="1.0", median="50.0", q1="40.0", q3="60.0", n=40
    )
    assert r_iqr_fail["possible"] is False
    assert r_iqr_fail["detail"].startswith("FAIL")

    # Hard FAIL 3: impossible quartile ordering (Q1 > median)
    r_ord_fail = check_mean_median_consistency(
        mean="50.0", sd="10.0", median="45.0", q1="52.0", q3="60.0", n=40
    )
    assert r_ord_fail["possible"] is False

    # Soft FLAG: satisfies hard bounds, but SD is ~4x Wan IQR estimate
    r_soft = check_mean_median_consistency(
        mean="50.0", sd="30.0", median="50.0", q1="45.0", q3="55.0", n=100
    )
    assert r_soft["plausible"] is False
    assert r_soft["detail"].startswith("FLAG")


# ── NEW: Correlation-matrix PSD feasibility under rounding ────────────────────


def test_correlation_matrix_psd_pass_rounded_and_fail():
    """Verify exact PSD pass, rounded-PSD pass, and non-PSD dual-certificate FAIL."""
    # Valid PSD 3x3 matrix
    R_ok = [
        ["1.00", "0.50", "0.30"],
        ["0.50", "1.00", "0.40"],
        ["0.30", "0.40", "1.00"],
    ]
    r_pass = check_correlation_matrix_psd(R_ok)
    assert r_pass["possible"] is True
    assert r_pass["psd_exact"] is True

    # Rank-deficient true PSD matrix rounded to 2dp so raw min eigenvalue is
    # slightly negative, but a true PSD matrix lives inside the +/-0.005 box!
    # Vectors: u1=(1,0), u2=(cos 60, sin 60), u3=(cos 120, sin 120)
    # Exact correlations: r12=0.5, r23=0.5, r13=-0.5 -> min eig = 0 exactly.
    # Perturb slightly within 0.004 to simulate rounding -> raw min eig < 0,
    # yet box contains the exact PSD matrix!
    R_rounded = [
        ["1.00", "0.50", "-0.50"],
        ["0.50", "1.00", "0.51"],
        ["-0.50", "0.51", "1.00"],
    ]
    # Note: for R_rounded with r23=0.504 (within 0.005 of 0.51 -> no, 0.505 is 0.005 away;
    # let's construct a genuine rounded correlation matrix from actual rank-2 vectors!)
    v1 = np.array([1.0, 0.0])
    v2 = np.array([0.8165, 0.57735])
    v3 = np.array([0.3333, 0.94281])
    V = np.vstack([v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2), v3 / np.linalg.norm(v3)])
    R_true = V @ V.T
    R_2dp = [[f"{R_true[i, j]:.2f}" for j in range(3)] for i in range(3)]
    r_round = check_correlation_matrix_psd(R_2dp)
    assert r_round["possible"] is True
    assert r_round["psd_within_rounding"] is True

    # Mathematically impossible 3x3 correlation matrix (transitivity violation):
    # x1~x2 (+0.9) and x1~x3 (+0.9) cannot coexist with r(x2, x3) = -0.9
    R_bad = [
        ["1.00", "0.90", "0.90"],
        ["0.90", "1.00", "-0.90"],
        ["0.90", "-0.90", "1.00"],
    ]
    r_fail = check_correlation_matrix_psd(R_bad)
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")
    assert r_fail["dual_margin"] < 0


# ── NEW: STALT terminal-digit test ────────────────────────────────────────────


def test_stalt_uniform_biased_and_min_k_guard():
    """STALT terminal-digit uniformity (Heathers 2025) with minimum-k guard."""
    # Perfectly balanced terminal digits 0..9 across 100 exact 3-dp p-values -> PASS
    uniform_ps = [f"0.{(i // 10) + 1}{(i % 10)}{(i % 10)}" for i in range(100)]
    r_pass = stalt(uniform_ps, min_k=30)
    assert r_pass["conforms"] is True
    assert r_pass["suspicious"] is False
    assert r_pass["k"] == 100

    # Hand-typed p-values ending heavily in 0 and 5 -> FLAG
    biased_ps = [f"0.{10 + i % 80}{'0' if i % 2 == 0 else '5'}" for i in range(60)]
    r_flag = stalt(biased_ps, min_k=30)
    assert r_flag["conforms"] is False
    assert r_flag["suspicious"] is True
    assert r_flag["zero_five_proportion"] == 1.0
    assert r_flag["detail"].startswith("FLAG")

    # Minimum-k guard + exclusion of inequalities and boundary 0.000 / 1.000
    mixed_small = ["<0.001", "0.000", "1.000", "ns"] + [f"0.12{i}" for i in range(10)]
    r_guard = stalt(mixed_small, min_k=30)
    assert r_guard["sufficient_data"] is False
    assert r_guard["k"] == 10
    assert r_guard["skipped"] == 4
    assert r_guard["detail"].startswith("UNDETERMINED")


# ── Benford's law ─────────────────────────────────────────────────────────────


def test_benfords_law_pass_flag_and_span_guard():
    rng = np.random.default_rng(42)
    # Log-uniform over 4 orders of magnitude obeys Benford's law
    log_vals = 10.0 ** rng.uniform(0, 4, size=300)
    assert benfords_law(log_vals.tolist())["conforms"] is True

    # Uniform leading digits 1..9 over wide range violates Benford
    uniform_lead = [d * (10.0 ** (i % 3)) for i in range(270) for d in range(1, 10)][:270]
    assert benfords_law(uniform_lead)["conforms"] is False

    # Narrow range (< 1 order of magnitude) -> UNDETERMINED
    narrow = [50.0 + (i % 40) * 0.5 for i in range(100)]
    r_narrow = benfords_law(narrow)
    assert r_narrow["applicable"] is False
    assert r_narrow["detail"].startswith("UNDETERMINED")


# ── Carlisle-Stouffer-Fisher ──────────────────────────────────────────────────


def test_carlisle_stouffer_fisher_pass_flag_boundary_and_split():
    """Carlisle (2017) Table 1 baseline p-value balance test."""
    # Well-spread uniform p-values -> PASS
    uniform_ps = [0.08, 0.21, 0.37, 0.52, 0.64, 0.79, 0.91]
    assert carlisle_stouffer_fisher(uniform_ps)["suspicious"] is False

    # Suspiciously high baseline p-values (over-balanced) -> FLAG
    high_ps = [0.91, 0.94, 0.89, 0.96, 0.92, 0.95, 0.93]
    r_flag = carlisle_stouffer_fisher(high_ps)
    assert r_flag["suspicious"] is True
    assert r_flag["combined_z"] < 0

    # Printed boundary values "1.00" and "0.00" never cause inf/NaN
    boundary_ps = ["1.00", "0.52", "0.31", "0.74", "0.18"]
    r_bnd = carlisle_stouffer_fisher(boundary_ps)
    assert np.isfinite(r_bnd["combined_z"])
    assert np.isfinite(r_bnd["fisher_x2"])

    # Typed categorical + continuous auto-split returns 3 dicts
    typed = [
        (0.45, "categorical"),
        (0.62, "categorical"),
        (0.28, "categorical"),
        (0.91, "continuous"),
        (0.95, "continuous"),
        (0.93, "continuous"),
    ]
    split = carlisle_stouffer_fisher(typed)
    assert isinstance(split, list)
    assert [r["variable_type"] for r in split] == ["categorical", "continuous", "combined"]
    assert split[0]["suspicious"] is False
    assert split[1]["suspicious"] is True
