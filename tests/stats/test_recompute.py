"""Tests for inferential recalculation checks (`snifftest.stats.recompute`).

Covers: t-tests (paired & independent), sample_size_from_t, one-way ANOVA,
two-way factorial ANOVA (balanced & unbalanced), chi-squared, correlation
r/n/p/CI, linear regression (R^2, adj R^2, F, coefficients), and 2x2 OR/RR/CI.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sp

from snifftest.stats import (
    check_anova_oneway,
    check_anova_twoway,
    check_chi_squared,
    check_correlation_stat,
    check_odds_risk_ratio,
    check_regression_stats,
    check_ttest_independent,
    check_ttest_paired,
    sample_size_from_t,
)


def test_ttest_paired_pass_and_fail():
    """Synthetic paired t-test: t(24) = 2.5 -> p = 0.0197."""
    # mean=1.5, sd=3.0, n=25 -> se=0.6, t=2.5, df=24, p=0.01965
    r_pass = check_ttest_paired(1.5, 3.0, 25, "0.020")
    assert r_pass["plausible"] is True

    # Decision flip: claims non-significant when p=0.0197
    r_flag = check_ttest_paired(1.5, 3.0, 25, "0.42")
    assert r_flag["plausible"] is False
    assert r_flag["detail"].startswith("FLAG")

    # Negative SD -> FAIL
    r_fail = check_ttest_paired(1.5, -3.0, 25, "0.02")
    assert r_fail["plausible"] is False
    assert r_fail["detail"].startswith("FAIL")


def test_ttest_independent_pass_and_fail():
    """Synthetic independent-samples t-test (Welch and Student)."""
    r_pass = check_ttest_independent(10.0, 2.0, 30, 8.5, 2.2, 30, "0.008")
    assert r_pass["plausible"] is True

    r_flag = check_ttest_independent(10.0, 2.0, 30, 8.5, 2.2, 30, "0.55")
    assert r_flag["plausible"] is False

    r_fail = check_ttest_independent(10.0, -1.0, 30, 8.5, 2.2, 30, "0.05")
    assert r_fail["detail"].startswith("FAIL")


def test_sample_size_from_t_pass_and_fail():
    """Exact t=2.50 at n=20 (df=19) gives p=0.0217 -> rounds to 0.022."""
    assert sample_size_from_t(2.50, "0.022", reported_n=20)["plausible"] is True
    assert sample_size_from_t(2.50, "0.001", reported_n=20)["plausible"] is False


def test_anova_oneway_pass_and_fail():
    """Synthetic 3-group one-way ANOVA constructed from exact arrays."""
    g1 = np.array([10.0, 12.0, 11.0, 13.0, 9.0, 11.0])
    g2 = np.array([15.0, 16.0, 14.0, 17.0, 15.0, 13.0])
    g3 = np.array([19.0, 21.0, 20.0, 18.0, 22.0, 20.0])
    f_true, p_true = sp.f_oneway(g1, g2, g3)

    means = [float(g.mean()) for g in (g1, g2, g3)]
    sds = [float(g.std(ddof=1)) for g in (g1, g2, g3)]
    ns = [len(g) for g in (g1, g2, g3)]

    r_pass = check_anova_oneway(
        means, sds, ns, reported_f=round(float(f_true), 2), reported_p="<0.001"
    )
    assert r_pass["consistent"] is True

    r_flag = check_anova_oneway(
        means, sds, ns, reported_f=1.20, reported_p="0.35"
    )
    assert r_flag["consistent"] is False
    assert len(r_flag["flags"]) == 2


def test_anova_twoway_balanced_and_unbalanced():
    """Verify two-way factorial ANOVA against exact sum-of-squares computation."""
    # Balanced 2x2 design with n=10 per cell
    means = [[10.0, 14.0], [16.0, 24.0]]
    sds = [[2.0, 2.0], [2.0, 2.0]]
    ns = [[10, 10], [10, 10]]
    # Analytical values:
    # grand = 16.0; row means 12, 20 -> SS_A = 20*((12-16)^2 + (20-16)^2) = 640
    # col means 13, 19 -> SS_B = 20*((13-16)^2 + (19-16)^2) = 360
    # interaction residuals: +1, -1, -1, +1 -> SS_AB = 10 * 4 = 40
    # SS_error = 4 * 9 * 4 = 144, df_error = 36, MS_error = 4.0
    # F_A = 160.0, F_B = 90.0, F_AB = 10.0
    r_pass = check_anova_twoway(
        means,
        sds,
        ns,
        reported_f_a=160.0,
        reported_p_a="<0.001",
        reported_f_b=90.0,
        reported_p_b="<0.001",
        reported_f_ab=10.0,
        reported_p_ab="0.003",
    )
    assert r_pass["consistent"] is True
    assert abs(r_pass["effects"]["A"]["f_calculated"] - 160.0) < 1e-6
    assert abs(r_pass["effects"]["B"]["f_calculated"] - 90.0) < 1e-6
    assert abs(r_pass["effects"]["AxB"]["f_calculated"] - 10.0) < 1e-6

    # Mismatched interaction F and p -> FLAG
    r_flag = check_anova_twoway(
        means, sds, ns, reported_f_ab=0.50, reported_p_ab="0.48"
    )
    assert r_flag["consistent"] is False
    assert r_flag["detail"].startswith("FLAG")

    # Unbalanced 2x2 design: exact Type III check against WLS
    ns_unbal = [[8, 12], [15, 9]]
    r_unbal = check_anova_twoway(means, sds, ns_unbal)
    assert r_unbal["balanced"] is False
    assert r_unbal["consistent"] is True
    f_ab_u = r_unbal["effects"]["AxB"]["f_calculated"]
    p_ab_u = r_unbal["effects"]["AxB"]["p_calculated"]
    r_unbal_check = check_anova_twoway(
        means, sds, ns_unbal, reported_f_ab=round(f_ab_u, 2), reported_p_ab=f"{p_ab_u:.4f}"
    )
    assert r_unbal_check["consistent"] is True

    # Negative SD -> FAIL
    r_fail = check_anova_twoway(means, [[-2.0, 2.0], [2.0, 2.0]], ns)
    assert r_fail["detail"].startswith("FAIL")


def test_chi_squared_pass_yates_and_flag():
    """2x2 chi-squared accepts both Pearson and Yates, flags mismatches."""
    table = [[30, 10], [15, 25]]
    res = check_chi_squared(table)
    chi2_p = res["chi2_calculated"]
    chi2_y = res["chi2_yates"]
    p_p = res["p_calculated"]

    assert check_chi_squared(table, reported_chi2=round(chi2_p, 2), reported_p=f"{p_p:.4f}")["consistent"] is True
    assert check_chi_squared(table, reported_chi2=round(chi2_y, 2))["chi2_matched"] == "yates"
    assert check_chi_squared(table, reported_chi2=0.50, reported_p="0.48")["consistent"] is False
    assert check_chi_squared([[-1, 10], [15, 25]])["detail"].startswith("FAIL")


def test_correlation_stat_pass_flag_and_fail():
    """Correlation r/n/t/p/CI recomputation."""
    # r = 0.45, n = 50 -> df = 48, t = 3.4926, p = 0.00103, 95% CI [0.196, 0.648]
    r_pass = check_correlation_stat(
        "0.45",
        n=50,
        reported_t=3.49,
        reported_p="0.001",
        reported_ci_lower=0.20,
        reported_ci_upper=0.65,
    )
    assert r_pass["consistent"] is True

    # One-tailed-only match -> FLAG ("matches one-tailed")
    r_ot = check_correlation_stat("0.45", n=50, reported_p="0.0005")
    assert r_ot["consistent"] is False
    assert r_ot["detail"].startswith("FLAG")
    assert "matches one-tailed" in r_ot["detail"]

    # Same-side reporting error -> FLAG
    r_flag = check_correlation_stat("0.45", n=50, reported_p="0.025")
    assert r_flag["consistent"] is False
    assert r_flag["detail"].startswith("FLAG")

    # Decision-flipping p (opposite side of alpha = 0.05) -> FAIL (agrees with check_reported_tests)
    r_flip = check_correlation_stat("0.45", n=50, reported_p="0.25")
    assert r_flip["consistent"] is False
    assert r_flip["possible"] is False
    assert r_flip["detail"].startswith("FAIL")

    # Impossible |r| > 1 -> FAIL
    r_fail = check_correlation_stat("1.12", n=50, reported_p="0.001")
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")


def test_regression_stats_ols_pass_flag_and_fail():
    """OLS regression consistency verified against exact numpy least squares."""
    rng = np.random.default_rng(1234)
    n, k = 60, 2
    X_raw = rng.normal(size=(n, k))
    y = 2.0 + 1.5 * X_raw[:, 0] - 0.8 * X_raw[:, 1] + rng.normal(scale=1.2, size=n)
    X = np.column_stack([np.ones(n), X_raw])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    f_val = (r2 / k) / ((1.0 - r2) / (n - k - 1))
    p_val = float(sp.f.sf(f_val, k, n - k - 1))
    mse = ss_res / (n - k - 1)
    se = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
    t_vals = beta / se
    p_coefs = 2.0 * sp.t.sf(np.abs(t_vals), n - k - 1)
    t_crit = float(sp.t.ppf(0.975, n - k - 1))

    coefs = [
        {
            "name": f"x{j}",
            "beta": f"{beta[j]:.3f}",
            "se": f"{se[j]:.3f}",
            "t": f"{t_vals[j]:.2f}",
            "p": f"{p_coefs[j]:.4f}",
            "ci_lower": round(float(beta[j] - t_crit * se[j]), 3),
            "ci_upper": round(float(beta[j] + t_crit * se[j]), 3),
        }
        for j in (1, 2)
    ]

    r_pass = check_regression_stats(
        n=n,
        k=k,
        r2=f"{r2:.3f}",
        adj_r2=f"{adj_r2:.3f}",
        f_stat=f"{f_val:.2f}",
        reported_p="<0.001" if p_val < 0.001 else f"{p_val:.4f}",
        coefficients=coefs,
    )
    assert r_pass["consistent"] is True

    # Flag: wrong omnibus F and wrong coefficient t
    bad_coefs = [dict(coefs[0], t="0.10")]
    r_flag = check_regression_stats(
        n=n, k=k, r2=f"{r2:.3f}", f_stat="1.00", coefficients=bad_coefs
    )
    assert r_flag["consistent"] is False
    assert r_flag["detail"].startswith("FLAG")

    # Hard FAIL: adj R^2 > R^2
    r_fail = check_regression_stats(n=n, k=k, r2="0.40", adj_r2="0.55")
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")


def test_odds_risk_ratio_2x2_pass_flag_and_fail():
    """2x2 table OR, RR, and Wald 95% CIs."""
    # [[20, 30], [10, 40]] -> OR = 800/300 = 2.6667, RR = 0.40/0.20 = 2.0000
    table = [[20, 30], [10, 40]]
    se_or = math.sqrt(1 / 20 + 1 / 30 + 1 / 10 + 1 / 40)
    or_ci = (math.exp(math.log(2.6667) - 1.96 * se_or), math.exp(math.log(2.6667) + 1.96 * se_or))
    se_rr = math.sqrt(1 / 20 - 1 / 50 + 1 / 10 - 1 / 50)
    rr_ci = (math.exp(math.log(2.0) - 1.96 * se_rr), math.exp(math.log(2.0) + 1.96 * se_rr))

    r_pass = check_odds_risk_ratio(
        table,
        reported_or=2.67,
        reported_or_ci=(round(or_ci[0], 2), round(or_ci[1], 2)),
        reported_rr=2.00,
        reported_rr_ci=(round(rr_ci[0], 2), round(rr_ci[1], 2)),
        reported_p="0.03",
    )
    assert r_pass["consistent"] is True

    # Flag: wrong OR and wrong RR
    r_flag = check_odds_risk_ratio(table, reported_or=5.50, reported_rr=4.00)
    assert r_flag["consistent"] is False
    assert r_flag["detail"].startswith("FLAG")

    # Hard FAIL: point estimate outside reported CI
    r_fail = check_odds_risk_ratio(table, reported_or=2.67, reported_or_ci=(3.0, 5.0))
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")

    # Zero cell handled via Haldane-Anscombe without crashing
    r_zero = check_odds_risk_ratio([[0, 20], [5, 15]])
    assert r_zero["haldane_correction"] is True
    assert r_zero["consistent"] is True
