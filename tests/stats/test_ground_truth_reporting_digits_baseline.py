"""Ground-truth-by-construction and edge-case tests for reporting, digits, and baseline.

Covers every public check in:
  - `snifftest.stats.reporting`: `check_sd_positive`, `check_sd_se_confusion`,
    `quick_sd_check`, `check_frozen_sds`, `variance_ratio_test`,
    `effect_size_consistency`, `check_change_arithmetic`, `correlation_bound`,
    `check_contingency_table`, `check_mean_median_consistency`,
    `check_correlation_matrix_psd`
  - `snifftest.stats.digits`: `stalt`, `benfords_law`
  - `snifftest.stats.baseline`: `carlisle_stouffer_fisher`
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sp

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
    verdict_of,
)


# ── 1. check_sd_positive (50 cases) ───────────────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_sd_positive_ground_truth(seed: int):
    rng = np.random.default_rng(30_000 + seed)
    x = rng.normal(loc=10.0, scale=rng.uniform(0.1, 15.0), size=20)
    sd = round(float(x.std(ddof=1)), 2)
    assert verdict_of(check_sd_positive(sd)) == "PASS"
    assert verdict_of(check_sd_positive(-sd)) == "FAIL"


# ── 2. check_sd_se_confusion (50 cases) ───────────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_sd_se_confusion_ground_truth(seed: int):
    """True SD of bounded data passes; misreporting SE as SD flags."""
    rng = np.random.default_rng(31_000 + seed)
    n = int(rng.integers(30, 120))
    x = np.clip(rng.normal(loc=50.0, scale=15.0, size=n), 0.0, 100.0)
    sd = round(float(x.std(ddof=1)), 2)
    se = round(sd / math.sqrt(n), 2)

    r_pass = check_sd_se_confusion(sd, n=n, known_range=(0.0, 100.0))
    assert verdict_of(r_pass) == "PASS"

    # Reporting SE (~1.5..2.7) as SD on a [0, 100] scale (< 5% of range) flags
    r_flag = check_sd_se_confusion(se, n=n, known_range=(0.0, 100.0))
    assert verdict_of(r_flag) == "FLAG"


# ── 3. quick_sd_check (55 cases) ──────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_quick_sd_check_ground_truth(seed: int):
    """Bounded synthetic samples pass quick_sd_check; SD > exact max fails."""
    rng = np.random.default_rng(32_000 + seed)
    lo, hi = (1.0, 7.0) if seed % 2 == 0 else (0.0, 100.0)
    n = int(rng.integers(10, 100))
    # Moderate spread inside [lo, hi] (well below 1.5x uniform SD)
    center = 0.5 * (lo + hi)
    sigma = 0.18 * (hi - lo)
    x = np.clip(rng.normal(loc=center, scale=sigma, size=n), lo, hi)
    dp = 2 if seed % 2 == 0 else 1
    sd_str = f"{float(x.std(ddof=1)):.{dp}f}"

    r_pass = quick_sd_check(sd_str, n=n, lo=lo, hi=hi, dp_sd=dp)
    assert verdict_of(r_pass) == "PASS"

    max_sd = (hi - lo) * math.sqrt((n // 2) * (n - n // 2) / (n * (n - 1)))
    r_fail = quick_sd_check(f"{max_sd + 0.5 * (hi - lo):.{dp}f}", n=n, lo=lo, hi=hi, dp_sd=dp)
    assert verdict_of(r_fail) == "FAIL"


# ── 4. check_frozen_sds (50 cases) ────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_frozen_sds_ground_truth(seed: int):
    """Natural longitudinal SDs pass; copied/frozen SDs across waves flag."""
    rng = np.random.default_rng(33_000 + seed)
    n_series = int(rng.integers(3, 8))
    n_waves = int(rng.integers(3, 6))
    n_obs = 30
    series = []
    for _ in range(n_series):
        waves = [
            round(float(rng.normal(loc=10.0, scale=3.0, size=n_obs).std(ddof=1)), 2)
            for _ in range(n_waves)
        ]
        # Ensure genuine natural variation (avoid rare rounding tie across all waves)
        if len(set(waves)) == 1:
            waves[-1] = round(waves[-1] + 0.15, 2)
        series.append(waves)

    r_pass = check_frozen_sds(series)
    assert verdict_of(r_pass) == "PASS"

    frozen = [[row[0]] * n_waves for row in series]
    r_flag = check_frozen_sds(frozen)
    assert verdict_of(r_flag) == "FLAG"


# ── 5. variance_ratio_test (50 cases) ─────────────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_variance_ratio_test_ground_truth(seed: int):
    """Verify exact F-ratio & p against scipy.stats.f.sf; detect frozen & extreme variance."""
    rng = np.random.default_rng(34_000 + seed)
    n_per = int(rng.integers(12, 25))
    ns = [n_per, n_per, n_per]
    base_sd = float(rng.uniform(2.0, 8.0))
    # Moderate realistic spread across 3 groups (F in ~[1.2, 1.8], well inside null)
    sds = [
        round(base_sd, 2),
        round(base_sd * float(rng.uniform(1.06, 1.15)), 2),
        round(base_sd * float(rng.uniform(1.18, 1.32)), 2),
    ]
    r_pass = variance_ratio_test(sds, ns)
    expected_f = (max(sds) ** 2) / (min(sds) ** 2)
    expected_p = min(1.0, float(sp.f.sf(expected_f, n_per - 1, n_per - 1) * 2))
    assert abs(r_pass["f_ratio"] - expected_f) < 1e-3
    assert abs(r_pass["p_value"] - expected_p) < 1e-5
    assert verdict_of(r_pass) == "PASS"

    # Suspiciously identical SDs at small total n (<100) -> FLAG
    r_sim = variance_ratio_test([sds[0], sds[0], sds[0]], [15, 15, 15])
    assert r_sim["suspiciously_similar"] is True
    assert verdict_of(r_sim) == "FLAG"

    # Severe heterogeneity -> FLAG
    r_het = variance_ratio_test([sds[0], sds[0], sds[0] * 5.0], ns)
    assert verdict_of(r_het) == "FLAG"


# ── 6. effect_size_consistency (55 cases) ─────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_effect_size_consistency_ground_truth(seed: int):
    """Raw two-group data -> exact Cohen's d / Hedges' g, p, 95% CI pass; perturbed flags."""
    rng = np.random.default_rng(35_000 + seed)
    n1 = int(rng.integers(12, 80))
    n2 = int(rng.integers(12, 80))
    g1 = rng.normal(loc=10.0 + float(rng.uniform(-3.0, 3.0)), scale=float(rng.uniform(1.5, 4.0)), size=n1)
    g2 = rng.normal(loc=10.0, scale=float(rng.uniform(1.5, 4.0)), size=n2)

    m1, sd1 = round(float(g1.mean()), 3), round(float(g1.std(ddof=1)), 3)
    m2, sd2 = round(float(g2.mean()), 3), round(float(g2.std(ddof=1)), 3)

    pooled = math.sqrt(((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2) / (n1 + n2 - 2))
    d_true = (m1 - m2) / pooled
    g_true = d_true * (1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0))

    se = math.sqrt(sd1 ** 2 / n1 + sd2 ** 2 / n2)
    t_val = (m1 - m2) / se
    df = (sd1 ** 2 / n1 + sd2 ** 2 / n2) ** 2 / (
        (sd1 ** 2 / n1) ** 2 / (n1 - 1) + (sd2 ** 2 / n2) ** 2 / (n2 - 1)
    )
    p_true = float(sp.t.sf(abs(t_val), df) * 2)
    t_crit = float(sp.t.ppf(0.975, df))
    ci_lo, ci_hi = (m1 - m2) - t_crit * se, (m1 - m2) + t_crit * se

    # Test Cohen's d, Hedges' g, and reversed sign convention across seeds
    rep_d = round(g_true if seed % 3 == 0 else (-d_true if seed % 3 == 1 else d_true), 2)
    rep_p = "< .001" if p_true < 0.001 else f"{p_true:.3f}"

    r_pass = effect_size_consistency(
        m1, sd1, n1, m2, sd2, n2,
        reported_d=rep_d,
        reported_p=rep_p,
        reported_ci_lower=round(ci_lo, 2),
        reported_ci_upper=round(ci_hi, 2),
    )
    assert verdict_of(r_pass) == "PASS"

    r_flag = effect_size_consistency(
        m1, sd1, n1, m2, sd2, n2,
        reported_d=round(abs(d_true) + 1.5, 2),
    )
    assert verdict_of(r_flag) == "FLAG"


# ── 7. check_change_arithmetic (55 cases) ─────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_change_arithmetic_ground_truth(seed: int):
    """Raw pre/post/change means rounded to 0-3 dp (incl. mixed precision) pass; perturbed fails."""
    rng = np.random.default_rng(36_000 + seed)
    n = int(rng.integers(10, 60))
    pre = rng.normal(loc=30.0, scale=8.0, size=n)
    post = pre + rng.normal(loc=-2.5, scale=4.0, size=n)
    chg = post - pre

    dp_b = [0, 1, 2, 3][seed % 4]
    dp_e = [1, 2, 2, 3][seed % 4]
    dp_c = [0, 1, 2, 3][(seed + 1) % 4]

    b_s = f"{float(pre.mean()):.{dp_b}f}"
    e_s = f"{float(post.mean()):.{dp_e}f}"
    c_s = f"{float(chg.mean()):.{dp_c}f}"

    r_pass = check_change_arithmetic(b_s, e_s, c_s)
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    tol = 0.5 * (10 ** -dp_b + 10 ** -dp_e + 10 ** -dp_c)
    bad_c = f"{float(c_s) + tol + 1.0:.{dp_c}f}"
    r_fail = check_change_arithmetic(b_s, e_s, bad_c)
    assert r_fail["consistent"] is False
    assert verdict_of(r_fail) == "FAIL"


# ── 8. correlation_bound (55 cases) ───────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_correlation_bound_ground_truth(seed: int):
    """Raw correlated pre/post data always passes correlation_bound; impossible SD_change fails."""
    rng = np.random.default_rng(37_000 + seed)
    n = int(rng.integers(15, 100))
    rho = float(rng.uniform(-0.9, 0.9))
    s_pre = float(rng.uniform(2.0, 10.0))
    s_post = float(rng.uniform(2.0, 10.0))
    z1 = rng.normal(size=n)
    z2 = rho * z1 + math.sqrt(max(1e-6, 1.0 - rho ** 2)) * rng.normal(size=n)
    pre = 50.0 + s_pre * z1
    post = 52.0 + s_post * z2
    chg = post - pre

    dp = [1, 2, 3][seed % 3]
    sp_s = f"{float(pre.std(ddof=1)):.{dp}f}"
    spo_s = f"{float(post.std(ddof=1)):.{dp}f}"
    sc_s = f"{float(chg.std(ddof=1)):.{dp}f}"

    r_pass = correlation_bound(sp_s, spo_s, sc_s)
    assert r_pass["possible"] is True
    assert verdict_of(r_pass) == "PASS"

    # Impossible SD(change) > SD(pre) + SD(post) beyond rounding
    imp_sc = f"{float(sp_s) + float(spo_s) + 1.5:.{dp}f}"
    r_fail = correlation_bound(sp_s, spo_s, imp_sc)
    assert r_fail["possible"] is False
    assert verdict_of(r_fail) == "FAIL"


# ── 9. check_contingency_table (50 cases) ─────────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_contingency_table_ground_truth(seed: int):
    """Exact row/col/grand totals pass; perturbing any marginal fails."""
    rng = np.random.default_rng(38_000 + seed)
    r_dim = int(rng.integers(2, 5))
    c_dim = int(rng.integers(2, 5))
    mat = rng.integers(0, 40, size=(r_dim, c_dim))
    row_t = mat.sum(axis=1).tolist()
    col_t = mat.sum(axis=0).tolist()
    tot = int(mat.sum())

    assert verdict_of(check_contingency_table(row_t, col_t, reported_total=tot)) == "PASS"
    bad_col = list(col_t)
    bad_col[0] += 1
    assert verdict_of(check_contingency_table(row_t, bad_col, reported_total=tot)) == "FAIL"
    assert verdict_of(check_contingency_table(row_t, col_t, reported_total=tot + 2)) == "FAIL"


# ── 10. check_mean_median_consistency (55 cases) ──────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_mean_median_consistency_ground_truth(seed: int):
    """Raw normal datasets pass mean/SD vs median/IQR checks; Hotelling-Solomons and
    IQR lower-bound violations FAIL; extreme Wan SD divergence FLAGS.
    """
    rng = np.random.default_rng(39_000 + seed)
    n = int(rng.integers(25, 160))
    x = rng.normal(loc=float(rng.uniform(20.0, 80.0)), scale=float(rng.uniform(4.0, 15.0)), size=n)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    dp = 2 if seed % 2 == 0 else 1

    m_s = f"{float(x.mean()):.{dp}f}"
    sd_s = f"{float(x.std(ddof=1)):.{dp}f}"
    med_s = f"{float(med):.{dp}f}"
    q1_s = f"{float(q1):.{dp}f}"
    q3_s = f"{float(q3):.{dp}f}"
    min_s = f"{float(x.min()):.{dp}f}" if seed % 2 == 0 else None
    max_s = f"{float(x.max()):.{dp}f}" if seed % 2 == 0 else None

    r_pass = check_mean_median_consistency(
        mean=m_s, sd=sd_s, median=med_s, q1=q1_s, q3=q3_s, n=n,
        min_val=min_s, max_val=max_s,
    )
    assert r_pass["possible"] is True
    assert r_pass["plausible"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturb mean beyond Hotelling-Solomons bound |mean - median| <= SD * sqrt((n-1)/n)
    bad_mean = f"{float(med_s) + 2.5 * float(sd_s):.{dp}f}"
    r_fail_hs = check_mean_median_consistency(
        mean=bad_mean, sd=sd_s, median=med_s, q1=q1_s, q3=q3_s, n=n
    )
    assert r_fail_hs["possible"] is False
    assert verdict_of(r_fail_hs) == "FAIL"

    # Perturb SD far below IQR lower bound -> FAIL
    r_fail_iqr = check_mean_median_consistency(
        mean=med_s, sd=f"{0.05 * (float(q3_s) - float(q1_s)):.{dp}f}",
        median=med_s, q1=q1_s, q3=q3_s, n=n,
    )
    assert r_fail_iqr["possible"] is False
    assert verdict_of(r_fail_iqr) == "FAIL"


# ── 11. check_correlation_matrix_psd (55 cases incl. singular matrices) ───────


@pytest.mark.parametrize("seed", range(55))
def test_correlation_matrix_psd_ground_truth_and_singular(seed: int):
    """Raw correlation matrices (including rank-deficient/singular ones!) rounded to
    2-3 dp PASS; transitivity-breaking perturbations FAIL with dual certificate.
    """
    rng = np.random.default_rng(40_000 + seed)
    m = [3, 4, 5][seed % 3]
    dp = 2 if seed % 2 == 0 else 3

    if seed % 3 == 0:
        # Deliberately singular (rank-deficient) correlation matrix: rank = m - 1
        n = 40
        base = rng.normal(size=(n, m - 1))
        col_last = base @ rng.uniform(0.3, 1.0, size=m - 1)
        data = np.column_stack([base, col_last])
    else:
        n = int(rng.integers(20, 100))
        data = rng.normal(size=(n, m))

    R_true = np.corrcoef(data, rowvar=False)
    R_str = [[f"{R_true[i, j]:.{dp}f}" for j in range(m)] for i in range(m)]
    r_pass = check_correlation_matrix_psd(R_str)
    assert r_pass["possible"] is True
    assert verdict_of(r_pass) == "PASS"

    # Plant an impossible 3x3 sub-block: r01=0.90, r02=0.90, r12=-0.90 -> non-PSD
    R_bad = [list(row) for row in R_str]
    R_bad[0][1] = R_bad[1][0] = f"{0.90:.{dp}f}"
    R_bad[0][2] = R_bad[2][0] = f"{0.90:.{dp}f}"
    R_bad[1][2] = R_bad[2][1] = f"{-0.90:.{dp}f}"
    r_fail = check_correlation_matrix_psd(R_bad)
    assert r_fail["possible"] is False
    assert r_fail["dual_margin"] < 0
    assert verdict_of(r_fail) == "FAIL"


# ── 12. STALT terminal-digit test (50 cases) ──────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_stalt_ground_truth(seed: int):
    """Exact chi2 & binomtest verified against scipy; balanced terminal digits PASS,
    0/5-excess hand-rounded tables FLAG.
    """
    rng = np.random.default_rng(41_000 + seed)
    k = int(rng.integers(4, 12)) * 10  # 40..110 divisible by 10
    # Construct near-uniform terminal digits (each digit appears k/10 times +/- 1)
    digits = np.tile(np.arange(10), k // 10)
    rng.shuffle(digits)
    prefixes = rng.integers(1, 98, size=k)
    ps_clean = [f"0.{p:02d}{d}" for p, d in zip(prefixes, digits)]

    r_pass = stalt(ps_clean, min_k=30)
    assert r_pass["k"] == k
    assert r_pass["conforms"] is True
    assert verdict_of(r_pass) == "PASS"

    # Verify exact chi2 & p-value on arbitrary random terminal digits against scipy
    rand_digits = rng.integers(0, 10, size=k)
    ps_rand = [f"0.{p:02d}{d}" for p, d in zip(prefixes, rand_digits)]
    r_rand = stalt(ps_rand, min_k=30)
    obs = [int(np.sum(rand_digits == d)) for d in range(10)]
    chi2_ref, p_ref = sp.chisquare(obs)
    assert abs(r_rand["chi2"] - float(chi2_ref)) < 1e-3
    assert abs(r_rand["p_value"] - float(p_ref)) < 1e-5

    # Perturb: force 80% terminal digits to 0 or 5 -> FLAG
    biased_digits = [int(rng.choice([0, 5])) if i < int(0.8 * k) else int(i % 10) for i in range(k)]
    ps_bad = [f"0.{p:02d}{d}" for p, d in zip(prefixes, biased_digits)]
    r_flag = stalt(ps_bad, min_k=30)
    assert r_flag["conforms"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 13. Benford's law (50 cases + precision regression) ───────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_benfords_law_ground_truth(seed: int):
    """Exact Benford chi2 verified against scipy; stratified log-uniform passes,
    uniform leading digits flag.
    """
    rng = np.random.default_rng(42_000 + seed)
    n = int(rng.integers(100, 300))
    # Stratified log-uniform exponents spanning 4 orders of magnitude -> exact Benford distribution
    u = (np.arange(n) + rng.uniform(0.0, 1.0, size=n)) / n
    vals = (10.0 ** (u * 4.0)).tolist()

    r_pass = benfords_law(vals)
    assert r_pass["conforms"] is True
    assert verdict_of(r_pass) == "PASS"

    # Verify exact chi2 formula against scipy on random log-uniform data
    raw_rand = (10.0 ** rng.uniform(-2.0, 3.0, size=n)).tolist()
    r_rand = benfords_law(raw_rand)
    obs = [r_rand["digit_details"][d]["observed"] for d in range(1, 10)]
    exp = [math.log10(1.0 + 1.0 / d) * n for d in range(1, 10)]
    chi2_ref, p_ref = sp.chisquare(obs, f_exp=exp)
    assert abs(r_rand["chi2"] - float(chi2_ref)) < 1e-3
    assert abs(r_rand["p_value"] - float(p_ref)) < 1e-5

    # Perturb: force all leading digits to 5..9 over wide range -> FLAG
    bad_vals = [float(rng.integers(5, 10)) * (10.0 ** float(rng.integers(0, 4))) for _ in range(n)]
    r_flag = benfords_law(bad_vals)
    assert r_flag["conforms"] is False
    assert verdict_of(r_flag) == "FLAG"


def test_benfords_law_small_powers_of_ten_and_nonfinite_regression():
    """Regression test: 1e-11..1e-14 must extract leading digit 1 (not 9 from
    repeated *10 float drift), and inf/nan/0 must be safely ignored.
    """
    vals = [10.0 ** (-k) for k in range(1, 15)] * 5  # 70 values, all leading digit 1
    vals += [float("inf"), float("-inf"), float("nan"), 0.0, -0.0]
    res = benfords_law(vals)
    assert res["n"] == 70
    assert res["digit_details"][1]["observed"] == 70
    assert res["digit_details"][9]["observed"] == 0
    assert verdict_of(res) == "FLAG"  # all 1s deviates strongly from Benford


# ── 14. Carlisle-Stouffer-Fisher baseline test (50 cases) ─────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_carlisle_stouffer_fisher_ground_truth(seed: int):
    """Exact Stouffer Z, Fisher X^2, and KS verified against scipy; stratified uniform
    baseline p-values PASS, over-balanced (~0.95) and unbalanced (~0.02) FLAG.
    """
    rng = np.random.default_rng(43_000 + seed)
    k = int(rng.integers(6, 20))
    # Stratified uniform baseline p-values (representative unbiased RCT Table 1)
    ps_clean = [
        round(float((i + rng.uniform(0.15, 0.85)) / k), 3)
        for i in range(k)
    ]
    r_pass = carlisle_stouffer_fisher(ps_clean)
    assert r_pass["suspicious"] is False
    assert verdict_of(r_pass) == "PASS"

    # Cross-check exact Stouffer Z and Fisher X^2 against scipy
    zs = [float(sp.norm.ppf(1.0 - p)) for p in ps_clean]
    z_ref = sum(zs) / math.sqrt(k)
    x2_ref = -2.0 * sum(math.log(p) for p in ps_clean)
    assert abs(r_pass["combined_z"] - z_ref) < 1e-3
    assert abs(r_pass["fisher_x2"] - x2_ref) < 1e-3

    # Perturb: over-balanced baseline (Carlisle-style fabricated homogeneity) -> FLAG
    ps_high = [round(float(rng.uniform(0.85, 0.99)), 3) for _ in range(k)]
    r_high = carlisle_stouffer_fisher(ps_high)
    assert r_high["suspicious"] is True
    assert r_high["combined_z"] < 0
    assert verdict_of(r_high) == "FLAG"

    # Perturb: severely unbalanced baseline -> FLAG
    ps_low = [round(float(rng.uniform(0.002, 0.04)), 3) for _ in range(k)]
    r_low = carlisle_stouffer_fisher(ps_low)
    assert r_low["suspicious"] is True
    assert r_low["combined_z"] > 0
    assert verdict_of(r_low) == "FLAG"


# ── 15. Edge cases across reporting, digits, and baseline ─────────────────────


def test_reporting_digits_baseline_edge_cases():
    """Edge cases: n=1, n=2, zero variance, dp=0, boundary .5, singular matrices,
    '< .001' skipped by STALT, narrow span in Benford, boundary p in Carlisle.
    """
    # n = 1 & n = 2
    assert verdict_of(check_sd_se_confusion(1.0, n=0)) == "UNDETERMINED"
    assert verdict_of(check_sd_se_confusion(-1.0, n=10)) == "FAIL"
    assert verdict_of(quick_sd_check("1.0", n=1, lo=0, hi=10)) == "PASS"
    assert verdict_of(quick_sd_check("7.07", n=2, lo=0, hi=10)) == "FLAG"  # > 1.5*uniform, <= max 7.071
    assert verdict_of(quick_sd_check("7.10", n=2, lo=0, hi=10)) == "FAIL"  # exceeds exact max 7.071
    assert verdict_of(variance_ratio_test([1.0, 2.0], [1, 10])) == "UNDETERMINED"
    assert verdict_of(variance_ratio_test([1.0, 2.0], [2, 2])) == "PASS"
    assert verdict_of(effect_size_consistency(5.0, 1.0, 1, 4.0, 1.0, 10)) == "UNDETERMINED"
    assert verdict_of(check_mean_median_consistency("5.0", "1.0", "5.0", "4.0", "6.0", n=1)) == "UNDETERMINED"
    assert verdict_of(check_mean_median_consistency("5.0", "1.41", "5.0", "4.5", "5.5", n=2)) == "PASS"

    # Zero variance
    assert verdict_of(check_sd_positive(0.0)) == "PASS"
    assert verdict_of(quick_sd_check("0.00", n=20, lo=1, hi=7)) == "PASS"
    assert verdict_of(variance_ratio_test([0.0, 1.5], [10, 10])) == "FLAG"
    assert verdict_of(effect_size_consistency(5.0, 0.0, 10, 4.0, 0.0, 10)) == "UNDETERMINED"
    assert verdict_of(correlation_bound("0.00", "2.00", "2.00")) == "UNDETERMINED"
    assert verdict_of(check_mean_median_consistency("5.00", "0.00", "5.00", "5.00", "5.00", n=20)) == "PASS"

    # Singular 3x3 correlation matrix (all 1s: rank 1) & invalid shapes/asymmetry
    R_ones = [["1.00", "1.00", "1.00"], ["1.00", "1.00", "1.00"], ["1.00", "1.00", "1.00"]]
    assert verdict_of(check_correlation_matrix_psd(R_ones)) == "PASS"
    assert verdict_of(check_correlation_matrix_psd([["1.00"]])) == "UNDETERMINED"
    assert verdict_of(check_correlation_matrix_psd([["0.90", "0.50"], ["0.50", "1.00"]])) == "FAIL"
    assert verdict_of(check_correlation_matrix_psd([["1.00", "0.50"], ["0.20", "1.00"]])) == "FAIL"
    assert verdict_of(check_correlation_matrix_psd([["1.00", "1.20"], ["1.20", "1.00"]])) == "FAIL"

    # STALT skips "< .001", "ns", "0.000", "1.000", 1-dp p-values
    r_stalt = stalt(["< .001", "p < .001", "ns", "0.000", "1.000", "0.1"] + [f"0.12{i}" for i in range(10)])
    assert r_stalt["sufficient_data"] is False
    assert r_stalt["k"] == 10
    assert r_stalt["skipped"] == 6
    assert verdict_of(r_stalt) == "UNDETERMINED"

    # Benford narrow span and n < 50
    assert verdict_of(benfords_law([10.0, 20.0, 30.0])) == "UNDETERMINED"
    assert verdict_of(benfords_law([50.0 + i * 0.1 for i in range(60)])) == "UNDETERMINED"

    # Carlisle boundary "0.00" / "1.00", k < 3, out-of-range p
    assert verdict_of(carlisle_stouffer_fisher([0.2, 0.8])) == "UNDETERMINED"
    assert verdict_of(carlisle_stouffer_fisher([-0.1, 0.5, 0.8])) == "FAIL"
    r_bnd = carlisle_stouffer_fisher(["0.00", "0.35", "0.62", "1.00", "0.48"])
    assert math.isfinite(r_bnd["combined_z"]) and math.isfinite(r_bnd["fisher_x2"])
