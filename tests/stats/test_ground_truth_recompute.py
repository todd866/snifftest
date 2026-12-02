"""Ground-truth-by-construction and edge-case tests for `snifftest.stats.recompute`.

Generates raw synthetic datasets with numpy (fixed seeds), computes exact
inferential statistics via scipy / numpy.linalg.lstsq / explicit raw-data sums
of squares, rounds as a paper would (1–3 dp), and verifies PASS on honest
reports and FLAG/FAIL on perturbed or impossible reports.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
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
    verdict_of,
)


def _fmt_p(p: float, dp: int = 3) -> str:
    """Format a p-value as a paper would (using '< .001' below 0.001)."""
    if p < 0.001:
        return "< .001"
    return f"{p:.{dp}f}"


def _perturb_p(p: float) -> str:
    """Return a blatantly wrong p-value on the opposite side of 0.05 (or far off)."""
    if p < 0.04:
        return "0.620"
    return "0.001"


# ── 1. Paired t-test (55 cases) ───────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_ttest_paired_ground_truth(seed: int):
    """Raw paired data -> scipy.stats.ttest_rel -> rounded summary passes; perturbed p flags."""
    rng = np.random.default_rng(20_000 + seed)
    n = int(rng.integers(8, 120))
    effect = rng.uniform(-1.5, 1.5)
    pre = rng.normal(loc=20.0, scale=4.0, size=n)
    post = pre + effect + rng.normal(loc=0.0, scale=2.5, size=n)
    diff = post - pre

    _, p_true = sp.ttest_rel(post, pre)
    p_true = float(p_true)
    dp = 2 if seed % 2 == 0 else 3

    m_chg = round(float(np.mean(diff)), dp)
    sd_chg = round(float(np.std(diff, ddof=1)), dp)
    # Recompute exact p at rounded summary to guard against razor-edge 0.05 flips
    # only if the raw p was within rounding noise of alpha = 0.05.
    if abs(p_true - 0.05) < 0.005:
        dp = 3
        m_chg = round(float(np.mean(diff)), 3)
        sd_chg = round(float(np.std(diff, ddof=1)), 3)

    r_pass = check_ttest_paired(m_chg, sd_chg, n, _fmt_p(p_true, dp=3))
    assert r_pass["plausible"] is True
    assert verdict_of(r_pass) == "PASS"

    r_flag = check_ttest_paired(m_chg, sd_chg, n, _perturb_p(p_true))
    assert r_flag["plausible"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 2. Independent-samples t-test: Welch & Student (55 cases) ─────────────────


@pytest.mark.parametrize("seed", range(55))
def test_ttest_independent_ground_truth(seed: int):
    """Raw two-group data -> scipy.stats.ttest_ind (Welch & Student) passes; perturbed p flags."""
    rng = np.random.default_rng(21_000 + seed)
    n1 = int(rng.integers(8, 80))
    n2 = int(rng.integers(8, 80))
    s1 = float(rng.uniform(1.5, 5.0))
    s2 = float(rng.uniform(1.5, 5.0))
    shift = float(rng.uniform(-2.5, 2.5))

    g1 = rng.normal(loc=10.0 + shift, scale=s1, size=n1)
    g2 = rng.normal(loc=10.0, scale=s2, size=n2)

    equal_var = (seed % 2 == 0)
    _, p_true = sp.ttest_ind(g1, g2, equal_var=equal_var)
    p_true = float(p_true)
    dp = 3 if abs(p_true - 0.05) < 0.01 else 2

    m1, sd1 = round(float(g1.mean()), dp), round(float(g1.std(ddof=1)), dp)
    m2, sd2 = round(float(g2.mean()), dp), round(float(g2.std(ddof=1)), dp)

    r_pass = check_ttest_independent(m1, sd1, n1, m2, sd2, n2, _fmt_p(p_true, dp=3))
    assert r_pass["plausible"] is True
    assert verdict_of(r_pass) == "PASS"

    # Choose a perturbed p guaranteed outside 10x ratio / opposite side of 0.05
    # for BOTH Welch (p_calculated) and Student (p_student).
    p_w, p_s = r_pass["p_calculated"], r_pass["p_student"]
    bad_p = "0.0001" if min(p_w, p_s) > 0.005 else "0.950"
    r_flag = check_ttest_independent(m1, sd1, n1, m2, sd2, n2, bad_p)
    assert r_flag["plausible"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 3. sample_size_from_t (55 cases) ──────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_sample_size_from_t_ground_truth(seed: int):
    """Exact t from raw sample matches stated n at reported dp; wrong p flags."""
    rng = np.random.default_rng(22_000 + seed)
    n = int(rng.integers(5, 120))
    two_tailed = (seed % 4 != 0)
    x = rng.normal(loc=float(rng.uniform(-0.8, 0.8)), scale=1.5, size=n)
    t_val = float(x.mean() / (x.std(ddof=1) / math.sqrt(n)))
    p_true = float(sp.t.sf(abs(t_val), n - 1)) * (2 if two_tailed else 1)

    p_rep = "< .001" if p_true < 0.001 else f"{p_true:.3f}"
    r_pass = sample_size_from_t(t_val, p_rep, reported_n=n, two_tailed=two_tailed)
    assert r_pass["plausible"] is True
    assert verdict_of(r_pass) == "PASS"

    bad_p = "0.850" if p_true < 0.4 else "0.001"
    r_flag = sample_size_from_t(t_val, bad_p, reported_n=n, two_tailed=two_tailed)
    assert r_flag["plausible"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 4. One-way ANOVA (55 cases) ───────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_anova_oneway_ground_truth(seed: int):
    """Raw k-group data -> scipy.stats.f_oneway -> rounded summary passes; perturbed F/p flags."""
    rng = np.random.default_rng(23_000 + seed)
    k = int(rng.integers(2, 6))
    ns = [int(rng.integers(6, 40)) for _ in range(k)]
    groups = [
        rng.normal(loc=10.0 + i * rng.uniform(-1.0, 1.5), scale=rng.uniform(1.5, 4.0), size=ni)
        for i, ni in enumerate(ns)
    ]
    f_true, p_true = sp.f_oneway(*groups)
    f_true, p_true = float(f_true), float(p_true)
    dp = 3 if abs(p_true - 0.05) < 0.01 else 2

    means = [round(float(g.mean()), dp) for g in groups]
    sds = [round(float(g.std(ddof=1)), dp) for g in groups]

    r_pass = check_anova_oneway(
        means, sds, ns, reported_f=round(f_true, 2), reported_p=_fmt_p(p_true, dp=3)
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturb F well outside tolerance max(0.1, 0.1 * F)
    bad_f = round(f_true * 2.5 + 3.0, 2)
    r_flag = check_anova_oneway(
        means, sds, ns, reported_f=bad_f, reported_p=_perturb_p(p_true)
    )
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 5. Two-way factorial ANOVA: balanced & unbalanced (55 cases) ──────────────


def _raw_twoway_ss(
    cells: list[list[np.ndarray]],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]], float, int]:
    """Compute exact Type III and Type II F-statistics directly from raw observations
    via explicit OLS projections (`np.linalg.lstsq`), independent of `check_anova_twoway`.
    """
    a_levels = len(cells)
    b_levels = len(cells[0])

    # Effects-coding basis (sum-to-zero)
    ba = np.zeros((a_levels, a_levels - 1))
    for j in range(a_levels - 1):
        ba[j, j] = 1.0
        ba[a_levels - 1, j] = -1.0
    bb = np.zeros((b_levels, b_levels - 1))
    for j in range(b_levels - 1):
        bb[j, j] = 1.0
        bb[b_levels - 1, j] = -1.0

    y_list, r_int, r_a, r_b, r_ab = [], [], [], [], []
    for i in range(a_levels):
        for j in range(b_levels):
            arr = cells[i][j]
            n_ij = len(arr)
            y_list.append(arr)
            r_int.append(np.ones((n_ij, 1)))
            r_a.append(np.repeat(ba[i : i + 1], n_ij, axis=0))
            r_b.append(np.repeat(bb[j : j + 1], n_ij, axis=0))
            r_ab.append(np.repeat(np.outer(ba[i], bb[j]).ravel()[None, :], n_ij, axis=0))

    y = np.concatenate(y_list)
    X0 = np.vstack(r_int)
    Xa = np.vstack(r_a)
    Xb = np.vstack(r_b)
    Xab = np.vstack(r_ab)
    X_full = np.hstack([X0, Xa, Xb, Xab])

    def _rss(X: np.ndarray) -> float:
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        return float(np.dot(res, res))

    rss_full = _rss(X_full)
    df_err = len(y) - X_full.shape[1]
    ms_err = rss_full / df_err

    # Type III: drop each block from full effects-coded model
    ss_a_t3 = _rss(np.hstack([X0, Xb, Xab])) - rss_full
    ss_b_t3 = _rss(np.hstack([X0, Xa, Xab])) - rss_full
    ss_ab = _rss(np.hstack([X0, Xa, Xb])) - rss_full

    # Type II: A|B and B|A without interaction
    rss_add = _rss(np.hstack([X0, Xa, Xb]))
    ss_a_t2 = _rss(np.hstack([X0, Xb])) - rss_add
    ss_b_t2 = _rss(np.hstack([X0, Xa])) - rss_add

    df_a = a_levels - 1
    df_b = b_levels - 1
    df_ab = df_a * df_b

    def _fp(ss: float, df_eff: int) -> tuple[float, float]:
        fv = max(0.0, (ss / df_eff) / ms_err)
        return fv, float(sp.f.sf(fv, df_eff, df_err))

    t3 = {"A": _fp(ss_a_t3, df_a), "B": _fp(ss_b_t3, df_b), "AxB": _fp(ss_ab, df_ab)}
    t2 = {"A": _fp(ss_a_t2, df_a), "B": _fp(ss_b_t2, df_b), "AxB": _fp(ss_ab, df_ab)}
    return t3, t2, ms_err, df_err


@pytest.mark.parametrize("seed", range(55))
def test_anova_twoway_ground_truth_balanced_and_unbalanced(seed: int):
    """Raw 2x2 and 2x3 datasets (balanced & unbalanced) verified against explicit raw-data
    OLS Type III & Type II sums of squares; rounded summaries pass, perturbed F flags.
    """
    rng = np.random.default_rng(24_000 + seed)
    a_levels = 2
    b_levels = 2 if seed % 2 == 0 else 3
    balanced = (seed % 2 == 0)

    if balanced:
        n_cell = int(rng.integers(6, 20))
        ns = [[n_cell] * b_levels for _ in range(a_levels)]
    else:
        ns = [[int(rng.integers(5, 22)) for _ in range(b_levels)] for _ in range(a_levels)]

    eff_a = rng.normal(0.0, 2.0, size=a_levels)
    eff_b = rng.normal(0.0, 2.0, size=b_levels)
    eff_ab = rng.normal(0.0, 1.5, size=(a_levels, b_levels))

    cells = [
        [
            rng.normal(loc=20.0 + eff_a[i] + eff_b[j] + eff_ab[i, j], scale=3.0, size=ns[i][j])
            for j in range(b_levels)
        ]
        for i in range(a_levels)
    ]

    t3, t2, _, df_err = _raw_twoway_ss(cells)

    raw_means = [[float(c.mean()) for c in row] for row in cells]
    raw_sds = [[float(c.std(ddof=1)) for c in row] for row in cells]

    # Exact unrounded check matches raw-data Type III F to tight tolerance
    r_exact = check_anova_twoway(raw_means, raw_sds, ns)
    assert r_exact["df_error"] == df_err
    for key in ("A", "B", "AxB"):
        assert abs(r_exact["effects"][key]["f_calculated"] - t3[key][0]) < 1e-3

    # Rounded paper-style inputs pass under Type III (and Type II on unbalanced)
    dp = 3
    means_r = [[round(m, dp) for m in row] for row in raw_means]
    sds_r = [[round(s, dp) for s in row] for row in raw_sds]
    ref_ss = t2 if (not balanced and seed % 3 == 0) else t3

    r_pass = check_anova_twoway(
        means_r,
        sds_r,
        ns,
        reported_f_a=round(ref_ss["A"][0], 2),
        reported_p_a=_fmt_p(ref_ss["A"][1], dp=3),
        reported_f_b=round(ref_ss["B"][0], 2),
        reported_p_b=_fmt_p(ref_ss["B"][1], dp=3),
        reported_f_ab=round(ref_ss["AxB"][0], 2),
        reported_p_ab=_fmt_p(ref_ss["AxB"][1], dp=3),
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturb interaction F far beyond tolerance -> FLAG
    bad_f_ab = round(t3["AxB"][0] * 3.0 + 4.0, 2)
    r_flag = check_anova_twoway(means_r, sds_r, ns, reported_f_ab=bad_f_ab)
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 6. Chi-squared (55 cases) ─────────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_chi_squared_ground_truth(seed: int):
    """Synthetic 2x2 and 3x3 tables -> scipy.stats.chi2_contingency (Pearson & Yates) passes."""
    rng = np.random.default_rng(25_000 + seed)
    shape = (2, 2) if seed % 3 != 0 else (3, 3)
    table = rng.integers(5, 60, size=shape).tolist()

    use_yates = (shape == (2, 2) and seed % 2 == 1)
    chi2_true, p_true, _, _ = sp.chi2_contingency(table, correction=use_yates)
    chi2_true, p_true = float(chi2_true), float(p_true)

    r_pass = check_chi_squared(
        table, reported_chi2=round(chi2_true, 2), reported_p=_fmt_p(p_true, dp=3)
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    bad_chi2 = round(chi2_true * 2.5 + 5.0, 2)
    r_flag = check_chi_squared(
        table, reported_chi2=bad_chi2, reported_p=_perturb_p(p_true)
    )
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 7. Correlation stat (55 cases) ────────────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_correlation_stat_ground_truth(seed: int):
    """Raw bivariate normal data -> scipy.stats.pearsonr + Fisher-z CI passes; perturbed flags."""
    rng = np.random.default_rng(26_000 + seed)
    n = int(rng.integers(10, 150))
    rho = float(rng.uniform(-0.85, 0.85))
    x = rng.normal(size=n)
    y = rho * x + math.sqrt(max(1e-6, 1.0 - rho ** 2)) * rng.normal(size=n)

    r_true, p_true = sp.pearsonr(x, y)
    r_true, p_true = float(r_true), float(p_true)
    t_true = r_true * math.sqrt((n - 2) / (1.0 - r_true ** 2))
    zr = math.atanh(r_true)
    se_z = 1.0 / math.sqrt(n - 3)
    z_crit = float(sp.norm.ppf(0.975))
    ci_lo = math.tanh(zr - z_crit * se_z)
    ci_hi = math.tanh(zr + z_crit * se_z)

    dp = 2 if seed % 2 == 0 else 3
    r_pass = check_correlation_stat(
        f"{r_true:.{dp}f}",
        n=n,
        reported_t=round(t_true, 2),
        reported_p=_fmt_p(p_true, dp=3),
        reported_ci_lower=round(ci_lo, 2),
        reported_ci_upper=round(ci_hi, 2),
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturb t far outside interval -> FLAG
    r_flag = check_correlation_stat(
        f"{r_true:.{dp}f}",
        n=n,
        reported_t=round(t_true + (4.0 if t_true >= 0 else -4.0), 2),
    )
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 8. Linear regression stats (55 cases) ─────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_regression_stats_ground_truth(seed: int):
    """Raw OLS datasets via numpy.linalg.lstsq -> rounded R^2, adj R^2, F, p, coefs pass."""
    rng = np.random.default_rng(27_000 + seed)
    k = int(rng.integers(1, 5))
    n = int(rng.integers(25, 140))
    X_raw = rng.normal(size=(n, k))
    true_beta = rng.uniform(-2.0, 2.0, size=k)
    y = 1.5 + X_raw @ true_beta + rng.normal(scale=float(rng.uniform(1.0, 4.0)), size=n)

    X = np.column_stack([np.ones(n), X_raw])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    df_resid = n - k - 1
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    f_val = (r2 / k) / ((1.0 - r2) / df_resid)
    p_val = float(sp.f.sf(f_val, k, df_resid))

    mse = ss_res / df_resid
    se = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
    t_vals = beta / se
    p_coefs = 2.0 * sp.t.sf(np.abs(t_vals), df_resid)
    t_crit = float(sp.t.ppf(0.975, df_resid))

    dp = 3 if seed % 2 == 0 else 2
    coefs = [
        {
            "name": f"x{j}",
            "beta": f"{beta[j]:.{dp}f}",
            "se": f"{se[j]:.{dp}f}",
            "t": f"{t_vals[j]:.2f}",
            "p": _fmt_p(float(p_coefs[j]), dp=3),
            "ci_lower": round(float(beta[j] - t_crit * se[j]), dp),
            "ci_upper": round(float(beta[j] + t_crit * se[j]), dp),
        }
        for j in range(1, k + 1)
    ]

    r_pass = check_regression_stats(
        n=n,
        k=k,
        r2=f"{r2:.{dp}f}",
        adj_r2=f"{adj_r2:.{dp}f}",
        f_stat=f"{f_val:.2f}",
        reported_p=_fmt_p(p_val, dp=3),
        coefficients=coefs,
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturb omnibus F -> FLAG
    r_flag = check_regression_stats(
        n=n,
        k=k,
        r2=f"{r2:.{dp}f}",
        adj_r2=f"{adj_r2:.{dp}f}",
        f_stat=f"{f_val * 2.5 + 5.0:.2f}",
        coefficients=coefs,
    )
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


def test_regression_stats_omnibus_p_inside_rounding_interval_regression():
    """Regression test: coarse 1-dp R^2 whose omnibus p interval straddles 0.05
    must PASS when true reported_p lies strictly inside [p_lo, p_hi].
    """
    # n=300, k=12, df_resid=287, true r2=0.068 -> true F=1.745, true p=0.057 -> Wait:
    # Check true r2=0.072 -> F = (0.072/12)/(0.928/287) = 1.8555, p = 0.0398.
    # Rounded to 1 dp: r2="0.1" (interval [0.05, 0.15]).
    # Endpoints give p_hi=0.242 (>0.05, decision flip), p_calc=0.0021 (<0.1x), p_lo=4e-6.
    # Yet true p=0.040 sits strictly inside [p_lo, p_hi]!
    r = check_regression_stats(n=300, k=12, r2="0.1", reported_p="0.040")
    assert r["consistent"] is True
    assert verdict_of(r) == "PASS"


# ── 9. Odds Ratio & Risk Ratio (55 cases) ─────────────────────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_odds_risk_ratio_ground_truth(seed: int):
    """Synthetic 2x2 count tables (including zero-cell cases) pass exact OR/RR/CI/p;
    perturbed OR or RR flags.
    """
    rng = np.random.default_rng(28_000 + seed)
    if seed % 11 == 0:
        # Plant a zero cell to exercise Haldane-Anscombe path
        a = 0
        b = int(rng.integers(10, 40))
        c = int(rng.integers(3, 25))
        d = int(rng.integers(10, 40))
    else:
        a = int(rng.integers(5, 60))
        b = int(rng.integers(5, 60))
        c = int(rng.integers(5, 60))
        d = int(rng.integers(5, 60))
    table = [[a, b], [c, d]]

    z_crit = float(sp.norm.ppf(0.975))
    if a == 0 or b == 0 or c == 0 or d == 0:
        ah, bh, ch, dh = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        or_v = (ah * dh) / (bh * ch)
        se_or = math.sqrt(1 / ah + 1 / bh + 1 / ch + 1 / dh)
    else:
        or_v = (a * d) / (b * c)
        se_or = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    or_ci = (
        round(math.exp(math.log(or_v) - z_crit * se_or), 2),
        round(math.exp(math.log(or_v) + z_crit * se_or), 2),
    )

    n1, n0 = a + b, c + d
    if a == 0 or c == 0:
        ar, n1r, cr, n0r = a + 0.5, n1 + 1.0, c + 0.5, n0 + 1.0
        rr_v = (ar / n1r) / (cr / n0r)
        se_rr = math.sqrt(1 / ar - 1 / n1r + 1 / cr - 1 / n0r)
    else:
        rr_v = (a / n1) / (c / n0)
        se_rr = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    rr_ci = (
        round(math.exp(math.log(rr_v) - z_crit * se_rr), 2),
        round(math.exp(math.log(rr_v) + z_crit * se_rr), 2),
    )

    p_fisher = float(sp.fisher_exact(table).pvalue)
    r_pass = check_odds_risk_ratio(
        table,
        reported_or=round(or_v, 2),
        reported_or_ci=or_ci,
        reported_rr=round(rr_v, 2),
        reported_rr_ci=rr_ci,
        reported_p=_fmt_p(p_fisher, dp=3),
    )
    assert r_pass["consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    r_flag = check_odds_risk_ratio(table, reported_or=round(or_v * 3.0 + 1.5, 2))
    assert r_flag["consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


# ── 10. Edge cases across all recompute checks ────────────────────────────────


def test_recompute_edge_cases():
    """Edge cases: n=1, n=2, zero variance, '< .001', one-tailed, negative stats,
    zero cells in 2x2 tables, and unbalanced two-way designs with n=1 cell.
    """
    # n = 1 -> UNDETERMINED
    assert verdict_of(check_ttest_paired(1.0, 0.5, 1, "0.05")) == "UNDETERMINED"
    assert verdict_of(check_ttest_independent(5.0, 1.0, 1, 4.0, 1.0, 10, "0.10")) == "UNDETERMINED"
    assert verdict_of(sample_size_from_t(2.0, "0.05", reported_n=1)) == "UNDETERMINED"
    assert verdict_of(check_anova_oneway([1.0, 2.0], [0.0, 0.0], [1, 1])) == "UNDETERMINED"
    assert verdict_of(check_correlation_stat("0.50", n=2)) == "UNDETERMINED"
    assert verdict_of(check_regression_stats(n=3, k=2, r2="0.50")) == "UNDETERMINED"

    # n = 2 -> valid computation
    assert verdict_of(check_ttest_paired(2.0, 1.0, 2, "0.217")) == "PASS"
    assert verdict_of(check_ttest_independent(5.0, 1.0, 2, 1.0, 1.0, 2, "0.057")) == "PASS"
    assert verdict_of(sample_size_from_t(1.0, "0.500", reported_n=2)) == "PASS"

    # Zero variance -> UNDETERMINED (never false FAIL)
    assert verdict_of(check_ttest_paired(1.0, 0.0, 20, "0.05")) == "UNDETERMINED"
    assert verdict_of(check_ttest_independent(5.0, 0.0, 10, 4.0, 0.0, 10, "0.05")) == "UNDETERMINED"
    assert verdict_of(check_anova_oneway([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [5, 5, 5])) == "UNDETERMINED"
    assert verdict_of(check_anova_twoway([[1, 2], [3, 4]], [[0, 0], [0, 0]], [[5, 5], [5, 5]])) == "UNDETERMINED"

    # p reported as "< .001", "> .05", "ns", and one-tailed in sample_size_from_t (regression)
    assert verdict_of(sample_size_from_t(6.0, "< .001", reported_n=25)) == "PASS"
    assert verdict_of(sample_size_from_t(0.5, "< .001", reported_n=25)) == "FLAG"
    assert verdict_of(sample_size_from_t(0.5, "ns", reported_n=25)) == "PASS"
    assert verdict_of(sample_size_from_t(0.5, "> .05", reported_n=25)) == "PASS"
    assert verdict_of(sample_size_from_t(2.5, "p = 0.022", reported_n=20)) == "PASS"
    assert verdict_of(sample_size_from_t(1.8, "0.041", reported_n=31, two_tailed=False)) == "PASS"
    assert verdict_of(sample_size_from_t(2.0, "not_a_p", reported_n=20)) == "UNDETERMINED"
    assert verdict_of(sample_size_from_t(2.0, "1.50", reported_n=20)) == "UNDETERMINED"

    # Negative statistics
    assert verdict_of(check_ttest_paired(-1.5, 3.0, 25, "0.020")) == "PASS"
    assert verdict_of(check_ttest_independent(8.5, 2.2, 30, 10.0, 2.0, 30, "0.008")) == "PASS"
    assert verdict_of(check_correlation_stat("-0.45", n=50, reported_t=-3.49, reported_p="0.001")) == "PASS"
    assert verdict_of(check_anova_oneway([1.0, 2.0], [1.0, 1.0], [10, 10], reported_f=-1.5)) == "FAIL"
    assert verdict_of(check_anova_twoway([[1, 2], [3, 4]], [[1, 1], [1, 1]], [[5, 5], [5, 5]], reported_f_a=-0.5)) == "FAIL"
    assert verdict_of(check_chi_squared([[10, 10], [10, 10]], reported_chi2=-1.0)) == "FAIL"
    assert verdict_of(check_regression_stats(n=50, k=2, r2="0.30", f_stat=-2.0)) == "FAIL"
    assert verdict_of(check_regression_stats(n=50, k=2, coefficients=[{"name": "x1", "beta": "1.0", "se": "-0.2"}])) == "FAIL"
    assert verdict_of(check_odds_risk_ratio([[10, 10], [10, 10]], reported_or=-1.0)) == "FAIL"
    assert verdict_of(check_odds_risk_ratio([[10, 10], [10, 10]], reported_rr=-0.5)) == "FAIL"

    # Zero cells in 2x2 tables
    assert verdict_of(check_chi_squared([[0, 0], [10, 10]])) == "UNDETERMINED"
    assert verdict_of(check_chi_squared([[0, 0], [0, 0]])) == "FAIL"
    assert verdict_of(check_odds_risk_ratio([[0, 20], [0, 20]])) == "PASS"
    assert verdict_of(check_odds_risk_ratio([[20, 0], [20, 0]])) == "PASS"
    assert verdict_of(check_odds_risk_ratio([[20, 0], [10, 10]])) == "PASS"
    assert verdict_of(check_odds_risk_ratio([[0, 0], [10, 10]])) == "UNDETERMINED"

    # Unbalanced 2x2 with one n=1 cell (still has df_error > 0)
    r_n1_cell = check_anova_twoway(
        [[10.0, 14.0], [16.0, 24.0]],
        [[0.0, 2.0], [2.0, 2.0]],
        [[1, 10], [10, 10]],
    )
    assert r_n1_cell["df_error"] == 27
    assert verdict_of(r_n1_cell) == "PASS"
