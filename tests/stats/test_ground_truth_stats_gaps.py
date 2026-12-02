"""Ground-truth-by-construction tests for the forensic statistics extensions:

  1. Truncation-only propagation in `grim`, `grimmer`, and `sprite`
  2. Cross-check grid: `check_correlation_stat` agrees with `check_reported_tests`
  3. `reported_t` / `reported_F` comparison on t-tests and ANOVA (including p < .001 saturation)
  4. Raw-data verification (`check_raw_rows`, `check_raw_data`, YAML/JSON loader, CLI `rawcheck`)
  5. Monte Carlo / permutation p-value floor (`check_permutation_p_floor`)
  6. Subgroup-to-overall aggregate consistency (`check_subgroup_aggregate`)
  7. Relative change claim verifier (`check_relative_change`, `parse_relative_change_claim`)
  8. Mean ± SD vs reported 95% CI consistency (`check_mean_sd_ci`)
  9. Mean/SD column-swap diagnostic across pre/post/change rows (`check_pre_post_column_swap`)
 10. Table mode, text mode, CSV mode, and CLI JSON report wiring

All fixtures are purely synthetic (fixed RNG seeds) or mathematical identities.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sp

from snifftest.cli import main as cli_main
from snifftest.stats import (
    check_anova_oneway,
    check_anova_twoway,
    check_correlation_stat,
    check_mean_sd_ci,
    check_permutation_p_floor,
    check_pre_post_column_swap,
    check_raw_data,
    check_raw_rows,
    check_relative_change,
    check_reported_tests,
    check_subgroup_aggregate,
    check_ttest_independent,
    check_ttest_paired,
    csv_to_table_spec,
    grim,
    grimmer,
    load_reported_spec,
    parse_relative_change_claim,
    run_table_checks,
    sprite,
    verdict_of,
)


def _trunc_str(val: float, dp: int = 2) -> str:
    """Truncate `val` toward zero to `dp` decimal places and format as string."""
    factor = 10 ** dp
    t = math.trunc(val * factor) / factor
    return f"{t:.{dp}f}"


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Truncation-only propagation: grim, grimmer, sprite (55 synthetic cases)
# ═══════════════════════════════════════════════════════════════════════════════


def _build_truncation_only_cases(count: int = 55):
    """Synthesize integer datasets on [1, 7] whose toward-zero truncated 2-dp
    mean is strictly unreachable under round-half rounding.
    """
    rng = np.random.default_rng(71_000)
    cases = []
    while len(cases) < count:
        n = int(rng.integers(6, 22))
        data = rng.integers(1, 8, size=n)
        m = float(np.mean(data))
        sd = float(np.std(data, ddof=1))
        m_trunc = _trunc_str(m, 2)
        m_round = f"{m:.2f}"
        sd_round = f"{sd:.2f}"
        if m_trunc == m_round:
            continue
        # Ensure m_trunc is genuinely truncation-only (not round-half consistent for another sum)
        g = grim(m_trunc, n=n, scale=1, dp=2, convention="both")
        if g["possible"] is True and g["round_half_consistent"] is False:
            cases.append((len(cases), n, m_trunc, m_round, sd_round))
    return cases


_TRUNC_CASES = _build_truncation_only_cases(55)


@pytest.mark.parametrize("case", _TRUNC_CASES, ids=lambda c: f"case_{c[0]}_n{c[1]}")
def test_truncation_only_propagates_grim_grimmer_sprite(case):
    _, n, m_trunc, m_round, sd_round = case

    # Truncated mean -> FLAG in grim, grimmer, sprite (with "truncation" in detail)
    r_grim = grim(m_trunc, n=n, scale=1, dp=2)
    assert verdict_of(r_grim) == "FLAG"
    assert "truncation" in r_grim["detail"].lower()

    r_grimmer = grimmer(m_trunc, sd_round, n=n, scale=1, dp_mean=2, dp_sd=2)
    assert r_grimmer["possible"] is True
    assert r_grimmer["truncation_only"] is True
    assert verdict_of(r_grimmer) == "FLAG"
    assert "truncation" in r_grimmer["detail"].lower()

    r_sprite = sprite(m_trunc, sd_round, n=n, lo=1, hi=7, max_iter=50_000, n_seeds=3)
    assert r_sprite["possible"] is True
    assert r_sprite["truncation_only"] is True
    assert verdict_of(r_sprite) == "FLAG"
    assert "truncation" in r_sprite["detail"].lower()

    # Honest round-half mean -> PASS in all three
    assert verdict_of(grim(m_round, n=n, scale=1, dp=2)) == "PASS"
    assert verdict_of(grimmer(m_round, sd_round, n=n, scale=1, dp_mean=2, dp_sd=2)) == "PASS"
    assert verdict_of(sprite(m_round, sd_round, n=n, lo=1, hi=7, max_iter=50_000, n_seeds=3)) == "PASS"

    # Strict convention="round" -> FAIL in all three
    assert verdict_of(grim(m_trunc, n=n, scale=1, dp=2, convention="round")) == "FAIL"
    assert verdict_of(grimmer(m_trunc, sd_round, n=n, scale=1, dp_mean=2, dp_sd=2, convention="round")) == "FAIL"
    assert verdict_of(sprite(m_trunc, sd_round, n=n, lo=1, hi=7, convention="round")) == "FAIL"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Cross-check grid: check_correlation_stat vs check_reported_tests (60+ cases)
# ═══════════════════════════════════════════════════════════════════════════════


def _build_corr_crosscheck_grid():
    """Grid spanning PASS (two-tailed, < .001, ns), FLAG (one-tailed-only,
    same-side reporting error), FAIL (decision flip, |r| > 1), and UNDETERMINED (p > 1).
    """
    grid = []
    # Exact constructed cases for 12 (r, n) pairs x 5 p-scenarios = 60 cases
    base_pairs = [
        ("0.35", 26),   # two-tailed p ~ 0.0797 (ns), one-tailed ~ 0.0399 (sig)
        ("-0.35", 26),
        ("0.45", 50),   # two-tailed p ~ 0.00103, one-tailed ~ 0.000515
        ("-0.45", 50),
        ("0.22", 60),   # two-tailed p ~ 0.091, one-tailed ~ 0.046
        ("0.52", 30),   # two-tailed p ~ 0.0032, one-tailed ~ 0.0016
        ("0.18", 80),   # two-tailed p ~ 0.110, one-tailed ~ 0.055
        ("0.60", 20),   # two-tailed p ~ 0.0052, one-tailed ~ 0.0026
        ("0.31", 40),   # two-tailed p ~ 0.0516, one-tailed ~ 0.0258
        ("0.75", 40),   # two-tailed p < .001
        ("0.05", 50),   # two-tailed p ~ 0.730, ns
        ("-0.28", 45),  # two-tailed p ~ 0.0625, one-tailed ~ 0.0312
    ]
    for r_str, n in base_pairs:
        df = n - 2
        r_v = float(r_str)
        t_v = r_v * math.sqrt(df / (1.0 - r_v ** 2))
        p_two = float(sp.t.sf(abs(t_v), df) * 2)
        p_one = p_two / 2.0

        # Scenario 1: honest two-tailed (exact or < .001)
        p_honest = "< .001" if p_two < 0.001 else f"{p_two:.3f}"
        grid.append((r_str, n, p_honest, "PASS"))

        # Scenario 2: one-tailed value (when distinct from two-tailed rounding box)
        if p_two >= 0.002:
            p_ot = f"{p_one:.4f}"
            grid.append((r_str, n, p_ot, "FLAG_ONETAILED"))
        else:
            grid.append((r_str, n, "< .001", "PASS"))

        # Scenario 3: clear decision flip across alpha = 0.05 (when rounding box doesn't straddle 0.05)
        r_lo_c = max(-0.999999, r_v - 0.005)
        r_hi_c = min(0.999999, r_v + 0.005)
        p_box = [
            float(sp.t.sf(abs(rv * math.sqrt(df / (1.0 - rv ** 2))), df) * 2)
            for rv in (r_lo_c, r_hi_c)
        ]
        if min(p_box) > 0.052:
            grid.append((r_str, n, "0.001", "FAIL"))
        elif max(p_box) < 0.048:
            grid.append((r_str, n, "0.450", "FAIL"))
        else:
            # Rounding box straddles alpha = 0.05 -> cannot prove decision flip, both return FLAG
            grid.append((r_str, n, "0.800", "FLAG"))

        # Scenario 4: same-side reporting error (far outside both, no decision flip)
        if p_two < 0.01:
            grid.append((r_str, n, "0.035", "FLAG"))
        elif p_two > 0.15:
            grid.append((r_str, n, "0.950", "FLAG"))
        else:
            grid.append((r_str, n, "0.850", "FLAG"))

        # Scenario 5: ns claim
        grid.append((r_str, n, "ns", "PASS" if p_two > 0.05 else "FAIL"))

    # Add structural FAIL (|r| > 1) and UNDETERMINED (p > 1)
    grid.append(("1.12", 50, "0.001", "FAIL"))
    grid.append(("-1.05", 30, "0.010", "FAIL"))
    grid.append(("0.45", 50, "1.25", "UNDETERMINED"))
    return grid


_CORR_GRID = _build_corr_crosscheck_grid()


@pytest.mark.parametrize("r_str,n,rep_p,expected_kind", _CORR_GRID)
def test_correlation_stat_agrees_with_check_reported_tests(r_str, n, rep_p, expected_kind):
    df = n - 2
    if rep_p == "ns":
        prose = f"r({df}) = {r_str}, ns."
    elif rep_p.startswith(("<", ">")):
        prose = f"r({df}) = {r_str}, p {rep_p}."
    else:
        prose = f"r({df}) = {r_str}, p = {rep_p}."

    text_rep = check_reported_tests(prose)
    assert len(text_rep["findings"]) == 1
    text_finding = text_rep["findings"][0]
    text_verdict = text_finding["verdict"]

    stat_res = check_correlation_stat(r_str, n, reported_p=rep_p)
    stat_verdict = verdict_of(stat_res)

    # Exact verdict agreement across the entire grid
    assert stat_verdict == text_verdict, (
        f"Disagreement for r={r_str}, n={n}, p={rep_p}: "
        f"stat={stat_verdict} ({stat_res['detail']}) vs text={text_verdict} ({text_finding['detail']})"
    )

    if expected_kind == "FLAG_ONETAILED":
        assert stat_verdict == "FLAG"
        assert "matches one-tailed" in stat_res["detail"]
        assert "matches one-tailed" in text_finding["detail"]
    elif expected_kind in ("PASS", "FAIL", "UNDETERMINED"):
        assert stat_verdict == expected_kind


# ═══════════════════════════════════════════════════════════════════════════════
# 3. reported_t / reported_F on t-tests and ANOVA (55 cases each, incl. p<.001)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_ttest_paired_reported_t_ground_truth(seed: int):
    """High-effect paired t-tests where p < .001 saturates: honest reported_t
    passes, perturbed reported_t flags even when reported_p='< .001' passes.
    """
    rng = np.random.default_rng(72_000 + seed)
    n = int(rng.integers(15, 90))
    # Half high-effect (p < .001 saturation), half moderate effect
    shift = float(rng.uniform(4.0, 9.0)) if seed % 2 == 0 else float(rng.uniform(-2.0, 2.0))
    if seed % 4 == 0:
        shift = -shift
    diff = rng.normal(loc=shift, scale=2.0, size=n)
    t_true, p_true = sp.ttest_1samp(diff, 0.0)
    t_true, p_true = float(t_true), float(p_true)

    m_str = f"{float(diff.mean()):.2f}"
    sd_str = f"{float(diff.std(ddof=1)):.2f}"
    p_str = "< .001" if p_true < 0.001 else f"{p_true:.3f}"
    t_str = f"{t_true:.2f}"

    r_pass = check_ttest_paired(m_str, sd_str, n, reported_p=p_str, reported_t=t_str)
    assert r_pass["plausible"] is True
    assert r_pass["t_consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Also works with reported_t alone (reported_p omitted)
    assert verdict_of(check_ttest_paired(m_str, sd_str, n, reported_t=t_str)) == "PASS"

    # Perturbed t while keeping reported_p="< .001" -> FLAG caught by reported_t!
    bad_t = f"{abs(t_true) + 3.5:.2f}"
    r_flag = check_ttest_paired(m_str, sd_str, n, reported_p=p_str, reported_t=bad_t)
    assert r_flag["plausible"] is False
    assert r_flag["t_consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


@pytest.mark.parametrize("seed", range(55))
def test_ttest_independent_reported_t_ground_truth(seed: int):
    """Independent t-test with reported_t (Welch & Student, including p<.001 saturation)."""
    rng = np.random.default_rng(73_000 + seed)
    n1 = int(rng.integers(12, 70))
    n2 = int(rng.integers(12, 70))
    shift = float(rng.uniform(4.0, 10.0)) if seed % 2 == 0 else float(rng.uniform(-2.5, 2.5))
    g1 = rng.normal(loc=10.0 + shift, scale=float(rng.uniform(1.5, 3.5)), size=n1)
    g2 = rng.normal(loc=10.0, scale=float(rng.uniform(1.5, 3.5)), size=n2)

    equal_var = seed % 2 == 0
    t_true, p_true = sp.ttest_ind(g1, g2, equal_var=equal_var)
    t_true, p_true = float(t_true), float(p_true)

    m1, s1 = f"{float(g1.mean()):.2f}", f"{float(g1.std(ddof=1)):.2f}"
    m2, s2 = f"{float(g2.mean()):.2f}", f"{float(g2.std(ddof=1)):.2f}"
    p_str = "< .001" if p_true < 0.001 else f"{p_true:.3f}"
    t_str = f"{t_true:.2f}"

    r_pass = check_ttest_independent(m1, s1, n1, m2, s2, n2, reported_p=p_str, reported_t=t_str)
    assert r_pass["plausible"] is True
    assert r_pass["t_consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturbed t even when p < .001 saturates -> FLAG
    bad_t = f"{max(abs(r_pass['t_calculated']), abs(r_pass['t_student'])) + 4.5:.2f}"
    r_flag = check_ttest_independent(m1, s1, n1, m2, s2, n2, reported_p=p_str, reported_t=bad_t)
    assert r_flag["plausible"] is False
    assert r_flag["t_consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


@pytest.mark.parametrize("seed", range(55))
def test_anova_oneway_reported_F_saturation_ground_truth(seed: int):
    """One-way ANOVA with `reported_F` alias and exact rounding-interval bounds."""
    rng = np.random.default_rng(74_000 + seed)
    k = int(rng.integers(3, 6))
    ns = [int(rng.integers(10, 40)) for _ in range(k)]
    step = float(rng.uniform(3.0, 6.0)) if seed % 2 == 0 else float(rng.uniform(0.3, 1.5))
    groups = [rng.normal(loc=10.0 + i * step, scale=2.0, size=ni) for i, ni in enumerate(ns)]
    f_true, p_true = sp.f_oneway(*groups)
    f_true, p_true = float(f_true), float(p_true)

    means = [f"{float(g.mean()):.2f}" for g in groups]
    sds = [f"{float(g.std(ddof=1)):.2f}" for g in groups]
    p_str = "< .001" if p_true < 0.001 else f"{p_true:.3f}"

    r_pass = check_anova_oneway(means, sds, ns, reported_F=f"{f_true:.2f}", reported_p=p_str)
    assert r_pass["consistent"] is True
    assert r_pass["f_consistent"] is True
    assert verdict_of(r_pass) == "PASS"

    # Perturbed F while p < .001 still passes -> caught by reported_F!
    bad_f = f"{f_true * 0.4 if f_true > 10 else f_true + 8.0:.2f}"
    r_flag = check_anova_oneway(means, sds, ns, reported_F=bad_f, reported_p=p_str)
    assert r_flag["consistent"] is False
    assert r_flag["f_consistent"] is False
    assert verdict_of(r_flag) == "FLAG"


def test_anova_twoway_reported_F_aliases():
    means = [[10.0, 14.0], [16.0, 24.0]]
    sds = [[2.0, 2.0], [2.0, 2.0]]
    ns = [[10, 10], [10, 10]]
    r_ok = check_anova_twoway(
        means, sds, ns, reported_F_a=160.0, reported_F_b=90.0, reported_F_ab=10.0
    )
    assert verdict_of(r_ok) == "PASS"
    r_bad = check_anova_twoway(
        means, sds, ns, reported_F_a=50.0, reported_p_a="< .001"
    )
    assert verdict_of(r_bad) == "FLAG"


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Raw-data verification + YAML parser + CLI rawcheck (55 synthetic datasets)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_raw_data_verification_ground_truth(seed: int):
    """Synthesize raw grouped observations -> exact summaries, Pearson/Spearman
    correlations, and independent/paired t-tests PASS; perturbed values FAIL.
    """
    rng = np.random.default_rng(75_000 + seed)
    n1 = int(rng.integers(12, 50))
    n2 = int(rng.integers(12, 50))
    x1 = rng.normal(loc=25.0, scale=4.0, size=n1)
    y1 = 0.6 * x1 + rng.normal(loc=5.0, scale=3.0, size=n1)
    x2 = rng.normal(loc=21.0, scale=3.5, size=n2)
    y2 = 0.4 * x2 + rng.normal(loc=8.0, scale=3.5, size=n2)

    rows = []
    for xv, yv in zip(x1, y1):
        rows.append({"arm": "Tx", "pre": f"{xv:.6f}", "post": f"{yv:.6f}"})
    for xv, yv in zip(x2, y2):
        rows.append({"arm": "Ctrl", "pre": f"{xv:.6f}", "post": f"{yv:.6f}"})

    all_x = np.concatenate([x1, x2])
    all_y = np.concatenate([y1, y2])
    r_p, p_p = sp.pearsonr(all_x, all_y)
    r_s, p_s = sp.spearmanr(all_x, all_y)
    t_ind, p_ind = sp.ttest_ind(x1, x2, equal_var=(seed % 2 == 0))
    t_rel, p_rel = sp.ttest_rel(y1, x1)

    reported_clean = {
        "group_col": "arm",
        "summaries": [
            {
                "column": "pre",
                "group": "Tx",
                "n": n1,
                "mean": f"{float(x1.mean()):.2f}",
                "sd": f"{float(x1.std(ddof=1)):.2f}",
                "se": f"{float(x1.std(ddof=1) / math.sqrt(n1)):.2f}",
            },
            {
                "column": "pre",
                "group": "Ctrl",
                "n": n2,
                "mean": f"{float(x2.mean()):.2f}",
                "sd": f"{float(x2.std(ddof=1)):.2f}",
                "se": f"{float(x2.std(ddof=1) / math.sqrt(n2)):.2f}",
            },
        ],
        "correlations": [
            {
                "x": "pre",
                "y": "post",
                "method": "pearson",
                "n": n1 + n2,
                "r": f"{float(r_p):.3f}",
                "p": "< .001" if float(p_p) < 0.001 else f"{float(p_p):.3f}",
            },
            {
                "x": "pre",
                "y": "post",
                "method": "spearman",
                "n": n1 + n2,
                "r": f"{float(r_s):.3f}",
                "p": "< .001" if float(p_s) < 0.001 else f"{float(p_s):.3f}",
            },
        ],
        "ttests": [
            {
                "kind": "independent",
                "column": "pre",
                "group1": "Tx",
                "group2": "Ctrl",
                "t": f"{float(t_ind):.2f}",
                "p": "< .001" if float(p_ind) < 0.001 else f"{float(p_ind):.3f}",
            },
            {
                "kind": "paired",
                "col1": "post",
                "col2": "pre",
                "group": "Tx",
                "t": f"{float(t_rel):.2f}",
                "p": "< .001" if float(p_rel) < 0.001 else f"{float(p_rel):.3f}",
            },
        ],
    }

    rep_ok = check_raw_rows(rows, reported_clean, source=f"synth_{seed}.csv")
    assert rep_ok["counts"]["PASS"] == 6
    assert rep_ok["counts"]["FAIL"] == 0
    assert rep_ok["dead_end"] is False

    # Perturb mean, r, and t -> FAIL
    reported_bad = {
        "group_col": "arm",
        "summaries": [
            {"column": "pre", "group": "Tx", "n": n1 + 5, "mean": f"{float(x1.mean()) + 3.5:.2f}"}
        ],
        "correlations": [
            {"x": "pre", "y": "post", "method": "pearson", "r": f"{max(-0.95, float(r_p) - 0.55):.3f}"}
        ],
        "ttests": [
            {
                "kind": "independent",
                "column": "pre",
                "group1": "Tx",
                "group2": "Ctrl",
                "t": f"{float(t_ind) + 5.0:.2f}",
            }
        ],
    }
    rep_bad = check_raw_rows(rows, reported_bad, source=f"synth_bad_{seed}.csv")
    assert rep_bad["counts"]["FAIL"] == 3
    assert rep_bad["dead_end"] is True


def test_rawcheck_yaml_parser_rescues_and_cli(tmp_path: Path, capsys):
    """End-to-end test of built-in YAML loader, ddof=0 & Spearman rescues, and
    `snifftest stats rawcheck data.csv reported.yaml` CLI.
    """
    rng = np.random.default_rng(75_999)
    a = rng.normal(15.0, 3.0, size=25)
    b = rng.normal(12.0, 2.5, size=25)
    y_a = 0.7 * a + rng.normal(0.0, 2.0, size=25)
    y_b = 0.7 * b + rng.normal(0.0, 2.0, size=25)

    csv_path = tmp_path / "deposit.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "score", "outcome"])
        for xv, yv in zip(a, y_a):
            w.writerow(["A", f"{xv:.6f}", f"{yv:.6f}"])
        for xv, yv in zip(b, y_b):
            w.writerow(["B", f"{xv:.6f}", f"{yv:.6f}"])

    all_x = np.concatenate([a, b])
    all_y = np.concatenate([y_a, y_b])
    r_p, p_p = sp.pearsonr(all_x, all_y)
    t_ab, p_ab = sp.ttest_ind(a, b, equal_var=False)

    yaml_clean = tmp_path / "reported_clean.yaml"
    yaml_clean.write_text(
        f"""# Synthetic deposited summary report
group_col: group
summaries:
  - column: score
    group: A
    n: 25
    mean: "{a.mean():.2f}"
    sd: "{a.std(ddof=1):.2f}"
    se: "{a.std(ddof=1) / math.sqrt(25):.2f}"
  - column: score
    group: B
    n: 25
    mean: "{b.mean():.2f}"
    sd: "{b.std(ddof=1):.2f}"
correlations:
  - x: score
    y: outcome
    method: pearson
    n: 50
    r: "{r_p:.3f}"
    p: "{'< .001' if p_p < 0.001 else f'{p_p:.3f}'}"
ttests:
  - kind: independent
    column: score
    group1: A
    group2: B
    t: "{t_ab:.2f}"
    p: "{'< .001' if p_ab < 0.001 else f'{p_ab:.3f}'}"
""",
        encoding="utf-8",
    )

    parsed_spec = load_reported_spec(yaml_clean)
    assert parsed_spec["group_col"] == "group"
    assert len(parsed_spec["summaries"]) == 2

    json_out = tmp_path / "raw_clean.json"
    rc = cli_main(["stats", "rawcheck", str(csv_path), str(yaml_clean), "--json-out", str(json_out), "--check"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "It stinks!" not in out
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["mode"] == "rawcheck"
    assert rep["dead_end"] is False
    assert rep["counts"]["PASS"] == 4

    # Defective YAML -> exit code 1 under --check and "It stinks!"
    yaml_bad = tmp_path / "reported_bad.yaml"
    yaml_bad.write_text(
        f"""group_col: group
summaries:
  - column: score
    group: A
    n: 30
    mean: "{a.mean() + 4.0:.2f}"
    sd: "{a.std(ddof=0):.2f}"
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, "-m", "snifftest.cli", "stats", "rawcheck", str(csv_path), str(yaml_bad), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "It stinks!" in proc.stdout

    # Soft rescue: ddof=0 SD alone -> FLAG (not FAIL)
    rep_ddof0 = check_raw_data(
        csv_path,
        {"summaries": [{"column": "score", "group": "A", "sd": f"{a.std(ddof=0):.4f}"}]},
    )
    assert rep_ddof0["counts"]["FLAG"] == 1
    assert rep_ddof0["counts"]["FAIL"] == 0
    assert "ddof=0" in rep_ddof0["findings"][0]["detail"]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Monte Carlo / permutation p-value floor (55 parametrised cases)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_permutation_p_floor_ground_truth(seed: int):
    """Exact permutation p-values `(b + 1) / (N_perm + 1)` (unadjusted,
    Bonferroni, Holm, BH) ALWAYS pass; values strictly below the floor FAIL.
    """
    rng = np.random.default_rng(76_000 + seed)
    n_perm = int(rng.choice([99, 199, 499, 999, 1000, 4999, 9999, 10000]))
    correction = ["none", "bonferroni", "holm", "bh"][seed % 4]
    n_tests = 1 if correction == "none" else int(rng.integers(2, 25))
    mult = n_tests if correction in ("bonferroni", "holm") else 1
    floor = min(1.0, mult / (n_perm + 1))

    # Achievable p: b in [0, n_perm]
    b = int(rng.integers(0, min(50, n_perm + 1)))
    p_ach = min(1.0, mult * (b + 1) / (n_perm + 1))
    r_pass = check_permutation_p_floor(
        f"{p_ach:.6f}", n_perm=n_perm, n_tests=n_tests, correction=correction
    )
    assert r_pass["possible"] is True
    assert verdict_of(r_pass) == "PASS"

    # Impossible p: strictly below floor (well beyond rounding half-ulp)
    p_imp = floor * 0.25
    r_fail = check_permutation_p_floor(
        f"{p_imp:.8f}", n_perm=n_perm, n_tests=n_tests, correction=correction
    )
    assert r_fail["possible"] is False
    assert verdict_of(r_fail) == "FAIL"

    # Strict inequality `< floor` (truncated downward so printed bound <= floor) is impossible
    floor_down = math.floor(floor * 1e8) / 1e8
    r_lt_fail = check_permutation_p_floor(
        f"< {floor_down:.8f}", n_perm=n_perm, n_tests=n_tests, correction=correction
    )
    assert r_lt_fail["possible"] is False
    assert verdict_of(r_lt_fail) == "FAIL"


def test_permutation_p_floor_edge_cases():
    # n_perm=1000: floor=1/1001=0.000999 -> p < 0.001 PASS, p = 0.000 FAIL, p = 0.00 PASS
    assert verdict_of(check_permutation_p_floor("< 0.001", n_perm=1000)) == "PASS"
    assert verdict_of(check_permutation_p_floor("0.000", n_perm=1000)) == "FAIL"
    assert verdict_of(check_permutation_p_floor("0.00", n_perm=1000)) == "PASS"
    assert verdict_of(check_permutation_p_floor(0.0, n_perm=1000)) == "FAIL"

    # n_perm=999: floor=1/1000=0.001 -> p < 0.001 FAIL, p <= 0.001 PASS
    assert verdict_of(check_permutation_p_floor("< 0.001", n_perm=999)) == "FAIL"
    assert verdict_of(check_permutation_p_floor("<= 0.001", n_perm=999)) == "PASS"

    # Holm/Bonferroni scaling: n_perm=999, 10 tests -> floor=0.01
    assert verdict_of(check_permutation_p_floor("0.005", n_perm=999, n_tests=10, correction="holm")) == "FAIL"
    assert verdict_of(check_permutation_p_floor("0.010", n_perm=999, n_tests=10, correction="holm")) == "PASS"

    # Invalid inputs -> UNDETERMINED
    assert verdict_of(check_permutation_p_floor("0.01", n_perm=0)) == "UNDETERMINED"
    assert verdict_of(check_permutation_p_floor("1.5", n_perm=1000)) == "UNDETERMINED"
    assert verdict_of(check_permutation_p_floor("ns", n_perm=1000)) == "PASS"


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Subgroup-to-overall aggregate consistency (55 parametrised cases)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_subgroup_aggregate_ground_truth(seed: int):
    """Exact subgroup means and weights ALWAYS pass both hull and weighted checks;
    out-of-hull and wrong-weighted values FAIL.
    """
    rng = np.random.default_rng(77_000 + seed)
    k = int(rng.integers(2, 7))
    ns = [int(rng.integers(5, 80)) for _ in range(k)]
    groups = [rng.normal(loc=float(rng.uniform(5.0, 50.0)), scale=4.0, size=ni) for ni in ns]
    all_vals = np.concatenate(groups)
    dp = 1 if seed % 2 == 0 else 2

    sub_strs = [f"{float(g.mean()):.{dp}f}" for g in groups]
    ov_str = f"{float(all_vals.mean()):.{dp}f}"

    # Unweighted convex hull -> PASS
    assert verdict_of(check_subgroup_aggregate(ov_str, sub_strs)) == "PASS"
    # Weighted with exact ns -> PASS
    assert verdict_of(check_subgroup_aggregate(ov_str, sub_strs, ns=ns)) == "PASS"
    # Weighted with rounded percentage weights -> PASS
    total_n = sum(ns)
    pct_weights = [f"{100.0 * ni / total_n:.1f}" for ni in ns]
    assert verdict_of(check_subgroup_aggregate(ov_str, sub_strs, weights=pct_weights)) == "PASS"

    # Outside convex hull -> FAIL both unweighted and weighted
    sub_floats = [float(s) for s in sub_strs]
    bad_hi = f"{max(sub_floats) + 1.5:.{dp}f}"
    bad_lo = f"{min(sub_floats) - 1.5:.{dp}f}"
    assert verdict_of(check_subgroup_aggregate(bad_hi, sub_strs)) == "FAIL"
    assert verdict_of(check_subgroup_aggregate(bad_lo, sub_strs, ns=ns)) == "FAIL"

    # Inside convex hull but far from exact weighted mean -> FAIL when ns given
    span = max(sub_floats) - min(sub_floats)
    if span > 3.0:
        wm = float(all_vals.mean())
        target_far = max(sub_floats) - 0.1 if abs(max(sub_floats) - wm) > abs(min(sub_floats) - wm) else min(sub_floats) + 0.1
        if abs(target_far - wm) > 1.0:
            assert verdict_of(check_subgroup_aggregate(f"{target_far:.{dp}f}", sub_strs)) == "PASS"
            assert verdict_of(check_subgroup_aggregate(f"{target_far:.{dp}f}", sub_strs, ns=ns)) == "FAIL"


def test_subgroup_aggregate_edge_cases():
    assert verdict_of(check_subgroup_aggregate("10.0", ["10.0"])) == "UNDETERMINED"
    assert verdict_of(check_subgroup_aggregate("10.0", ["8.0", "12.0"], weights=[-1, 5])) == "FAIL"
    assert verdict_of(check_subgroup_aggregate("10.0", ["8.0", "12.0"], weights=[0, 0])) == "UNDETERMINED"
    assert verdict_of(check_subgroup_aggregate("10.0", ["8.0", "12.0"], ns=[10, 10, 10])) == "UNDETERMINED"


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Relative change claim verifier (55 parametrised cases)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_relative_change_ground_truth(seed: int):
    """Exact relative change from rounded (before, after) passes point, approx,
    and range claims; perturbed or sign-flipped claims FAIL.
    """
    rng = np.random.default_rng(78_000 + seed)
    before = float(rng.uniform(15.0, 200.0))
    pct_true = float(rng.uniform(5.0, 45.0)) * (1.0 if seed % 2 == 0 else -1.0)
    after = before * (1.0 + pct_true / 100.0)

    b_str, a_str = f"{before:.2f}", f"{after:.2f}"
    word = "increase" if pct_true > 0 else "reduction"
    mag = abs(pct_true)

    # Exact point claim -> PASS
    assert verdict_of(check_relative_change(f"{mag:.1f}% {word}", b_str, a_str)) == "PASS"
    # Approximate claim -> PASS
    assert verdict_of(check_relative_change(f"~{round(mag)}% {word}", b_str, a_str)) == "PASS"
    # Range claim enclosing true change -> PASS
    lo_r, hi_r = max(1, math.floor(mag - 2.0)), math.ceil(mag + 2.0)
    assert verdict_of(check_relative_change(f"{lo_r}-{hi_r}% {word}", b_str, a_str)) == "PASS"

    # Opposite direction claim -> FAIL
    opp_word = "reduction" if pct_true > 0 else "increase"
    assert verdict_of(check_relative_change(f"{mag:.1f}% {opp_word}", b_str, a_str)) == "FAIL"

    # Blatantly wrong magnitude -> FAIL
    bad_mag = mag + 25.0
    assert verdict_of(check_relative_change(f"~{bad_mag:.0f}% {word}", b_str, a_str)) == "FAIL"


def test_relative_change_edge_cases_and_alt_denominator():
    # Multi-pair range check: gains of 8.0%, 9.0%, 7.5% inside "6-10%"
    pairs = [("100.0", "108.0"), ("50.0", "54.5"), ("80.0", "86.0")]
    assert verdict_of(check_relative_change("6-10%", pairs=pairs)) == "PASS"
    assert verdict_of(check_relative_change("20-25%", pairs=pairs)) == "FAIL"

    # Alternate denominator rescue: before=100, after=125 -> +25% of before, +20% of after
    r_alt = check_relative_change("20.0% increase", before="100.0", after="125.0")
    assert verdict_of(r_alt) == "FLAG"
    assert "alternate denominator" in r_alt["detail"]

    # Zero baseline -> UNDETERMINED; unparseable -> UNDETERMINED
    assert verdict_of(check_relative_change("20%", before="0.00", after="5.00")) == "UNDETERMINED"
    assert verdict_of(check_relative_change("not a pct", before="10.0", after="12.0")) == "UNDETERMINED"
    assert parse_relative_change_claim("6-10% reduction")["lo"] == -10.0


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Mean +/- SD vs reported 95% CI consistency (55 parametrised cases)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_mean_sd_ci_ground_truth_and_sd_as_ci(seed: int):
    """Honest t-CI and z-CI PASS (with and without n); [mean - SD, mean + SD]
    presented as a 95% CI FAILS (implied non-integer n).
    """
    rng = np.random.default_rng(79_000 + seed)
    n = int(rng.integers(10, 120))
    x = rng.normal(loc=float(rng.uniform(10.0, 80.0)), scale=float(rng.uniform(2.0, 10.0)), size=n)
    m = float(x.mean())
    sd = float(x.std(ddof=1))
    use_z = seed % 3 == 0
    crit = float(sp.norm.ppf(0.975)) if use_z else float(sp.t.ppf(0.975, n - 1))
    hw = crit * sd / math.sqrt(n)

    m_s, sd_s = f"{m:.2f}", f"{sd:.2f}"
    lo_s, hi_s = f"{m - hw:.2f}", f"{m + hw:.2f}"

    # Honest CI passes with n and without n
    assert verdict_of(check_mean_sd_ci(m_s, sd_s, lo_s, hi_s, n=n)) == "PASS"
    assert verdict_of(check_mean_sd_ci(m_s, sd_s, lo_s, hi_s)) == "PASS"

    # [mean - SD, mean + SD] reported as a 95% CI -> FAIL (both with n and without n!)
    sd_lo_s, sd_hi_s = f"{m - sd:.2f}", f"{m + sd:.2f}"
    r_with_n = check_mean_sd_ci(m_s, sd_s, sd_lo_s, sd_hi_s, n=n)
    assert r_with_n["sd_as_ci_detected"] is True
    assert verdict_of(r_with_n) == "FAIL"

    r_no_n = check_mean_sd_ci(m_s, sd_s, sd_lo_s, sd_hi_s)
    assert r_no_n["sd_as_ci_detected"] is True
    assert verdict_of(r_no_n) == "FAIL"
    assert "non-integer" in r_no_n["detail"].lower()

    # [mean - 1.96*SD, mean + 1.96*SD] (prediction/reference range) -> FAIL
    pred_lo_s, pred_hi_s = f"{m - 1.959964 * sd:.2f}", f"{m + 1.959964 * sd:.2f}"
    r_pred = check_mean_sd_ci(m_s, sd_s, pred_lo_s, pred_hi_s, n=n)
    assert r_pred["prediction_interval_as_ci"] is True
    assert verdict_of(r_pred) == "FAIL"


def test_mean_sd_ci_edge_cases():
    # Structural impossibilities -> FAIL
    assert verdict_of(check_mean_sd_ci("10.0", "-2.0", "8.0", "12.0", n=20)) == "FAIL"
    assert verdict_of(check_mean_sd_ci("10.0", "2.0", "12.0", "8.0", n=20)) == "FAIL"
    assert verdict_of(check_mean_sd_ci("15.0", "2.0", "8.0", "12.0", n=20)) == "FAIL"
    assert verdict_of(check_mean_sd_ci("10.0", "0.00", "9.50", "10.50", n=20)) == "FAIL"

    # General n mismatch (e.g. reported CI for n=10 when n=80) -> FLAG
    r_mis = check_mean_sd_ci("10.00", "3.00", "7.85", "12.15", n=80)
    assert verdict_of(r_mis) == "FLAG"

    # Asymmetric bootstrap-like CI without n -> FLAG (not false FAIL)
    r_asym = check_mean_sd_ci("10.00", "3.00", "8.50", "13.20")
    assert verdict_of(r_asym) == "FLAG"

    # Invalid n -> UNDETERMINED
    assert verdict_of(check_mean_sd_ci("10.0", "2.0", "9.0", "11.0", n=1)) == "UNDETERMINED"


# ═══════════════════════════════════════════════════════════════════════════════
# 9. Mean/SD column-swap diagnostic across pre/post/change rows (55 cases)
# ═══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("seed", range(55))
def test_pre_post_column_swap_ground_truth(seed: int):
    """Synthesize multi-row pre/post/change tables: clean rows PASS; swapped
    change mean/SD, baseline mean/SD, or SD-difference formula defects trigger
    ONE layout defect FLAG.
    """
    rng = np.random.default_rng(80_000 + seed)
    n_rows = int(rng.integers(3, 8))
    clean_rows = []
    for i in range(n_rows):
        n_obs = int(rng.integers(20, 60))
        pre = rng.normal(loc=float(rng.uniform(40.0, 90.0)), scale=float(rng.uniform(4.0, 10.0)), size=n_obs)
        delta = rng.normal(loc=float(rng.uniform(3.0, 12.0)) * (1 if i % 2 == 0 else -1), scale=float(rng.uniform(3.0, 7.0)), size=n_obs)
        post = pre + delta
        clean_rows.append(
            {
                "name": f"Outcome_{i + 1}",
                "baseline_mean": f"{pre.mean():.2f}",
                "baseline_sd": f"{pre.std(ddof=1):.2f}",
                "end_mean": f"{post.mean():.2f}",
                "end_sd": f"{post.std(ddof=1):.2f}",
                "change_mean": f"{delta.mean():.2f}",
                "change_sd": f"{delta.std(ddof=1):.2f}",
            }
        )

    # Clean table -> PASS, swap_detected=False
    r_clean = check_pre_post_column_swap(clean_rows)
    assert r_clean["swap_detected"] is False
    assert verdict_of(r_clean) == "PASS"

    # Plant defect variant based on seed % 3
    variant = seed % 3
    if variant == 0:
        # Swap change_mean and change_sd (printed change_sd == End - Baseline!)
        swapped = [
            {**r, "change_mean": r["change_sd"], "change_sd": r["change_mean"]}
            for r in clean_rows
        ]
        expected_pat = "change_mean_sd_swap"
    elif variant == 1:
        # Swap baseline_mean and baseline_sd
        swapped = [
            {**r, "baseline_mean": r["baseline_sd"], "baseline_sd": r["baseline_mean"]}
            for r in clean_rows
        ]
        expected_pat = "baseline_mean_sd_swap"
    else:
        # Formula drag bug: change_sd = end_sd - baseline_sd (frequently negative/impossible)
        swapped = [
            {
                **r,
                "change_sd": f"{float(r['end_sd']) - float(r['baseline_sd']):.2f}",
            }
            for r in clean_rows
        ]
        expected_pat = "change_sd_equals_sd_diff"

    r_swap = check_pre_post_column_swap(swapped)
    if r_swap["n_broken"] >= 2:
        assert r_swap["swap_detected"] is True
        assert r_swap["pattern"] == expected_pat
        assert verdict_of(r_swap) == "FLAG"


def test_pre_post_column_swap_suppresses_n_impossibilities_in_table_runner():
    """Verify `run_table_checks` emits ONE layout defect FLAG instead of 2N
    independent FAIL impossibilities when change mean/SD are swapped across rows.
    """
    swapped_rows = [
        {
            "name": f"Var_{i}",
            "baseline_mean": f"{50.0 + i * 5:.2f}",
            "baseline_sd": "5.00",
            "end_mean": f"{58.0 + i * 5:.2f}",
            "end_sd": "5.20",
            # Swapped: change_mean holds SD_change (3.50), change_sd holds End - Baseline (8.00)
            "change_mean": "3.50",
            "change_sd": "8.00",
        }
        for i in range(5)
    ]
    # Add one negative-delta row so change_sd would also fail negative-SD / correlation_bound
    swapped_rows.append(
        {
            "name": "Var_neg",
            "baseline_mean": "60.00",
            "baseline_sd": "4.00",
            "end_mean": "48.00",
            "end_sd": "4.20",
            "change_mean": "3.10",
            "change_sd": "-12.00",
        }
    )

    rep = run_table_checks({"pre_post_rows": swapped_rows}, source="swapped_table.json")
    swap_findings = [f for f in rep["findings"] if f["check"] == "check_pre_post_column_swap"]
    assert len(swap_findings) == 1
    assert swap_findings[0]["verdict"] == "FLAG"
    # No redundant per-row arithmetic or correlation_bound FAILs emitted!
    assert rep["counts"]["FAIL"] == 0
    assert rep["dead_end"] is False
    assert not any(f["check"] in ("check_change_arithmetic", "correlation_bound") for f in rep["findings"])


# ═══════════════════════════════════════════════════════════════════════════════
# 10. Full table-mode, CSV-mode, text-mode, and CLI JSON wiring
# ═══════════════════════════════════════════════════════════════════════════════


def test_all_new_checks_wired_into_table_text_csv_and_cli(tmp_path: Path, capsys):
    # 1. Table JSON spec with every new check wired
    spec = {
        "variables": [
            {
                "name": "Score",
                "overall": "15.00",
                "groups": [
                    {"name": "A", "n": 20, "mean": "12.00", "sd": "3.00", "ci_lower": "10.60", "ci_upper": "13.40"},
                    {"name": "B", "n": 20, "mean": "18.00", "sd": "3.00", "ci_lower": "16.60", "ci_upper": "19.40"},
                ],
            }
        ],
        "tests": [
            {
                "type": "ttest_paired",
                "target": "Paired t",
                "mean_change": "2.00",
                "sd_change": "4.00",
                "n": 25,
                "reported_t": "2.50",
                "reported_p": "0.020",
            },
            {
                "type": "ttest_independent",
                "target": "Indep t",
                "mean1": "10.00",
                "sd1": "2.00",
                "n1": 30,
                "mean2": "8.50",
                "sd2": "2.20",
                "n2": 30,
                "reported_t": "2.76",
                "reported_p": "0.008",
            },
            {
                "type": "anova_oneway",
                "target": "ANOVA F",
                "means": ["10.00", "14.00", "18.00"],
                "sds": ["2.00", "2.00", "2.00"],
                "ns": [15, 15, 15],
                "reported_F": "60.00",
                "reported_p": "< .001",
            },
            {
                "type": "permutation_p",
                "target": "Perm test",
                "reported_p": "0.001",
                "n_perm": 1000,
            },
        ],
        "aggregates": [
            {"name": "Subgroup check", "overall": "25.00", "subgroups": ["20.00", "30.00"], "ns": [10, 10]}
        ],
        "relative_changes": [
            {"name": "Gain claim", "claimed": "~24% increase", "before": "50.0", "after": "62.0"}
        ],
        "mean_sd_ci": [
            {"name": "CI check", "mean": "20.00", "sd": "4.00", "ci_lower": "18.35", "ci_upper": "21.65", "n": 25}
        ],
        "pre_post_rows": [
            {
                "name": "Row1",
                "baseline_mean": "10.0",
                "baseline_sd": "2.0",
                "end_mean": "12.5",
                "end_sd": "2.1",
                "change_mean": "2.5",
                "change_sd": "1.8",
            }
        ],
    }
    spec_path = tmp_path / "wired_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rc = cli_main(["stats", "check", str(spec_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    rep = json.loads(out)
    checks_seen = {f["check"] for f in rep["findings"]}
    assert {
        "check_ttest_paired",
        "check_ttest_independent",
        "check_anova_oneway",
        "check_permutation_p_floor",
        "check_subgroup_aggregate",
        "check_relative_change",
        "check_mean_sd_ci",
        "check_pre_post_column_swap",
    }.issubset(checks_seen)
    assert rep["counts"]["FAIL"] == 0
    assert rep["dead_end"] is False

    # 2. Text mode prose extraction for permutation floor, relative change, and mean±SD vs 95% CI
    prose = (
        "Using 1,000 permutations, p < 0.0001. "
        "Scores changed from 10.0 to 11.2 (a 24% increase). "
        "The estimate was mean = 20.00, SD = 4.00, 95% CI [16.00, 24.00], n = 25."
    )
    text_rep = check_reported_tests(prose, source="prose.txt")
    text_checks = {f["check"]: f["verdict"] for f in text_rep["findings"]}
    assert text_checks["check_permutation_p_floor"] == "FAIL"
    assert text_checks["check_relative_change"] == "FAIL"
    assert text_checks["check_mean_sd_ci"] == "FAIL"
    assert text_rep["dead_end"] is True

    # 3. CSV mode auto-detection for new columns (ci_lower/ci_upper, claimed_change, n_perm)
    csv_path = tmp_path / "summary_ext.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["variable", "group", "n", "mean", "sd", "ci_lower", "ci_upper", "before", "after", "claimed_change", "n_perm", "p"],
        )
        w.writeheader()
        w.writerow(
            {
                "variable": "MetricA",
                "group": "G1",
                "n": "25",
                "mean": "20.00",
                "sd": "4.00",
                "ci_lower": "16.00",
                "ci_upper": "24.00",
                "before": "10.0",
                "after": "11.2",
                "claimed_change": "24% increase",
                "n_perm": "999",
                "p": "< 0.001",
            }
        )
    csv_spec = csv_to_table_spec(csv_path)
    csv_rep = run_table_checks(csv_spec, source=str(csv_path))
    failed = {f["check"] for f in csv_rep["findings"] if f["verdict"] == "FAIL"}
    assert {"check_mean_sd_ci", "check_relative_change", "check_permutation_p_floor"}.issubset(failed)
