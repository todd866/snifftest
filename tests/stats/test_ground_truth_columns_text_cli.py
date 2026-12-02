"""Ground-truth, edge-case, and CLI end-to-end tests for columns, text statcheck,
and `snifftest stats check`.

Covers:
  - `snifftest.stats.columns`: `as_fraction`, `load_grouped_csv`, `extract_column`,
    `test_pair`, `spread`, `check_columns_rows`, `check_columns_csv`
  - `snifftest.stats.text`: `extract_reported_tests`, `recompute_p`,
    `parse_reported_p`, `reported_p_verdict`, `check_reported_tests`
  - `snifftest.cli`: end-to-end `snifftest stats check` on synthetic CSV, JSON,
    and APA text fixtures (both planted-impossibility and clean fixtures).
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sp

from snifftest.cli import main as cli_main
from snifftest.stats import (
    as_fraction,
    check_columns_csv,
    check_columns_rows,
    check_reported_tests,
    extract_column,
    extract_reported_tests,
    load_grouped_csv,
    parse_reported_p,
    recompute_p,
    reported_p_verdict,
    spread,
    test_pair,
)


# ── 1. Column-transform forensics ground truth (55 cases) ─────────────────────


@pytest.mark.parametrize("seed", range(55))
def test_columns_forensics_ground_truth(seed: int):
    """Independent noisy groups PASS; planted TRANSLATE, SCALE, IDENTICAL, and
    DEGENERATE transforms are detected exactly via Fraction arithmetic.
    """
    rng = np.random.default_rng(50_000 + seed)
    n = int(rng.integers(8, 22))
    dp = [0, 1, 2, 3][seed % 4]

    a_raw = np.round(rng.uniform(5.0, 50.0, size=n), dp)
    # Ensure non-degenerate
    if len(set(a_raw.tolist())) == 1:
        a_raw[0] += 1.0
    b_clean = np.round(rng.uniform(5.0, 50.0, size=n), dp)
    if len(set(b_clean.tolist())) == 1:
        b_clean[0] += 1.0

    a_frac = [as_fraction(f"{v:.{dp}f}") for v in a_raw]
    b_frac = [as_fraction(f"{v:.{dp}f}") for v in b_clean]
    assert all(v is not None for v in a_frac)

    # Verify exact spread matches numpy
    m_f, r_f, v_f = spread(a_frac)
    assert abs(float(m_f) - float(np.mean(a_raw))) < 1e-6
    assert abs(float(r_f) - float(np.ptp(a_raw))) < 1e-6
    assert abs(float(v_f) - float(np.var(a_raw, ddof=1))) < 1e-5

    # Clean pair -> no exact transform hit
    assert test_pair(a_frac, b_frac) == []

    # Planted transform selected deterministically by seed
    perm = rng.permutation(n)
    a_perm = [a_frac[i] for i in perm]
    kind_idx = seed % 4
    if kind_idx == 0:
        b_planted = [v + Fraction(7, 10) for v in a_perm]
        expected_kind = "TRANSLATE"
    elif kind_idx == 1:
        b_planted = [v * Fraction(3, 2) for v in a_perm]
        expected_kind = "SCALE"
    elif kind_idx == 2:
        b_planted = list(a_perm)
        expected_kind = "IDENTICAL"
    else:
        b_planted = [Fraction(10)] * n
        expected_kind = "DEGENERATE"

    hits = test_pair(b_planted, a_frac)
    assert any(k == expected_kind for k, _ in hits)

    # Full check_columns_rows with 3 groups (G1, G2, G3) and a shared panel index ('wave'):
    # 'wave' is identical across ALL 3 groups so Guard 1 skips it; 'planted' transforms
    # G1 vs G2 while G3 is independent, so IDENTICAL/TRANSLATE/SCALE/DEGENERATE are caught.
    c_clean = np.round(rng.uniform(55.0, 95.0, size=n), dp)
    if len(set(c_clean.tolist())) == 1:
        c_clean[0] += 1.0
    rows = []
    for i in range(n):
        rows.append(
            {
                "group": "G1",
                "wave": str(i + 1),
                "clean": f"{a_raw[i]:.{dp}f}",
                "planted": str(float(a_frac[i])) if dp == 0 else f"{float(a_frac[i]):.4f}",
            }
        )
    for i in range(n):
        rows.append(
            {
                "group": "G2",
                "wave": str(i + 1),
                "clean": f"{b_clean[i]:.{dp}f}",
                "planted": str(float(b_planted[i])) if dp == 0 else f"{float(b_planted[i]):.4f}",
            }
        )
    for i in range(n):
        rows.append(
            {
                "group": "G3",
                "wave": str(i + 1),
                "clean": f"{c_clean[i]:.{dp}f}",
                "planted": f"{c_clean[i]:.{dp}f}",
            }
        )
    rep = check_columns_rows(rows, group_col="group", source=f"seed_{seed}")
    assert "wave" in rep["skipped_shared_columns"]
    assert any(
        h["column"] == "planted" and h["kind"] == expected_kind for h in rep["hits"]
    )
    assert not any(h["column"] == "clean" for h in rep["hits"])


def test_columns_edge_cases(tmp_path: Path):
    """Edge cases: n=1, n=2, low-n guard (n=7), CSV loader errors, non-numeric columns."""
    assert test_pair([Fraction(1)], [Fraction(2)]) == []
    assert test_pair([Fraction(1), Fraction(1)], [Fraction(2), Fraction(3)])[0][0] == "DEGENERATE"
    # n = 7 < MIN_N_FOR_RELATION (8) suppresses TRANSLATE/SCALE
    seven = [Fraction(i) for i in range(1, 8)]
    assert test_pair([v + 5 for v in seven], seven) == []
    assert test_pair([v * 2 for v in seven], seven) == []
    # Empty rows -> empty report
    empty_rep = check_columns_rows([], group_col="group")
    assert empty_rep["findings"] == []

    # load_grouped_csv & extract_column
    p = tmp_path / "sample.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["grp", "label", "x"])
        for g in ("A", "B"):
            for i in range(4):
                w.writerow([g, f"row{i}", f"{i + 0.5:.1f}"])
    groups, numeric = load_grouped_csv(p, group_col="grp")
    assert set(groups) == {"A", "B"}
    assert numeric == ["x"]
    assert len(extract_column(groups["A"], "x")) == 4

    with pytest.raises(ValueError, match="no column"):
        load_grouped_csv(p, group_col="missing")


# ── 2. Text statcheck extraction ground truth (60 cases) ──────────────────────


@pytest.mark.parametrize("seed", range(60))
def test_statcheck_text_ground_truth(seed: int):
    """Generate raw data for t, F, chi2, r, and z, format as APA prose (1-3 dp),
    verify extraction + PASS, then perturb p to verify FLAG (same side) and FAIL (decision flip).
    """
    rng = np.random.default_rng(51_000 + seed)
    stat_kind = ["t", "F", "chi2", "r", "z"][seed % 5]
    dp = 2 if seed % 2 == 0 else 3

    if stat_kind == "t":
        n1 = int(rng.integers(12, 50))
        n2 = int(rng.integers(12, 50))
        shift = float(rng.uniform(-2.0, 2.0))
        g1 = rng.normal(shift, 2.0, size=n1)
        g2 = rng.normal(0.0, 2.0, size=n2)
        t_val, p_val = sp.ttest_ind(g1, g2, equal_var=True)
        df = n1 + n2 - 2
        val_str = f"{float(t_val):.{dp}f}"
        if seed % 10 == 0 and float(t_val) < 0:
            val_str = val_str.replace("-", "\u2212")  # unicode minus
        stat_str = f"t({df}) = {val_str}"
        p_true = float(p_val)
    elif stat_kind == "F":
        n_g = int(rng.integers(10, 30))
        groups = [rng.normal(i * float(rng.uniform(0.0, 1.2)), 2.0, size=n_g) for i in range(3)]
        f_val, p_val = sp.f_oneway(*groups)
        stat_str = f"F(2, {3 * n_g - 3}) = {float(f_val):.{dp}f}"
        p_true = float(p_val)
    elif stat_kind == "chi2":
        tbl = rng.integers(8, 50, size=(2, 2))
        chi2_val, p_val, df, _ = sp.chi2_contingency(tbl, correction=False)
        stat_str = f"chi2({df}) = {float(chi2_val):.{dp}f}"
        p_true = float(p_val)
    elif stat_kind == "r":
        n = int(rng.integers(15, 100))
        rho = float(rng.uniform(-0.75, 0.75))
        x = rng.normal(size=n)
        y = rho * x + math.sqrt(max(1e-6, 1.0 - rho ** 2)) * rng.normal(size=n)
        r_val, p_val = sp.pearsonr(x, y)
        stat_str = f"r({n - 2}) = {float(r_val):.{dp}f}"
        p_true = float(p_val)
    else:
        z_val = float(rng.uniform(-4.0, 4.0))
        p_true = float(sp.norm.sf(abs(z_val)) * 2)
        stat_str = f"z = {z_val:.{dp}f}"

    if p_true < 0.001:
        p_clause = "p < .001"
    elif seed % 7 == 0 and p_true > 0.08:
        p_clause = "ns"
    else:
        p_clause = f"p = {p_true:.3f}"

    clean_text = f"The synthetic analysis yielded {stat_str}, {p_clause}."
    exts = extract_reported_tests(clean_text)
    assert len(exts) == 1
    assert exts[0]["stat"] == stat_kind

    rep_pass = check_reported_tests(clean_text)
    assert rep_pass["counts"]["PASS"] == 1
    assert rep_pass["dead_end"] is False

    # Decision-flipping perturbation across alpha = 0.05 -> FAIL (unless p_true sits right on 0.05)
    if p_true < 0.02:
        flip_text = f"Misreported as {stat_str}, p = .450."
        rep_fail = check_reported_tests(flip_text)
        assert rep_fail["counts"]["FAIL"] == 1
        assert rep_fail["dead_end"] is True
    elif p_true > 0.15:
        flip_text = f"Misreported as {stat_str}, p = .001."
        rep_fail = check_reported_tests(flip_text)
        assert rep_fail["counts"]["FAIL"] == 1
        assert rep_fail["dead_end"] is True


def test_statcheck_edge_cases():
    """Edge cases: '< .001', '<=', '>=', one-tailed, negative stats, decimal Welch df,
    impossible |r|>=1, df=0, negative F/chi2, p outside [0, 1].
    """
    # Exact recompute_p & parse_reported_p checks
    assert abs(recompute_p("z", 1.95996398454) - 0.05) < 1e-6
    assert abs(recompute_p("z", -1.95996398454) - 0.05) < 1e-6
    assert parse_reported_p("< .001")[:2] == ("<", 0.001)
    assert parse_reported_p("p <= .05*")[:2] == ("<=", 0.05)
    assert parse_reported_p("n.s.")[:2] == ("ns", None)
    assert reported_p_verdict(0.0002, "< .001")["verdict"] == "PASS"
    assert reported_p_verdict(0.25, "< .001")["verdict"] == "FLAG"
    assert reported_p_verdict(float("nan"), "0.05")["verdict"] == "UNDETERMINED"

    # Decimal Welch df + <= / >= operators + unicode chi-squared
    prose_ok = (
        "Welch t(27.4) = -2.15, p = .041; "
        "exact bound t(30) = 2.50, p <= .05; "
        "non-sig t(30) = 1.20, p >= .10; "
        "unicode \u03c72(1, N = 80) = 6.63, p = .010."
    )
    rep_ok = check_reported_tests(prose_ok)
    assert rep_ok["counts"]["PASS"] == 4
    assert rep_ok["dead_end"] is False

    # One-tailed rescue -> FLAG (not FAIL)
    rep_ot = check_reported_tests("Directional t(30) = 1.80, p = .041.")
    assert rep_ot["counts"]["FLAG"] == 1
    assert rep_ot["dead_end"] is False

    # Same-side reporting error -> FLAG (not FAIL)
    rep_err = check_reported_tests("Wrong p: t(30) = 0.50, p = .200.")  # true p = 0.621
    assert rep_err["counts"]["FLAG"] == 1
    assert rep_err["dead_end"] is False

    # Hard impossibilities -> FAIL
    prose_imp = (
        "Bad r: r(20) = 1.05, p = .001. "
        "Zero df: t(0) = 2.00, p = .050. "
        "Neg F: F(2, 30) = -1.50, p = .200. "
        "Neg chi2: chi2(1) = -3.20, p = .070."
    )
    rep_imp = check_reported_tests(prose_imp)
    assert rep_imp["counts"]["FAIL"] == 4
    assert rep_imp["dead_end"] is True

    # Out-of-range reported p -> UNDETERMINED
    rep_oor = check_reported_tests("Typo p: t(20) = 2.00, p = 1.25.")
    assert rep_oor["counts"]["UNDETERMINED"] == 1


# ── 3. CLI end-to-end tests: planted defects vs clean fixtures ────────────────


def test_cli_e2e_planted_csv_fixture_and_clean_csv(tmp_path: Path, capsys):
    """End-to-end CLI test on a synthetic CSV fixture planting one hard impossibility
    of every CSV-supported kind (GRIM, GRIMMER, GRIM-percentage, DEBIT, change arithmetic,
    correlation bound, mean/median Hotelling-Solomons, negative SD) vs a clean CSV fixture.
    """
    bad_csv = tmp_path / "planted_bad.csv"
    headers = [
        "variable", "group", "n", "mean", "sd", "granularity", "binary",
        "percentage", "baseline", "end", "reported_change",
        "sd_pre", "sd_post", "sd_change", "median", "q1", "q3",
    ]
    with open(bad_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=headers)
        w.writeheader()
        # 1. GRIM fail (n=12, mean=5.19 impossible)
        w.writerow({"variable": "GrimVar", "group": "A", "n": "12", "mean": "5.19", "sd": "1.00", "granularity": "1"})
        # 2. GRIMMER fail (n=3, mean=5.00, SD=1.41 impossible under integer DP; wait convention='both'
        #    accepts truncation, so use SD=0.30 where sumsq in [75.18, 75.32] has no integer!)
        w.writerow({"variable": "GrimmerVar", "group": "A", "n": "3", "mean": "5.00", "sd": "0.30", "granularity": "1"})
        # 3. GRIM-percentage fail (40.0% of 26 = 10.4 -> impossible)
        w.writerow({"variable": "PctVar", "group": "A", "n": "26", "percentage": "40.0"})
        # 4. DEBIT binary fail (n=100, mean=0.50, SD=0.40 impossible)
        w.writerow({"variable": "BinVar", "group": "A", "n": "100", "mean": "0.50", "sd": "0.40", "binary": "true"})
        # 5. Change arithmetic fail (15.5 - 20.0 = -4.5, reported -10.0)
        w.writerow({"variable": "ChgVar", "group": "A", "baseline": "20.0", "end": "15.5", "reported_change": "-10.0"})
        # 6. Correlation bound fail (sd_pre=1.00, sd_post=3.00 -> sd_change must be in [2, 4], 0.50 impossible)
        w.writerow({"variable": "CorrVar", "group": "A", "sd_pre": "1.00", "sd_post": "3.00", "sd_change": "0.50"})
        # 7. Mean/Median Hotelling-Solomons fail (|65 - 50| = 15 > SD=5)
        w.writerow({"variable": "MedVar", "group": "A", "n": "50", "mean": "65.0", "sd": "5.0", "median": "50.0", "q1": "47.0", "q3": "53.0"})
        # 8. Negative SD fail
        w.writerow({"variable": "NegSdVar", "group": "A", "n": "20", "mean": "5.00", "sd": "-1.50"})

    json_out = tmp_path / "bad_csv_report.json"
    proc = subprocess.run(
        [sys.executable, "-m", "snifftest.cli", "stats", "check", str(bad_csv), "--json-out", str(json_out), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "It stinks!" in proc.stdout
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["dead_end"] is True

    failed_checks = {f["check"] for f in report["findings"] if f["verdict"] == "FAIL"}
    expected_failed = {
        "grim",
        "grimmer",
        "grim_percentage",
        "debit",
        "check_change_arithmetic",
        "correlation_bound",
        "check_mean_median_consistency",
        "check_sd_positive",
    }
    assert expected_failed.issubset(failed_checks)

    # Clean CSV fixture -> PASS, NO "It stinks!", exit code 0 under --check
    clean_csv = tmp_path / "clean.csv"
    with open(clean_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=headers)
        w.writeheader()
        w.writerow({"variable": "GrimVar", "group": "A", "n": "12", "mean": "5.17", "sd": "1.19", "granularity": "1"})
        w.writerow({"variable": "PctVar", "group": "A", "n": "26", "percentage": "38.5"})
        w.writerow({"variable": "BinVar", "group": "A", "n": "100", "mean": "0.50", "sd": "0.50", "binary": "true"})
        w.writerow({"variable": "ChgVar", "group": "A", "baseline": "20.0", "end": "15.5", "reported_change": "-4.5"})
        w.writerow({"variable": "CorrVar", "group": "A", "sd_pre": "4.00", "sd_post": "4.00", "sd_change": "4.00"})
        w.writerow({"variable": "MedVar", "group": "A", "n": "50", "mean": "50.0", "sd": "10.0", "median": "50.0", "q1": "43.0", "q3": "57.0"})

    clean_out = tmp_path / "clean_csv_report.json"
    rc_clean = cli_main(
        ["stats", "check", str(clean_csv), "--json-out", str(clean_out), "--check"]
    )
    out_clean = capsys.readouterr().out
    assert rc_clean == 0
    assert "It stinks!" not in out_clean
    clean_report = json.loads(clean_out.read_text(encoding="utf-8"))
    assert clean_report["dead_end"] is False
    assert clean_report["counts"]["FAIL"] == 0


def test_cli_e2e_planted_json_and_text_fixtures(tmp_path: Path, capsys):
    """End-to-end CLI test on a synthetic JSON table spec (covering PSD, regression,
    correlation, 2x2 OR, ANOVA, contingency marginals) and an APA text fixture.
    """
    bad_spec = {
        "scale": {"lo": 1, "hi": 7, "granularity": 1},
        "variables": [
            {"name": "Scale1", "groups": [{"name": "T", "n": 12, "mean": "5.19", "sd": "5.50"}]},
        ],
        "percentages": [{"name": "Resp", "n": 26, "percentage": "40.0"}],
        "binary": [{"name": "Flag", "n": 100, "mean": "0.50", "sd": "0.40"}],
        "changes": [{"name": "Delta", "baseline": "10.0", "end": "12.0", "reported_change": "5.0"}],
        "pre_post": [{"name": "CorrBnd", "sd_pre": "1.0", "sd_post": "3.0", "sd_change": "0.5"}],
        "mean_median": [{"name": "HS", "mean": "65.0", "sd": "5.0", "median": "50.0", "q1": "47.0", "q3": "53.0", "n": 50}],
        "contingency_tables": [{"name": "Tab1", "row_totals": [20, 30], "col_totals": [25, 20], "reported_total": 50}],
        "correlation_matrices": [
            {
                "name": "BadCorrMat",
                "matrix": [
                    ["1.00", "0.90", "0.90"],
                    ["0.90", "1.00", "-0.90"],
                    ["0.90", "-0.90", "1.00"],
                ],
            }
        ],
        "tests": [
            {"type": "regression", "target": "Reg1", "n": 50, "k": 2, "r2": "0.40", "adj_r2": "0.55"},
            {"type": "correlation", "target": "Corr1", "r": "1.12", "n": 40, "reported_p": "0.001"},
            {"type": "odds_risk_ratio", "target": "OR1", "table": [[20, 30], [10, 40]], "reported_or": 2.67, "reported_or_ci": [3.5, 5.0]},
            {"type": "anova_twoway", "target": "TwoWay1", "means": [[10, 12], [14, 16]], "sds": [[2, 2], [2, 2]], "ns": [[10, 10], [10, 10]], "reported_f_a": -1.0},
            {"type": "anova_oneway", "target": "OneWay1", "means": [10, 12], "sds": [2, 2], "ns": [10, 10], "reported_f": -2.0},
            {"type": "chi_squared", "target": "Chi1", "table": [[20, 10], [10, 20]], "reported_chi2": -1.5},
        ],
    }
    bad_json = tmp_path / "planted_bad.json"
    bad_json.write_text(json.dumps(bad_spec), encoding="utf-8")
    out_json = tmp_path / "planted_bad_out.json"

    rc = cli_main(["stats", "check", str(bad_json), "--json-out", str(out_json), "--check"])
    stdout = capsys.readouterr().out
    assert rc == 1
    assert "It stinks!" in stdout
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["dead_end"] is True
    failed_checks = {f["check"] for f in rep["findings"] if f["verdict"] == "FAIL"}
    assert {
        "grim",
        "quick_sd_check",
        "grim_percentage",
        "debit",
        "check_change_arithmetic",
        "correlation_bound",
        "check_mean_median_consistency",
        "check_contingency_table",
        "check_correlation_matrix_psd",
        "check_regression_stats",
        "check_correlation_stat",
        "check_odds_risk_ratio",
        "check_anova_twoway",
        "check_anova_oneway",
        "check_chi_squared",
    }.issubset(failed_checks)

    # Planted APA text file with impossible & decision-flipping tests -> "It stinks!"
    bad_txt = tmp_path / "manuscript_bad.txt"
    bad_txt.write_text(
        "Study 1: t(30) = 1.10, p = .020; F(2, 57) = 0.50, p = .010; "
        "chi2(1) = 0.40, p = .005; r(25) = 1.15, p = .001; z = 0.50, p = .010.\n",
        encoding="utf-8",
    )
    txt_out = tmp_path / "manuscript_bad_out.json"
    rc_txt = cli_main(["stats", "check", str(bad_txt), "--json-out", str(txt_out), "--check"])
    stdout_txt = capsys.readouterr().out
    assert rc_txt == 1
    assert "It stinks!" in stdout_txt
    rep_txt = json.loads(txt_out.read_text(encoding="utf-8"))
    assert rep_txt["dead_end"] is True
    assert rep_txt["counts"]["FAIL"] == 5

    # Clean APA text file -> NO "It stinks!", exit 0
    clean_txt = tmp_path / "manuscript_clean.txt"
    clean_txt.write_text(
        "Study 1: t(38) = 2.85, p = .007; F(2, 57) = 4.50, p = .015; "
        "chi2(1) = 5.40, p = .020; r(48) = .35, p = .013; z = 2.10, p = .036.\n",
        encoding="utf-8",
    )
    rc_clean = cli_main(["stats", "check", str(clean_txt), "--check"])
    stdout_clean = capsys.readouterr().out
    assert rc_clean == 0
    assert "It stinks!" not in stdout_clean
    assert '"dead_end": false' in stdout_clean
