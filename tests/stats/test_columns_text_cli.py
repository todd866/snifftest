"""Tests for column-transform forensics, APA statcheck text extraction,
table-mode runner wiring, and the `snifftest stats check` CLI.
"""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from pathlib import Path

from snifftest.cli import main as cli_main
from snifftest.stats import (
    check_columns_csv,
    check_columns_rows,
    check_reported_tests,
    extract_reported_tests,
    run_table_checks,
    test_pair,
)


# ── Column-transform forensics ────────────────────────────────────────────────


def test_column_forensics_translate_scale_identical_degenerate_and_guards(tmp_path: Path):
    """Exact Fraction column-transform detection and guards."""
    # DEGENERATE short-circuits
    hits_deg = test_pair([Fraction(5)] * 10, [Fraction(3)] * 10)
    assert all(k == "DEGENERATE" for k, _ in hits_deg)

    # IDENTICAL
    base = [Fraction(i, 10) for i in range(1, 11)]
    assert test_pair(base, list(reversed(base)))[0][0] == "IDENTICAL"

    # TRANSLATE (permuted, n=10)
    shifted = [v + Fraction(6, 10) for v in reversed(base)]
    assert test_pair(shifted, base)[0][0] == "TRANSLATE"

    # SCALE (permuted, n=10)
    scaled = [v * Fraction(3, 2) for v in reversed(base)]
    assert test_pair(scaled, base)[0][0] == "SCALE"

    # Low-n guard (n=4 suppresses TRANSLATE/SCALE)
    small = [Fraction(1), Fraction(2), Fraction(3), Fraction(4)]
    assert test_pair([v + 1 for v in small], small) == []

    # CSV runner: skips shared panel index ('year') and catches exact translate
    csv_path = tmp_path / "groups.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "year", "metric_clean", "metric_shifted"])
        for i in range(10):
            w.writerow(["A", 2010 + i, f"{1.0 + i * 0.37:.2f}", f"{2.0 + i * 0.5:.2f}"])
        for i in range(10):
            w.writerow(["B", 2010 + i, f"{1.2 + i * 0.41 + (i % 3) * 0.1:.2f}", f"{2.6 + (9 - i) * 0.5:.2f}"])

    rep = check_columns_csv(csv_path, group_col="group")
    assert "year" in rep["skipped_shared_columns"]
    assert any(h["column"] == "metric_shifted" and h["kind"] == "TRANSLATE" for h in rep["hits"])
    assert not any(h["column"] == "metric_clean" for h in rep["hits"])


# ── APA statcheck text extraction (Nuijten et al. 2016) ───────────────────────


def test_statcheck_text_pass_flag_onetailed_and_decision_flip():
    """Nuijten et al. (2016) statcheck extraction & interval-safe p-checks."""
    prose = (
        "Group differences were significant, t(38) = 2.85, p = .007, "
        "confirmed by ANOVA, F(2, 57) = 4.50, p = .015, and chi2(1) = 5.40, p = .020. "
        "A second measure showed r(48) = .35, p = .013 and z = 2.10, p = .036. "
        # Decision error: t(30) = 1.10 gives p = 0.280, reported as p = .02 -> FAIL
        "However a misreported test read t(30) = 1.10, p = .02. "
        # One-tailed rescue: t(30) = 1.80 gives two-tailed p = 0.082, one-tailed p = 0.041 -> FLAG
        "An unstated directional test gave t(30) = 1.80, p = .041. "
        # Impossible correlation |r| > 1 -> FAIL
        "A typo produced r(20) = 1.15, p = .001."
    )
    extracted = extract_reported_tests(prose)
    assert len(extracted) == 8

    rep = check_reported_tests(prose, source="synthetic.txt")
    assert rep["counts"]["PASS"] == 5
    assert rep["counts"]["FLAG"] == 1
    assert rep["counts"]["FAIL"] == 2
    assert rep["dead_end"] is True


# ── Full table-mode runner wiring ─────────────────────────────────────────────


def test_run_table_checks_wires_all_reporting_and_new_checks():
    """Verify every check — including previously unwired effect_size_consistency,
    check_sd_se_confusion, check_frozen_sds, plus all new Phase 2 checks — runs
    through `run_table_checks`.
    """
    spec = {
        "scale": {"lo": 1, "hi": 7, "granularity": 1},
        "variables": [
            {
                "name": "ScoreA",
                "groups": [
                    {"name": "T", "n": 20, "mean": "4.00", "sd": "1.21"},
                    {"name": "C", "n": 20, "mean": "3.50", "sd": "1.10"},
                ],
                "baseline_p": 0.45,
            },
            {"name": "ScoreB", "groups": [], "baseline_p": 0.62},
            {"name": "ScoreC", "groups": [], "baseline_p": 0.28},
        ],
        "percentages": [{"name": "responder", "n": 20, "percentage": "45.0"}],
        "binary": [{"name": "flag_var", "n": 100, "mean": "0.50", "sd": "0.50"}],
        "effect_sizes": [
            {
                "name": "Primary d",
                "mean1": 12.0,
                "sd1": 4.0,
                "n1": 30,
                "mean2": 10.0,
                "sd2": 4.0,
                "n2": 30,
                "reported_d": 0.50,
            }
        ],
        "sd_se": [{"name": "Suspicious SE", "reported_sd": 1.0, "n": 40, "known_range": [0, 100]}],
        "frozen_sds": {
            "name": "Longitudinal SDs",
            "sds": [[2.5, 2.5, 2.5], [3.1, 3.1, 3.1]],
            "labels": ["Var1", "Var2"],
        },
        "pre_post": [{"name": "Delta", "sd_pre": "4.0", "sd_post": "4.0", "sd_change": "4.0"}],
        "changes": [{"name": "Diff", "baseline": "10.0", "end": "12.5", "reported_change": "2.5"}],
        "mean_median": [
            {
                "name": "SkewCheck",
                "mean": "50.0",
                "sd": "10.0",
                "median": "50.0",
                "q1": "43.0",
                "q3": "57.0",
                "n": 80,
            }
        ],
        "correlation_matrices": [
            {
                "name": "Table 3",
                "matrix": [
                    ["1.00", "0.40", "0.20"],
                    ["0.40", "1.00", "0.30"],
                    ["0.20", "0.30", "1.00"],
                ],
            }
        ],
        "tests": [
            {
                "type": "anova_twoway",
                "target": "2x2",
                "means": [[10.0, 14.0], [16.0, 24.0]],
                "sds": [[2.0, 2.0], [2.0, 2.0]],
                "ns": [[10, 10], [10, 10]],
                "reported_f_ab": 10.0,
            },
            {
                "type": "regression",
                "target": "Model 1",
                "n": 50,
                "k": 2,
                "r2": "0.360",
                "adj_r2": "0.333",
            },
            {
                "type": "correlation",
                "target": "r(48)",
                "r": "0.45",
                "n": 50,
                "reported_p": "0.001",
            },
            {
                "type": "odds_risk_ratio",
                "target": "2x2 OR",
                "table": [[20, 30], [10, 40]],
                "reported_or": 2.67,
            },
        ],
        "p_values": [f"0.{(i // 10) + 1}{i % 10}{i % 10}" for i in range(40)],
    }

    rep = run_table_checks(spec, source="full_spec.json")
    checks_seen = {f["check"] for f in rep["findings"]}
    expected_checks = {
        "grim",
        "grimmer",
        "quick_sd_check",
        "check_sd_se_confusion",
        "variance_ratio_test",
        "carlisle_stouffer_fisher",
        "grim_percentage",
        "debit",
        "effect_size_consistency",
        "check_frozen_sds",
        "correlation_bound",
        "check_change_arithmetic",
        "check_mean_median_consistency",
        "check_correlation_matrix_psd",
        "check_anova_twoway",
        "check_regression_stats",
        "check_correlation_stat",
        "check_odds_risk_ratio",
        "stalt",
    }
    assert expected_checks.issubset(checks_seen)
    assert rep["counts"]["FAIL"] == 0
    assert rep["dead_end"] is False


# ── CLI `snifftest stats check` ───────────────────────────────────────────────


def test_cli_stats_check_text_csv_json_and_it_stinks(tmp_path: Path, capsys):
    """Test `snifftest stats check` across text, summary CSV, and JSON modes,
    verifying JSON + Markdown output and the 'It stinks!' flourish on FAIL.
    """
    # 1. Text mode with a decision-flipping FAIL -> prints Markdown + JSON + "It stinks!"
    rc = cli_main(["stats", "check", "t(30) = 1.10, p = .02"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "| Verdict | Check | Target | Detail | Ref |" in out
    assert "It stinks!" in out
    assert '"dead_end": true' in out

    # --quiet suppresses "It stinks!"
    cli_main(["stats", "check", "t(30) = 1.10, p = .02", "--quiet"])
    out_q = capsys.readouterr().out
    assert "It stinks!" not in out_q

    # --check returns exit code 1 on FAIL
    rc_strict = cli_main(["stats", "check", "t(30) = 1.10, p = .02", "--check", "--json"])
    out_j = capsys.readouterr().out
    assert rc_strict == 1
    parsed = json.loads(out_j)
    assert parsed["dead_end"] is True
    assert parsed["counts"]["FAIL"] == 1

    # 2. Clean text -> NO "It stinks!"
    rc_clean = cli_main(["stats", "check", "t(38) = 2.85, p = .007"])
    out_clean = capsys.readouterr().out
    assert rc_clean == 0
    assert "It stinks!" not in out_clean
    assert '"dead_end": false' in out_clean

    # 3. Summary CSV with an impossible GRIM mean (5.19 at n=12)
    csv_file = tmp_path / "summary.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "group", "n", "mean", "sd", "granularity"])
        w.writerow(["ScaleX", "A", "12", "5.19", "1.00", "1"])

    json_out = tmp_path / "report.json"
    rc_csv = cli_main(["stats", "check", str(csv_file), "--json-out", str(json_out)])
    out_csv = capsys.readouterr().out
    assert rc_csv == 0
    assert "It stinks!" in out_csv
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["dead_end"] is True
    assert saved["counts"]["FAIL"] >= 1
