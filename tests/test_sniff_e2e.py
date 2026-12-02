"""End-to-end offline tests for `snifftest sniff` on the synthetic example and clean variants."""

from __future__ import annotations

import json
from pathlib import Path

from snifftest.cli import main as cli_main
from snifftest.pc import CARGO_TOML, LAKEFILE_TOML, LEAN_TOOLCHAIN, STARTER_RUST
from snifftest.pc.tool import check_toolchains

# Without lake/cargo (e.g. the Python-only CI jobs) the pc stage can only lint, so it FLAGs.
HAVE_TOOLCHAINS = all(check_toolchains().values())
PC_OK = "PASS" if HAVE_TOOLCHAINS else "FLAG"

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "01_synthetic__adaptive_margin_scoring"
REFS_FIXTURE = EXAMPLE_DIR / "fixtures" / "refs_recorded.json"
PA_FIXTURE = EXAMPLE_DIR / "fixtures" / "prior_art_recorded.json"


def test_sniff_example_reports_all_planted_defects_and_stinks(capsys, tmp_path):
    out_md = tmp_path / "report.md"
    rc = cli_main(
        [
            "sniff",
            str(EXAMPLE_DIR),
            "--refs-fixtures",
            str(REFS_FIXTURE),
            "--prior-art-fixtures",
            str(PA_FIXTURE),
            "--out",
            str(out_md),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "It stinks!" in out

    # Stage table present with all 4 stages in order
    assert "| 1. refs |" in out
    assert "| 2. stats |" in out
    assert "| 3. prior-art |" in out
    assert "| 4. pc |" in out

    # Defect 1: Stats — GRIM-impossible mean (11.43, n=22) and statcheck t(48)=1.62, p=0.012
    assert "grim" in out
    assert "11.43" in out
    assert "p_recalculation" in out
    assert "t(48) = 1.62" in out

    # Defect 2: Refs — fabricated DOI_DEAD 10.9999/synth.2025.00404 + prior-art Platt/temp scaling
    assert "DOI_DEAD" in out
    assert "10.9999/synth.2025.00404" in out
    assert "On Calibration of Modern Neural Networks" in out
    assert "Probabilistic Outputs for Support Vector Machines" in out

    # Defect 3 & 5: Parallel construction — known_subsumed + Lean/Rust equivalence & ECE witness
    assert "known_subsumed" in out

    # Defect 4: Table 1 arithmetic / N=210 vs 200 mismatch
    assert "check_contingency_table" in out
    assert "200" in out and "210" in out

    # Both --out files written
    out_json = out_md.with_suffix(".json")
    assert out_md.is_file()
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == "snifftest-sniff/1"
    assert payload["overall_status"] == "FAIL"
    assert payload["stinks"] is True
    assert [s["name"] for s in payload["stages"]] == ["refs", "stats", "prior-art", "pc"]
    assert payload["stages"][0]["status"] == "FAIL"
    assert payload["stages"][0]["pass"] == 3
    assert payload["stages"][0]["fail"] == 1
    assert payload["stages"][1]["status"] == "FAIL"
    assert payload["stages"][1]["fail"] == 3
    assert payload["stages"][2]["status"] == "FLAG"
    assert payload["stages"][3]["status"] == PC_OK
    if HAVE_TOOLCHAINS:
        assert payload["stages"][3]["details"]["triage_verdict"] == "known_subsumed"
        assert payload["stages"][3]["details"]["lean_theorems"] == 8
        assert payload["stages"][3]["details"]["rust_tests"] == 4


def test_sniff_quiet_and_json_suppress_it_stinks(capsys):
    rc_q = cli_main(
        [
            "sniff",
            str(EXAMPLE_DIR),
            "--refs-fixtures",
            str(REFS_FIXTURE),
            "--prior-art-fixtures",
            str(PA_FIXTURE),
            "--quiet",
        ]
    )
    out_q = capsys.readouterr().out
    assert rc_q == 1
    assert "It stinks!" not in out_q

    rc_j = cli_main(
        [
            "sniff",
            str(EXAMPLE_DIR),
            "--refs-fixtures",
            str(REFS_FIXTURE),
            "--prior-art-fixtures",
            str(PA_FIXTURE),
            "--json",
        ]
    )
    out_j = capsys.readouterr().out
    assert rc_j == 1
    assert "It stinks!" not in out_j
    parsed = json.loads(out_j)
    assert parsed["stinks"] is True


def test_sniff_default_offline_skips_network_stages(capsys):
    rc = cli_main(["sniff", str(EXAMPLE_DIR), "--json"])
    out = capsys.readouterr().out
    assert rc == 1  # stats stage still runs offline and FAILs
    parsed = json.loads(out)
    assert parsed["mode"] == "offline"
    assert parsed["stages"][0]["status"] == "SKIPPED"
    assert "offline" in parsed["stages"][0]["summary"]
    assert parsed["stages"][1]["status"] == "FAIL"
    assert parsed["stages"][2]["status"] == "SKIPPED"
    assert "offline" in parsed["stages"][2]["summary"]
    assert parsed["stages"][3]["status"] == PC_OK


def test_sniff_clean_synthetic_variant_passes_without_stink(tmp_path, capsys):
    clean_dir = tmp_path / "clean_synthetic_case"
    (clean_dir / "tables").mkdir(parents=True)
    (clean_dir / "manuscript.md").write_text(
        "# Clean Synthetic Study\n\n"
        "The group difference was significant, t(48) = 2.68, p = 0.010.\n",
        encoding="utf-8",
    )
    (clean_dir / "references.txt").write_text(
        "[1] Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. "
        "Proceedings of the 22nd International Conference on Machine Learning, 625-632. doi:10.1145/1102351.1102430\n"
        "[2] Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. "
        "Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 694-699. doi:10.1145/775047.775151\n",
        encoding="utf-8",
    )
    # 11.50 * 22 = 253 (valid integer sum), contingency totals match 200 == 200
    (clean_dir / "stats.yaml").write_text(
        "variables:\n"
        "  - name: 'Symptom score (0-20)'\n"
        "    granularity: 1\n"
        "    lo: 0\n"
        "    hi: 20\n"
        "    groups:\n"
        "      - name: 'Pilot'\n"
        "        n: 22\n"
        "        mean: '11.50'\n"
        "contingency_tables:\n"
        "  - name: 'Cohort confusion matrix'\n"
        "    row_totals: [60, 140]\n"
        "    col_totals: [70, 130]\n"
        "    reported_total: 200\n",
        encoding="utf-8",
    )
    # Minimal valid parallel_construction with real_kernel verdict
    pc_dir = clean_dir / "parallel_construction"
    (pc_dir / "lean").mkdir(parents=True)
    (pc_dir / "rust" / "src").mkdir(parents=True)
    (pc_dir / "lean" / "lean-toolchain").write_text(LEAN_TOOLCHAIN, encoding="utf-8")
    (pc_dir / "lean" / "lakefile.toml").write_text(LAKEFILE_TOML, encoding="utf-8")
    (pc_dir / "lean" / "ParallelConstruction.lean").write_text(
        "theorem add_zero_id (n : Nat) : n + 0 = n := by omega\n", encoding="utf-8"
    )
    (pc_dir / "rust" / "Cargo.toml").write_text(CARGO_TOML, encoding="utf-8")
    (pc_dir / "rust" / "src" / "main.rs").write_text(STARTER_RUST, encoding="utf-8")
    (pc_dir / "results.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(
        "---\n"
        "folder: clean_synthetic_case\n"
        "triage_verdict: real_kernel\n"
        "lean_theorems: 1\n"
        "rust_tests: 1\n"
        'kernel_summary: "Clean synthetic identity holds."\n'
        'next_action: "None."\n'
        "---\n\n"
        "## Known-method equivalence\n\n"
        "None found: checked synthetic identity against baseline transforms.\n",
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "sniff",
            str(clean_dir),
            "--refs-fixtures",
            str(REFS_FIXTURE),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "It stinks!" not in out
    assert "| 1. refs | Reference & retraction check | **PASS** |" in out
    assert "| 2. stats | Text + table + column forensics | **PASS** |" in out
    assert f"| 4. pc | Lean 4 / Rust construction | **{PC_OK}** |" in out


def test_sniff_dead_end_verdict_triggers_fail_and_stinks(tmp_path, capsys):
    case_dir = tmp_path / "dead_end_case"
    pc_dir = case_dir / "parallel_construction"
    (pc_dir / "lean").mkdir(parents=True)
    (pc_dir / "rust" / "src").mkdir(parents=True)
    (pc_dir / "lean" / "lean-toolchain").write_text(LEAN_TOOLCHAIN, encoding="utf-8")
    (pc_dir / "lean" / "lakefile.toml").write_text(LAKEFILE_TOML, encoding="utf-8")
    (pc_dir / "lean" / "ParallelConstruction.lean").write_text(
        "theorem add_zero_id (n : Nat) : n + 0 = n := by omega\n", encoding="utf-8"
    )
    (pc_dir / "rust" / "Cargo.toml").write_text(CARGO_TOML, encoding="utf-8")
    (pc_dir / "rust" / "src" / "main.rs").write_text(STARTER_RUST, encoding="utf-8")
    (pc_dir / "results.json").write_text('{"status": "dead_end"}\n', encoding="utf-8")
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(
        "---\n"
        "folder: dead_end_case\n"
        "triage_verdict: dead_end\n"
        "lean_theorems: 1\n"
        "rust_tests: 1\n"
        'kernel_summary: "Core hypothesis collapses."\n'
        'next_action: "Archive."\n'
        "---\n\n"
        "## Known-method equivalence\n\n"
        "None found: core claim is vacuous.\n",
        encoding="utf-8",
    )

    rc = cli_main(["sniff", str(case_dir)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "It stinks!" in out


def test_sniff_missing_directory_returns_usage_error(tmp_path, capsys):
    rc = cli_main(["sniff", str(tmp_path / "does_not_exist")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "not found" in err.lower()
