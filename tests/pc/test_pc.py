"""Tests for Pillar 1 (`snifftest.pc`): static lint, strict/lenient modes, scaffold, prompt, build/verify."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from snifftest.cli import main as cli_main
from snifftest.pc import (
    CARGO_TOML,
    LAKEFILE_TOML,
    LEAN_TOOLCHAIN,
    STARTER_RUST,
    analyze_lean_source,
    build_pc,
    check_toolchains,
    generate_prompt_text,
    has_known_method_equivalence,
    lint_one,
    resolve_pc_dir,
    scaffold_pc,
    tool_env,
    verify_one,
)

VALID_ASSEMBLY = """---
folder: synthetic_case
triage_verdict: narrower_theorem
lean_theorems: 1
rust_tests: 1
kernel_summary: "Synthetic test construction."
next_action: "Keep narrowed hypothesis."
---

# Claim Assembly

## Known-method equivalence

None found: checked Eq. 1 scaling rule against Platt scaling and isotonic regression.
"""


def _make_pc_dir(
    root: Path,
    *,
    lean_code: str,
    assembly_md: str = VALID_ASSEMBLY,
    lakefile: str = LAKEFILE_TOML,
    cargo_toml: str = CARGO_TOML,
    rust_code: str = STARTER_RUST,
    write_results: bool = False,
) -> Path:
    pc_dir = root / "parallel_construction"
    (pc_dir / "lean").mkdir(parents=True)
    (pc_dir / "rust" / "src").mkdir(parents=True)
    (pc_dir / "lean" / "lean-toolchain").write_text(LEAN_TOOLCHAIN, encoding="utf-8")
    (pc_dir / "lean" / "lakefile.toml").write_text(lakefile, encoding="utf-8")
    (pc_dir / "lean" / "ParallelConstruction.lean").write_text(lean_code, encoding="utf-8")
    (pc_dir / "rust" / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
    (pc_dir / "rust" / "src" / "main.rs").write_text(rust_code, encoding="utf-8")
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(assembly_md, encoding="utf-8")
    if write_results:
        (pc_dir / "results.json").write_text('{"status": "ok"}\n', encoding="utf-8")
    return pc_dir


def test_closed_literal_detection_true_cases():
    src = """
/-- Verifies Eq. 3 numeric bound. -/
theorem a : (8 : Nat) < 9 ∧ 2 * 4 < 9 * 1 := by decide

/-- Verifies Table 1 identity. -/
lemma b : 2 + 2 = 4 := rfl

/-- Verifies Section 2 sum. -/
theorem c : 1 + 1 = 2 := by
  omega

/-- Verifies §3 trivial case. -/
theorem d : True := by simp

/-- Verifies Appendix A check. -/
theorem e : 3 * 3 = 9 := by native_decide

/-- Verifies line 42 check. -/
theorem f : 10 = 10 := by norm_num

/-- Verifies Theorem 5.3 radicand. -/
theorem g :
    let n : Nat := 100
    let b : Nat := 1
    4 * n * (b * b) = 400 := by
  decide
"""
    info = analyze_lean_source(src)
    assert info["theorem_count"] == 7
    assert info["closed_literal_count"] == 7
    assert info["has_native_decide"] is True
    assert [t["name"] for t in info["closed_literal_theorems"]] == [
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
    ]
    assert all(t["has_citation"] for t in info["closed_literal_theorems"])


def test_closed_literal_detection_false_binder_and_nontrivial_proof_cases():
    src = """
theorem t (n : Nat) : n + 0 = n := by omega

theorem t_braced {n : Nat} : n + 0 = n := by omega

theorem t_bracket [Inhabited Nat] : (0 : Nat) = 0 := by rfl

theorem t_forall : ∀ n : Nat, n + 0 = n := by omega

theorem t_exists : ∃ n : Nat, n = 0 := by
  exact ⟨0, rfl⟩

theorem t_fun : (fun x : Nat => x) 1 = 1 := by rfl

theorem t_multi_tactic : 1 + 1 = 2 := by
  have h : 1 + 1 = 2 := rfl
  exact h

theorem t_term_proof : 1 + 1 = 2 := Eq.refl 2
"""
    info = analyze_lean_source(src)
    assert info["theorem_count"] == 8
    assert info["closed_literal_count"] == 0
    assert info["closed_literal_theorems"] == []
    assert info["has_sorry"] is False
    assert info["has_axiom"] is False
    assert info["has_native_decide"] is False


def test_forbidden_lean_constructs_fail_even_when_lenient(tmp_path):
    cases = [
        ("theorem t (n : Nat) : n = n := by sorry\n", "sorry/admit"),
        ("theorem t (n : Nat) : n = n := by admit\n", "sorry/admit"),
        ("axiom magic : False\ntheorem t (n : Nat) : n = n := rfl\n", "custom axiom"),
        (
            "/-- Table 1 check. -/\ntheorem t : 2 + 2 = 4 := by native_decide\n",
            "native_decide",
        ),
    ]
    for idx, (lean_code, expected) in enumerate(cases):
        pc_dir = _make_pc_dir(tmp_path / f"case_{idx}", lean_code=lean_code)
        res = lint_one(pc_dir, strict=False)
        assert not res["ok"]
        assert any(expected in e for e in res["errors"]), res["errors"]


def test_comments_do_not_trigger_sorry_or_native_decide(tmp_path):
    lean = """
-- sorry admit native_decide
/- axiom fake : False
   /- nested sorry native_decide -/
-/
theorem clean_id (n : Nat) : n + 0 = n := by omega
"""
    pc_dir = _make_pc_dir(tmp_path, lean_code=lean)
    res = lint_one(pc_dir)
    assert res["ok"], res["errors"]


def test_external_deps_rejected_for_lean_and_rust(tmp_path):
    bad_lake = LAKEFILE_TOML + '\n[[require]]\nname = "mathlib"\n'
    bad_cargo = CARGO_TOML + 'serde = "1.0"\n'
    pc_dir = _make_pc_dir(
        tmp_path,
        lean_code="theorem q (n : Nat) : n + 0 = n := by omega\n",
        lakefile=bad_lake,
        cargo_toml=bad_cargo,
    )
    res = lint_one(pc_dir)
    assert not res["ok"]
    assert any("external requirement" in e for e in res["errors"])
    assert any("Cargo.toml has disallowed dependencies" in e for e in res["errors"])


@pytest.mark.parametrize(
    "name",
    [
        "thm51_one_step_counterexample",
        "claim_refuted_numeric",
        "disproves_bound",
        "rate_impossible_at_one",
        "contradiction_in_table",
        "violates_monotonicity",
        "estimator_fails_check",
        "inequality_is_false",
    ],
)
def test_overclaim_name_strict_default_vs_lenient(tmp_path, name):
    lean = f"""
theorem helper (n : Nat) : n + 0 = n := by omega

/-- Checks Theorem 5.1 Eq. 3 numeric step. -/
theorem {name} : (8 : Nat) < 9 ∧ 2 * 4 < 9 * 1 := by decide
"""
    pc_dir = _make_pc_dir(tmp_path, lean_code=lean)

    strict_res = lint_one(pc_dir)  # strict is default
    assert not strict_res["ok"]
    assert any("overclaiming name on closed arithmetic" in e and name in e for e in strict_res["errors"])

    lenient_res = lint_one(pc_dir, strict=False)
    assert lenient_res["ok"]
    assert lenient_res["errors"] == []
    assert any("overclaiming name on closed arithmetic" in w and name in w for w in lenient_res["warnings"])


def test_missing_citation_rules(tmp_path):
    lean = """
theorem h1 (n : Nat) : n + 0 = n := by omega
theorem h2 (n : Nat) : n + 1 = 1 + n := by omega
theorem h3 (n : Nat) : n * 1 = n := by omega
theorem h4 (n : Nat) : n + n = 2 * n := by omega

-- plain comment is not a docstring
theorem no_doc_check : (2 : Nat) < 3 := by decide

/- ordinary block comment with Eq. 1 is not a doc comment -/
theorem non_doc_block_check : (2 : Nat) < 3 := by decide

/-- Checks the proposed property without a manuscript citation. -/
theorem uncited_doc_check : (2 : Nat) < 3 := by decide

/-- Verifies Eq. 4 arithmetic. -/
theorem good_cited_check : (2 : Nat) < 3 := by decide
"""
    pc_dir = _make_pc_dir(tmp_path, lean_code=lean)
    res = lint_one(pc_dir)

    assert res["lean_theorems"] == 8
    assert res["closed_literal"] == 4
    assert res["closed_literal_fraction"] == 0.5
    assert not res["ok"]
    assert any("no_doc_check" in e and "missing /-- ... -/ docstring" in e for e in res["errors"])
    assert any("non_doc_block_check" in e and "missing /-- ... -/ docstring" in e for e in res["errors"])
    assert any("uncited_doc_check" in e and "lacks manuscript citation" in e for e in res["errors"])
    assert not any("good_cited_check" in e for e in res["errors"])

    lenient = lint_one(pc_dir, strict=False)
    assert lenient["ok"]
    assert len(lenient["warnings"]) == 3


def test_closed_literal_fraction_threshold(tmp_path):
    lean_half = """
theorem q1 (n : Nat) : n + 0 = n := by omega
/-- Table 1 check. -/
theorem c1 : (1 : Nat) < 2 := by decide
"""
    pc_half = _make_pc_dir(tmp_path / "half", lean_code=lean_half)
    res_half = lint_one(pc_half)
    assert res_half["ok"]
    assert res_half["closed_literal"] == 1
    assert res_half["closed_literal_fraction"] == 0.5

    lean_over = """
theorem q1 (n : Nat) : n + 0 = n := by omega
/-- Table 1 check. -/
theorem c1 : (1 : Nat) < 2 := by decide
/-- Table 2 check. -/
theorem c2 : (2 : Nat) < 3 := by decide
"""
    pc_over = _make_pc_dir(tmp_path / "over", lean_code=lean_over)
    res_over = lint_one(pc_over)
    assert not res_over["ok"]
    assert res_over["closed_literal"] == 2
    assert res_over["closed_literal_fraction"] == round(2 / 3, 4)
    assert any("exceeds 50%" in e for e in res_over["errors"])

    res_lenient = lint_one(pc_over, strict=False)
    assert res_lenient["ok"]
    assert any("exceeds 50%" in w for w in res_lenient["warnings"])


def test_equivalence_section_and_verdict_validation(tmp_path):
    lean = "theorem q1 (n : Nat) : n + 0 = n := by omega\n"

    bad_verdict_md = """---
folder: synthetic_case
triage_verdict: pending
---

## Known-method equivalence

None found: checked Eq. 1 against Platt scaling.
"""
    pc_bad_v = _make_pc_dir(tmp_path / "bad_v", lean_code=lean, assembly_md=bad_verdict_md)
    assert not lint_one(pc_bad_v)["ok"]
    assert not lint_one(pc_bad_v, strict=False)["ok"]

    missing_md = """---
folder: synthetic_case
triage_verdict: known_subsumed
lean_theorems: 1
rust_tests: 1
kernel_summary: "Summary."
next_action: "Next."
---

# Claim Assembly
"""
    pc_dir = _make_pc_dir(tmp_path / "equiv", lean_code=lean, assembly_md=missing_md)
    res_missing = lint_one(pc_dir)
    assert not res_missing["ok"]
    assert any("Known-method equivalence" in e for e in res_missing["errors"])

    res_lenient = lint_one(pc_dir, strict=False)
    assert res_lenient["ok"]
    assert any("Known-method equivalence" in w for w in res_lenient["warnings"])

    empty_md = missing_md + "\n## Known-method equivalence\n\n<!-- comment only -->\n"
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(empty_md, encoding="utf-8")
    assert not has_known_method_equivalence(empty_md)
    assert not lint_one(pc_dir)["ok"]

    todo_md = missing_md + "\n## Known-method equivalence\n\nTODO\n"
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(todo_md, encoding="utf-8")
    assert not has_known_method_equivalence(todo_md)
    assert not lint_one(pc_dir)["ok"]

    valid_equiv_md = (
        missing_md
        + "\n## Known-method equivalence\n\n"
        + "Proposed margin transform equals Platt temperature scaling in log-odds (`ams_order_equivalent`).\n"
    )
    (pc_dir / "CLAIM_ASSEMBLY.md").write_text(valid_equiv_md, encoding="utf-8")
    assert has_known_method_equivalence(valid_equiv_md)
    assert lint_one(pc_dir)["ok"]


def test_scaffold_prompt_and_path_resolution(tmp_path):
    manuscript_dir = tmp_path / "synthetic_paper"
    manuscript_dir.mkdir()
    (manuscript_dir / "manuscript.md").write_text("# Synthetic Paper\n", encoding="utf-8")

    res = scaffold_pc(manuscript_dir)
    pc_dir = Path(res["pc_dir"])
    assert pc_dir == manuscript_dir / "parallel_construction"
    assembly_text = (pc_dir / "CLAIM_ASSEMBLY.md").read_text(encoding="utf-8")
    assert "## Known-method equivalence" in assembly_text
    assert "triage_verdict: pending" in assembly_text

    # resolve_pc_dir finds both manuscript_dir and direct pc_dir
    _, r1 = resolve_pc_dir(manuscript_dir)
    _, r2 = resolve_pc_dir(pc_dir)
    assert r1 == pc_dir.resolve()
    assert r2 == pc_dir.resolve()

    prompt_text = generate_prompt_text(manuscript_dir)
    assert "Known-method equivalence" in prompt_text
    assert "No padding" in prompt_text
    assert "snifftest pc build" in prompt_text
    assert "snifftest pc verify" in prompt_text


def test_toolchain_discovery_order_and_missing_failure(tmp_path, monkeypatch):
    # PATH must come before ~/.elan/bin and ~/.cargo/bin
    env = tool_env({"PATH": "/custom/bin:/usr/bin"})
    parts = env["PATH"].split(os.pathsep)
    assert parts[0] == "/custom/bin"
    assert parts[1] == "/usr/bin"
    assert any(p.endswith("/.elan/bin") for p in parts[2:])
    assert any(p.endswith("/.cargo/bin") for p in parts[2:])

    # Missing toolchains fail clearly in build and verify
    pc_dir = _make_pc_dir(
        tmp_path,
        lean_code="theorem q1 (n : Nat) : n + 0 = n := by omega\n",
        write_results=True,
    )
    monkeypatch.setattr("snifftest.pc.tool.shutil.which", lambda name, path=None: None)
    bres = build_pc(pc_dir, env={"PATH": ""})
    assert not bres["ok"]
    assert any("lake" in e for e in bres["errors"])
    assert any("cargo" in e for e in bres["errors"])

    vres = verify_one(pc_dir, env={"PATH": ""}, require_toolchains=True)
    assert not vres["ok"]
    assert any("lake" in e for e in vres["errors"])
    assert any("cargo" in e for e in vres["errors"])


def test_cli_pc_lint_dead_end_flourish_and_quiet_json(tmp_path, capsys):
    dead_md = VALID_ASSEMBLY.replace("narrower_theorem", "dead_end")
    pc_dir = _make_pc_dir(
        tmp_path,
        lean_code="theorem q1 (n : Nat) : n + 0 = n := by omega\n",
        assembly_md=dead_md,
    )

    rc = cli_main(["pc", "lint", str(pc_dir)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "It stinks!" in out

    rc_q = cli_main(["pc", "lint", str(pc_dir), "--quiet"])
    out_q = capsys.readouterr().out
    assert rc_q == 0
    assert "It stinks!" not in out_q

    rc_j = cli_main(["pc", "lint", str(pc_dir), "--json"])
    out_j = capsys.readouterr().out
    assert rc_j == 0
    assert "It stinks!" not in out_j
    parsed = json.loads(out_j)
    assert parsed["triage_verdict"] == "dead_end"
    assert parsed["dead_end"] is True


_TC = check_toolchains()
_HAS_TOOLCHAINS = bool(_TC["lake"] and _TC["cargo"])


@pytest.mark.skipif(not _HAS_TOOLCHAINS, reason="Lean 4 (lake) and Rust (cargo) toolchains required")
def test_real_build_and_verify_roundtrip(tmp_path):
    pc_dir = _make_pc_dir(
        tmp_path,
        lean_code="theorem add_zero_right (n : Nat) : n + 0 = n := by omega\n",
    )
    bres = build_pc(pc_dir)
    assert bres["ok"], bres["errors"]
    assert (pc_dir / "results.json").is_file()

    vres = verify_one(pc_dir)
    assert vres["ok"], vres["errors"]
    assert vres["toolchains_ran"] is True
    assert vres["lean_theorems"] == 1
    assert vres["rust_tests"] >= 1
