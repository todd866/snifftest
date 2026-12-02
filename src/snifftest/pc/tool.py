"""Scaffold, build, verify, lint, and prompt commands for `snifftest pc`."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .lint import (
    CARGO_TOML,
    LAKEFILE_TOML,
    LEAN_TOOLCHAIN,
    LOCAL_GITIGNORE,
    STARTER_LEAN,
    STARTER_RUST,
    lint_one,
)


def tool_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return process env with PATH first, followed by `$HOME/.elan/bin` and `$HOME/.cargo/bin`."""
    env = dict(os.environ if base_env is None else base_env)
    home = str(Path.home())
    fallback_dirs = [f"{home}/.elan/bin", f"{home}/.cargo/bin"]
    current = env.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    for fb in fallback_dirs:
        if fb not in parts:
            parts.append(fb)
    env["PATH"] = os.pathsep.join(parts)
    return env


def find_binary(name: str, env: dict[str, str] | None = None) -> str | None:
    """Locate `name` searching PATH first, then `$HOME/.elan/bin` and `$HOME/.cargo/bin`."""
    effective_env = tool_env(env)
    return shutil.which(name, path=effective_env.get("PATH", ""))


def check_toolchains(env: dict[str, str] | None = None) -> dict[str, str | None]:
    """Return resolved paths (or None) for required `lake` and `cargo` binaries."""
    effective_env = tool_env(env)
    return {
        "lake": find_binary("lake", effective_env),
        "cargo": find_binary("cargo", effective_env),
    }


def missing_toolchain_errors(env: dict[str, str] | None = None) -> list[str]:
    """Return actionable error messages for any missing `lake` or `cargo` binary."""
    found = check_toolchains(env)
    errs: list[str] = []
    if not found["lake"]:
        errs.append(
            "Lean 4 toolchain binary 'lake' not found in PATH or ~/.elan/bin "
            "(install via elan: https://github.com/leanprover/elan)"
        )
    if not found["cargo"]:
        errs.append(
            "Rust toolchain binary 'cargo' not found in PATH or ~/.cargo/bin "
            "(install via rustup: https://rustup.rs)"
        )
    return errs


def resolve_pc_dir(folder_arg: str | Path, *, for_scaffold: bool = False) -> tuple[Path, Path]:
    """Resolve `(project_dir, pc_dir)` purely from the user-supplied path argument.

    Accepted inputs:
    - A `parallel_construction` directory itself (or a directory already containing
      `lean/`, `rust/`, or `CLAIM_ASSEMBLY.md` when not scaffolding).
    - A manuscript/project directory containing `parallel_construction/` (or
      `analysis/parallel_construction/`).
    """
    target = Path(folder_arg).expanduser().resolve()

    if target.name == "parallel_construction":
        proj = target.parent.parent if target.parent.name == "analysis" else target.parent
        return proj, target

    if not for_scaffold:
        if (
            (target / "lean").is_dir()
            or (target / "rust").is_dir()
            or (target / "CLAIM_ASSEMBLY.md").is_file()
        ):
            proj = target.parent.parent if target.parent.name == "analysis" else target.parent
            return proj, target
        direct = target / "parallel_construction"
        if direct.is_dir():
            return target, direct
        nested = target / "analysis" / "parallel_construction"
        if nested.is_dir():
            return target, nested
        return target, direct

    return target, (target / "parallel_construction")


def scaffold_pc(folder_arg: str | Path, *, force: bool = False) -> dict[str, Any]:
    """Create a starter Lean 4 (`Init`-only) + pure-`std` Rust construction layout."""
    project_dir, pc_dir = resolve_pc_dir(folder_arg, for_scaffold=True)
    if not project_dir.is_dir():
        raise FileNotFoundError(f"target directory does not exist: {project_dir}")

    label = project_dir.name
    (pc_dir / "lean").mkdir(parents=True, exist_ok=True)
    (pc_dir / "rust" / "src").mkdir(parents=True, exist_ok=True)

    assembly_template = (
        "---\n"
        f"folder: {label}\n"
        "triage_verdict: pending # real_kernel | narrower_theorem | known_subsumed | dead_end\n"
        "lean_theorems: 0\n"
        "rust_tests: 0\n"
        'kernel_summary: "TODO"\n'
        'next_action: "TODO"\n'
        "---\n\n"
        f"# Parallel Construction — Claim Assembly (`{label}`)\n\n"
        "Map every core claim `C-001..C-00k` to Lean theorems and Rust checks.\n\n"
        "| Claim ID | Manuscript Claim | Lean Theorem / Counterexample | Rust Test & Numeric Output | Exposed Hidden Assumptions | Verdict |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| `C-001` | TODO | `TODO` | `TODO` | TODO | `Holds` / `Conditional` / `Refuted` |\n\n"
        "## Known-method equivalence\n\n"
        "<!-- State which existing method each proposed method, score, or update rule exactly equals "
        "(with the Lean theorem and Rust test names that prove it), or write an explicit "
        "`None found:` line listing what was checked. -->\n"
        "TODO\n"
    )

    files = {
        pc_dir / ".gitignore": LOCAL_GITIGNORE,
        pc_dir / "lean" / "lean-toolchain": LEAN_TOOLCHAIN,
        pc_dir / "lean" / "lakefile.toml": LAKEFILE_TOML,
        pc_dir / "lean" / "ParallelConstruction.lean": STARTER_LEAN,
        pc_dir / "rust" / "Cargo.toml": CARGO_TOML,
        pc_dir / "rust" / "src" / "main.rs": STARTER_RUST,
        pc_dir / "CLAIM_ASSEMBLY.md": assembly_template,
    }
    created: list[str] = []
    skipped: list[str] = []
    for path, content in files.items():
        if path.exists() and not force:
            skipped.append(str(path))
        else:
            path.write_text(content, encoding="utf-8")
            created.append(str(path))

    return {
        "project_dir": str(project_dir),
        "pc_dir": str(pc_dir),
        "created": created,
        "skipped": skipped,
    }


def build_pc(folder_arg: str | Path, *, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Run `lake build`, `cargo test --release`, and `cargo run --release --quiet > results.json`."""
    effective_env = tool_env(env)
    _, pc_dir = resolve_pc_dir(folder_arg)
    lean_dir = pc_dir / "lean"
    rust_dir = pc_dir / "rust"
    if not lean_dir.is_dir() or not rust_dir.is_dir():
        return {
            "ok": False,
            "pc_dir": str(pc_dir),
            "errors": [f"missing lean/ or rust/ under {pc_dir}"],
        }

    tc_errors = missing_toolchain_errors(effective_env)
    if tc_errors:
        return {"ok": False, "pc_dir": str(pc_dir), "errors": tc_errors}

    errors: list[str] = []

    res_lean = subprocess.run(
        ["lake", "build"],
        cwd=lean_dir,
        env=effective_env,
        capture_output=True,
        text=True,
    )
    if res_lean.returncode != 0:
        tail = (res_lean.stdout + "\n" + res_lean.stderr).strip().splitlines()[-8:]
        errors.append("lake build failed: " + " | ".join(tail))
        return {"ok": False, "pc_dir": str(pc_dir), "errors": errors}

    res_test = subprocess.run(
        ["cargo", "test", "--release"],
        cwd=rust_dir,
        env=effective_env,
        capture_output=True,
        text=True,
    )
    if res_test.returncode != 0:
        tail = (res_test.stdout + "\n" + res_test.stderr).strip().splitlines()[-8:]
        errors.append("cargo test --release failed: " + " | ".join(tail))
        return {"ok": False, "pc_dir": str(pc_dir), "errors": errors}

    matches = re.findall(r"test result: ok\. (\d+) passed;", res_test.stdout)
    rust_passed = sum(int(m) for m in matches)

    res_run = subprocess.run(
        ["cargo", "run", "--release", "--quiet"],
        cwd=rust_dir,
        env=effective_env,
        capture_output=True,
        text=True,
    )
    if res_run.returncode != 0:
        tail = (res_run.stdout + "\n" + res_run.stderr).strip().splitlines()[-8:]
        errors.append("cargo run --release --quiet failed: " + " | ".join(tail))
        return {"ok": False, "pc_dir": str(pc_dir), "errors": errors}

    try:
        parsed = json.loads(res_run.stdout)
    except json.JSONDecodeError as exc:
        errors.append(f"cargo run --release --quiet stdout is not valid JSON: {exc}")
        return {"ok": False, "pc_dir": str(pc_dir), "errors": errors}

    out_path = pc_dir / "results.json"
    out_path.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "pc_dir": str(pc_dir),
        "rust_tests": rust_passed,
        "results_path": str(out_path),
        "errors": [],
    }


def verify_one(
    pc_dir: Path | str,
    *,
    env: dict[str, str] | None = None,
    strict: bool = True,
    require_toolchains: bool = True,
) -> dict[str, Any]:
    """Run static lint plus `lake build`, `cargo test --release`, and `results.json` validation."""
    effective_env = tool_env(env)
    pc_path = Path(pc_dir).resolve()
    res_lint = lint_one(pc_path, strict=strict)
    errors = list(res_lint["errors"])
    warnings = list(res_lint["warnings"])
    lean_dir = pc_path / "lean"
    rust_dir = pc_path / "rust"
    results_path = pc_path / "results.json"

    tc_errors = missing_toolchain_errors(effective_env)
    toolchains_ran = False
    rust_passed = res_lint["rust_tests"]

    if tc_errors:
        if require_toolchains:
            errors.extend(tc_errors)
        else:
            warnings.extend(f"toolchain check skipped: {e}" for e in tc_errors)
    else:
        toolchains_ran = True
        lean_files = (
            sorted(p for p in lean_dir.rglob("*.lean") if ".lake" not in p.parts)
            if lean_dir.is_dir()
            else []
        )
        if lean_files:
            res = subprocess.run(
                ["lake", "build"],
                cwd=lean_dir,
                env=effective_env,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
                errors.append("lake build failed: " + " | ".join(tail))

        rust_passed = 0
        cargo_toml = rust_dir / "Cargo.toml"
        if cargo_toml.is_file():
            res_test = subprocess.run(
                ["cargo", "test", "--release"],
                cwd=rust_dir,
                env=effective_env,
                capture_output=True,
                text=True,
            )
            if res_test.returncode != 0:
                tail = (res_test.stdout + "\n" + res_test.stderr).strip().splitlines()[-8:]
                errors.append("cargo test --release failed: " + " | ".join(tail))
            else:
                matches = re.findall(r"test result: ok\. (\d+) passed;", res_test.stdout)
                rust_passed = sum(int(m) for m in matches)
                if rust_passed < 1:
                    errors.append("cargo test passed 0 tests")

            res_run = subprocess.run(
                ["cargo", "run", "--release", "--quiet"],
                cwd=rust_dir,
                env=effective_env,
                capture_output=True,
                text=True,
            )
            if res_run.returncode != 0:
                errors.append("cargo run --release --quiet failed")
            else:
                try:
                    json.loads(res_run.stdout)
                except json.JSONDecodeError as exc:
                    errors.append(f"cargo run --release --quiet did not emit valid JSON: {exc}")

    if not results_path.is_file():
        errors.append("missing results.json")
    else:
        try:
            json.loads(results_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"invalid results.json: {exc}")

    out = {k: v for k, v in res_lint.items() if k != "strict_offenders"}
    out["rust_tests"] = rust_passed
    out["toolchains_ran"] = toolchains_ran
    out["errors"] = errors
    out["warnings"] = warnings
    out["ok"] = len(errors) == 0
    return out


def generate_prompt_text(folder_arg: str | Path) -> str:
    """Generate a self-contained prompt for building a Lean 4 + Rust parallel construction."""
    project_dir, pc_dir = resolve_pc_dir(folder_arg, for_scaffold=True)
    if not project_dir.is_dir():
        raise FileNotFoundError(f"target directory does not exist: {project_dir}")

    label = project_dir.name
    try:
        rel_pc = pc_dir.relative_to(project_dir).as_posix()
    except ValueError:
        rel_pc = pc_dir.name

    sources: list[str] = []
    pdfs: list[str] = []
    skip_dirs = {"archive", ".git", "__pycache__", ".lake", "target", "parallel_construction"}
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in skip_dirs]
        for fn in sorted(files):
            p = Path(root) / fn
            rel = p.relative_to(project_dir).as_posix()
            if fn.endswith((".tex", ".md", ".txt", ".py", ".yaml", ".yml", ".json", ".csv")):
                sources.append(rel)
            elif fn.endswith(".pdf"):
                pdfs.append(rel)

    src_block = "\n".join(f"  - {s}" for s in sources[:20]) or "  - (inspect folder directly)"
    pdf_note = (
        "\nPDF sources (inspect locally with `pdftotext <pdf> - | head -n 400` if no `.tex`/`.md` exists):\n"
        + "\n".join(f"  - {p}" for p in pdfs[:8])
        if pdfs
        else ""
    )

    prompt = f"""Excavate and verify `{label}` by building an offline Lean 4 + Rust parallel construction in `{rel_pc}/`.

Primary sources (read-only inside `{label}`):
{src_block}{pdf_note}

Strict boundaries:
- Keep all work 100% local and offline; never upload manuscript text to external services.
- Do NOT edit, reformat, or delete any source manuscript files outside `{rel_pc}/`.
- Keep scope crisp: **6–14 Lean theorems (`120–240` lines)** and **4–10 Rust `#[test]` functions (`120–300` lines, `<5s` runtime)**.
- Never fabricate results: if a claim is false or depends on hidden hypotheses, formalize the exact obstruction or counterexample in Lean and reproduce it numerically in Rust.

Pure Lean 4.36.0 (`Init`-only) rules — no Mathlib, zero external dependencies:
- NO `import Mathlib`, NO `linarith`/`ring`/`nlinarith`, NO `sorry`/`admit`/`axiom`/`native_decide`.
- Forbidden non-core names that FAIL without Mathlib: `by_contra`, `le_total`, `le_rfl`, `le_or_gt`, `mul_comm`, `add_mul`, `sub_ne_zero`, `exact_mod_cast`, `Nat.cast_add`, `List.Nodup.subperm`.
- NEVER name a variable `λ` (reserved lambda token in Lean 4; use `lam`, `l1`, etc.).
- NEVER put `@[simp]` on the same line before `theorem` or `lemma`.
- Prefix core lemmas explicitly: `Int.mul_comm`, `Int.mul_assoc`, `Int.mul_left_comm`, `Int.mul_add`, `Int.add_mul`, `Int.mul_sub`, `Int.sub_mul`, `Int.neg_mul`, `Int.neg_mul_neg`, `Int.le_total`, `Nat.pow_succ`, `Nat.add_mul`, `Nat.mul_comm`, `Nat.lt_or_ge`, `Nat.le_div_iff_mul_le`.
- Clear denominators over `Int`/`Nat` instead of `Rat`; use `if h : cond then ... else ...` instead of `by_contra`/`le_or_gt`; finish linear arithmetic with `omega` or `decide`.

Steps:
1. Scaffold `{rel_pc}/`:
   `snifftest pc scaffold {label}`
2. Read the primary manuscript, tables, and code thoroughly. Identify 4–7 core claims (`C-001`..`C-00k`).
   - **Known-method equivalence first:** for every proposed method, score, loss, or update rule, ask first: is it EXACTLY (up to a reparametrisation, a monotone transform, or a fixed hyperparameter) an existing known method? If so, prove the equivalence in Lean; that is usually the highest-value theorem in the construction.
3. Write `{rel_pc}/lean/ParallelConstruction.lean` (`0` `sorry`/`admit`/`axiom`/`native_decide`).
   - **No padding:** every theorem must be either quantified (`∀`/`∃`/binders) or evaluate the manuscript's own stated numbers with an explicit section/equation/table citation in its `/-- ... -/` docstring. Bare closed comparisons of constants (e.g. `8 < 9`) fail strict lint, and closed-literal theorems must not exceed 50% of the file.
   - **Honest theorem names:** names state what is proved, never more (never use `counterexample`, `refutes`, `disproves`, `impossible`, `contradiction`, `violates`, `fails`, or `false` on a closed-literal arithmetic check).
   - Compile immediately via:
     `snifftest pc build {label}`
4. Write `{rel_pc}/rust/Cargo.toml` (empty `[dependencies]`) and `{rel_pc}/rust/src/main.rs` (pure-`std` `#[test]` suite + deterministic JSON emitted to stdout by `main()`). Run:
   `snifftest pc build {label}`
5. Write `{rel_pc}/CLAIM_ASSEMBLY.md`:
   - Valid YAML frontmatter (`folder: {label}`, `triage_verdict` strictly one of `real_kernel` | `narrower_theorem` | `known_subsumed` | `dead_end`, `lean_theorems`, `rust_tests`, 1-line `kernel_summary`, concrete `next_action`).
   - Claim-by-claim table citing only verified Lean theorem names and Rust test/JSON outputs.
   - Mandatory non-empty `## Known-method equivalence` section: state which existing method each proposed method, score, or update rule equals (with Lean theorem and Rust test names), or write an explicit `None found:` line listing every proposed method checked and the closest incumbents compared.
6. Verify everything passes strict lint + build:
   `snifftest pc verify {label}`
"""
    return prompt.strip()


def _format_pc_result(res: dict[str, Any], *, verb: str, quiet: bool = False) -> str:
    mode = "strict" if res.get("strict", True) else "lenient"
    status = "PASS" if res["ok"] else "FAIL"
    lines = [
        f"snifftest pc {verb} [{mode}]: [{status}] {res['pc_dir']}",
        (
            f"  verdict={res['triage_verdict']} | "
            f"lean_theorems={res['lean_theorems']} | "
            f"closed_literal={res['closed_literal']} ({res['closed_literal_fraction']:.0%}) | "
            f"rust_tests={res['rust_tests']}"
        ),
    ]
    for err in res.get("errors", []):
        lines.append(f"  ERROR: {err}")
    for warn in res.get("warnings", []):
        lines.append(f"  WARNING: {warn}")
    if res.get("dead_end") and not quiet:
        lines.append("Verdict: dead_end — It stinks!")
    return "\n".join(lines)


def add_pc_subparser(subparsers: argparse._SubParsersAction) -> None:
    """Attach `snifftest pc <scaffold|build|lint|verify|prompt>` to the main CLI parser."""
    pc_parser = subparsers.add_parser(
        "pc",
        help="Offline Lean 4 (Init-only) + pure-std Rust parallel construction (Pillar 1)",
    )
    pc_sub = pc_parser.add_subparsers(dest="pc_command", required=True)

    ps = pc_sub.add_parser("scaffold", help="Scaffold a parallel_construction/ directory")
    ps.add_argument("target", help="Manuscript/project directory or parallel_construction/ path")
    ps.add_argument("--force", action="store_true", help="Overwrite existing template files")

    pb = pc_sub.add_parser(
        "build",
        help="Run lake build, cargo test --release, and write results.json",
    )
    pb.add_argument("target", help="Manuscript/project directory or parallel_construction/ path")
    pb.add_argument("--json", action="store_true", help="Emit JSON output")

    pl = pc_sub.add_parser(
        "lint",
        help="Fast static check of Lean/Rust rules and CLAIM_ASSEMBLY.md (no lake/cargo)",
    )
    pl.add_argument("target", help="Manuscript/project directory or parallel_construction/ path")
    pl.add_argument(
        "--lenient",
        action="store_true",
        help="Downgrade strict anti-padding and equivalence rules from errors to warnings",
    )
    pl.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict rules as errors (default behavior)",
    )
    pl.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero on failure (default behavior)",
    )
    pl.add_argument("--json", action="store_true", help="Emit JSON output")
    pl.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' flourish on dead_end verdicts",
    )

    pv = pc_sub.add_parser(
        "verify",
        help="Run static lint plus lake build, cargo test --release, and results.json checks",
    )
    pv.add_argument("target", help="Manuscript/project directory or parallel_construction/ path")
    pv.add_argument(
        "--lenient",
        action="store_true",
        help="Downgrade strict anti-padding and equivalence rules from errors to warnings",
    )
    pv.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict rules as errors (default behavior)",
    )
    pv.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero on failure (default behavior)",
    )
    pv.add_argument("--json", action="store_true", help="Emit JSON output")
    pv.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the 'It stinks!' flourish on dead_end verdicts",
    )

    pp = pc_sub.add_parser(
        "prompt",
        help="Print a self-contained parallel-construction prompt for a manuscript directory",
    )
    pp.add_argument("target", help="Manuscript/project directory")


def run_pc_command(args: argparse.Namespace) -> int:
    """Execute a parsed `snifftest pc ...` subcommand."""
    cmd = args.pc_command

    if cmd == "scaffold":
        try:
            res = scaffold_pc(args.target, force=bool(args.force))
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(
            f"Scaffolded {res['pc_dir']} "
            f"(created={len(res['created'])}, kept_existing={len(res['skipped'])})"
        )
        for p in res["created"]:
            print(f"  + {p}")
        return 0

    if cmd == "build":
        res = build_pc(args.target)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            if res["ok"]:
                print(
                    f"[build] PASS {res['pc_dir']} "
                    f"(rust_tests={res['rust_tests']}, results={res['results_path']})"
                )
            else:
                print(f"[build] FAIL {res['pc_dir']}", file=sys.stderr)
                for err in res["errors"]:
                    print(f"  ERROR: {err}", file=sys.stderr)
        return 0 if res["ok"] else 1

    if cmd == "lint":
        _, pc_dir = resolve_pc_dir(args.target)
        if not pc_dir.is_dir():
            print(f"Error: parallel_construction directory not found: {pc_dir}", file=sys.stderr)
            return 2
        strict = not bool(args.lenient)
        res = lint_one(pc_dir, strict=strict)
        public_res = {k: v for k, v in res.items() if k != "strict_offenders"}
        if args.json:
            print(json.dumps(public_res, indent=2))
        else:
            print(_format_pc_result(public_res, verb="lint", quiet=bool(args.quiet)))
        return 0 if res["ok"] else 1

    if cmd == "verify":
        _, pc_dir = resolve_pc_dir(args.target)
        if not pc_dir.is_dir():
            print(f"Error: parallel_construction directory not found: {pc_dir}", file=sys.stderr)
            return 2
        strict = not bool(args.lenient)
        res = verify_one(pc_dir, strict=strict, require_toolchains=True)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(_format_pc_result(res, verb="verify", quiet=bool(args.quiet)))
        return 0 if res["ok"] else 1

    if cmd == "prompt":
        try:
            print(generate_prompt_text(args.target))
            return 0
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    print(f"Error: unknown pc subcommand: {cmd}", file=sys.stderr)
    return 2
