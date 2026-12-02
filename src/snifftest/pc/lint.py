"""Static linter for Lean 4 (`Init`-only) + pure-`std` Rust parallel constructions.

Enforces:
- Offline, zero-dependency Lean 4 (`Init`-only; no external Lake `require`s)
- Pure-`std` Rust (empty `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`)
- Zero `sorry`, `admit`, custom `axiom`, or `native_decide`
- `CLAIM_ASSEMBLY.md` YAML frontmatter with `triage_verdict` in
  `real_kernel | narrower_theorem | known_subsumed | dead_end`
- Strict anti-padding & equivalence rules (errors by default; warnings with `strict=False`):
  - Required non-empty `## Known-method equivalence` section in `CLAIM_ASSEMBLY.md`
  - Overclaiming names banned on closed-literal arithmetic theorems
  - Closed-literal theorems must have a `/-- ... -/` docstring with a manuscript citation
  - Closed-literal fraction must not exceed 50% of theorems
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

THEOREM_DECL_RE = re.compile(
    r"(?m)^([ \t]*)(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([^\s:({\[⦃]+)"
)
TOP_LEVEL_DECL_RE = re.compile(
    r"^([ \t]*)(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(?:theorem|lemma|def|abbrev|structure|inductive|class|instance|axiom|example|"
    r"namespace|section|end|open|variable|universe|#print|#check|#eval|attribute|"
    r"@\[|set_option|infix|prefix|notation|macro|syntax|mutual|deriving)\b"
)
SINGLE_CLOSED_TACTIC_RE = re.compile(
    r"^(?:rfl|by\s+(?:decide|rfl|native_decide|omega|simp|norm_num))$"
)
OVERCLAIM_NAME_RE = re.compile(
    r"counterexample|refut|disprov|impossib|contradict|violat|fails|false",
    re.IGNORECASE,
)
CITATION_RE = re.compile(
    r"(?:§|\bEqs?\.|\bSec\.|\bFig\.|\bThm\.|\bProp\.|"
    r"\b(?:Section|Table|Figure|Thm|Theorem|Lemma|Prop|Proposition|Appendix)\b|"
    r"\blines?\s+\d)",
    re.IGNORECASE,
)
EQUIV_HEADING_RE = re.compile(r"(?m)^##\s+Known-method equivalence\s*$", re.IGNORECASE)

LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0\n"
LAKEFILE_TOML = (
    'name = "parallel_construction"\n'
    'defaultTargets = ["ParallelConstruction"]\n\n'
    "[[lean_lib]]\n"
    'name = "ParallelConstruction"\n'
)
CARGO_TOML = (
    "[package]\n"
    'name = "parallel_construction"\n'
    'version = "0.1.0"\n'
    'edition = "2021"\n\n'
    "[dependencies]\n"
)
LOCAL_GITIGNORE = "lean/.lake/\nrust/target/\n"

STARTER_LEAN = """/-
Parallel Construction — pure Lean 4 core (`Init` only; zero external deps, zero `sorry`).
Replace the placeholder example below with formalizations of the paper's core claims,
known-method equivalences, exact hypotheses, and counterexamples.
-/

theorem placeholder_identity (n : Nat) : n + 0 = n := by
  omega
"""

STARTER_RUST = """//! Parallel Construction — pure std Rust executable checks + deterministic results.json.

#[cfg(test)]
mod tests {
    #[test]
    fn placeholder_sanity() {
        assert_eq!(2 + 2, 4);
    }
}

fn main() {
    println!(
        "{{\\"status\\": \\"pending\\", \\"note\\": \\"replace placeholder checks before claiming triage\\"}}"
    );
}
"""

VALID_VERDICTS = ("real_kernel", "narrower_theorem", "known_subsumed", "dead_end")
VERDICT_LABELS = {
    "real_kernel": "Real kernel (develop)",
    "narrower_theorem": "Narrower true theorem (rescope)",
    "known_subsumed": "Known / subsumed (fold or retire)",
    "dead_end": "Dead end (archive)",
}


def strip_lean_comments(src: str) -> str:
    """Remove `-- ...` line comments and nested `/- ... -/` block comments."""
    out: list[str] = []
    i = 0
    n = len(src)
    block_depth = 0
    in_string = False
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _preceding_docstring(raw_lines: list[str], start_line: int) -> str | None:
    """Return the `/-- ... -/` docstring immediately preceding `start_line` (0-indexed), if any."""
    idx = start_line - 1
    while idx >= 0:
        stripped = raw_lines[idx].strip()
        if not stripped or re.fullmatch(r"@\[.*\]", stripped):
            idx -= 1
            continue
        break
    if idx < 0 or not raw_lines[idx].rstrip().endswith("-/"):
        return None
    prefix = "\n".join(raw_lines[: idx + 1]).rstrip()
    depth = 0
    i = len(prefix) - 1
    open_pos: int | None = None
    while i >= 1:
        pair = prefix[i - 1 : i + 1]
        if pair == "-/":
            depth += 1
            i -= 2
        elif pair == "/-":
            depth -= 1
            if depth == 0:
                open_pos = i - 1
                break
            i -= 2
        else:
            i -= 1
    if open_pos is None:
        return None
    line_start = prefix.rfind("\n", 0, open_pos) + 1
    if prefix[line_start:open_pos].strip():
        return None
    block = prefix[open_pos:]
    if not block.startswith("/--"):
        return None
    return block


def _skip_lean_string(text: str, i: int) -> int:
    """Given text[i] == '\"', return the index immediately after the closing quote."""
    n = len(text)
    i += 1
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == '"':
            return i + 1
        i += 1
    return n


def analyze_lean_source(raw_src: str) -> dict[str, Any]:
    """Statically inspect Lean source for sorry/admit/axiom/native_decide and closed-literal theorems."""
    code = strip_lean_comments(raw_src)
    has_sorry = bool(re.search(r"\b(sorry|admit)\b", code))
    has_axiom = bool(re.search(r"(?m)^\s*axiom\b", code))
    has_native_decide = bool(re.search(r"\bnative_decide\b", code))

    raw_lines = raw_src.splitlines()
    code_lines = code.splitlines(keepends=True)
    line_offsets: list[int] = []
    pos = 0
    for ln in code_lines:
        line_offsets.append(pos)
        pos += len(ln)

    theorems: list[dict[str, Any]] = []
    closed_literals: list[dict[str, Any]] = []

    for m in THEOREM_DECL_RE.finditer(code):
        decl_indent = len(m.group(1))
        name = m.group(2)
        if ".{" in name:
            name = name.split(".{", 1)[0]
        start_line = code.count("\n", 0, m.start())
        end_line = len(code_lines)
        for idx in range(start_line + 1, len(code_lines)):
            ln = code_lines[idx]
            if not ln.strip():
                continue
            tm = TOP_LEVEL_DECL_RE.match(ln)
            if tm and len(tm.group(1)) <= decl_indent:
                end_line = idx
                break

        chunk = "".join(code_lines[start_line:end_line])
        after_name = chunk[m.end() - line_offsets[start_line] :]

        # Find first top-level `:` (not `:=`) to separate pre-colon binders from the statement type.
        depth = 0
        colon_idx: int | None = None
        i = 0
        n_after = len(after_name)
        while i < n_after:
            ch = after_name[i]
            if ch == '"':
                i = _skip_lean_string(after_name, i)
                continue
            if ch in "({[⦃":
                depth += 1
            elif ch in ")}]⦄":
                depth = max(0, depth - 1)
            elif ch == ":" and depth == 0:
                if i + 1 < n_after and after_name[i + 1] == "=":
                    break
                colon_idx = i
                break
            i += 1

        is_closed_literal = False
        proof_str = ""
        if colon_idx is not None:
            pre_colon = after_name[:colon_idx].strip()
            has_pre_binders = bool(pre_colon) or any(
                ch in after_name[:colon_idx] for ch in "({[⦃"
            )
            if not has_pre_binders:
                rest = after_name[colon_idx + 1 :]
                depth = 0
                let_bal = 0
                i = 0
                n_rest = len(rest)
                assign_idx: int | None = None
                while i < n_rest:
                    ch = rest[i]
                    if ch == '"':
                        i = _skip_lean_string(rest, i)
                        continue
                    if ch in "({[⦃":
                        depth += 1
                        i += 1
                    elif ch in ")}]⦄":
                        depth = max(0, depth - 1)
                        i += 1
                    elif depth == 0 and rest[i : i + 2] == ":=":
                        if let_bal > 0:
                            let_bal -= 1
                            i += 2
                        else:
                            assign_idx = i
                            break
                    elif (
                        depth == 0
                        and rest.startswith("let", i)
                        and (i == 0 or not (rest[i - 1].isalnum() or rest[i - 1] in "_'"))
                        and (
                            i + 3 == n_rest
                            or not (rest[i + 3].isalnum() or rest[i + 3] in "_'")
                        )
                    ):
                        let_bal += 1
                        i += 3
                    else:
                        i += 1

                if assign_idx is not None:
                    stmt = rest[:assign_idx]
                    has_stmt_binder = any(sym in stmt for sym in ("∀", "∃", "λ")) or bool(
                        re.search(r"\b(?:fun|forall|exists)\b", stmt)
                    )
                    proof_str = rest[assign_idx + 2 :].strip()
                    if not has_stmt_binder and SINGLE_CLOSED_TACTIC_RE.fullmatch(proof_str):
                        is_closed_literal = True

        doc = _preceding_docstring(raw_lines, start_line) if is_closed_literal else None
        has_citation = bool(doc is not None and CITATION_RE.search(doc))
        overclaim = bool(is_closed_literal and OVERCLAIM_NAME_RE.search(name))
        entry = {
            "name": name,
            "line": start_line + 1,
            "is_closed_literal": is_closed_literal,
            "proof": " ".join(proof_str.split()) if is_closed_literal else "",
            "has_docstring": doc is not None,
            "has_citation": has_citation,
            "overclaim_name": overclaim,
        }
        theorems.append(entry)
        if is_closed_literal:
            closed_literals.append(entry)

    return {
        "theorem_count": len(theorems),
        "closed_literal_count": len(closed_literals),
        "closed_literal_theorems": closed_literals,
        "theorems": theorems,
        "has_sorry": has_sorry,
        "has_axiom": has_axiom,
        "has_native_decide": has_native_decide,
    }


def has_known_method_equivalence(assembly_text: str) -> bool:
    """Return True if CLAIM_ASSEMBLY.md has a non-empty `## Known-method equivalence` section."""
    m = EQUIV_HEADING_RE.search(assembly_text)
    if not m:
        return False
    rest = assembly_text[m.end() :]
    next_heading = re.search(r"(?m)^#{1,6}\s+", rest)
    body = rest[: next_heading.start()] if next_heading else rest
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL).strip()
    if not body:
        return False
    if re.fullmatch(r"(?:[-*]\s*)?TODO\.?", body, re.IGNORECASE):
        return False
    return True


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Minimal stdlib YAML-frontmatter parser for CLAIM_ASSEMBLY.md."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}
    data: dict[str, Any] = {}
    for raw in lines[1:end_idx]:
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val and val[0] not in ('"', "'") and " #" in val:
            val = val.split(" #", 1)[0].strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        if re.fullmatch(r"-?\d+", val):
            data[key] = int(val)
        else:
            data[key] = val
    return data


def check_cargo_deps_empty(cargo_toml: Path) -> list[str]:
    """Ensure `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]` are empty."""
    errors: list[str] = []
    section = ""
    for raw in cargo_toml.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line.strip("[]").strip()
            continue
        if section in ("dependencies", "dev-dependencies", "build-dependencies"):
            errors.append(f"Cargo.toml has disallowed {section} entry: {line}")
    return errors


def count_rust_tests_static(rust_dir: Path) -> int:
    """Count `#[test]` attributes across `rust/src/**/*.rs`."""
    src_dir = rust_dir / "src"
    if not src_dir.is_dir():
        return 0
    total = 0
    for rs in sorted(src_dir.rglob("*.rs")):
        total += len(re.findall(r"(?m)^\s*#\[test\]", rs.read_text(encoding="utf-8")))
    return total


def lint_one(pc_dir: Path, *, strict: bool = True) -> dict[str, Any]:
    """Static lint of a parallel_construction directory (does NOT invoke lake or cargo).

    By default (`strict=True`), anti-padding and known-method equivalence rules are
    hard errors. Passing `strict=False` (`--lenient`) downgrades those rules to warnings.
    """
    pc_path = Path(pc_dir).resolve()
    errors: list[str] = []
    warnings: list[str] = []
    strict_offenders: list[dict[str, Any]] = []

    def add_strict_issue(
        rule: str,
        message: str,
        *,
        file_name: str = "",
        line: int = 0,
        name: str = "",
    ) -> None:
        strict_offenders.append(
            {
                "rule": rule,
                "file": file_name,
                "line": line,
                "name": name,
                "message": message,
            }
        )
        if strict:
            errors.append(message)
        else:
            warnings.append(message)

    lean_dir = pc_path / "lean"
    rust_dir = pc_path / "rust"
    assembly_path = pc_path / "CLAIM_ASSEMBLY.md"

    theorem_count = 0
    closed_literal_count = 0

    if not (lean_dir / "lean-toolchain").is_file():
        errors.append("missing lean/lean-toolchain")
    lakefile = lean_dir / "lakefile.toml"
    if not lakefile.is_file():
        errors.append("missing lean/lakefile.toml")
    else:
        for raw in lakefile.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if re.match(r"^(?:require\b|\[\[require\]\]|\[require\])", s):
                errors.append(f"lean/lakefile.toml has external requirement: {s}")

    lean_files = (
        sorted(p for p in lean_dir.rglob("*.lean") if ".lake" not in p.parts)
        if lean_dir.is_dir()
        else []
    )
    if not lean_files:
        errors.append("no .lean files in lean/")
    else:
        for lf in lean_files:
            info = analyze_lean_source(lf.read_text(encoding="utf-8"))
            if info["has_sorry"]:
                errors.append(f"{lf.name} contains sorry/admit")
            if info["has_axiom"]:
                errors.append(f"{lf.name} declares custom axiom")
            if info["has_native_decide"]:
                errors.append(f"{lf.name} uses disallowed native_decide")
            theorem_count += info["theorem_count"]
            closed_literal_count += info["closed_literal_count"]
            for thm in info["closed_literal_theorems"]:
                if thm["overclaim_name"]:
                    add_strict_issue(
                        "overclaim_name",
                        f"{lf.name}:{thm['line']}: overclaiming name on closed arithmetic: {thm['name']}",
                        file_name=lf.name,
                        line=thm["line"],
                        name=thm["name"],
                    )
                if not thm["has_citation"]:
                    reason = (
                        "missing /-- ... -/ docstring"
                        if not thm["has_docstring"]
                        else "docstring lacks manuscript citation"
                    )
                    add_strict_issue(
                        "missing_citation",
                        f"{lf.name}:{thm['line']}: closed-literal theorem {thm['name']} {reason}",
                        file_name=lf.name,
                        line=thm["line"],
                        name=thm["name"],
                    )

    closed_literal_fraction = (
        round(closed_literal_count / theorem_count, 4) if theorem_count > 0 else 0.0
    )
    if theorem_count > 0 and (closed_literal_count / theorem_count) > 0.5:
        add_strict_issue(
            "closed_literal_fraction",
            f"closed-literal fraction {closed_literal_count}/{theorem_count} "
            f"({closed_literal_count / theorem_count:.1%}) exceeds 50%",
        )

    cargo_toml = rust_dir / "Cargo.toml"
    if not cargo_toml.is_file():
        errors.append("missing rust/Cargo.toml")
    else:
        errors.extend(check_cargo_deps_empty(cargo_toml))
    rust_tests_static = count_rust_tests_static(rust_dir)

    meta: dict[str, Any] = {}
    has_equiv = False
    if not assembly_path.is_file():
        errors.append("missing CLAIM_ASSEMBLY.md")
    else:
        txt = assembly_path.read_text(encoding="utf-8").strip()
        if not txt:
            errors.append("empty CLAIM_ASSEMBLY.md")
        else:
            meta = parse_frontmatter(txt)
            verdict = str(meta.get("triage_verdict", "")).strip()
            if verdict not in VALID_VERDICTS:
                errors.append(
                    f"CLAIM_ASSEMBLY.md frontmatter triage_verdict={verdict!r} "
                    f"must be one of {VALID_VERDICTS}"
                )
            has_equiv = has_known_method_equivalence(txt)
            if not has_equiv:
                add_strict_issue(
                    "missing_equivalence",
                    "CLAIM_ASSEMBLY.md missing non-empty '## Known-method equivalence' section",
                    file_name="CLAIM_ASSEMBLY.md",
                )

    triage_verdict = str(meta.get("triage_verdict", "")).strip() or "missing"
    return {
        "pc_dir": str(pc_path),
        "triage_verdict": triage_verdict,
        "dead_end": triage_verdict == "dead_end",
        "strict": strict,
        "has_known_method_equivalence": has_equiv,
        "lean_theorems": theorem_count,
        "closed_literal": closed_literal_count,
        "closed_literal_fraction": closed_literal_fraction,
        "rust_tests": rust_tests_static,
        "kernel_summary": str(meta.get("kernel_summary", "")).strip(),
        "next_action": str(meta.get("next_action", "")).strip(),
        "assembly_path": str(assembly_path) if assembly_path.is_file() else "",
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "strict_offenders": strict_offenders,
    }
