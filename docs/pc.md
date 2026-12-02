# Pillar 1 — Lean 4 & Rust Parallel Construction (`snifftest pc`)

`snifftest pc` scaffolds, compiles, lints, and verifies offline **parallel constructions**: minimal, zero-dependency formalizations of a manuscript's mathematical and numerical claims in **Lean 4.36.0 (`Init`-only)** and **pure-`std` Rust**.

## Core Principles

1. **Known-method equivalence first:** Before proving downstream properties of a proposed score, loss, estimator, or update rule, ask whether it equals an existing known method up to reparametrisation, a strictly monotone transform, or a fixed hyperparameter. If so, prove the equivalence in Lean — that is often the single highest-value result in a review.
2. **100% offline, zero external dependencies:**
   - **Lean 4:** `leanprover/lean4:v4.36.0` using `Init` only (no Mathlib, no external `require` entries in `lakefile.toml`). Clear denominators over `Nat`/`Int` and discharge linear arithmetic with `omega` or `decide`.
   - **Rust:** Stable Rust (edition 2021) using `std` only (empty `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]` in `Cargo.toml`).
3. **Zero proof holes:** `sorry`, `admit`, custom `axiom` declarations, and `native_decide` are hard errors in every mode (including `--lenient`).
4. **Anti-padding strict lint (enabled by default):**
   - `CLAIM_ASSEMBLY.md` must include YAML frontmatter with `triage_verdict` strictly in:
     - `real_kernel` — genuine surviving mathematical/algorithmic kernel
     - `narrower_theorem` — core claim holds only under narrower explicit hypotheses
     - `known_subsumed` — proposed method reduces to an existing known method
     - `dead_end` — central claim is refuted or vacuous (triggers `"It stinks!"` unless `--quiet`/`--json`)
   - `CLAIM_ASSEMBLY.md` must include a non-empty `## Known-method equivalence` section (not blank, not HTML comments only, not `TODO`).
   - **Closed-literal theorem rules:** Any theorem with no binders (`(x : T)`, `∀`, `∃`, `fun`/`λ`) proved by a single closed tactic (`rfl`, `by decide`, `by omega`, `by simp`, `by norm_num`) must:
     1. Be preceded by a `/-- ... -/` docstring containing an explicit manuscript citation (`Eq.`, `Section`, `§`, `Table`, `Figure`, `Theorem`, `Lemma`, `Proposition`, `Appendix`, or `line N`).
     2. Never use an overclaiming name (`counterexample`, `refut*`, `disprov*`, `impossib*`, `contradict*`, `violat*`, `fails`, `false`).
     3. Account for at most **50%** of all theorems in the construction (`closed_literal_fraction <= 0.5`).
   - Strict rules are **errors by default**; pass `--lenient` to downgrade them to warnings.

## Directory Layout

```text
<manuscript-dir>/
└── parallel_construction/
    ├── .gitignore                 # ignores lean/.lake/ and rust/target/
    ├── CLAIM_ASSEMBLY.md          # YAML frontmatter + claim table + ## Known-method equivalence
    ├── results.json               # deterministic JSON emitted by `cargo run --release --quiet`
    ├── lean/
    │   ├── lean-toolchain         # leanprover/lean4:v4.36.0
    │   ├── lakefile.toml          # Init-only, zero require entries
    │   └── ParallelConstruction.lean
    └── rust/
        ├── Cargo.toml             # pure std, empty [dependencies]
        └── src/
            └── main.rs            # #[test] suite + deterministic JSON stdout
```

All `snifftest pc` commands accept either `<manuscript-dir>` or `<manuscript-dir>/parallel_construction` directly.

## Toolchain Discovery

`snifftest pc build` and `snifftest pc verify` locate `lake` and `cargo` by searching:
1. The current `PATH` first, then
2. `$HOME/.elan/bin` and `$HOME/.cargo/bin`.

If either binary is absent, `build` and `verify` fail immediately with an actionable installation message. `snifftest pc lint`, `scaffold`, and `prompt` require only Python.

## CLI Reference

```bash
# Create starter Lean 4 + Rust files and CLAIM_ASSEMBLY.md template
snifftest pc scaffold path/to/manuscript_dir

# Print a self-contained construction prompt (with known-method-equivalence-first & no-padding rules)
snifftest pc prompt path/to/manuscript_dir

# Fast static lint (no lake/cargo required; strict rules are errors by default)
snifftest pc lint path/to/manuscript_dir
snifftest pc lint path/to/manuscript_dir --lenient --json

# Compile Lean (`lake build`), run Rust (`cargo test --release`), and write results.json
snifftest pc build path/to/manuscript_dir

# Full verification: static lint + lake build + cargo test + cargo run JSON + results.json check
snifftest pc verify path/to/manuscript_dir
snifftest pc verify path/to/manuscript_dir --json
```
