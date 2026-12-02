"""Top-level `snifftest sniff <manuscript-dir>` orchestrator.

Runs the four verification stages in fixed deterministic order:
  1. ``refs``       — bibliography verification & retraction checks (offline unless fixtures or ``--online``)
  2. ``stats``      — text-mode statcheck + table/YAML/CSV forensic stats + column forensics (100% offline)
  3. ``prior-art``  — OA prior-art neighborhood & known-method equivalence check (offline unless fixtures or ``--online``)
  4. ``pc``         — Lean 4 (`Init`-only) + pure-`std` Rust parallel construction lint & verify (100% offline)

100% offline by default: stages requiring network access report ``SKIPPED`` unless
``--online`` or the corresponding fixture path (``--refs-fixtures`` / ``--prior-art-fixtures``)
is explicitly passed.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from . import __version__
from .harvest.http import FixtureStore, PoliteHttpClient
from .harvest.prior_art import run_prior_art
from .harvest.sources import DEFAULT_SOURCES
from .pc.lint import lint_one
from .pc.tool import check_toolchains, verify_one
from .refs.verify import (
    HARD_ISSUE_VERDICTS,
    VERDICT_NOT_FOUND,
    VERDICT_RESOLVED,
    NoReferencesSectionError,
    verify_file,
)
from .stats.columns import check_columns_csv
from .stats.rawcheck import check_raw_data
from .stats.report import (
    VERDICTS as STATS_VERDICTS,
    csv_to_table_spec,
    run_table_checks,
)
from .stats.text import check_reported_tests

_SUMMARY_CSV_COLS = {
    "mean",
    "sd",
    "percentage",
    "pct",
    "baseline",
    "end",
    "reported_change",
    "sd_pre",
    "sd_post",
    "sd_change",
    "median",
    "q1",
    "q3",
    "baseline_p",
    "ci_lower",
    "ci_upper",
    "claimed_change",
    "n_perm",
}


def _csv_looks_like_summary(path: Path) -> bool:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
    if not header:
        return False
    lower = {h.strip().lower() for h in header}
    return bool(lower & _SUMMARY_CSV_COLS)


def _find_first(base: Path, candidates: Sequence[str]) -> Optional[Path]:
    for rel in candidates:
        p = base / rel
        if p.is_file():
            return p
    return None


def _find_pc_dir(base: Path) -> Optional[Path]:
    for rel in ("parallel_construction", "analysis/parallel_construction"):
        p = base / rel
        if p.is_dir():
            return p
    return None


def _sources_from_fixture_store(store: FixtureStore) -> List[str]:
    """Infer which harvest sources have entries in a FixtureStore to avoid spurious misses."""
    detected: List[str] = []
    keys_text = "\n".join(store.keys()).lower()
    mapping = (
        ("openalex", "api.openalex.org"),
        ("arxiv", "arxiv.org/api/query"),
        ("semantic_scholar", "api.semanticscholar.org"),
        ("biorxiv", "api.biorxiv.org/details/biorxiv"),
        ("medrxiv", "api.biorxiv.org/details/medrxiv"),
    )
    for name, marker in mapping:
        if marker in keys_text:
            detected.append(name)
    return detected or list(DEFAULT_SOURCES)


def _rel_display(path: Optional[Path], base: Path) -> str:
    if path is None:
        return "—"
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _run_refs_stage(
    manuscript_dir: Path,
    *,
    online: bool,
    refs_fixtures: Optional[Path],
    contact: Optional[str],
    manuscript_path: Optional[Path],
) -> Dict[str, Any]:
    ref_path = _find_first(
        manuscript_dir,
        (
            "references.txt",
            "references.bib",
            "source_materials/references.txt",
            "source_materials/references.bib",
        ),
    )
    if ref_path is None:
        ref_path = manuscript_path

    source_label = _rel_display(ref_path, manuscript_dir)
    if ref_path is None:
        return {
            "stage": 1,
            "name": "refs",
            "pillar": "Reference & retraction check",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "no references.txt, references.bib, or manuscript found",
            "source": source_label,
            "details": {"reason": "no_input"},
        }

    if not online and refs_fixtures is None:
        return {
            "stage": 1,
            "name": "refs",
            "pillar": "Reference & retraction check",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "offline — pass --online or --refs-fixtures",
            "source": source_label,
            "details": {"reason": "offline"},
        }

    if refs_fixtures is not None:
        store = FixtureStore.load(refs_fixtures)
        client = PoliteHttpClient(
            contact=contact,
            use_cache=False,
            fixture_store=store,
            fixture_mode="replay",
        )
    else:
        client = PoliteHttpClient(contact=contact, use_cache=True, fixture_mode="live")

    mode = "auto"
    if ref_path.suffix.lower() == ".bib":
        mode = "bibtex"
    elif ref_path.name.lower() == "references.txt":
        mode = "auto"

    try:
        report = verify_file(ref_path, mode=mode, client=client)
    except NoReferencesSectionError as exc:
        return {
            "stage": 1,
            "name": "refs",
            "pillar": "Reference & retraction check",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "no References section in manuscript; body text is never sent",
            "source": source_label,
            "details": {"reason": "no_references_section", "message": str(exc)},
        }
    counts = report.get("summary", {})
    n_fail = sum(int(counts.get(v, 0)) for v in HARD_ISSUE_VERDICTS)
    n_flag = int(counts.get(VERDICT_NOT_FOUND, 0))
    n_pass = int(counts.get(VERDICT_RESOLVED, 0))

    if n_fail > 0:
        status = "FAIL"
    elif n_flag > 0:
        status = "FLAG"
    elif report.get("total", 0) == 0:
        status = "SKIPPED"
    else:
        status = "PASS"

    hard_notes = [
        f"[{r['index']}] {r['verdict']} ({r.get('extracted_doi') or r.get('resolved_id') or 'no-id'})"
        for r in report.get("results", [])
        if r.get("verdict") in HARD_ISSUE_VERDICTS
    ]
    summary = (
        f"{report.get('total', 0)} refs: {n_pass} resolved, {n_fail} hard issues, {n_flag} not found"
    )
    if hard_notes:
        summary += " (" + "; ".join(hard_notes[:3]) + ")"

    return {
        "stage": 1,
        "name": "refs",
        "pillar": "Reference & retraction check",
        "status": status,
        "fail": n_fail,
        "flag": n_flag,
        "pass": n_pass,
        "summary": summary,
        "source": source_label,
        "details": report,
    }


def _load_structured_spec(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(raw)
    return yaml.safe_load(raw)


def _run_stats_stage(
    manuscript_dir: Path,
    *,
    manuscript_path: Optional[Path],
) -> Dict[str, Any]:
    all_findings: List[Dict[str, Any]] = []
    sources_used: List[str] = []
    sub_reports: List[Dict[str, Any]] = []

    # 1. Text-mode statcheck on manuscript
    if manuscript_path is not None:
        text = manuscript_path.read_text(encoding="utf-8", errors="replace")
        rel = _rel_display(manuscript_path, manuscript_dir)
        text_rep = check_reported_tests(text, source=rel)
        sources_used.append(rel)
        sub_reports.append(text_rep)
        all_findings.extend(text_rep.get("findings", []))

    # 2. Structured stats.yaml / stats.yml / stats.json
    spec_candidates = [
        manuscript_dir / "stats.yaml",
        manuscript_dir / "stats.yml",
        manuscript_dir / "stats.json",
        manuscript_dir / "analysis" / "stats_tables.json",
    ]
    tables_dir = manuscript_dir / "tables"
    if tables_dir.is_dir():
        for ext in ("*.yaml", "*.yml", "*.json"):
            spec_candidates.extend(sorted(tables_dir.glob(ext)))

    seen_specs: set[Path] = set()
    for sp in spec_candidates:
        if not sp.is_file():
            continue
        resolved = sp.resolve()
        if resolved in seen_specs:
            continue
        seen_specs.add(resolved)
        rel = _rel_display(sp, manuscript_dir)
        data = _load_structured_spec(sp)
        if not isinstance(data, dict):
            continue
        sources_used.append(rel)
        # Optional rawcheck entries inside stats.yaml
        rawchecks = data.get("rawcheck")
        if isinstance(rawchecks, list):
            for rc_entry in rawchecks:
                if not isinstance(rc_entry, dict):
                    continue
                csv_rel = rc_entry.get("data_csv")
                rep_rel = rc_entry.get("reported")
                if csv_rel and rep_rel:
                    csv_p = manuscript_dir / str(csv_rel)
                    rep_p = manuscript_dir / str(rep_rel)
                    if csv_p.is_file() and rep_p.is_file():
                        rc_rep = check_raw_data(
                            csv_p,
                            rep_p,
                            group_col=rc_entry.get("group_col"),
                            source=_rel_display(csv_p, manuscript_dir),
                        )
                        sub_reports.append(rc_rep)
                        all_findings.extend(rc_rep.get("findings", []))
        # Table checks
        table_rep = run_table_checks(data, source=rel)
        if table_rep.get("findings"):
            sub_reports.append(table_rep)
            all_findings.extend(table_rep.get("findings", []))

    # 3. CSV files under tables/ (and fallback source_materials/*.csv)
    csv_files: List[Path] = []
    if tables_dir.is_dir():
        csv_files.extend(sorted(tables_dir.glob("*.csv")))
    sm_dir = manuscript_dir / "source_materials"
    if sm_dir.is_dir():
        csv_files.extend(sorted(sm_dir.glob("*.csv")))

    for csv_path in csv_files:
        rel = _rel_display(csv_path, manuscript_dir)
        sources_used.append(rel)
        if _csv_looks_like_summary(csv_path):
            spec = csv_to_table_spec(csv_path)
            rep = run_table_checks(spec, source=rel)
        else:
            rep = check_columns_csv(csv_path)
            rep["source"] = rel
        sub_reports.append(rep)
        all_findings.extend(rep.get("findings", []))

    if not sources_used:
        return {
            "stage": 2,
            "name": "stats",
            "pillar": "Text + table + column forensics",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "no manuscript, stats.yaml, or tables/*.csv found",
            "source": "—",
            "details": {"reason": "no_input", "findings": []},
        }

    counts = {v: 0 for v in STATS_VERDICTS}
    for f in all_findings:
        v = f.get("verdict", "UNDETERMINED")
        counts[v] = counts.get(v, 0) + 1

    if counts["FAIL"] > 0:
        status = "FAIL"
    elif counts["FLAG"] > 0:
        status = "FLAG"
    else:
        status = "PASS"

    summary = (
        f"{len(all_findings)} checks: {counts['FAIL']} FAIL, "
        f"{counts['FLAG']} FLAG, {counts['PASS']} PASS, {counts['UNDETERMINED']} UNDETERMINED"
    )
    return {
        "stage": 2,
        "name": "stats",
        "pillar": "Text + table + column forensics",
        "status": status,
        "fail": counts["FAIL"],
        "flag": counts["FLAG"],
        "pass": counts["PASS"],
        "undetermined": counts["UNDETERMINED"],
        "summary": summary,
        "source": ", ".join(sources_used),
        "details": {
            "counts": counts,
            "sources": sources_used,
            "findings": all_findings,
        },
    }


def _run_prior_art_stage(
    manuscript_dir: Path,
    *,
    online: bool,
    prior_art_fixtures: Optional[Path],
    contact: Optional[str],
    pc_dir: Optional[Path],
) -> Dict[str, Any]:
    query_path = _find_first(
        manuscript_dir,
        (
            "prior_art_query.txt",
            "prior_art_query.md",
            "prior_art_query.json",
            "prior_art.txt",
            "analysis/prior_art_query.txt",
            "analysis/prior_art_query.md",
        ),
    )
    source_label = _rel_display(query_path, manuscript_dir)
    if query_path is None:
        return {
            "stage": 3,
            "name": "prior-art",
            "pillar": "OA neighborhood & equivalence",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "no prior_art_query.{txt,md,json} found",
            "source": source_label,
            "details": {"reason": "no_input"},
        }

    if not online and prior_art_fixtures is None:
        return {
            "stage": 3,
            "name": "prior-art",
            "pillar": "OA neighborhood & equivalence",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "offline — pass --online or --prior-art-fixtures",
            "source": source_label,
            "details": {"reason": "offline"},
        }

    if prior_art_fixtures is not None:
        store = FixtureStore.load(prior_art_fixtures)
        sources = _sources_from_fixture_store(store)
        client = PoliteHttpClient(
            contact=contact,
            use_cache=False,
            fixture_store=store,
            fixture_mode="replay",
        )
    else:
        sources = list(DEFAULT_SOURCES)
        client = PoliteHttpClient(contact=contact, use_cache=True, fixture_mode="live")

    report = run_prior_art(query_path, sources=sources, max_results=20, top_k=10, client=client)
    candidates = report.get("candidates", [])
    high_overlap = [c for c in candidates if float(c.get("score", 0.0)) >= 0.5]

    equiv_documented = False
    if pc_dir is not None and (pc_dir / "CLAIM_ASSEMBLY.md").is_file():
        from .pc.lint import has_known_method_equivalence

        equiv_documented = has_known_method_equivalence(
            (pc_dir / "CLAIM_ASSEMBLY.md").read_text(encoding="utf-8")
        )

    n_flag = len(high_overlap)
    n_pass = max(0, len(candidates) - n_flag)
    if high_overlap:
        status = "FLAG"
        top_title = high_overlap[0]["title"][:60]
        equiv_note = (
            "equivalence documented in CLAIM_ASSEMBLY.md"
            if equiv_documented
            else "check known-method equivalence"
        )
        summary = (
            f"{len(candidates)} candidates ({len(high_overlap)} high-overlap; "
            f"top: \"{top_title}\") — {equiv_note}"
        )
    else:
        status = "PASS"
        summary = f"{len(candidates)} prior-art candidates harvested (no high-overlap flags)"

    report["high_overlap_count"] = len(high_overlap)
    report["equivalence_documented"] = equiv_documented

    return {
        "stage": 3,
        "name": "prior-art",
        "pillar": "OA neighborhood & equivalence",
        "status": status,
        "fail": 0,
        "flag": n_flag,
        "pass": n_pass,
        "summary": summary,
        "source": source_label,
        "details": report,
    }


def _run_pc_stage(
    manuscript_dir: Path,
    *,
    pc_dir: Optional[Path],
    strict: bool = True,
) -> Dict[str, Any]:
    source_label = _rel_display(pc_dir, manuscript_dir)
    if pc_dir is None:
        return {
            "stage": 4,
            "name": "pc",
            "pillar": "Lean 4 / Rust construction",
            "status": "SKIPPED",
            "fail": 0,
            "flag": 0,
            "pass": 0,
            "summary": "no parallel_construction/ directory found",
            "source": source_label,
            "details": {"reason": "no_input", "triage_verdict": None},
        }

    tc = check_toolchains()
    has_tc = bool(tc["lake"] and tc["cargo"])
    res = verify_one(pc_dir, strict=strict, require_toolchains=False)

    n_fail = len(res.get("errors", []))
    n_warn = len(res.get("warnings", []))
    verdict = res.get("triage_verdict", "missing")
    n_pass = int(res.get("lean_theorems", 0)) + int(res.get("rust_tests", 0))

    if n_fail > 0:
        status = "FAIL"
    elif verdict == "dead_end":
        status = "FAIL"
    elif n_warn > 0:
        status = "FLAG"
    else:
        status = "PASS"

    tc_note = "verified with lake+cargo" if has_tc else "static lint + results.json (lake/cargo absent)"
    summary = (
        f"verdict={verdict}, lean={res['lean_theorems']} theorems, "
        f"rust={res['rust_tests']} tests ({tc_note})"
    )
    if n_fail > 0:
        summary += f" — {n_fail} error(s)"

    return {
        "stage": 4,
        "name": "pc",
        "pillar": "Lean 4 / Rust construction",
        "status": status,
        "fail": n_fail,
        "flag": n_warn,
        "pass": n_pass,
        "summary": summary,
        "source": source_label,
        "details": res,
    }


def run_sniff(
    manuscript_dir: Path | str,
    *,
    online: bool = False,
    refs_fixtures: Optional[Path | str] = None,
    prior_art_fixtures: Optional[Path | str] = None,
    contact: Optional[str] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Run all four SniffTest stages on ``manuscript_dir`` and return a structured report dict."""
    base = Path(manuscript_dir).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"manuscript directory not found: {base}")

    refs_fx = Path(refs_fixtures).resolve() if refs_fixtures is not None else None
    if refs_fx is not None and not refs_fx.exists():
        raise FileNotFoundError(f"refs fixtures path not found: {refs_fx}")

    pa_fx = Path(prior_art_fixtures).resolve() if prior_art_fixtures is not None else None
    if pa_fx is not None and not pa_fx.exists():
        raise FileNotFoundError(f"prior-art fixtures path not found: {pa_fx}")

    manuscript_path = _find_first(
        base,
        (
            "manuscript.md",
            "manuscript.txt",
            "source_materials/manuscript.md",
            "source_materials/manuscript.txt",
        ),
    )
    pc_dir = _find_pc_dir(base)

    stages = [
        _run_refs_stage(
            base,
            online=online,
            refs_fixtures=refs_fx,
            contact=contact,
            manuscript_path=manuscript_path,
        ),
        _run_stats_stage(base, manuscript_path=manuscript_path),
        _run_prior_art_stage(
            base,
            online=online,
            prior_art_fixtures=pa_fx,
            contact=contact,
            pc_dir=pc_dir,
        ),
        _run_pc_stage(base, pc_dir=pc_dir, strict=strict),
    ]

    pc_details = stages[3].get("details", {})
    triage_verdict = pc_details.get("triage_verdict")
    any_fail = any(s["status"] == "FAIL" for s in stages)
    stinks = bool(any_fail or triage_verdict == "dead_end")

    overall_status = "FAIL" if stinks else (
        "FLAG" if any(s["status"] == "FLAG" for s in stages) else "PASS"
    )

    return {
        "schema": "snifftest-sniff/1",
        "version": __version__,
        "manuscript_dir": base.name,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "online" if online else "offline",
        "overall_status": overall_status,
        "triage_verdict": triage_verdict,
        "stinks": stinks,
        "stages": stages,
    }


def format_sniff_markdown(report: Dict[str, Any], *, quiet: bool = False) -> str:
    """Render a `snifftest sniff` report as concise GitHub-flavored Markdown."""

    def _esc(val: Any) -> str:
        return str(val).replace("|", "\\|").replace("\n", " ").strip()

    lines = [
        f"# SniffTest Report — `{report['manuscript_dir']}`",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Overall status:** `{report['overall_status']}`",
    ]
    if report.get("triage_verdict"):
        lines.append(f"- **Construction triage verdict:** `{report['triage_verdict']}`")
    lines.extend(
        [
            "",
            "| Stage | Pillar | Status | FAIL | FLAG | PASS | Source | Summary |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
        ]
    )

    for s in report.get("stages", []):
        lines.append(
            f"| {s['stage']}. {s['name']} | {_esc(s['pillar'])} | **{s['status']}** | "
            f"{s['fail']} | {s['flag']} | {s['pass']} | `{_esc(s['source'])}` | "
            f"{_esc(s['summary'])} |"
        )

    # Detailed findings section for non-clean stages
    detail_blocks: List[str] = []

    refs_stage = report["stages"][0]
    if refs_stage["status"] in ("FAIL", "FLAG"):
        ref_lines = ["## Reference Findings", ""]
        for item in refs_stage.get("details", {}).get("results", []):
            if item["verdict"] != VERDICT_RESOLVED:
                flags = "; ".join(item.get("flags") or ["unverified"])
                ref_lines.append(
                    f"- `[{item['index']}]` **{item['verdict']}** (`{item.get('extracted_doi') or item.get('resolved_id') or 'no-id'}`): {flags}"
                )
        if len(ref_lines) > 2:
            detail_blocks.append("\n".join(ref_lines))

    stats_stage = report["stages"][1]
    if stats_stage["status"] in ("FAIL", "FLAG"):
        stat_lines = ["## Forensic Statistics Findings", ""]
        for f in stats_stage.get("details", {}).get("findings", []):
            if f["verdict"] in ("FAIL", "FLAG"):
                stat_lines.append(
                    f"- **{f['verdict']}** `{f['check']}` ({f['target']}): {f['detail']}"
                )
        if len(stat_lines) > 2:
            detail_blocks.append("\n".join(stat_lines))

    pa_stage = report["stages"][2]
    if pa_stage["status"] in ("FAIL", "FLAG", "PASS") and pa_stage.get("details", {}).get("candidates"):
        pa_lines = ["## Prior-Art Candidates", ""]
        for cand in pa_stage["details"]["candidates"][:5]:
            ident = cand.get("doi") or (
                f"arXiv:{cand['arxiv_id']}" if cand.get("arxiv_id") else "—"
            )
            pa_lines.append(
                f"- #{cand['rank']} (score={cand['score']:.3f}, {cand.get('year') or '—'}): "
                f"{cand['title']} (`{ident}`)"
            )
        detail_blocks.append("\n".join(pa_lines))

    pc_stage = report["stages"][3]
    if pc_stage["status"] != "SKIPPED":
        pc_det = pc_stage.get("details", {})
        pc_lines = [
            "## Parallel Construction Summary",
            "",
            f"- **Triage verdict:** `{pc_det.get('triage_verdict')}`",
            f"- **Lean theorems:** `{pc_det.get('lean_theorems', 0)}` (closed-literal: `{pc_det.get('closed_literal', 0)}`)",
            f"- **Rust tests:** `{pc_det.get('rust_tests', 0)}`",
        ]
        if pc_det.get("kernel_summary"):
            pc_lines.append(f"- **Kernel summary:** {pc_det['kernel_summary']}")
        for err in pc_det.get("errors", []):
            pc_lines.append(f"- **ERROR:** {err}")
        for warn in pc_det.get("warnings", []):
            pc_lines.append(f"- **WARNING:** {warn}")
        detail_blocks.append("\n".join(pc_lines))

    if detail_blocks:
        lines.append("")
        lines.append("\n\n".join(detail_blocks))

    if report.get("stinks") and not quiet:
        verdict_note = (
            f" (construction verdict: {report['triage_verdict']})"
            if report.get("triage_verdict")
            else ""
        )
        lines.extend(["", f"Verdict: {report['overall_status']}{verdict_note} — It stinks!"])

    return "\n".join(lines) + "\n"


def write_sniff_outputs(
    report: Dict[str, Any],
    out_path: Path,
    *,
    quiet: bool = False,
) -> Tuple[Path, Path]:
    """Write both Markdown and JSON reports derived from ``out_path``."""
    target = Path(out_path)
    if target.is_dir():
        md_path = target / "snifftest_report.md"
        json_path = target / "snifftest_report.json"
    elif target.suffix.lower() == ".json":
        json_path = target
        md_path = target.with_suffix(".md")
    else:
        md_path = target
        json_path = target.with_suffix(".json")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(format_sniff_markdown(report, quiet=quiet), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path
