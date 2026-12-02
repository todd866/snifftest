"""Shared Finding/Report contract and table-mode forensic check runner.

All checks in `snifftest.stats` emit plain dicts that normalize cleanly into
the shared Finding/Report schema:

    Finding = {
        "check": "<check name>",
        "verdict": "PASS" | "FLAG" | "FAIL" | "UNDETERMINED",
        "target": "<human label>",
        "inputs": {<inputs>},
        "detail": "<one-line explanation>",
        "ref": "<published method citation>",
        optional "anchor": "<matched text>",
        optional "page": <1-based page int>,
    }

    Report = {
        "source": "<input path or label>",
        "mode": "table" | "text" | "columns",
        "counts": {"PASS": n, "FLAG": n, "FAIL": n, "UNDETERMINED": n},
        "dead_end": <bool: True iff counts["FAIL"] > 0>,
        "findings": [Finding, ...],
        "summary": "<one-line summary>",
    }

Verdict semantics (forensic cardinal rule):
  - FAIL         — arithmetically impossible as reported (hard inconsistency)
  - FLAG         — suspicious or discrepant, not proven impossible
  - PASS         — consistent within rounding
  - UNDETERMINED — cannot test / insufficient data; never treated as bad news
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

from ._helpers import _as_str, _dp_from_str, _int, _num, infer_column_dp

__all__ = [
    "VERDICTS",
    "CHECK_REFS",
    "verdict_of",
    "verdict_from_result",
    "make_finding",
    "finding_from_result",
    "build_report",
    "has_hard_inconsistency",
    "format_markdown_table",
    "csv_to_table_spec",
    "run_table_checks",
]

VERDICTS = ("PASS", "FLAG", "FAIL", "UNDETERMINED")

CHECK_REFS = {
    "grim": "Brown & Heathers 2017",
    "grim_percentage": "Brown & Heathers 2017",
    "grim_row": "Brown & Heathers 2017",
    "grimmer": "Anaya 2016; Heathers & Brown 2019",
    "sprite": "Heathers et al. 2018",
    "debit": "Heathers & Brown 2019",
    "quick_sd_check": "Heathers 2025",
    "check_sd_positive": "Heathers 2025",
    "check_sd_se_confusion": "Heathers 2025",
    "check_frozen_sds": "Heathers 2025",
    "variance_ratio_test": "Heathers 2025",
    "effect_size_consistency": "Heathers 2025",
    "carlisle_stouffer_fisher": "Carlisle 2017",
    "stalt": "Heathers 2025",
    "benfords_law": "Benford 1938",
    "check_ttest_independent": "Heathers 2025",
    "check_ttest_paired": "Heathers 2025",
    "sample_size_from_t": "Heathers 2025",
    "check_anova_oneway": "Heathers 2025",
    "check_anova_twoway": "Heathers 2025",
    "check_chi_squared": "Heathers 2025",
    "check_correlation_stat": "Heathers 2025",
    "check_regression_stats": "Heathers 2025",
    "check_odds_risk_ratio": "Heathers 2025",
    "correlation_bound": "Jane 2024",
    "check_change_arithmetic": "Heathers 2025",
    "check_contingency_table": "Heathers 2025",
    "check_mean_median_consistency": "Wan et al. 2014; Luo et al. 2018; Hozo et al. 2005",
    "check_correlation_matrix_psd": "Heathers 2025",
    "check_permutation_p_floor": "Phipson & Smyth 2010",
    "check_subgroup_aggregate": "SniffTest aggregate consistency",
    "check_relative_change": "SniffTest relative-change verification",
    "check_mean_sd_ci": "Heathers 2025",
    "check_pre_post_column_swap": "SniffTest table-layout diagnostics",
    "raw_summary": "SniffTest raw-data verification",
    "raw_correlation": "SniffTest raw-data verification",
    "raw_ttest": "SniffTest raw-data verification",
    "column_forensics": "SniffTest exact column forensics",
    "p_recalculation": "Nuijten et al. 2016 (statcheck)",
}


def verdict_of(result: dict) -> str:
    """Map a forensic check result dict to one of PASS/FLAG/FAIL/UNDETERMINED."""
    detail = str(result.get("detail", ""))
    for key, default in (
        ("possible", "FAIL"),
        ("plausible", "FAIL"),
        ("consistent", "FLAG"),
    ):
        if key in result:
            value = result[key]
            if value is None:
                return "UNDETERMINED"
            if bool(value):
                return "FLAG" if detail.startswith("FLAG") else "PASS"
            if detail.startswith("FLAG"):
                return "FLAG"
            if detail.startswith("FAIL"):
                return "FAIL"
            return default
    if "suspicious" in result:
        return "FLAG" if result["suspicious"] else "PASS"
    if "flags" in result:
        flags = result.get("flags") or []
        if not flags:
            return "PASS"
        if any("IMPOSSIBLE" in str(flag).upper() for flag in flags):
            return "FAIL"
        return "FLAG"
    return "UNDETERMINED"


def verdict_from_result(result: dict) -> str:
    """Alias for `verdict_of()`."""
    return verdict_of(result)


def make_finding(
    check: str,
    verdict: str,
    target: str,
    inputs: dict,
    detail: str,
    ref: str,
    anchor: Optional[str] = None,
    page: Optional[int] = None,
) -> dict:
    """Construct a Finding dict."""
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict: {verdict!r}")
    finding: dict = {
        "check": check,
        "verdict": verdict,
        "target": target,
        "inputs": inputs,
        "detail": detail,
        "ref": ref,
    }
    if anchor is not None:
        finding["anchor"] = anchor
    if page is not None:
        finding["page"] = page
    return finding


def finding_from_result(
    check: str,
    result: dict,
    target: str,
    inputs: dict,
    ref: Optional[str] = None,
    anchor: Optional[str] = None,
    page: Optional[int] = None,
) -> dict:
    """Convert a raw check result dict into a Finding."""
    return make_finding(
        check,
        verdict_of(result),
        target,
        inputs,
        str(result.get("detail", "")),
        ref if ref is not None else CHECK_REFS.get(check, ""),
        anchor=anchor,
        page=page,
    )


def has_hard_inconsistency(report: dict) -> bool:
    """Return True if the report contains at least one hard FAIL finding."""
    counts = report.get("counts") or {}
    return int(counts.get("FAIL", 0)) > 0


def build_report(source: str, mode: str, findings: List[dict]) -> dict:
    """Assemble a Report dict with verdict counts, `dead_end` flag, and summary."""
    counts = {verdict: 0 for verdict in VERDICTS}
    for finding in findings:
        counts[finding["verdict"]] += 1
    dead_end = counts["FAIL"] > 0
    summary = (
        f"{len(findings)} checks: {counts['FAIL']} impossible, "
        f"{counts['FLAG']} flagged, {counts['PASS']} passed, "
        f"{counts['UNDETERMINED']} undetermined"
    )
    return {
        "source": source,
        "mode": mode,
        "counts": counts,
        "dead_end": dead_end,
        "findings": findings,
        "summary": summary,
    }


def format_markdown_table(report: dict) -> str:
    """Render a Report's findings as a compact GitHub-flavored Markdown table."""

    def _esc(text: str) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ").strip()

    lines = [
        "| Verdict | Check | Target | Detail | Ref |",
        "| --- | --- | --- | --- | --- |",
    ]
    findings = report.get("findings") or []
    if not findings:
        lines.append("| UNDETERMINED | — | — | No checkable statistics found | — |")
    else:
        for f in findings:
            lines.append(
                f"| {_esc(f['verdict'])} | {_esc(f['check'])} | "
                f"{_esc(f['target'])} | {_esc(f['detail'])} | {_esc(f.get('ref', ''))} |"
            )
    return "\n".join(lines)


def _entries(table: dict, key: str) -> List[dict]:
    section = table.get(key)
    if not isinstance(section, list):
        return []
    return [e for e in section if isinstance(e, dict)]


def _safe(
    check: str, fn: Callable, target: str, inputs: dict, **kwargs
) -> dict:
    """Run a check safely: exceptions map to UNDETERMINED, never FAIL."""
    try:
        result = fn(**kwargs)
    except Exception as exc:
        result = {
            "detail": (
                f"UNDETERMINED: could not run {check} "
                f"({type(exc).__name__}: {exc}) — cannot test"
            )
        }
    if isinstance(result, list):
        result = result[-1] if result else {"detail": "UNDETERMINED: empty result"}
    if not isinstance(result, dict):
        result = {"detail": f"UNDETERMINED: {check} returned no result dict"}
    return finding_from_result(check, result, target, inputs)


def csv_to_table_spec(
    path: Union[str, Path],
    granularity: Optional[float] = None,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> dict:
    """Convert a summary-statistics CSV file into a table-mode spec dict.

    Recognized column names (case-insensitive, all optional):
      - `variable` / `name` (variable name), `group` (group name)
      - `n`, `mean`, `sd`, `dp`, `granularity`, `binary` (`true`/`1`),
        `lo` / `min`, `hi` / `max`, `baseline_p`, `baseline_p_type`
      - `percentage` (checked with `grim_percentage` using `n`)
      - `baseline`, `end`, `change` / `reported_change` (change arithmetic)
      - `sd_pre`, `sd_post`, `sd_change` (correlation bound)
      - `median`, `q1`, `q3` (mean/SD vs median/IQR consistency)
    """
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    spec: dict = {"meta": {"source": str(path)}}
    scale: dict = {}
    if granularity is not None:
        scale["granularity"] = granularity
    if lo is not None:
        scale["lo"] = lo
    if hi is not None:
        scale["hi"] = hi
    if scale:
        spec["scale"] = scale

    vars_by_name: Dict[str, dict] = {}
    percentages: List[dict] = []
    changes: List[dict] = []
    pre_post: List[dict] = []
    mean_median: List[dict] = []
    mean_sd_ci: List[dict] = []
    relative_changes: List[dict] = []
    permutation_tests: List[dict] = []
    binary_entries: List[dict] = []
    stalt_ps: List[str] = []

    for idx, raw_row in enumerate(rows):
        row = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k}
        vname = row.get("variable") or row.get("name") or f"row_{idx + 1}"
        gname = row.get("group") or "all"

        def _nonempty(key: str) -> Optional[str]:
            val = row.get(key)
            return val if val not in (None, "") else None

        n_val = _nonempty("n")
        mean_val = _nonempty("mean")
        sd_val = _nonempty("sd")
        pct_val = _nonempty("percentage") or _nonempty("pct")
        binary_flag = (row.get("binary") or "").lower() in ("1", "true", "yes")

        if binary_flag and mean_val is not None and sd_val is not None and n_val is not None:
            binary_entries.append(
                {"name": f"{vname} / {gname}", "mean": mean_val, "sd": sd_val, "n": n_val}
            )

        if mean_val is not None or sd_val is not None or _nonempty("baseline_p") is not None:
            v_entry = vars_by_name.setdefault(vname, {"name": vname, "groups": []})
            if _nonempty("granularity") is not None:
                v_entry["granularity"] = _num(_nonempty("granularity"))
            if _nonempty("dp") is not None:
                v_entry["dp"] = _int(_nonempty("dp"))
            if binary_flag:
                v_entry["binary"] = True
            if _nonempty("lo") is not None:
                v_entry["lo"] = _num(_nonempty("lo"))
            if _nonempty("hi") is not None:
                v_entry["hi"] = _num(_nonempty("hi"))
            if _nonempty("baseline_p") is not None:
                v_entry["baseline_p"] = _nonempty("baseline_p")
            if _nonempty("baseline_p_type") is not None:
                v_entry["baseline_p_type"] = _nonempty("baseline_p_type")

            if mean_val is not None or sd_val is not None:
                g_entry: dict = {"name": gname}
                if n_val is not None:
                    g_entry["n"] = n_val
                if mean_val is not None:
                    g_entry["mean"] = mean_val
                if sd_val is not None:
                    g_entry["sd"] = sd_val
                v_entry["groups"].append(g_entry)

        if pct_val is not None and n_val is not None:
            percentages.append(
                {"name": vname, "group": gname, "percentage": pct_val, "n": n_val}
            )

        b_val = _nonempty("baseline")
        e_val = _nonempty("end")
        c_val = _nonempty("reported_change") or _nonempty("change")
        if b_val is not None and e_val is not None and c_val is not None:
            changes.append(
                {"name": f"{vname} / {gname}", "baseline": b_val, "end": e_val, "reported_change": c_val}
            )

        sp_val = _nonempty("sd_pre")
        spo_val = _nonempty("sd_post")
        sc_val = _nonempty("sd_change")
        if sp_val is not None and spo_val is not None and sc_val is not None:
            pre_post.append(
                {"name": f"{vname} / {gname}", "sd_pre": sp_val, "sd_post": spo_val, "sd_change": sc_val}
            )

        med_val = _nonempty("median")
        q1_val = _nonempty("q1")
        q3_val = _nonempty("q3")
        if (
            mean_val is not None
            and sd_val is not None
            and med_val is not None
            and q1_val is not None
            and q3_val is not None
            and n_val is not None
        ):
            mm_item = {
                "name": f"{vname} / {gname}",
                "mean": mean_val,
                "sd": sd_val,
                "median": med_val,
                "q1": q1_val,
                "q3": q3_val,
                "n": n_val,
            }
            if _nonempty("min") is not None:
                mm_item["min_val"] = _nonempty("min")
            if _nonempty("max") is not None:
                mm_item["max_val"] = _nonempty("max")
            mean_median.append(mm_item)

        if _nonempty("p") is not None:
            stalt_ps.append(str(_nonempty("p")))

        ci_lo_val = _nonempty("ci_lower") or _nonempty("ci_lo")
        ci_hi_val = _nonempty("ci_upper") or _nonempty("ci_hi")
        if (
            mean_val is not None
            and sd_val is not None
            and ci_lo_val is not None
            and ci_hi_val is not None
        ):
            ci_item: dict = {
                "name": f"{vname} / {gname}",
                "mean": mean_val,
                "sd": sd_val,
                "ci_lower": ci_lo_val,
                "ci_upper": ci_hi_val,
            }
            if n_val is not None:
                ci_item["n"] = n_val
            if _nonempty("ci_level") is not None:
                ci_item["level"] = _num(_nonempty("ci_level"))
            mean_sd_ci.append(ci_item)

        claimed_rc = _nonempty("claimed_change") or _nonempty("claimed_relative_change")
        rc_before = _nonempty("before") or b_val
        rc_after = _nonempty("after") or e_val
        if claimed_rc is not None and rc_before is not None and rc_after is not None:
            relative_changes.append(
                {
                    "name": f"{vname} / {gname}",
                    "claimed": claimed_rc,
                    "before": rc_before,
                    "after": rc_after,
                }
            )

        n_perm_val = _nonempty("n_perm")
        perm_p_val = _nonempty("perm_p") or _nonempty("p")
        if n_perm_val is not None and perm_p_val is not None:
            perm_item: dict = {
                "name": f"{vname} / {gname}",
                "reported_p": perm_p_val,
                "n_perm": _int(n_perm_val),
            }
            if _nonempty("n_tests") is not None:
                perm_item["n_tests"] = _int(_nonempty("n_tests"))
            if _nonempty("correction") is not None:
                perm_item["correction"] = _nonempty("correction")
            permutation_tests.append(perm_item)

    if vars_by_name:
        spec["variables"] = list(vars_by_name.values())
    if percentages:
        spec["percentages"] = percentages
    if binary_entries:
        spec["binary"] = binary_entries
    if changes:
        spec["changes"] = changes
    if pre_post:
        spec["pre_post"] = pre_post
    if mean_median:
        spec["mean_median"] = mean_median
    if mean_sd_ci:
        spec["mean_sd_ci"] = mean_sd_ci
    if relative_changes:
        spec["relative_changes"] = relative_changes
    if permutation_tests:
        spec["permutation_tests"] = permutation_tests
    if stalt_ps:
        spec["p_values"] = stalt_ps
    return spec


def run_table_checks(table: dict, source: str = "") -> dict:
    """Run every applicable forensic check over a table spec dict and return a
    Report dict.

    Supported sections (all optional):
      - `scale`: `{lo, hi, granularity, convention, binary}`
      - `variables`: per-variable groups -> `grim`, `grimmer`, `debit` (if
        binary), `check_sd_positive`, `quick_sd_check`, `check_sd_se_confusion`,
        `variance_ratio_test`, `check_mean_median_consistency`, and
        `carlisle_stouffer_fisher` across collected `baseline_p` values
      - `percentages`: `grim_percentage`
      - `binary`: `debit`
      - `tests`: `ttest_independent`, `ttest_paired`, `sample_size_from_t`,
        `anova_oneway`, `anova_twoway`, `chi_squared`, `correlation`,
        `regression`, `odds_risk_ratio`, `effect_size`
      - `effect_sizes`: `effect_size_consistency`
      - `sd_se`: `check_sd_se_confusion`
      - `frozen_sds` / `longitudinal_sds`: `check_frozen_sds`
      - `pre_post`: `correlation_bound`
      - `changes`: `check_change_arithmetic`
      - `mean_median`: `check_mean_median_consistency`
      - `correlation_matrices`: `check_correlation_matrix_psd`
      - `contingency_tables`: `check_contingency_table`
      - `p_values` / `stalt`: `stalt`
    """
    from .baseline import carlisle_stouffer_fisher
    from .debit import debit
    from .digits import stalt
    from .granularity import grim, grim_percentage, grimmer
    from .recompute import (
        check_anova_oneway,
        check_anova_twoway,
        check_chi_squared,
        check_correlation_stat,
        check_odds_risk_ratio,
        check_permutation_p_floor,
        check_regression_stats,
        check_ttest_independent,
        check_ttest_paired,
        sample_size_from_t,
    )
    from .reporting import (
        check_change_arithmetic,
        check_contingency_table,
        check_correlation_matrix_psd,
        check_frozen_sds,
        check_mean_median_consistency,
        check_mean_sd_ci,
        check_pre_post_column_swap,
        check_relative_change,
        check_sd_positive,
        check_sd_se_confusion,
        check_subgroup_aggregate,
        correlation_bound,
        effect_size_consistency,
        quick_sd_check,
        variance_ratio_test,
    )

    if not isinstance(table, dict):
        raise ValueError("table-mode input must be a JSON object (dict)")

    findings: List[dict] = []

    scale_spec = table.get("scale") if isinstance(table.get("scale"), dict) else {}
    scale_granularity = _num(scale_spec.get("granularity"))
    scale_convention = scale_spec.get("convention")
    scale_binary = bool(scale_spec.get("binary"))
    scale_lo = _num(scale_spec.get("lo"))
    scale_hi = _num(scale_spec.get("hi"))

    baseline_entries: List[tuple] = []
    for var in _entries(table, "variables"):
        vname = str(var.get("name", "variable"))
        groups = [g for g in (var.get("groups") or []) if isinstance(g, dict)]

        mean_strs = [_as_str(g["mean"]) for g in groups if g.get("mean") is not None]
        sd_strs = [_as_str(g["sd"]) for g in groups if g.get("sd") is not None]
        dp = _int(var.get("dp"))
        dp_mean = dp if dp is not None else (infer_column_dp(mean_strs) if mean_strs else None)
        dp_sd = dp if dp is not None else (infer_column_dp(sd_strs) if sd_strs else None)

        grim_optout = var.get("grim") is False
        var_gran = _num(var.get("granularity"))
        if var_gran is not None:
            eff_gran, gran_known = var_gran, True
        elif scale_granularity is not None:
            eff_gran, gran_known = scale_granularity, True
        else:
            eff_gran, gran_known = None, False
        run_gran = gran_known and not grim_optout
        convention = var.get("convention") or scale_convention or "both"
        is_binary = bool(var.get("binary")) or scale_binary

        lo = _num(var.get("lo"))
        if lo is None:
            lo = scale_lo
        hi = _num(var.get("hi"))
        if hi is None:
            hi = scale_hi
        have_bounds = lo is not None and hi is not None

        vr_sds: List[float] = []
        vr_ns: List[int] = []
        vr_labels: List[str] = []

        for g in groups:
            gname = str(g.get("name", "group"))
            target = f"{vname} / {gname}"
            n = _int(g.get("n"))
            mean = g.get("mean")
            sd = g.get("sd")
            sd_f = _num(sd)

            if sd_f is not None and sd_f < 0:
                findings.append(
                    _safe(
                        "check_sd_positive",
                        check_sd_positive,
                        target,
                        {"sd": sd_f},
                        sd=sd_f,
                        label=target,
                    )
                )

            if is_binary and mean is not None and sd is not None and n is not None:
                findings.append(
                    _safe(
                        "debit",
                        debit,
                        target,
                        {"mean": mean, "sd": sd, "n": n},
                        mean=_as_str(mean),
                        sd=_as_str(sd),
                        n=n,
                        dp_mean=dp_mean,
                        dp_sd=dp_sd,
                        convention=convention,
                    )
                )

            if mean is not None and n is not None:
                if run_gran:
                    findings.append(
                        _safe(
                            "grim",
                            grim,
                            target,
                            {
                                "mean": mean,
                                "n": n,
                                "scale": eff_gran,
                                "dp": dp_mean,
                                "convention": convention,
                            },
                            mean=_as_str(mean),
                            n=n,
                            scale=eff_gran,
                            dp=dp_mean,
                            convention=convention,
                        )
                    )
                elif not grim_optout and not is_binary:
                    findings.append(
                        finding_from_result(
                            "grim",
                            {
                                "detail": (
                                    f"UNDETERMINED: {target}: integer granularity "
                                    f"unknown (no per-variable or scale granularity "
                                    f"declared) — cannot apply GRIM to a "
                                    f"possibly-continuous measure"
                                )
                            },
                            target,
                            {"mean": mean, "n": n},
                        )
                    )

            if mean is not None and sd is not None and n is not None:
                if run_gran:
                    findings.append(
                        _safe(
                            "grimmer",
                            grimmer,
                            target,
                            {
                                "mean": mean,
                                "sd": sd,
                                "n": n,
                                "scale": eff_gran,
                                "convention": convention,
                            },
                            mean=_as_str(mean),
                            sd=_as_str(sd),
                            n=n,
                            scale=eff_gran,
                            dp_mean=dp_mean,
                            dp_sd=dp_sd,
                            convention=convention,
                        )
                    )
                elif not grim_optout and not is_binary:
                    findings.append(
                        finding_from_result(
                            "grimmer",
                            {
                                "detail": (
                                    f"UNDETERMINED: {target}: integer granularity "
                                    f"unknown — cannot apply GRIMMER to a "
                                    f"possibly-continuous measure"
                                )
                            },
                            target,
                            {"mean": mean, "sd": sd, "n": n},
                        )
                    )

            if sd_f is not None and have_bounds and n is not None:
                findings.append(
                    _safe(
                        "quick_sd_check",
                        quick_sd_check,
                        target,
                        {"sd": sd_f, "n": n, "lo": lo, "hi": hi, "dp_sd": dp_sd},
                        sd=_as_str(sd),
                        n=n,
                        lo=lo,
                        hi=hi,
                        label=target,
                        dp_sd=dp_sd,
                    )
                )
                findings.append(
                    _safe(
                        "check_sd_se_confusion",
                        check_sd_se_confusion,
                        target,
                        {"reported_sd": sd_f, "n": n, "known_range": [lo, hi]},
                        reported_sd=sd_f,
                        n=n,
                        label=target,
                        known_range=(lo, hi),
                    )
                )

            if (
                mean is not None
                and sd is not None
                and n is not None
                and g.get("median") is not None
                and g.get("q1") is not None
                and g.get("q3") is not None
            ):
                findings.append(
                    _safe(
                        "check_mean_median_consistency",
                        check_mean_median_consistency,
                        target,
                        {
                            "mean": mean,
                            "sd": sd,
                            "median": g.get("median"),
                            "q1": g.get("q1"),
                            "q3": g.get("q3"),
                            "n": n,
                        },
                        mean=_as_str(mean),
                        sd=_as_str(sd),
                        median=_as_str(g.get("median")),
                        q1=_as_str(g.get("q1")),
                        q3=_as_str(g.get("q3")),
                        n=n,
                        min_val=g.get("min"),
                        max_val=g.get("max"),
                        label=target,
                    )
                )

            if (
                mean is not None
                and sd is not None
                and (
                    (g.get("ci_lower") is not None and g.get("ci_upper") is not None)
                    or (isinstance(g.get("ci"), (list, tuple)) and len(g.get("ci")) == 2)
                )
            ):
                ci_pair = g.get("ci")
                ci_lo_g = g.get("ci_lower") if g.get("ci_lower") is not None else ci_pair[0]
                ci_hi_g = g.get("ci_upper") if g.get("ci_upper") is not None else ci_pair[1]
                findings.append(
                    _safe(
                        "check_mean_sd_ci",
                        check_mean_sd_ci,
                        target,
                        {
                            "mean": mean,
                            "sd": sd,
                            "ci_lower": ci_lo_g,
                            "ci_upper": ci_hi_g,
                            "n": n,
                        },
                        mean=_as_str(mean),
                        sd=_as_str(sd),
                        ci_lower=_as_str(ci_lo_g),
                        ci_upper=_as_str(ci_hi_g),
                        n=n,
                        level=float(g.get("ci_level", 0.95)),
                        label=target,
                    )
                )

            if sd_f is not None and n is not None and sd_f >= 0:
                vr_sds.append(sd_f)
                vr_ns.append(n)
                vr_labels.append(gname)

        if var.get("overall") is not None and len(mean_strs) >= 2:
            agg_ns = [_int(g.get("n")) for g in groups if g.get("mean") is not None]
            use_ns = agg_ns if all(x is not None for x in agg_ns) else None
            findings.append(
                _safe(
                    "check_subgroup_aggregate",
                    check_subgroup_aggregate,
                    f"{vname} / overall vs subgroups",
                    {"overall": var.get("overall"), "subgroups": mean_strs, "ns": use_ns},
                    overall=_as_str(var.get("overall")),
                    subgroups=mean_strs,
                    ns=use_ns,
                    label=f"{vname} overall",
                )
            )

        if len(vr_sds) >= 2:
            findings.append(
                _safe(
                    "variance_ratio_test",
                    variance_ratio_test,
                    f"{vname} / SDs across groups",
                    {"sds": vr_sds, "ns": vr_ns},
                    sds=vr_sds,
                    ns=vr_ns,
                    labels=vr_labels,
                )
            )

        bp = _num(var.get("baseline_p"))
        if bp is not None:
            baseline_entries.append((bp, var.get("baseline_p_type")))

    # Carlisle across collected baseline_p values
    if len(baseline_entries) >= 3:
        if any(t for _, t in baseline_entries):
            typed = [(p, t or "unspecified") for p, t in baseline_entries]
            res = carlisle_stouffer_fisher(typed, label="Table 1 baseline p-values")
            for sub in res if isinstance(res, list) else [res]:
                vt = sub.get("variable_type", "")
                tgt = (
                    f"Table 1 baseline p-values ({vt})"
                    if vt
                    else "Table 1 baseline p-values"
                )
                findings.append(
                    finding_from_result(
                        "carlisle_stouffer_fisher",
                        sub,
                        tgt,
                        {"p_values": [p for p, _ in typed], "typed": True},
                    )
                )
        else:
            baseline_ps = [p for p, _ in baseline_entries]
            findings.append(
                _safe(
                    "carlisle_stouffer_fisher",
                    carlisle_stouffer_fisher,
                    "Table 1 baseline p-values",
                    {"p_values": baseline_ps},
                    p_values=baseline_ps,
                    label="Table 1 baseline p-values",
                )
            )

    # Percentages -> grim_percentage
    for entry in _entries(table, "percentages"):
        name = str(entry.get("name", "percentage"))
        gname = entry.get("group")
        target = f"{name} / {gname}" if gname else name
        pct = entry.get("percentage")
        n = _int(entry.get("n"))
        dp = _int(entry.get("dp"))
        if dp is None:
            dp = _dp_from_str(pct) if isinstance(pct, str) else 1
        pct_f = _num(pct)
        inputs = {"percentage": pct, "n": entry.get("n"), "dp": dp}
        if pct_f is None or n is None:
            findings.append(
                finding_from_result(
                    "grim_percentage",
                    {
                        "detail": (
                            f"UNDETERMINED: percentage/n missing or non-numeric "
                            f"for {target} — cannot test"
                        )
                    },
                    target,
                    inputs,
                )
            )
            continue
        findings.append(
            _safe(
                "grim_percentage",
                grim_percentage,
                target,
                inputs,
                percentage=_as_str(pct),
                n=n,
                dp=dp,
            )
        )

    # Binary -> DEBIT
    for entry in _entries(table, "binary"):
        target = str(entry.get("name", "binary"))
        n = _int(entry.get("n"))
        mean = entry.get("mean")
        sd = entry.get("sd")
        inputs = {"mean": mean, "sd": sd, "n": entry.get("n")}
        if mean is None or sd is None or n is None:
            findings.append(
                finding_from_result(
                    "debit",
                    {"detail": f"UNDETERMINED: missing mean/sd/n for {target}"},
                    target,
                    inputs,
                )
            )
            continue
        findings.append(
            _safe(
                "debit",
                debit,
                target,
                inputs,
                mean=_as_str(mean),
                sd=_as_str(sd),
                n=n,
                dp_mean=_int(entry.get("dp_mean")),
                dp_sd=_int(entry.get("dp_sd")),
                values=tuple(entry.get("values", (0.0, 1.0))),
                ddof=int(entry.get("ddof", 1)),
                convention=str(entry.get("convention", "both")),
            )
        )

    # Inferential recalculation tests
    for i, t in enumerate(_entries(table, "tests")):
        ttype = str(t.get("type", ""))
        target = str(t.get("target") or f"{ttype or 'test'} #{i + 1}")
        inputs = {k: v for k, v in t.items() if k not in ("type", "target")}
        if ttype == "ttest_independent":
            findings.append(
                _safe(
                    "check_ttest_independent",
                    check_ttest_independent,
                    target,
                    inputs,
                    mean1=t.get("mean1"),
                    sd1=t.get("sd1"),
                    n1=t.get("n1"),
                    mean2=t.get("mean2"),
                    sd2=t.get("sd2"),
                    n2=t.get("n2"),
                    reported_p=t.get("reported_p"),
                    reported_t=t.get("reported_t"),
                )
            )
        elif ttype == "ttest_paired":
            findings.append(
                _safe(
                    "check_ttest_paired",
                    check_ttest_paired,
                    target,
                    inputs,
                    mean_change=t.get("mean_change"),
                    sd_change=t.get("sd_change"),
                    n=t.get("n"),
                    reported_p=t.get("reported_p"),
                    reported_t=t.get("reported_t"),
                )
            )
        elif ttype == "sample_size_from_t":
            findings.append(
                _safe(
                    "sample_size_from_t",
                    sample_size_from_t,
                    target,
                    inputs,
                    t_val=t.get("t_val"),
                    p_reported=t.get("p_reported"),
                    reported_n=t.get("reported_n"),
                    two_tailed=bool(t.get("two_tailed", True)),
                )
            )
        elif ttype == "anova_oneway":
            findings.append(
                _safe(
                    "check_anova_oneway",
                    check_anova_oneway,
                    target,
                    inputs,
                    means=t.get("means") or [],
                    sds=t.get("sds") or [],
                    ns=t.get("ns") or [],
                    reported_f=t.get("reported_f", t.get("reported_F")),
                    reported_p=t.get("reported_p"),
                )
            )
        elif ttype == "anova_twoway":
            findings.append(
                _safe(
                    "check_anova_twoway",
                    check_anova_twoway,
                    target,
                    inputs,
                    means=t.get("means") or [],
                    sds=t.get("sds") or [],
                    ns=t.get("ns") or [],
                    reported_f_a=t.get("reported_f_a", t.get("reported_F_a")),
                    reported_p_a=t.get("reported_p_a"),
                    reported_f_b=t.get("reported_f_b", t.get("reported_F_b")),
                    reported_p_b=t.get("reported_p_b"),
                    reported_f_ab=t.get("reported_f_ab", t.get("reported_F_ab")),
                    reported_p_ab=t.get("reported_p_ab"),
                    factor_names=tuple(t.get("factor_names", ("A", "B"))),
                )
            )
        elif ttype in ("permutation_p", "permutation_floor"):
            findings.append(
                _safe(
                    "check_permutation_p_floor",
                    check_permutation_p_floor,
                    target,
                    inputs,
                    reported_p=t.get("reported_p", t.get("p")),
                    n_perm=_int(t.get("n_perm")) or 0,
                    n_tests=_int(t.get("n_tests")) or 1,
                    correction=t.get("correction"),
                    label=target,
                )
            )
        elif ttype == "chi_squared":
            findings.append(
                _safe(
                    "check_chi_squared",
                    check_chi_squared,
                    target,
                    inputs,
                    observed=t.get("table"),
                    reported_chi2=t.get("reported_chi2"),
                    reported_p=t.get("reported_p"),
                    label=target,
                )
            )
        elif ttype == "correlation":
            findings.append(
                _safe(
                    "check_correlation_stat",
                    check_correlation_stat,
                    target,
                    inputs,
                    r=t.get("r"),
                    n=t.get("n"),
                    reported_p=t.get("reported_p"),
                    reported_t=t.get("reported_t"),
                    reported_ci_lower=t.get("reported_ci_lower"),
                    reported_ci_upper=t.get("reported_ci_upper"),
                    label=target,
                )
            )
        elif ttype == "regression":
            findings.append(
                _safe(
                    "check_regression_stats",
                    check_regression_stats,
                    target,
                    inputs,
                    n=t.get("n"),
                    k=t.get("k"),
                    r2=t.get("r2"),
                    adj_r2=t.get("adj_r2"),
                    f_stat=t.get("f_stat"),
                    reported_p=t.get("reported_p"),
                    coefficients=t.get("coefficients"),
                    label=target,
                )
            )
        elif ttype in ("odds_risk_ratio", "2x2"):
            findings.append(
                _safe(
                    "check_odds_risk_ratio",
                    check_odds_risk_ratio,
                    target,
                    inputs,
                    table=t.get("table"),
                    reported_or=t.get("reported_or"),
                    reported_or_ci=t.get("reported_or_ci"),
                    reported_rr=t.get("reported_rr"),
                    reported_rr_ci=t.get("reported_rr_ci"),
                    reported_p=t.get("reported_p"),
                    label=target,
                )
            )
        elif ttype == "effect_size":
            findings.append(
                _safe(
                    "effect_size_consistency",
                    effect_size_consistency,
                    target,
                    inputs,
                    mean1=t.get("mean1"),
                    sd1=t.get("sd1"),
                    n1=t.get("n1"),
                    mean2=t.get("mean2"),
                    sd2=t.get("sd2"),
                    n2=t.get("n2"),
                    reported_d=t.get("reported_d"),
                    reported_p=t.get("reported_p"),
                    reported_ci_lower=t.get("reported_ci_lower"),
                    reported_ci_upper=t.get("reported_ci_upper"),
                )
            )
        else:
            findings.append(
                finding_from_result(
                    ttype or "unknown_test",
                    {"detail": f"UNDETERMINED: unknown test type '{ttype}' — cannot test"},
                    target,
                    inputs,
                )
            )

    # Dedicated effect_sizes section (wired!)
    for entry in _entries(table, "effect_sizes"):
        target = str(entry.get("name") or entry.get("target") or "effect_size")
        inputs = {k: v for k, v in entry.items() if k not in ("name", "target")}
        findings.append(
            _safe(
                "effect_size_consistency",
                effect_size_consistency,
                target,
                inputs,
                mean1=entry.get("mean1"),
                sd1=entry.get("sd1"),
                n1=entry.get("n1"),
                mean2=entry.get("mean2"),
                sd2=entry.get("sd2"),
                n2=entry.get("n2"),
                reported_d=entry.get("reported_d"),
                reported_p=entry.get("reported_p"),
                reported_ci_lower=entry.get("reported_ci_lower"),
                reported_ci_upper=entry.get("reported_ci_upper"),
            )
        )

    # Dedicated sd_se section (wired!)
    for entry in _entries(table, "sd_se"):
        target = str(entry.get("name", "sd_se"))
        kr = entry.get("known_range")
        kr_tuple = (float(kr[0]), float(kr[1])) if isinstance(kr, (list, tuple)) and len(kr) == 2 else None
        findings.append(
            _safe(
                "check_sd_se_confusion",
                check_sd_se_confusion,
                target,
                entry,
                reported_sd=entry.get("reported_sd"),
                n=entry.get("n"),
                label=target,
                known_range=kr_tuple,
            )
        )

    # Dedicated frozen_sds / longitudinal_sds section (wired!)
    for key in ("frozen_sds", "longitudinal_sds"):
        raw_frozen = table.get(key)
        if isinstance(raw_frozen, dict) and isinstance(raw_frozen.get("sds"), list):
            target = str(raw_frozen.get("name", "longitudinal SDs"))
            findings.append(
                _safe(
                    "check_frozen_sds",
                    check_frozen_sds,
                    target,
                    raw_frozen,
                    sds=raw_frozen.get("sds"),
                    labels=raw_frozen.get("labels"),
                    group_labels=raw_frozen.get("group_labels"),
                )
            )
        elif isinstance(raw_frozen, list) and raw_frozen:
            if all(isinstance(x, dict) for x in raw_frozen):
                series = [x["sds"] for x in raw_frozen if isinstance(x.get("sds"), list)]
                labels = [str(x.get("name", f"series_{i}")) for i, x in enumerate(raw_frozen)]
                if series:
                    findings.append(
                        _safe(
                            "check_frozen_sds",
                            check_frozen_sds,
                            "longitudinal SDs",
                            {"n_series": len(series)},
                            sds=series,
                            labels=labels,
                        )
                    )
            elif all(isinstance(x, list) for x in raw_frozen):
                findings.append(
                    _safe(
                        "check_frozen_sds",
                        check_frozen_sds,
                        "longitudinal SDs",
                        {"n_series": len(raw_frozen)},
                        sds=raw_frozen,
                    )
                )

    # Aligned pre/post/change column-swap diagnostic (suppresses redundant per-row
    # impossibilities when a single table layout swap explains them)
    explicit_pp_rows = _entries(table, "pre_post_rows")
    changes_entries = _entries(table, "changes")
    pre_post_entries = _entries(table, "pre_post")

    suppressed_row_names: set[str] = set()
    if explicit_pp_rows:
        swap_res = check_pre_post_column_swap(explicit_pp_rows, label="pre/post/change table")
        findings.append(
            finding_from_result(
                "check_pre_post_column_swap",
                swap_res,
                "pre/post/change table layout",
                {"n_rows": len(explicit_pp_rows)},
            )
        )
        if swap_res.get("swap_detected"):
            suppressed_row_names.update(swap_res.get("affected_rows") or [])
        # Run per-row arithmetic and correlation_bound for any row NOT explained by a swap
        for idx_r, r in enumerate(explicit_pp_rows):
            rname = str(r.get("name") or r.get("label") or r.get("variable") or f"row_{idx_r + 1}")
            if rname in suppressed_row_names:
                continue
            bm = r.get("baseline_mean", r.get("baseline", r.get("pre_mean")))
            em = r.get("end_mean", r.get("end", r.get("post_mean")))
            cm = r.get("change_mean", r.get("reported_change", r.get("change")))
            bs = r.get("baseline_sd", r.get("sd_pre", r.get("pre_sd")))
            es = r.get("end_sd", r.get("sd_post", r.get("post_sd")))
            cs = r.get("change_sd", r.get("sd_change"))
            if bm is not None and em is not None and cm is not None:
                findings.append(
                    _safe(
                        "check_change_arithmetic",
                        check_change_arithmetic,
                        rname,
                        {"baseline": bm, "end": em, "reported_change": cm},
                        baseline=bm,
                        end=em,
                        reported_change=cm,
                        label=rname,
                    )
                )
            if bs is not None and es is not None and cs is not None:
                findings.append(
                    _safe(
                        "correlation_bound",
                        correlation_bound,
                        rname,
                        {"sd_pre": bs, "sd_post": es, "sd_change": cs},
                        sd_pre=bs,
                        sd_post=es,
                        sd_change=cs,
                    )
                )
    elif changes_entries and pre_post_entries:
        # Pair matching row names across `changes` and `pre_post` to check for column swaps
        pp_by_name = {
            str(e.get("name", "")): e for e in pre_post_entries if e.get("name")
        }
        aligned: List[dict] = []
        for ch in changes_entries:
            cname = str(ch.get("name", ""))
            if cname and cname in pp_by_name:
                pp = pp_by_name[cname]
                aligned.append(
                    {
                        "name": cname,
                        "baseline": ch.get("baseline"),
                        "end": ch.get("end"),
                        "reported_change": ch.get("reported_change"),
                        "sd_pre": pp.get("sd_pre"),
                        "sd_post": pp.get("sd_post"),
                        "sd_change": pp.get("sd_change"),
                    }
                )
        if aligned:
            swap_res = check_pre_post_column_swap(aligned, label="pre/post/change table")
            if swap_res.get("swap_detected"):
                findings.append(
                    finding_from_result(
                        "check_pre_post_column_swap",
                        swap_res,
                        "pre/post/change table layout",
                        {"n_rows": len(aligned)},
                    )
                )
                suppressed_row_names.update(swap_res.get("affected_rows") or [])

    # pre_post -> correlation_bound
    for entry in pre_post_entries:
        target = str(entry.get("name", "pre/post"))
        if target in suppressed_row_names:
            continue
        findings.append(
            _safe(
                "correlation_bound",
                correlation_bound,
                target,
                {
                    "sd_pre": entry.get("sd_pre"),
                    "sd_post": entry.get("sd_post"),
                    "sd_change": entry.get("sd_change"),
                },
                sd_pre=entry.get("sd_pre"),
                sd_post=entry.get("sd_post"),
                sd_change=entry.get("sd_change"),
            )
        )

    # changes -> check_change_arithmetic
    for entry in changes_entries:
        target = str(entry.get("name", "change"))
        if target in suppressed_row_names:
            continue
        findings.append(
            _safe(
                "check_change_arithmetic",
                check_change_arithmetic,
                target,
                {
                    "baseline": entry.get("baseline"),
                    "end": entry.get("end"),
                    "reported_change": entry.get("reported_change"),
                },
                baseline=entry.get("baseline"),
                end=entry.get("end"),
                reported_change=entry.get("reported_change"),
                label=target,
            )
        )

    # permutation_tests / permutation_p -> check_permutation_p_floor
    for key in ("permutation_tests", "permutation_p"):
        for entry in _entries(table, key):
            target = str(entry.get("name") or entry.get("target") or "permutation p-value")
            findings.append(
                _safe(
                    "check_permutation_p_floor",
                    check_permutation_p_floor,
                    target,
                    entry,
                    reported_p=entry.get("reported_p", entry.get("p")),
                    n_perm=_int(entry.get("n_perm")) or 0,
                    n_tests=_int(entry.get("n_tests")) or 1,
                    correction=entry.get("correction"),
                    label=target,
                )
            )

    # aggregates / subgroup_aggregates -> check_subgroup_aggregate
    for key in ("aggregates", "subgroup_aggregates"):
        for entry in _entries(table, key):
            target = str(entry.get("name") or entry.get("target") or "subgroup aggregate")
            findings.append(
                _safe(
                    "check_subgroup_aggregate",
                    check_subgroup_aggregate,
                    target,
                    entry,
                    overall=entry.get("overall"),
                    subgroups=entry.get("subgroups") or [],
                    weights=entry.get("weights"),
                    ns=entry.get("ns"),
                    dp=_int(entry.get("dp")),
                    label=target,
                )
            )

    # relative_changes -> check_relative_change
    for entry in _entries(table, "relative_changes"):
        target = str(entry.get("name") or entry.get("target") or "relative change")
        findings.append(
            _safe(
                "check_relative_change",
                check_relative_change,
                target,
                entry,
                claimed=entry.get("claimed"),
                before=entry.get("before"),
                after=entry.get("after"),
                pairs=entry.get("pairs"),
                direction=str(entry.get("direction", "auto")),
                approx_tol=_num(entry.get("approx_tol")),
                label=target,
            )
        )

    # mean_sd_ci / ci_checks -> check_mean_sd_ci
    for key in ("mean_sd_ci", "ci_checks"):
        for entry in _entries(table, key):
            target = str(entry.get("name") or entry.get("target") or "mean/SD vs CI")
            ci_pair = entry.get("ci")
            ci_lo = entry.get("ci_lower") if entry.get("ci_lower") is not None else (
                ci_pair[0] if isinstance(ci_pair, (list, tuple)) and len(ci_pair) == 2 else None
            )
            ci_hi = entry.get("ci_upper") if entry.get("ci_upper") is not None else (
                ci_pair[1] if isinstance(ci_pair, (list, tuple)) and len(ci_pair) == 2 else None
            )
            findings.append(
                _safe(
                    "check_mean_sd_ci",
                    check_mean_sd_ci,
                    target,
                    entry,
                    mean=_as_str(entry.get("mean")),
                    sd=_as_str(entry.get("sd")),
                    ci_lower=_as_str(ci_lo),
                    ci_upper=_as_str(ci_hi),
                    n=_int(entry.get("n")),
                    level=float(entry.get("level", 0.95)),
                    label=target,
                )
            )

    # mean_median -> check_mean_median_consistency
    for entry in _entries(table, "mean_median"):
        target = str(entry.get("name", "mean/median"))
        n = _int(entry.get("n"))
        findings.append(
            _safe(
                "check_mean_median_consistency",
                check_mean_median_consistency,
                target,
                entry,
                mean=_as_str(entry.get("mean")),
                sd=_as_str(entry.get("sd")),
                median=_as_str(entry.get("median")),
                q1=_as_str(entry.get("q1")),
                q3=_as_str(entry.get("q3")),
                n=n if n is not None else 0,
                min_val=entry.get("min_val", entry.get("min")),
                max_val=entry.get("max_val", entry.get("max")),
                label=target,
            )
        )

    # correlation_matrices -> check_correlation_matrix_psd
    for entry in _entries(table, "correlation_matrices"):
        target = str(entry.get("name", "correlation matrix"))
        findings.append(
            _safe(
                "check_correlation_matrix_psd",
                check_correlation_matrix_psd,
                target,
                {"dimension": len(entry.get("matrix") or []), "dp": entry.get("dp")},
                matrix=entry.get("matrix") or [],
                dp=_int(entry.get("dp")),
                label=target,
            )
        )

    # contingency_tables -> check_contingency_table
    for entry in _entries(table, "contingency_tables"):
        target = str(entry.get("name", "contingency table"))
        findings.append(
            _safe(
                "check_contingency_table",
                check_contingency_table,
                target,
                entry,
                row_totals=entry.get("row_totals") or [],
                col_totals=entry.get("col_totals") or [],
                reported_total=_int(entry.get("reported_total")),
                label=target,
            )
        )

    # STALT terminal-digit p-value test
    stalt_raw = table.get("stalt") or table.get("p_values")
    if isinstance(stalt_raw, list) and stalt_raw:
        findings.append(
            _safe(
                "stalt",
                stalt,
                "reported p-values (STALT)",
                {"n_raw": len(stalt_raw)},
                p_values=stalt_raw,
                label="reported p-values",
            )
        )
    elif isinstance(stalt_raw, dict) and isinstance(stalt_raw.get("p_values"), list):
        target = str(stalt_raw.get("name", "reported p-values (STALT)"))
        findings.append(
            _safe(
                "stalt",
                stalt,
                target,
                {"n_raw": len(stalt_raw["p_values"])},
                p_values=stalt_raw["p_values"],
                min_k=int(stalt_raw.get("min_k", 30)),
                min_dp=int(stalt_raw.get("min_dp", 2)),
                label=target,
            )
        )

    return build_report(source, "table", findings)
