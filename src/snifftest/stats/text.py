"""statcheck-style APA inferential statistics extractor and p-value checker.

Extracts APA-formatted inferential statistics (`t`, `F`, `chi2`, `r`, `z` with
reported `p` or `ns`) from plain text, recomputes each p-value over the
rounding interval of the printed test statistic and degrees of freedom, and
returns a standard Report dict.

Verdict semantics:
    PASS         — reported p is consistent with the recomputed rounding range
    FLAG         — inconsistent (reporting error), or consistent only under a
                   one-tailed recomputation
    FAIL         — decision error (recomputed range lies entirely on the
                   opposite side of alpha = 0.05 from reported p), or printed
                   numbers are mathematically impossible (`|r| >= 1`, `df <= 0`,
                   negative `F` or `chi2`)
    UNDETERMINED — could not recompute or parse; never treated as an error

Ref: Nuijten, Hartgerink, van Assen, Epskamp & Wicherts (2016) "The prevalence
     of statistical reporting errors in psychology (1985-2013)", Behavior
     Research Methods, doi:10.3758/s13428-015-0664-2 (statcheck)
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

from scipy import stats as sp

from ._helpers import (
    ALPHA,
    _EPS,
    _dp_from_str,
    _reported_claims_significance,
    evaluate_p_range_verdict,
    parse_reported_p,
    reported_p_verdict,
)

__all__ = [
    "ALPHA",
    "extract_reported_tests",
    "recompute_p",
    "parse_reported_p",
    "reported_p_verdict",
    "check_reported_tests",
]

_REF = "Nuijten et al. 2016 (statcheck)"

_NUM = r"[-−]?(?:\d+(?:\.\d+)?|\.\d+)"
_DF = r"\d+(?:\.\d+)?"
_PNUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_EQ = r"\s*[=≈]\s*"
_P_TAIL = (
    r"\s*[,;]\s*"
    r"(?:[pP]\s*(?P<pop>[=<>≈≤≥]|<=|>=)\s*(?P<pnum>" + _PNUM + r")"
    r"|(?:[pP]\s*=\s*)?(?P<ns>ns)(?![A-Za-z]))"
)
_HEAD = r"(?<![A-Za-z0-9_])"

_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    (
        "t",
        re.compile(
            _HEAD
            + r"t\s*\(\s*(?P<df1>"
            + _DF
            + r")\s*\)"
            + _EQ
            + r"(?P<val>"
            + _NUM
            + r")"
            + _P_TAIL
        ),
    ),
    (
        "F",
        re.compile(
            _HEAD
            + r"F\s*\(\s*(?P<df1>"
            + _DF
            + r")\s*,\s*(?P<df2>"
            + _DF
            + r")\s*\)"
            + _EQ
            + r"(?P<val>"
            + _NUM
            + r")"
            + _P_TAIL
        ),
    ),
    (
        "chi2",
        re.compile(
            _HEAD
            + r"(?:chi2|chi-squared?|[χΧ]\s?[2²]|[xX]2)\s*"
            + r"\(\s*(?P<df1>"
            + _DF
            + r")\s*(?:,\s*[nN]\s*=\s*\d+\s*)?\)"
            + _EQ
            + r"(?P<val>"
            + _NUM
            + r")"
            + _P_TAIL
        ),
    ),
    (
        "r",
        re.compile(
            _HEAD
            + r"r\s*\(\s*(?P<df1>"
            + _DF
            + r")\s*\)"
            + _EQ
            + r"(?P<val>"
            + _NUM
            + r")"
            + _P_TAIL
        ),
    ),
    (
        "z",
        re.compile(_HEAD + r"z" + _EQ + r"(?P<val>" + _NUM + r")" + _P_TAIL),
    ),
]


def _to_float(s: str) -> float:
    return float(s.replace("−", "-"))


def extract_reported_tests(text: str) -> List[dict]:
    """Regex-extract APA-formatted inferential statistics from plain text."""
    extractions = []
    for stat, pattern in _PATTERNS:
        for m in pattern.finditer(text):
            groups = m.groupdict()
            value_str = groups["val"]
            df1_str = groups.get("df1")
            df2_str = groups.get("df2")
            if groups.get("ns") is not None:
                p_op, p, p_str = "ns", None, groups["ns"]
            else:
                raw_op = groups["pop"]
                p_op = {"≈": "=", "≤": "<=", "≥": ">="}.get(raw_op, raw_op)
                p_str = groups["pnum"]
                p = float(p_str)
            extractions.append(
                {
                    "stat": stat,
                    "df1": float(df1_str) if df1_str is not None else None,
                    "df2": float(df2_str) if df2_str is not None else None,
                    "df1_str": df1_str,
                    "df2_str": df2_str,
                    "value": _to_float(value_str),
                    "value_str": value_str,
                    "p_op": p_op,
                    "p": p,
                    "p_str": p_str,
                    "anchor": m.group(0),
                    "start": m.start(),
                    "end": m.end(),
                }
            )
    extractions.sort(key=lambda e: (e["start"], -e["end"]))
    result = []
    last_end = -1
    for e in extractions:
        if e["start"] >= last_end:
            result.append(e)
            last_end = e["end"]
    return result


def recompute_p(
    stat: str,
    value: float,
    df1: Optional[float] = None,
    df2: Optional[float] = None,
) -> float:
    """Recompute the two-tailed p-value for a reported test statistic."""
    if stat == "t":
        if df1 is None or df1 <= 0:
            raise ValueError(f"t-test requires df > 0 (got {df1})")
        return float(sp.t.sf(abs(value), df1) * 2)
    if stat == "F":
        if df1 is None or df2 is None or df1 <= 0 or df2 <= 0:
            raise ValueError(f"F-test requires two dfs > 0 (got {df1}, {df2})")
        if value < 0:
            raise ValueError(f"F cannot be negative (got {value})")
        return float(sp.f.sf(value, df1, df2))
    if stat == "chi2":
        if df1 is None or df1 <= 0:
            raise ValueError(f"chi2 requires df > 0 (got {df1})")
        if value < 0:
            raise ValueError(f"chi2 cannot be negative (got {value})")
        return float(sp.chi2.sf(value, df1))
    if stat == "r":
        if df1 is None or df1 <= 0:
            raise ValueError(f"r-test requires df > 0 (got {df1})")
        if abs(value) >= 1:
            raise ValueError(f"|r| must be < 1 (got {value})")
        t_val = value * math.sqrt(df1 / (1.0 - value ** 2))
        return float(sp.t.sf(abs(t_val), df1) * 2)
    if stat == "z":
        return float(sp.norm.sf(abs(value)) * 2)
    raise ValueError(f"unknown statistic {stat!r}")


def _value_corners(stat: str, value: float, value_str: str) -> List[float]:
    half_ulp = 0.5 * (10.0 ** -_dp_from_str(value_str))
    lo, hi = value - half_ulp, value + half_ulp
    if stat in ("F", "chi2"):
        return [max(0.0, lo), hi]
    if lo <= 0.0 <= hi:
        corners = [0.0, max(abs(lo), abs(hi))]
    else:
        corners = sorted([abs(lo), abs(hi)])
    if stat == "r":
        corners = [min(c, 1.0 - 1e-9) for c in corners]
    return corners


def _df_corners(df: Optional[float], df_str: Optional[str]) -> List:
    if df is None:
        return [None]
    if df_str and "." in df_str:
        half_ulp = 0.5 * (10.0 ** -_dp_from_str(df_str))
        return [max(df - half_ulp, 1e-9), df + half_ulp]
    return [df]


def _recomputed_p_range(ext: dict, one_tailed: bool = False) -> Tuple[float, float]:
    p_values = []
    for v in _value_corners(ext["stat"], ext["value"], ext["value_str"]):
        for d1 in _df_corners(ext["df1"], ext["df1_str"]):
            for d2 in _df_corners(ext["df2"], ext["df2_str"]):
                p = recompute_p(ext["stat"], v, d1, d2)
                p_values.append(p / 2.0 if one_tailed else p)
    return min(p_values), max(p_values)


def _consistent(
    p_lo: float, p_hi: float, p_op: str, p: Optional[float], p_str: str
) -> bool:
    if p_op == "ns":
        return p_hi > ALPHA - _EPS
    if p is None:
        return True
    if p_op == "=":
        half_ulp = 0.5 * (10.0 ** -_dp_from_str(p_str))
        return p_lo <= p + half_ulp + _EPS and p_hi >= max(0.0, p - half_ulp) - _EPS
    if p_op in ("<", "<="):
        return p_lo <= p + _EPS
    if p_op in (">", ">="):
        return p_hi >= p - _EPS
    return True


def _reported_p_repr(ext: dict) -> str:
    if ext["p_op"] == "ns":
        return "ns (p > .05)"
    return f"p {ext['p_op']} {ext['p_str']}"


def _target(ext: dict) -> str:
    if ext["stat"] == "z":
        return f"z = {ext['value_str']}"
    dfs = ext["df1_str"]
    if ext["df2_str"] is not None:
        dfs += f", {ext['df2_str']}"
    return f"{ext['stat']}({dfs}) = {ext['value_str']}"


def _round6(x: float) -> float:
    return float(f"{x:.6g}")


def _finding_for(ext: dict) -> dict:
    from .report import make_finding

    target = _target(ext)
    reported = _reported_p_repr(ext)
    inputs = {
        "stat": ext["stat"],
        "value": ext["value"],
        "dfs": [ext["df1"], ext["df2"]],
        "p_op": ext["p_op"],
        "reported_p": ext["p"],
        "recomputed_p_range": None,
    }

    def finding(verdict: str, detail: str) -> dict:
        return make_finding(
            "p_recalculation",
            verdict,
            target,
            inputs,
            detail,
            _REF,
            anchor=ext["anchor"],
        )

    if ext["p"] is not None and not (0.0 <= ext["p"] <= 1.0):
        return finding(
            "UNDETERMINED",
            f"UNDETERMINED: {target}: reported p = {ext['p_str']} is outside [0, 1] — cannot check",
        )

    if ext["stat"] == "r":
        r_half_ulp = 0.5 * (10.0 ** -_dp_from_str(ext["value_str"]))
        if abs(ext["value"]) - r_half_ulp >= 1.0 - _EPS:
            return finding(
                "FAIL",
                f"FAIL: {target}: impossible as printed — even allowing for rounding, |r| >= 1",
            )
    for df, name in ((ext["df1"], "df"), (ext["df2"], "second df")):
        if df is not None and df <= 0:
            return finding(
                "FAIL",
                f"FAIL: {target}: impossible as printed — {name} must be positive",
            )
    if ext["stat"] in ("F", "chi2") and ext["value"] < 0:
        return finding(
            "FAIL",
            f"FAIL: {target}: impossible as printed — {ext['stat']} cannot be negative",
        )

    try:
        p_lo, p_hi = _recomputed_p_range(ext)
    except (ValueError, OverflowError) as exc:
        return finding(
            "UNDETERMINED",
            f"UNDETERMINED: {target}: could not recompute p ({exc}) — not evidence of error",
        )

    inputs["recomputed_p_range"] = [_round6(p_lo), _round6(p_hi)]
    p_range = f"[{p_lo:.4g}, {p_hi:.4g}]"

    ev = evaluate_p_range_verdict(
        p_lo,
        p_hi,
        ext["p_op"],
        ext["p"],
        ext["p_str"],
        allow_one_tailed=ext["stat"] in ("t", "r", "z"),
    )
    if ev["verdict"] == "PASS":
        return finding(
            "PASS",
            f"PASS: {target}: recomputed two-tailed p range {p_range} "
            f"is consistent with reported {reported} (within rounding)",
        )
    if ev["reason"] == "one_tailed":
        ot_lo, ot_hi = ev["one_tailed_range"]
        return finding(
            "FLAG",
            f"FLAG: {target}: two-tailed p range {p_range} is inconsistent "
            f"with reported {reported}, but matches one-tailed recomputation "
            f"([{ot_lo:.4g}, {ot_hi:.4g}]) — possibly an unstated "
            f"one-tailed test, not proven impossible",
        )
    if ev["verdict"] == "FAIL":
        return finding(
            "FAIL",
            f"FAIL: {target}: recomputed two-tailed p range {p_range} sits "
            f"entirely on the other side of alpha = .05 from reported {reported} "
            f"— decision error",
        )
    return finding(
        "FLAG",
        f"FLAG: {target}: recomputed two-tailed p range {p_range} is "
        f"inconsistent with reported {reported}, but the significance decision "
        f"at alpha = .05 does not flip — reporting error, not proven impossible",
    )


_PERM_N_RE = r"(?P<nperm>\d{1,3}(?:,\d{3})+|\d+)"
_PERM_P_RE = r"[pP]\s*(?P<pop><=|>=|[=<>≈≤≥])\s*(?P<pnum>" + _PNUM + r"(?:[eE][+-]?\d+)?)"
_PERM_PATTERNS: List["re.Pattern[str]"] = [
    # "1,000 permutations, p < .0001" or "N_perm = 1000, p = 0.0001"
    re.compile(
        r"(?:"
        + _PERM_N_RE
        + r"\s+(?:Monte\s+Carlo\s+)?(?:permutations?|resamples?)|[nN]_?perm\s*=\s*(?P<nperm2>\d{1,3}(?:,\d{3})+|\d+))"
        r"[^.;\n]{0,60}?"
        + _PERM_P_RE,
        re.IGNORECASE,
    ),
    # "p < .0001 (1,000 permutations)" or "p = 0.0001 with 500 permutations"
    re.compile(
        _PERM_P_RE
        + r"[^.;\n]{0,40}?(?:(?:with|from|over|using|based\s+on|\()\s*)"
        + _PERM_N_RE
        + r"\s+(?:Monte\s+Carlo\s+)?(?:permutations?|resamples?)",
        re.IGNORECASE,
    ),
]
_PERM_CORR_RE = re.compile(
    r"(?P<corr>bonferroni|holm(?:-bonferroni)?)\s*(?:[- ]?(?:corrected|adjusted))?"
    r"(?:[^.;\n]{0,30}?(?P<m>\d+)\s+(?:tests?|comparisons?|hypotheses|endpoints?))?",
    re.IGNORECASE,
)

_REL_NUM = r"[-−]?(?:\d+(?:\.\d+)?|\.\d+)"
_REL_CLAIM_TOK = (
    r"(?:(?:~|≈|(?:approx(?:imately)?|about|around|roughly|nearly)\.?\s*)?"
    r"(?:[+\-−]?\d+(?:\.\d+)?(?:\s*%?\s*(?:[-–—]|\bto\b)\s*[+\-−]?\d+(?:\.\d+)?)?)\s*%)"
)
_REL_DIR_TOK = (
    r"(?:increase|increased|gain|higher|rise|growth|improvement|improved|"
    r"decrease|decreased|reduction|reduced|drop|decline|lower|less|loss)"
)
_REL_PATTERNS: List["re.Pattern[str]"] = [
    # "from 10.0 to 12.4 (a 24% increase)" / "from 50 to 45 (10% reduction)"
    re.compile(
        r"\bfrom\s+(?P<before>" + _REL_NUM + r")\s+to\s+(?P<after>" + _REL_NUM + r")"
        r"\s*\(\s*(?:a\s+|an\s+)?(?P<claim>" + _REL_CLAIM_TOK + r"(?:\s+" + _REL_DIR_TOK + r")?)\s*\)",
        re.IGNORECASE,
    ),
    # "increased by 24% (from 10.0 to 12.4)" / "a 6-10% reduction (from 50 to 45)"
    re.compile(
        r"(?P<dir1>" + _REL_DIR_TOK + r")\s+(?:by\s+)?(?P<claim>" + _REL_CLAIM_TOK + r")"
        r"\s*\(\s*from\s+(?P<before>" + _REL_NUM + r")\s+to\s+(?P<after>" + _REL_NUM + r")\s*\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?P<claim>" + _REL_CLAIM_TOK + r"\s+" + _REL_DIR_TOK + r")"
        r"\s*\(\s*from\s+(?P<before>" + _REL_NUM + r")\s+to\s+(?P<after>" + _REL_NUM + r")\s*\)",
        re.IGNORECASE,
    ),
]

_CI_PROSE_RE = re.compile(
    r"(?:mean\s*=\s*(?P<m1>" + _REL_NUM + r")\s*[,;]\s*SD\s*=\s*(?P<sd1>" + _REL_NUM + r")"
    r"|(?P<m2>" + _REL_NUM + r")\s*(?:±|\+/-)\s*(?P<sd2>" + _REL_NUM + r"))"
    r"(?:\s*[,;(]\s*[nN]\s*=\s*(?P<n1>\d+)\s*\)?)?"
    r"\s*[,;(]?\s*95%\s*CI\s*(?:=|:)?\s*\[\s*(?P<lo>" + _REL_NUM + r")\s*(?:,|to|–|—)\s*(?P<hi>" + _REL_NUM + r")\s*\]"
    r"(?:\s*[,;(]?\s*[nN]\s*=\s*(?P<n2>\d+))?",
    re.IGNORECASE,
)


def _extract_aux_prose_findings(text: str) -> List[dict]:
    """Extract explicit permutation-floor, relative-change, and mean±SD vs 95% CI
    claims from prose when phrased unambiguously.
    """
    from .recompute import check_permutation_p_floor
    from .report import finding_from_result
    from .reporting import check_mean_sd_ci, check_relative_change

    extra: List[dict] = []
    seen_spans: List[Tuple[int, int]] = []

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= a or s >= b) for a, b in seen_spans)

    for pat in _PERM_PATTERNS:
        for m in pat.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            seen_spans.append((m.start(), m.end()))
            raw_np = m.groupdict().get("nperm") or m.groupdict().get("nperm2")
            n_perm = int(raw_np.replace(",", ""))
            raw_op = {"≈": "=", "≤": "<=", "≥": ">="}.get(m.group("pop"), m.group("pop"))
            rep_p = f"{raw_op} {m.group('pnum')}"
            # Check for explicit Bonferroni/Holm family size in the matched clause
            corr = None
            n_tests = 1
            cm = _PERM_CORR_RE.search(m.group(0))
            if cm:
                corr = cm.group("corr").lower()
                if cm.group("m"):
                    n_tests = int(cm.group("m"))
            res = check_permutation_p_floor(rep_p, n_perm=n_perm, n_tests=n_tests, correction=corr)
            extra.append(
                finding_from_result(
                    "check_permutation_p_floor",
                    res,
                    f"permutation p ({n_perm} perms)",
                    {"reported_p": rep_p, "n_perm": n_perm, "n_tests": n_tests, "correction": corr},
                    anchor=m.group(0),
                )
            )

    for pat in _REL_PATTERNS:
        for m in pat.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            seen_spans.append((m.start(), m.end()))
            gd = m.groupdict()
            claim_str = gd["claim"]
            if gd.get("dir1"):
                claim_str = f"{claim_str} {gd['dir1']}"
            res = check_relative_change(claim_str, before=gd["before"], after=gd["after"])
            extra.append(
                finding_from_result(
                    "check_relative_change",
                    res,
                    f"relative change ({gd['before']} -> {gd['after']})",
                    {"claimed": claim_str, "before": gd["before"], "after": gd["after"]},
                    anchor=m.group(0),
                )
            )

    for m in _CI_PROSE_RE.finditer(text):
        if _overlaps(m.start(), m.end()):
            continue
        seen_spans.append((m.start(), m.end()))
        gd = m.groupdict()
        m_str = gd["m1"] or gd["m2"]
        sd_str = gd["sd1"] or gd["sd2"]
        n_str = gd["n1"] or gd["n2"]
        n_val = int(n_str) if n_str is not None else None
        res = check_mean_sd_ci(m_str, sd_str, gd["lo"], gd["hi"], n=n_val)
        extra.append(
            finding_from_result(
                "check_mean_sd_ci",
                res,
                f"mean={m_str}, SD={sd_str}, 95% CI [{gd['lo']}, {gd['hi']}]",
                {"mean": m_str, "sd": sd_str, "ci_lower": gd["lo"], "ci_upper": gd["hi"], "n": n_val},
                anchor=m.group(0),
            )
        )

    return extra


def check_reported_tests(text: str, source: str = "") -> dict:
    """Extract every reported APA inferential statistic (plus explicit
    permutation-floor, relative-change, and mean±SD vs 95% CI claims) from
    `text`, recompute over rounding intervals, and return a Report dict.
    """
    from .report import build_report

    findings = [_finding_for(ext) for ext in extract_reported_tests(text)]
    findings.extend(_extract_aux_prose_findings(text))
    return build_report(source, "text", findings)
