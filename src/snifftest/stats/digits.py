"""Digit-distribution forensic tests: STALT (terminal digits of p-values) and
Benford's law (first significant digits).

Both tests are probabilistic screens: a flag indicates deviation from the
expected digit distribution, never proof of fabrication. Both enforce strict
applicability guards (minimum sample size, magnitude span for Benford, exact
non-boundary p-values for STALT).

References:
    Heathers (2025) "An Introduction to Forensic Metascience" (STALT terminal-
        digit analysis of reported p-values), doi:10.5281/zenodo.14871843
    Benford (1938) "The law of anomalous numbers", Proc. American Philosophical
        Society 78(4):551-572
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Sequence, Union

from scipy import stats as sp

from ._helpers import _dp_from_str

__all__ = ["stalt", "benfords_law"]


_EXACT_P_RE = re.compile(r"^[pP]?\s*(?:=\s*)?(?P<num>\d*(?:\.\d+))\s*[*†‡]*$")


def stalt(
    p_values: Sequence[Union[str, float]],
    min_k: int = 30,
    min_dp: int = 2,
    alpha: float = 0.05,
    label: str = "",
) -> dict:
    """STALT: terminal-digit uniformity test on reported exact p-values.

    Tests whether the last printed digit (`0`–`9`) of reported exact p-values
    (excluding threshold inequalities like `<0.001`, `"ns"`, boundary `0.000`
    or `1.000`, and values with fewer than `min_dp` decimal places) is
    consistent with a discrete uniform distribution over `0..9`.

    Hand-typed or mentally rounded p-values frequently exhibit a marked excess
    of terminal `0` and `5` digits or other non-uniformity.

    **Pass p-values as strings** (e.g., `"0.230"`, `"0.047"`) so trailing zeros
    are preserved; Python floats strip trailing zeros and can bias digit `0`
    counts downward.

    Ref: Heathers (2025) *An Introduction to Forensic Metascience*
         doi:10.5281/zenodo.14871843

    Args:
        p_values: Sequence of reported p-values (strings strongly preferred).
        min_k: Minimum number of eligible exact p-values required (default 30).
            Below `min_k`, returns UNDETERMINED (`sufficient_data=False`).
        min_dp: Minimum decimal places required for a p-value to contribute a
            terminal digit (default 2).
        alpha: Significance threshold for flagging non-uniformity (default 0.05).
        label: Optional label for the table/dataset.
    """
    prefix = f"{label}: " if label else ""
    terminal_digits: List[int] = []
    skipped = 0
    float_inputs = 0

    for raw in p_values:
        if raw is None or isinstance(raw, bool):
            skipped += 1
            continue
        if isinstance(raw, (int, float)):
            float_inputs += 1
            s = f"{raw}"
        else:
            s = str(raw).strip()

        # Exclude inequalities (<0.001, >0.05, <=, >=) and 'ns'
        if any(op in s for op in ("<", ">", "≤", "≥")) or "ns" in s.lower():
            skipped += 1
            continue

        m = _EXACT_P_RE.match(s)
        if not m:
            skipped += 1
            continue
        num_str = m.group("num")
        dp = _dp_from_str(num_str)
        if dp < min_dp:
            skipped += 1
            continue
        try:
            val = float(num_str)
        except ValueError:
            skipped += 1
            continue
        # Exclude boundary floor/ceiling values (e.g., 0.000 or 1.000)
        if val <= 0.0 or val >= 1.0:
            skipped += 1
            continue

        last_ch = num_str[-1]
        if last_ch.isdigit():
            terminal_digits.append(int(last_ch))
        else:
            skipped += 1

    k = len(terminal_digits)
    if k < min_k:
        return {
            "sufficient_data": False,
            "k": k,
            "min_k": min_k,
            "skipped": skipped,
            "detail": (
                f"UNDETERMINED: {prefix}only {k} eligible exact p-values "
                f"(skipped {skipped}); need >= {min_k} for STALT terminal-digit test"
            ),
        }

    counts = Counter(terminal_digits)
    expected = k / 10.0
    chi2 = sum(((counts.get(d, 0) - expected) ** 2) / expected for d in range(10))
    p_value = float(sp.chi2.sf(chi2, df=9))

    # Supplementary diagnostic: proportion of terminal 0 or 5 (expected 0.20)
    zero_five_count = counts.get(0, 0) + counts.get(5, 0)
    zero_five_prop = zero_five_count / k
    p_zero_five = float(
        sp.binomtest(zero_five_count, k, p=0.2, alternative="two-sided").pvalue
    )

    digit_counts = {d: counts.get(d, 0) for d in range(10)}
    conforms = p_value >= alpha
    flags: List[str] = []
    if not conforms:
        flags.append(
            f"terminal digits deviate from uniformity "
            f"(chi2(9)={chi2:.2f}, p={p_value:.4f}, k={k}; "
            f"0/5 share={zero_five_prop:.1%})"
        )

    result = {
        "conforms": conforms,
        "suspicious": not conforms,
        "k": k,
        "skipped": skipped,
        "chi2": round(chi2, 4),
        "df": 9,
        "p_value": round(p_value, 6),
        "digit_counts": digit_counts,
        "zero_five_proportion": round(zero_five_prop, 4),
        "zero_five_p_value": round(p_zero_five, 6),
        "float_inputs_warning": float_inputs > 0,
        "flags": flags,
    }
    if conforms:
        result["detail"] = (
            f"PASS: {prefix}p-value terminal digits are consistent with "
            f"uniformity (chi2(9)={chi2:.2f}, p={p_value:.4f}, k={k})"
        )
    else:
        result["detail"] = (
            f"FLAG: {prefix}{'; '.join(flags)}. "
            f"Note: exact digit patterns can also arise from discrete tests "
            f"or rounding conventions and do not prove fabrication."
        )
    return result


def benfords_law(values: Sequence[float], label: str = "") -> dict:
    """Test whether first significant digits follow Benford's distribution.

    Requires at least 50 non-zero values spanning at least one order of
    magnitude (`max / min >= 10`). Narrow-range datasets return UNDETERMINED
    rather than a false flag.
    """
    digits = []
    magnitudes = []
    for v in values:
        v = abs(float(v))
        if not math.isfinite(v) or v == 0:
            continue
        magnitudes.append(v)
        # Extract leading digit via scientific notation (.12e) to avoid repeated
        # *10 /10 float drift and IEEE-754 1-ULP artifacts (e.g., 10**-11).
        digits.append(int(f"{v:.12e}"[0]))

    n = len(digits)
    if n < 50:
        return {
            "sufficient_data": False,
            "n": n,
            "detail": f"UNDETERMINED: only {n} values; need >= 50 for Benford's test",
        }

    span = max(magnitudes) / min(magnitudes) if magnitudes else 0.0
    prefix = f"{label}: " if label else ""
    if span < 10:
        return {
            "applicable": False,
            "n": n,
            "span": round(span, 3),
            "detail": (
                f"UNDETERMINED: {prefix}narrow-range data "
                f"(max/min = {span:.2f} < 10, spans <1 order of magnitude) "
                f"— Benford's law not applicable, cannot test"
            ),
        }

    benford_expected = {d: math.log10(1.0 + 1.0 / d) for d in range(1, 10)}
    observed = Counter(digits)
    chi2 = 0.0
    digit_details = {}
    for d in range(1, 10):
        obs = observed.get(d, 0)
        exp = benford_expected[d] * n
        chi2 += ((obs - exp) ** 2) / exp
        digit_details[d] = {
            "observed": obs,
            "expected": round(exp, 1),
            "obs_pct": round(obs / n * 100.0, 1),
            "exp_pct": round(benford_expected[d] * 100.0, 1),
        }

    p_value = float(sp.chi2.sf(chi2, df=8))
    conforms = p_value > 0.05

    result = {
        "conforms": conforms,
        "suspicious": not conforms,
        "chi2": round(chi2, 4),
        "p_value": round(p_value, 6),
        "n": n,
        "digit_details": digit_details,
    }
    if conforms:
        result["detail"] = (
            f"PASS: {prefix}first digits conform to Benford's law "
            f"(chi2={chi2:.2f}, p={p_value:.4f}, n={n})"
        )
    else:
        result["detail"] = (
            f"FLAG: {prefix}first digits deviate from Benford's law "
            f"(chi2={chi2:.2f}, p={p_value:.4f}, n={n}). "
            f"May indicate non-natural data generation or constrained scales."
        )
    return result
