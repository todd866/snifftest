"""Baseline randomization balance testing: Carlisle-Stouffer-Fisher method.

Tests whether baseline comparison p-values (typically Table 1 of a randomized
controlled trial) depart from `Uniform(0, 1)` via Stouffer's Z, Fisher's
combined chi-squared, and Kolmogorov-Smirnov tests. Supports splitting
categorical vs continuous baseline variables.

References:
    Carlisle (2017) "Data fabrication and other reasons for non-random sampling
        in 5087 randomised, controlled trials in anaesthetic and general
        medical journals", Anaesthesia, doi:10.1111/anae.13938
    Heathers (2025) "An Introduction to Forensic Metascience",
        doi:10.5281/zenodo.14871843
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple, Union

from scipy import stats as sp

from ._helpers import _p_half_ulp

__all__ = ["carlisle_stouffer_fisher"]


def carlisle_stouffer_fisher(
    p_values: Union[
        Sequence[Union[str, float]],
        Sequence[Tuple[Union[str, float], str]],
    ],
    label: str = "",
) -> Union[dict, List[dict]]:
    """Test whether baseline comparison p-values are consistent with random
    allocation (uniform on `[0, 1]`).

    Combines three complementary tests:
      - Stouffer: `Z = sum(Phi^-1(1 - p_i)) / sqrt(k)` (two-sided; `Z << 0`
        indicates suspiciously similar baselines, `Z >> 0` indicates unbalanced
        baselines)
      - Fisher: `X^2 = -2 * sum(ln p_i) ~ chi^2(2k)` (sensitive to small p)
      - Kolmogorov-Smirnov test against `Uniform(0, 1)`

    Each reported p-value is clamped into `[half_ulp, 1 - half_ulp]` at its
    printed precision so ordinary rounded boundary values (`"1.00"`, `"0.00"`)
    never produce `+/-inf` or `NaN`.

    Categorical and continuous baseline variables have different null
    distributions (discrete vs continuous) and should be tested separately.
    Passing `(p, variable_type)` tuples automatically splits by type and also
    appends a combined reference entry.
    """
    if p_values and isinstance(p_values[0], (tuple, list)):
        types_seen = {t for _, t in p_values}
        if len(types_seen) > 1:
            results = []
            for vtype in sorted(types_seen):
                sub = [p for p, t in p_values if t == vtype]
                sub_label = f"{label} ({vtype})" if label else vtype
                r = carlisle_stouffer_fisher(sub, label=sub_label)
                assert isinstance(r, dict)
                r["variable_type"] = vtype
                results.append(r)
            all_p = [p for p, _ in p_values]
            combined_label = f"{label} (combined)" if label else "combined"
            r_all = carlisle_stouffer_fisher(all_p, label=combined_label)
            assert isinstance(r_all, dict)
            r_all["variable_type"] = "combined"
            r_all["_note"] = (
                "Combined result — interpret with caution. "
                "Categorical and continuous variables were also "
                "tested separately (see other results)."
            )
            results.append(r_all)
            return results
        p_values = [p for p, _ in p_values]

    k = len(p_values)
    if k < 3:
        return {
            "sufficient_data": False,
            "detail": f"UNDETERMINED: need >= 3 p-values for Carlisle test (got {k})",
        }

    def _clamped(p: Union[str, float]) -> float:
        half = _p_half_ulp(p)
        return min(max(float(p), half), 1.0 - half)

    p_floats = [float(p) for p in p_values]
    if any(p < 0.0 or p > 1.0 for p in p_floats):
        return {
            "possible": False,
            "detail": "FAIL: baseline p-values must lie in [0, 1]",
        }
    p_clamped = [_clamped(p) for p in p_values]

    z_scores = [float(sp.norm.ppf(1.0 - p)) for p in p_clamped]
    combined_z = sum(z_scores) / math.sqrt(k)
    p_combined = float(sp.norm.sf(abs(combined_z)) * 2)

    fisher_x2 = -2.0 * sum(math.log(p) for p in p_clamped)
    p_fisher = float(sp.chi2.sf(fisher_x2, 2 * k))

    ks_stat, ks_p = sp.kstest(p_floats, "uniform")
    mean_p = sum(p_floats) / k
    median_p = sorted(p_floats)[k // 2]

    flags: List[str] = []
    if p_combined < 0.05 and combined_z < 0:
        flags.append(
            f"Stouffer combined Z = {combined_z:.3f} (p = {p_combined:.4f}) — "
            f"baseline variables are suspiciously well-balanced"
        )
    if p_combined < 0.05 and combined_z > 0:
        flags.append(
            f"Stouffer combined Z = {combined_z:.3f} (p = {p_combined:.4f}) — "
            f"baseline variables are suspiciously unbalanced"
        )
    if p_fisher < 0.05:
        flags.append(
            f"Fisher combined X^2 = {fisher_x2:.3f} (p = {p_fisher:.4f}) — "
            f"p-values cluster near 0 (suspiciously unbalanced baselines)"
        )
    if ks_p < 0.05:
        flags.append(
            f"KS test: p-values are not uniformly distributed "
            f"(D = {ks_stat:.3f}, p = {ks_p:.4f})"
        )

    prefix = f"{label}: " if label else ""
    result = {
        "suspicious": len(flags) > 0,
        "combined_z": round(combined_z, 4),
        "p_combined_stouffer": round(p_combined, 6),
        "fisher_x2": round(fisher_x2, 4),
        "p_combined_fisher": round(p_fisher, 6),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(ks_p), 6),
        "mean_p": round(mean_p, 4),
        "median_p": round(median_p, 4),
        "n_pvalues": k,
        "flags": flags,
    }
    if flags:
        result["detail"] = f"FLAG: {prefix}{'; '.join(flags)}"
    else:
        result["detail"] = (
            f"PASS: {prefix}Table 1 p-values appear consistent with randomization "
            f"(Stouffer Z = {combined_z:.3f}, p = {p_combined:.4f}; "
            f"mean p = {mean_p:.3f})"
        )
    return result
