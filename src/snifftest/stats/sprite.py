"""SPRITE: Sample Parameter Reconstruction via Iterative TEchniques.

Attempts to reconstruct a bounded integer dataset matching a reported mean and
standard deviation. Analytic impossibility returns FAIL (`possible=False`);
exhausting the randomized search budget with feasible targets returns FLAG
(`possible=None`), never FAIL.

Ref: Heathers, Anaya, van der Zee & Brown (2018) "Recovering data from summary
     statistics: Sample Parameter Reconstruction via Iterative TEchniques
     (SPRITE)", PeerJ Preprints, doi:10.7287/peerj.preprints.26968v1
"""

from __future__ import annotations

import math
import random
from typing import Optional, Union

from ._helpers import _dp_from_str, _truncation_interval

__all__ = ["sprite"]


def sprite(
    mean: Union[str, float],
    sd: Union[str, float],
    n: int,
    lo: int = 0,
    hi: int = 7,
    max_iter: int = 200_000,
    n_seeds: int = 5,
    seed: int = 42,
    dp: Optional[int] = None,
    dp_sd: Optional[int] = None,
    convention: str = "both",
) -> dict:
    """Reconstruct a bounded integer dataset on `[lo, hi]` matching `mean` and `sd`.

    Phase 1 checks analytical feasibility of integer sums and sums of squares
    within rounding intervals. Phase 2 performs sum-preserving perturbation
    search across `n_seeds` deterministic random seeds.

    Args:
        mean: Reported mean (string preserves trailing zeros).
        sd: Reported sample standard deviation (string preserves trailing zeros).
        n: Sample size.
        lo: Minimum possible integer value on the scale.
        hi: Maximum possible integer value on the scale.
        max_iter: Perturbation iterations per seed per feasible target sum.
        n_seeds: Number of independent seeds per target sum.
        seed: Base random seed for reproducibility.
        dp: Decimal places of `mean` (inferred when None).
        dp_sd: Decimal places of `sd` (inferred when None).
        convention: "both" (default), "round", or "truncate".
    """
    if isinstance(mean, str):
        if dp is None:
            dp = _dp_from_str(mean)
        mean_val = float(mean)
    else:
        if dp is None:
            dp = _dp_from_str(f"{mean}")
        mean_val = float(mean)

    if isinstance(sd, str):
        if dp_sd is None:
            dp_sd = _dp_from_str(sd)
        sd_val = float(sd)
    else:
        if dp_sd is None:
            dp_sd = _dp_from_str(f"{sd}")
        sd_val = float(sd)

    if n <= 0:
        return {
            "possible": None,
            "n": n,
            "detail": f"UNDETERMINED: invalid sample size n={n} — cannot test",
        }
    if n == 1:
        return {
            "possible": None,
            "n": n,
            "detail": "UNDETERMINED: SD is undefined for n=1 — cannot test",
        }
    if hi < lo:
        return {
            "possible": None,
            "n": n,
            "detail": f"UNDETERMINED: invalid scale bounds [{lo}, {hi}] — cannot test",
        }
    if sd_val < 0:
        return {
            "possible": False,
            "n": n,
            "detail": f"FAIL: SD ({sd_val}) is negative — impossible",
        }

    eps = 1e-9
    half_unit = 0.5 * (10.0 ** -dp)
    ulp = 10.0 ** -dp
    trunc_allowed = convention in ("both", "truncate")

    lo_round = math.ceil((mean_val - half_unit) * n - eps)
    hi_round = math.floor((mean_val + half_unit) * n + eps)
    round_sums = set(range(max(lo_round, lo * n), min(hi_round, hi * n) + 1))
    mean_round_half_consistent = bool(round_sums)

    mean_lo_bound = mean_val - half_unit
    mean_hi_bound = mean_val + half_unit
    if trunc_allowed:
        t_lo, t_hi, t_lo_inc, t_hi_inc = _truncation_interval(mean_val, ulp)
        lo_trunc = math.ceil(t_lo * n - (eps if t_lo_inc else -eps))
        hi_trunc = math.floor(t_hi * n + (eps if t_hi_inc else -eps))
        lo_sum_raw = min(lo_round, lo_trunc)
        hi_sum_raw = max(hi_round, hi_trunc)
        mean_lo_bound = min(mean_lo_bound, t_lo)
        mean_hi_bound = max(mean_hi_bound, t_hi)
    else:
        lo_sum_raw, hi_sum_raw = lo_round, hi_round

    lo_sum = max(lo_sum_raw, lo * n)
    hi_sum = min(hi_sum_raw, hi * n)
    possible_sums = list(range(lo_sum, hi_sum + 1))

    if not possible_sums:
        return {
            "possible": False,
            "grim_possible": False,
            "round_half_consistent": False,
            "truncation_only": False,
            "n_target_sums": 0,
            "detail": (
                f"FAIL: no integer sum compatible with mean={mean_val}, n={n}, "
                f"range=[{lo},{hi}] (GRIM/bounds failure). Sum range "
                f"[{mean_lo_bound * n:.4f}, {mean_hi_bound * n:.4f}] contains no "
                f"valid integer within scale bounds."
            ),
        }

    half_sd = 0.5 * (10.0 ** -dp_sd)
    ulp_sd = 10.0 ** -dp_sd
    sd_lo = max(0.0, sd_val - half_sd)
    sd_hi = sd_val + half_sd
    if trunc_allowed:
        st_lo, st_hi, _, _ = _truncation_interval(sd_val, ulp_sd)
        sd_lo = min(sd_lo, max(0.0, st_lo))
        sd_hi = max(sd_hi, st_hi)
    target_var = sd_val ** 2

    feasible_targets = []
    total_sumsq_targets = 0
    for ts in possible_sums:
        # Analytic min and max achievable sum-of-squares for fixed sum ts on [lo, hi]
        q_rem = ts - lo * n
        # Minimum variance: pack values tightly around ts / n
        base_val, extra = divmod(ts, n)
        min_sumsq = extra * ((base_val + 1) ** 2) + (n - extra) * (base_val ** 2)
        # Maximum variance: push values to endpoints lo and hi
        if hi > lo:
            n_hi, rem = divmod(q_rem, hi - lo)
            n_lo = n - n_hi - (1 if rem else 0)
            max_sumsq = (
                n_hi * (hi ** 2)
                + n_lo * (lo ** 2)
                + ((lo + rem) ** 2 if rem else 0)
            )
        else:
            max_sumsq = n * (lo ** 2)

        lo_sumsq = (sd_lo ** 2) * (n - 1) + (ts ** 2) / n
        hi_sumsq = (sd_hi ** 2) * (n - 1) + (ts ** 2) / n
        lo_int = max(min_sumsq, math.ceil(lo_sumsq - eps))
        hi_int = min(max_sumsq, math.floor(hi_sumsq + eps))
        if lo_int <= hi_int:
            # Parity filter: sum(x^2) == sum(x) (mod 2)
            parity = ts % 2
            first = lo_int if lo_int % 2 == parity else lo_int + 1
            if first <= hi_int:
                count = (hi_int - first) // 2 + 1
                feasible_targets.append((ts, first, hi_int))
                total_sumsq_targets += count

    # Prefer round-half-consistent target sums before truncation-only sums
    feasible_targets.sort(key=lambda item: (item[0] not in round_sums, item[0]))

    best_var_diff = float("inf")
    best_dataset = None
    best_stats = None
    found_dataset = None
    found_target_sum: Optional[int] = None

    for target_sum, _, _ in feasible_targets:
        for seed_offset in range(n_seeds):
            if found_dataset is not None:
                break

            rng = random.Random(seed + seed_offset + target_sum)

            # Initialize at maximum-spread or balanced start depending on seed_offset
            if seed_offset % 2 == 0:
                data = [lo] * n
                remaining = target_sum - lo * n
                for i in range(n):
                    add = min(remaining, hi - lo)
                    data[i] = lo + add
                    remaining -= add
                    if remaining <= 0:
                        break
            else:
                base_val, extra = divmod(target_sum, n)
                data = [base_val + (1 if i < extra else 0) for i in range(n)]
            rng.shuffle(data)

            cur_mean = target_sum / n
            cur_sumsq = sum(x * x for x in data)

            for _ in range(max_iter):
                cur_var = max(0.0, (cur_sumsq - (target_sum ** 2) / n) / (n - 1))
                vd = abs(cur_var - target_var)

                if vd < best_var_diff:
                    best_var_diff = vd
                    best_dataset = list(data)
                    best_stats = (cur_mean, cur_var ** 0.5)

                cur_sd = cur_var ** 0.5
                if sd_lo - eps <= cur_sd <= sd_hi + eps:
                    found_dataset = list(data)
                    found_target_sum = target_sum
                    break

                i, j = rng.sample(range(n), 2)
                if cur_var < target_var:
                    # Increase variance: move larger element up, smaller down
                    if data[i] < data[j]:
                        i, j = j, i
                    if data[i] < hi and data[j] > lo:
                        cur_sumsq += 2 * (data[i] - data[j]) + 2
                        data[i] += 1
                        data[j] -= 1
                else:
                    # Decrease variance: move larger element down, smaller up
                    if data[i] < data[j]:
                        i, j = j, i
                    if data[i] - data[j] >= 2:
                        cur_sumsq += 2 * (data[j] - data[i]) + 2
                        data[i] -= 1
                        data[j] += 1

        if found_dataset is not None:
            break

    if found_dataset is not None:
        verdict: Optional[bool] = True
    elif not feasible_targets:
        verdict = False
    else:
        verdict = None

    truncation_only = (found_dataset is not None) and (
        not mean_round_half_consistent or found_target_sum not in round_sums
    )

    result = {
        "possible": verdict,
        "grim_possible": True,
        "round_half_consistent": mean_round_half_consistent,
        "truncation_only": truncation_only,
        "n_target_sums": len(possible_sums),
        "possible_sums": possible_sums,
        "n_feasible_sum_targets": len(feasible_targets),
        "n_sumsq_targets": total_sumsq_targets,
        "target_mean": mean_val,
        "target_sd": sd_val,
        "n": n,
        "range": [lo, hi],
        "max_iter": max_iter,
        "n_seeds": n_seeds,
        "total_iterations": max_iter * n_seeds * len(feasible_targets),
    }

    if found_dataset is not None:
        example = sorted(found_dataset)
        actual_mean = sum(example) / n
        actual_sd = (
            sum((x - actual_mean) ** 2 for x in example) / (n - 1)
        ) ** 0.5
        result["example_dataset"] = example
        result["reconstructed_mean"] = round(actual_mean, 4)
        result["reconstructed_sd"] = round(actual_sd, 4)
        if truncation_only:
            result["detail"] = (
                f"FLAG: valid dataset found only under truncation (round-down) "
                f"for mean={mean_val}, n={n}; inconsistent with round-half rounding. "
                f"Reconstructs mean={actual_mean:.4f}, SD={actual_sd:.4f}"
            )
        else:
            result["detail"] = (
                f"PASS: valid dataset found. "
                f"Reconstructs mean={actual_mean:.4f}, SD={actual_sd:.4f}"
            )
    else:
        result["closest_var_diff"] = round(best_var_diff, 6)
        if best_stats:
            result["closest_mean"] = round(best_stats[0], 4)
            result["closest_sd"] = round(best_stats[1], 4)
        if not feasible_targets:
            result["detail"] = (
                f"FAIL: GRIM passes but no integer sum-of-squares is compatible "
                f"with SD={sd_val} for any valid sum on [{lo},{hi}]. "
                f"The mean and SD are mutually impossible for n={n}."
            )
        else:
            closest_sd_str = f"{best_stats[1]:.4f}" if best_stats else "n/a"
            trunc_note = (
                " (targets exist only under truncation)"
                if not mean_round_half_consistent
                else ""
            )
            result["detail"] = (
                f"FLAG: {total_sumsq_targets} valid (sum, sum_sq) targets exist{trunc_note}, "
                f"but no dataset found within budget "
                f"({result['total_iterations']:,} iterations). "
                f"Closest SD: {closest_sd_str} (target {sd_val}). "
                f"Not proven impossible — statistics are highly constrained."
            )
    return result
