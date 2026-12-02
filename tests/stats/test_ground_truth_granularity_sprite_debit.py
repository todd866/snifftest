"""Ground-truth, property, and edge-case tests for granularity, SPRITE, and DEBIT.

Covers `grim`, `grim_column`, `grim_row`, `grim_percentage`, `grimmer`,
`infer_column_dp`, `sprite`, and `debit`. All test data are either synthetic
numpy constructions (fixed seeds) or published method-paper examples cited
explicitly in docstrings.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from snifftest.stats import (
    debit,
    grim,
    grim_column,
    grim_percentage,
    grim_row,
    grimmer,
    infer_column_dp,
    sprite,
    verdict_of,
)


def _find_impossible_gap_mean(n: int, dp: int, scale: float = 1.0) -> str | None:
    """Return a formatted mean strictly in a GRIM-impossible gap under round-half,
    or None if the grid 10^-dp is too coarse to leave any gaps for (n, scale).
    """
    step = scale / n
    ulp = 10.0 ** -dp
    half_ulp = 0.5 * ulp
    if step <= ulp + 1e-12:
        return None
    # Midpoint between 1*step and 2*step rounded to dp
    mid = 1.5 * step
    cand = round(mid, dp)
    # Verify neither adjacent achievable multiple falls within round-half
    lo_m = math.floor(cand * n / scale) * step
    hi_m = math.ceil(cand * n / scale) * step
    if min(abs(cand - lo_m), abs(hi_m - cand)) > half_ulp + 1e-6:
        return f"{cand:.{dp}f}"
    # Scan up to 20 grid ticks near 1.5 * step
    base_tick = int(round(mid * (10 ** dp)))
    for delta in range(-10, 11):
        c = (base_tick + delta) * ulp
        lo_m = math.floor(c * n / scale) * step
        hi_m = math.ceil(c * n / scale) * step
        if min(abs(c - lo_m), abs(hi_m - c)) > half_ulp + 1e-6:
            return f"{c:.{dp}f}"
    return None


def _find_truncation_only_mean(n: int, dp: int) -> str | None:
    """Find a positive formatted mean achievable ONLY by toward-zero truncation
    (impossible under round-half) for integer data of size `n` at `dp` decimals.
    """
    ulp = 10.0 ** -dp
    half_ulp = 0.5 * ulp
    for k in range(1, n * 10):
        m = k / n
        trunc_val = math.floor(m * (10 ** dp) + 1e-12) * ulp
        # Must strictly exceed half_ulp from m and also have no OTHER integer
        # sum k' whose mean rounds to trunc_val.
        if m - trunc_val <= half_ulp + 1e-6:
            continue
        k_lo = math.floor(trunc_val * n)
        k_hi = math.ceil(trunc_val * n)
        nearest_dist = min(abs(trunc_val - k_lo / n), abs(k_hi / n - trunc_val))
        if nearest_dist > half_ulp + 1e-6:
            return f"{trunc_val:.{dp}f}"
    return None


# ── 1. GRIM ground-truth & property tests (60 cases) ──────────────────────────


@pytest.mark.parametrize("seed", range(60))
def test_grim_ground_truth_and_perturbation(seed: int):
    """Synthetic integer datasets always PASS GRIM; impossible-gap means FAIL."""
    rng = np.random.default_rng(10_000 + seed)
    n = int(rng.integers(3, 45))
    dp = [1, 2, 3][seed % 3]
    scale = 1.0 if seed % 4 != 0 else 0.5
    raw_ints = rng.integers(-10, 20, size=n)
    data = raw_ints * scale
    m_str = f"{float(np.mean(data)):.{dp}f}"

    res_pass = grim(m_str, n=n, scale=scale, dp=dp)
    assert res_pass["possible"] is True
    assert res_pass["round_half_consistent"] is True
    assert verdict_of(res_pass) == "PASS"

    gap = _find_impossible_gap_mean(n, dp, scale)
    if gap is not None:
        res_fail = grim(gap, n=n, scale=scale, dp=dp, convention="round")
        assert res_fail["possible"] is False
        assert verdict_of(res_fail) == "FAIL"


# ── 2. GRIM impossible-gap & truncation-only property tests (50 cases each) ───


_GAP_CASES = [
    (n, dp)
    for n in range(3, 40)
    for dp in (2, 3)
    if _find_impossible_gap_mean(n, dp) is not None
][:55]


@pytest.mark.parametrize("n,dp", _GAP_CASES)
def test_property_grim_impossible_gap_fails_under_round(n: int, dp: int):
    """Property: any mean sitting strictly inside an impossible gap fails under
    `convention="round"` across sample sizes and decimal precisions.
    """
    gap_str = _find_impossible_gap_mean(n, dp)
    assert gap_str is not None
    res = grim(gap_str, n=n, dp=dp, convention="round")
    assert res["possible"] is False
    assert verdict_of(res) == "FAIL"


_TRUNC_CASES = [
    (n, dp)
    for n in range(3, 60)
    for dp in (2,)
    if _find_truncation_only_mean(n, dp) is not None
][:50]


@pytest.mark.parametrize("n,dp", _TRUNC_CASES)
def test_property_grim_truncation_only_is_flag(n: int, dp: int):
    """Property: a mean reachable ONLY via toward-zero truncation yields FLAG
    under default `convention="both"` and FAIL under `convention="round"`.
    """
    trunc_str = _find_truncation_only_mean(n, dp)
    assert trunc_str is not None

    r_both = grim(trunc_str, n=n, dp=dp, convention="both")
    assert r_both["possible"] is True
    assert r_both["round_half_consistent"] is False
    assert r_both["truncation_consistent"] is True
    assert verdict_of(r_both) == "FLAG"

    r_round = grim(trunc_str, n=n, dp=dp, convention="round")
    assert r_round["possible"] is False
    assert verdict_of(r_round) == "FAIL"


# ── 3. grim_column & grim_row ground truth (50 cases) ─────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_grim_column_and_row_ground_truth(seed: int):
    """Synthetic pre/post/change integer datasets pass grim_column and grim_row;
    perturbing change arithmetic or mean triggers flags/failures.
    """
    rng = np.random.default_rng(11_000 + seed)
    n = int(rng.integers(5, 35))
    dp = 2
    pre = rng.integers(1, 10, size=n)
    post = rng.integers(1, 10, size=n)
    chg = post - pre

    b_str = f"{float(pre.mean()):.{dp}f}"
    e_str = f"{float(post.mean()):.{dp}f}"
    c_str = f"{float(chg.mean()):.{dp}f}"

    assert infer_column_dp([b_str, e_str, c_str]) == dp
    col = grim_column([b_str, e_str, c_str], ns=n, labels=["pre", "post", "chg"])
    assert all(verdict_of(r) == "PASS" for r in col)

    row_ok = grim_row(b_str, e_str, c_str, n=n, label=f"s{seed}")
    assert row_ok["arithmetic_ok"] is True
    assert row_ok["flags"] == []
    assert verdict_of(row_ok) == "PASS"

    # Perturb change beyond 1.5 * 10^-dp tolerance
    bad_c = f"{float(c_str) + 0.50:.{dp}f}"
    row_bad = grim_row(b_str, e_str, bad_c, n=n, label=f"s{seed}")
    assert row_bad["arithmetic_ok"] is False
    assert verdict_of(row_bad) == "FLAG"


# ── 4. grim_percentage ground truth & property tests (60 cases) ───────────────


@pytest.mark.parametrize("seed", range(60))
def test_grim_percentage_ground_truth_and_perturbation(seed: int):
    """Synthetic binary count percentages always PASS; impossible gaps FAIL."""
    rng = np.random.default_rng(12_000 + seed)
    n = int(rng.integers(3, 85))
    k = int(rng.integers(0, n + 1))
    dp = [0, 1, 2][seed % 3]
    pct_str = f"{(100.0 * k / n):.{dp}f}"

    r_pass = grim_percentage(pct_str, n=n, dp=dp)
    assert r_pass["possible"] is True
    assert verdict_of(r_pass) == "PASS"

    # When step = 100/n > 10^-dp, the midpoint between 0 and 100/n is impossible
    step = 100.0 / n
    ulp = 10.0 ** -dp
    if step > 2.0 * ulp:
        mid = round(0.5 * step, dp)
        if min(abs(mid), abs(step - mid)) > 0.5 * ulp + 1e-6:
            r_fail = grim_percentage(f"{mid:.{dp}f}", n=n, dp=dp, convention="round")
            assert r_fail["possible"] is False
            assert verdict_of(r_fail) == "FAIL"


# ── 5. GRIMMER ground truth & property tests (60 cases) ───────────────────────


@pytest.mark.parametrize("seed", range(60))
def test_grimmer_ground_truth_and_perturbation(seed: int):
    """Synthetic integer datasets always pass GRIMMER (never false FAIL);
    parity- or DP-impossible SDs FAIL under round-half.
    """
    rng = np.random.default_rng(13_000 + seed)
    n = int(rng.integers(3, 18))
    dp = 2 if seed % 4 != 0 else 1
    data = rng.integers(1, 8, size=n)
    m_str = f"{float(np.mean(data)):.{dp}f}"
    sd_str = f"{float(np.std(data, ddof=1)):.{dp}f}"

    r_pass = grimmer(m_str, sd_str, n=n, scale=1, dp_mean=dp, dp_sd=dp)
    assert r_pass["possible"] is not False
    assert verdict_of(r_pass) in ("PASS", "UNDETERMINED")

    # Construct an impossible SD for a known parity/sumsq gap at n=6, dp=2:
    # For small n where sum is unique at dp=2, find an SD whose sumsq interval
    # contains no integer of matching parity.
    if n <= 12 and dp == 2:
        ts = int(np.sum(data))
        parity = ts % 2
        # Pick a wrong-parity integer q strictly above min possible sumsq
        q_bad = int(np.sum(data * data)) + 1  # guaranteed opposite parity!
        sd_bad = math.sqrt((q_bad - (ts ** 2) / n) / (n - 1))
        # Check if +/- 0.005 interval around sd_bad excludes all valid parity integers
        lo_q = ((sd_bad - 0.005) ** 2) * (n - 1) + (ts ** 2) / n
        hi_q = ((sd_bad + 0.005) ** 2) * (n - 1) + (ts ** 2) / n
        valid_parity = [
            q for q in range(math.ceil(lo_q - 1e-9), math.floor(hi_q + 1e-9) + 1)
            if q % 2 == parity
        ]
        if not valid_parity:
            r_fail = grimmer(
                f"{ts / n:.2f}",
                f"{sd_bad:.2f}",
                n=n,
                scale=1,
                dp_mean=2,
                dp_sd=2,
                convention="round",
            )
            assert r_fail["possible"] is False
            assert verdict_of(r_fail) == "FAIL"


# ── 6. SPRITE ground truth (50 cases, fast) ───────────────────────────────────


@pytest.mark.parametrize("seed", range(50))
def test_sprite_ground_truth_and_perturbation(seed: int):
    """Synthetic bounded integer datasets are reconstructed by SPRITE (PASS);
    exceeding max possible SD on [lo, hi] fails analytically (FAIL).
    """
    rng = np.random.default_rng(14_000 + seed)
    n = int(rng.integers(5, 21))
    lo, hi = (1, 7) if seed % 2 == 0 else (0, 5)
    dp = 2
    data = rng.integers(lo, hi + 1, size=n)
    m_str = f"{float(np.mean(data)):.{dp}f}"
    sd_str = f"{float(np.std(data, ddof=1)):.{dp}f}"

    r_pass = sprite(
        m_str,
        sd_str,
        n=n,
        lo=lo,
        hi=hi,
        max_iter=15_000,
        n_seeds=2,
        seed=seed + 1,
        dp=dp,
        dp_sd=dp,
    )
    assert r_pass["possible"] is True
    assert verdict_of(r_pass) == "PASS"
    rec = r_pass["example_dataset"]
    assert len(rec) == n
    assert all(lo <= x <= hi for x in rec)

    # Perturb SD well above the finite-sample maximum (hi - lo) * sqrt(ceil*floor / n(n-1))
    max_sd = (hi - lo) * math.sqrt((n // 2) * (n - n // 2) / (n * (n - 1)))
    r_fail = sprite(
        m_str,
        f"{max_sd + 1.50:.2f}",
        n=n,
        lo=lo,
        hi=hi,
        max_iter=500,
        n_seeds=1,
        dp=dp,
        dp_sd=dp,
    )
    assert r_fail["possible"] is False
    assert verdict_of(r_fail) == "FAIL"


# ── 7. DEBIT ground truth & property tests (60 cases) ─────────────────────────


@pytest.mark.parametrize("seed", range(60))
def test_debit_ground_truth_and_perturbation(seed: int):
    """Synthetic binary {0, 1} and two-point {lo, hi} datasets ALWAYS pass DEBIT;
    perturbing SD beyond rounding tolerance FAILS.
    """
    rng = np.random.default_rng(15_000 + seed)
    n = int(rng.integers(4, 150))
    k = int(rng.integers(0, n + 1))
    values = (0.0, 1.0) if seed % 3 != 0 else (1.0, 2.0)
    ddof = 1 if seed % 5 != 0 else 0
    dp = [1, 2, 3][seed % 3]

    arr = np.array([values[1]] * k + [values[0]] * (n - k), dtype=float)
    m_str = f"{float(np.mean(arr)):.{dp}f}"
    sd_val = float(np.std(arr, ddof=ddof))
    sd_str = f"{sd_val:.{dp}f}"

    r_pass = debit(
        m_str, sd_str, n=n, dp_mean=dp, dp_sd=dp, values=values, ddof=ddof
    )
    assert r_pass["possible"] is True
    assert k in r_pass["matching_ks"]
    assert verdict_of(r_pass) == "PASS"

    # Perturb SD far from the achievable binary SD (max possible is ~0.58 * span)
    bad_sd = sd_val + 0.35 * (values[1] - values[0])
    r_fail = debit(
        m_str,
        f"{bad_sd:.{dp}f}",
        n=n,
        dp_mean=dp,
        dp_sd=dp,
        values=values,
        ddof=ddof,
        convention="round",
    )
    assert r_fail["possible"] is False
    assert verdict_of(r_fail) == "FAIL"


# ── 8. Edge cases & published method-paper examples ───────────────────────────


def test_granularity_sprite_debit_edge_cases():
    """Edge cases: n=1, n=2, zero variance, dp=0, boundary .5 rounding, negatives."""
    # n = 1
    assert verdict_of(grim("5.00", n=1)) == "PASS"
    assert verdict_of(grim("5.50", n=1, convention="round")) == "FAIL"
    assert verdict_of(grimmer("5.00", "0.00", n=1)) == "UNDETERMINED"
    assert verdict_of(sprite("5.00", "0.00", n=1, lo=1, hi=7)) == "UNDETERMINED"
    assert verdict_of(debit("1.00", "0.00", n=1)) == "UNDETERMINED"
    assert verdict_of(grim_percentage("100.0", n=1)) == "PASS"
    assert verdict_of(grim_percentage("50.0", n=1)) == "FAIL"

    # n = 2
    assert verdict_of(grim("2.50", n=2)) == "PASS"
    assert verdict_of(grim("2.25", n=2, convention="round")) == "FAIL"
    # [2, 3] -> mean=2.50, SD=sqrt(0.5)=0.7071 -> "0.71"
    assert verdict_of(grimmer("2.50", "0.71", n=2)) == "PASS"
    assert verdict_of(grimmer("2.50", "0.50", n=2, convention="round")) == "FAIL"
    assert verdict_of(sprite("2.50", "0.71", n=2, lo=1, hi=7, max_iter=1_000)) == "PASS"
    assert verdict_of(debit("0.50", "0.71", n=2)) == "PASS"
    assert verdict_of(debit("0.50", "0.20", n=2)) == "FAIL"

    # Zero variance (all identical values)
    assert verdict_of(grimmer("4.00", "0.00", n=10)) == "PASS"
    assert verdict_of(sprite("4.00", "0.00", n=10, lo=1, hi=7, max_iter=1_000)) == "PASS"
    assert verdict_of(debit("0.00", "0.00", n=15)) == "PASS"
    assert verdict_of(debit("1.00", "0.00", n=15)) == "PASS"
    assert verdict_of(debit("0.50", "0.00", n=15)) == "FAIL"

    # dp = 0 (integer-rounded reports)
    assert verdict_of(grim("5", n=10, dp=0)) == "PASS"
    assert verdict_of(grim("3", n=3, scale=5, dp=0)) == "PASS"  # 10/3 = 3.33 -> 3
    assert verdict_of(grim_percentage("33", n=3, dp=0)) == "PASS"
    assert verdict_of(grim_percentage("50", n=3, dp=0, convention="round")) == "FAIL"
    assert verdict_of(grimmer("4", "1", n=6, dp_mean=0, dp_sd=0)) == "PASS"
    assert verdict_of(debit("0", "0", n=10, dp_mean=0, dp_sd=0)) == "PASS"

    # Exact .5 rounding boundaries (positive and negative)
    assert verdict_of(grim("0.1", n=20, dp=1, convention="round")) == "PASS"
    assert verdict_of(grim("0.2", n=20, dp=1, convention="round")) == "PASS"
    assert verdict_of(grim("-0.1", n=20, dp=1, convention="round")) == "PASS"
    assert verdict_of(grim("-0.2", n=20, dp=1, convention="round")) == "PASS"

    # Negative scale / negative mean / negative SD
    assert verdict_of(grim("-2.50", n=4)) == "PASS"
    assert verdict_of(grimmer("-2.50", "1.29", n=4)) == "PASS"  # [-4, -3, -2, -1]
    assert verdict_of(sprite("-2.50", "1.29", n=4, lo=-5, hi=0, max_iter=5_000)) == "PASS"
    assert verdict_of(grimmer("4.00", "-1.00", n=10)) == "FAIL"
    assert verdict_of(sprite("4.00", "-1.00", n=10, lo=1, hi=7)) == "FAIL"
    assert verdict_of(debit("0.50", "-0.10", n=10)) == "FAIL"
    assert verdict_of(sprite("4.00", "1.00", n=10, lo=7, hi=1)) == "UNDETERMINED"
    assert verdict_of(grim("5.00", n=10, scale=0)) == "UNDETERMINED"
    assert verdict_of(debit("0.50", "0.50", n=10, values=(1.0, 1.0))) == "UNDETERMINED"


def test_published_worked_examples_brown_heathers_and_debit():
    """Published worked examples from the method papers:
    - Brown & Heathers (2017), SPPS, doi:10.1177/1948550616673876, p. 364:
      N=12 integer observations cannot yield M=5.19 (62/12=5.17, 63/12=5.25).
    - Heathers & Brown (2019), DEBIT (https://osf.io/pm825):
      Synthetic binary consistency check illustrating k/n exact SD coupling.
    """
    assert verdict_of(grim("5.19", n=12)) == "FAIL"
    assert verdict_of(grim("5.17", n=12)) == "PASS"
    assert verdict_of(grim("5.25", n=12)) == "PASS"

    # Synthetic DEBIT example (explicitly synthetic, not claiming a paper table):
    # n=40, k=10 -> M=0.25, exact sample SD = sqrt(300 / 1560) = 0.4385 -> "0.44"
    assert verdict_of(debit("0.25", "0.44", n=40)) == "PASS"
    assert verdict_of(debit("0.25", "0.25", n=40)) == "FAIL"
