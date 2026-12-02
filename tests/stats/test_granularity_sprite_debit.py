"""Tests for granularity (GRIM, GRIM-percentage, GRIMMER), SPRITE, and DEBIT.

Includes published worked examples from:
  - Brown & Heathers (2017) "The GRIM Test", doi:10.1177/1948550616673876
  - Anaya (2016) "The GRIMMER Test", doi:10.7287/peerj.preprints.2400v1
  - Heathers, Anaya, van der Zee & Brown (2018) "SPRITE",
    doi:10.7287/peerj.preprints.26968v1
  - Heathers & Brown (2019) "DEBIT", https://osf.io/pm825
"""

from __future__ import annotations

import math
import random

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
)


# ── GRIM ──────────────────────────────────────────────────────────────────────


def test_grim_published_examples_brown_heathers_2017():
    """Brown & Heathers (2017) worked examples: n=12 with mean 5.19 is
    impossible (62/12=5.17, 63/12=5.25), whereas 5.17 is achievable.
    """
    r_fail = grim("5.19", n=12)
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")

    r_pass = grim("5.17", n=12)
    assert r_pass["possible"] is True
    assert r_pass["detail"].startswith("PASS")


def test_grim_rounding_boundaries_dp1_and_dp2():
    """Verify .5 rounding boundaries at dp=1 and dp=2, plus truncation vs round."""
    # Exact 0.5 ulp boundary at dp=1: 3/20 = 0.15 -> rounds to 0.1 or 0.2
    assert grim("0.1", n=20, dp=1)["possible"] is True
    assert grim("0.2", n=20, dp=1)["possible"] is True

    # Exact 0.5 ulp boundary at dp=2: 1/200 = 0.005 -> rounds to 0.00 or 0.01
    assert grim("0.01", n=200, dp=2)["possible"] is True

    # Truncation-only case: 83/16 = 5.1875 truncates to "5.18", rounds to "5.19"
    r_both = grim("5.18", n=16, dp=2, convention="both")
    assert r_both["possible"] is True
    assert r_both["round_half_consistent"] is False
    assert r_both["truncation_consistent"] is True

    r_strict = grim("5.18", n=16, dp=2, convention="round")
    assert r_strict["possible"] is False

    # Negative toward-zero truncation: -83/16 = -5.1875 truncates to "-5.18"
    r_neg = grim("-5.18", n=16, dp=2, convention="both")
    assert r_neg["possible"] is True
    assert r_neg["truncation_consistent"] is True

    # Invalid n -> UNDETERMINED
    assert grim("5.00", n=0)["possible"] is None


def test_grim_column_and_row():
    """Column-level dp inference catches dropped trailing zeros; grim_row checks arithmetic."""
    assert infer_column_dp(["5.2", "5.17"]) == 2
    col_res = grim_column(["5.2", "5.17"], ns=[12, 12], labels=["A", "B"])
    # 5.20 * 12 = 62.4 -> nearest 62/12=5.1667, 63/12=5.25 -> impossible at 2dp
    assert col_res[0]["possible"] is False
    assert col_res[1]["possible"] is True

    # Valid row: sums 60, 48, -12 for n=12 -> 5.00, 4.00, -1.00
    row_pass = grim_row("5.00", "4.00", "-1.00", n=12)
    assert row_pass["flags"] == []
    assert row_pass["arithmetic_ok"] is True

    # Bad arithmetic + GRIM fail
    row_fail = grim_row("5.19", "4.00", "-2.50", n=12)
    assert len(row_fail["flags"]) >= 2
    assert row_fail["arithmetic_ok"] is False


def test_grim_percentage():
    """GRIM on percentages (Brown & Heathers 2017): integer count divisibility."""
    # 10/26 = 38.46% -> 38.5% passes; 40.0% of 26 = 10.4 -> fails
    assert grim_percentage("38.5", n=26)["possible"] is True
    assert grim_percentage("40.0", n=26)["possible"] is False
    # Out-of-range percentage -> impossible
    assert grim_percentage("105.0", n=20)["possible"] is False
    # Invalid n -> undetermined
    assert grim_percentage("50.0", n=0)["possible"] is None


# ── GRIMMER ───────────────────────────────────────────────────────────────────


def test_grimmer_known_pass_and_fail_anaya_2016():
    """Anaya (2016) / Heathers & Brown (2019) GRIMMER checks:
    - [4, 5, 6] has n=3, mean=5.00, SD=1.00 -> PASS
    - n=3, mean=5.00, SD=1.41 implies sum=15, sumsq=79 (passes parity, but no
      integer triple sums to 15 with sum of squares 79) -> FAIL via exact DP
    - n=10, mean=3.50, SD=1.10 -> FAIL (parity/integer sumsq impossible)
    """
    assert grimmer("5.00", "1.00", n=3)["possible"] is True
    assert grimmer("5.00", "1.41", n=3, convention="round")["possible"] is False
    assert grimmer("3.50", "1.10", n=10, convention="round")["possible"] is False
    # Negative SD -> FAIL
    assert grimmer("5.00", "-1.00", n=10)["possible"] is False
    # n=1 -> UNDETERMINED
    assert grimmer("5.00", "1.00", n=1)["possible"] is None


# ── SPRITE ────────────────────────────────────────────────────────────────────


def test_sprite_heathers_2018_pass_and_fail():
    """Heathers et al. (2018) SPRITE reconstruction on a 1-7 Likert scale."""
    # Constructive pass on [1, 7]: n=20, sum=80 -> mean=4.00; sumsq=364 -> SD=1.5218 -> "1.52"
    r_pass = sprite("4.00", "1.52", n=20, lo=1, hi=7, max_iter=50_000, n_seeds=3)
    assert r_pass["possible"] is True
    assert "example_dataset" in r_pass
    data = r_pass["example_dataset"]
    assert len(data) == 20
    assert all(1 <= x <= 7 for x in data)
    assert abs(sum(data) / 20 - 4.00) <= 0.005 + 1e-9

    # Parity-impossible SD on [1, 7]: n=20, mean=4.00, SD=1.50 requires odd sumsq 363
    r_parity_fail = sprite("4.00", "1.50", n=20, lo=1, hi=7, max_iter=1_000)
    assert r_parity_fail["possible"] is False
    assert r_parity_fail["detail"].startswith("FAIL")

    # Impossible SD exceeding scale range on [1, 7]: max sample SD for n=20 is ~3.08
    r_fail = sprite("4.00", "4.50", n=20, lo=1, hi=7, max_iter=10_000, n_seeds=2)
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")

    # GRIM-failing mean -> FAIL immediately
    r_grim_fail = sprite("5.19", "1.00", n=12, lo=1, hi=7, max_iter=1_000)
    assert r_grim_fail["possible"] is False
    assert r_grim_fail["grim_possible"] is False


# ── DEBIT ─────────────────────────────────────────────────────────────────────


def test_debit_heathers_brown_2019_worked_examples():
    """Heathers & Brown (2019) DEBIT binary mean/SD/n consistency test."""
    # n=100, k=50 -> mean=0.50, exact sample SD = sqrt(2500/9900) = 0.5025 -> "0.50"
    r_pass = debit("0.50", "0.50", n=100)
    assert r_pass["possible"] is True
    assert 50 in r_pass["matching_ks"]

    # Same mean/n with impossible SD "0.40"
    r_fail = debit("0.50", "0.40", n=100)
    assert r_fail["possible"] is False
    assert r_fail["detail"].startswith("FAIL")

    # n=20, k=5 -> mean=0.25, exact SD = sqrt(75/380) = 0.44426 -> "0.44"
    assert debit("0.25", "0.44", n=20)["possible"] is True
    assert debit("0.25", "0.30", n=20)["possible"] is False

    # Binary variable coded {1, 2}: n=20, 5 twos -> mean=1.25, SD=0.44
    assert debit("1.25", "0.44", n=20, values=(1.0, 2.0))["possible"] is True
    assert debit("1.25", "0.20", n=20, values=(1.0, 2.0))["possible"] is False

    # Mean outside [0, 1] -> FAIL
    assert debit("1.20", "0.40", n=20)["possible"] is False
    # n=1 -> UNDETERMINED
    assert debit("0.50", "0.50", n=1)["possible"] is None


# ── Property tests: genuine integer & binary datasets ALWAYS pass ────────────


def test_property_integer_datasets_always_pass_grim_and_grimmer():
    """Property test: any dataset generated from integers must pass GRIM and
    GRIMMER at dp=1 and dp=2 under standard rounding.
    """
    rng = random.Random(2026)
    for trial in range(60):
        n = rng.randint(4, 25)
        lo = rng.choice([0, 1])
        hi = rng.choice([5, 7, 10])
        data = [rng.randint(lo, hi) for _ in range(n)]
        mean_true = sum(data) / n
        sd_true = math.sqrt(sum((x - mean_true) ** 2 for x in data) / (n - 1))

        for dp in (1, 2):
            m_str = f"{mean_true:.{dp}f}"
            s_str = f"{sd_true:.{dp}f}"
            g = grim(m_str, n=n, scale=1, dp=dp)
            assert g["possible"] is True, f"trial={trial} dp={dp} data={data} -> {g}"

            gm = grimmer(m_str, s_str, n=n, scale=1, dp_mean=dp, dp_sd=dp)
            # Budget exhaustion (None) is allowed for large n/spread, never False
            assert gm["possible"] is not False, (
                f"trial={trial} dp={dp} data={data} m={m_str} s={s_str} -> {gm}"
            )


def test_property_binary_datasets_always_pass_debit():
    """Property test: any {0, 1} dataset must pass DEBIT at dp=1 and dp=2."""
    rng = random.Random(9001)
    for trial in range(80):
        n = rng.randint(5, 120)
        k = rng.randint(0, n)
        mean_true = k / n
        sd_true = math.sqrt(k * (n - k) / (n * (n - 1)))

        for dp in (1, 2):
            m_str = f"{mean_true:.{dp}f}"
            s_str = f"{sd_true:.{dp}f}"
            res = debit(m_str, s_str, n=n, dp_mean=dp, dp_sd=dp)
            assert res["possible"] is True, (
                f"trial={trial} n={n} k={k} dp={dp} m={m_str} s={s_str} -> {res}"
            )
