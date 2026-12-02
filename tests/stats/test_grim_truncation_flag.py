"""A mean reachable only by truncation is FLAG, not PASS (standard GRIM uses round-half).

Truncation-only status propagates cleanly from `grim` into `grimmer` and `sprite`.
"""
from snifftest.stats.granularity import grim, grimmer
from snifftest.stats.report import verdict_of
from snifftest.stats.sprite import sprite


def test_truncation_only_mean_is_flag():
    # Synthetic: 130/26 = 5.0000, 131/26 = 5.0385: 5.03 is impossible under round-half
    # but 5.0385 truncates to 5.03.
    r = grim(5.03, 26)
    assert r["round_half_consistent"] is False
    assert verdict_of(r) == "FLAG"


def test_round_consistent_mean_is_pass():
    assert verdict_of(grim(5.04, 26)) == "PASS"


def test_round_only_convention_fails():
    assert verdict_of(grim(5.03, 26, convention="round")) == "FAIL"


def test_truncation_only_propagates_to_grimmer_and_sprite():
    # n=16, sum=83 -> mean=5.1875 truncates to "5.18" (rounds to "5.19").
    # Dataset: 11 fives, 4 sixes, 1 four -> sum=83, SD=0.5439 -> "0.54"
    g = grim("5.18", 16)
    assert verdict_of(g) == "FLAG"
    assert "truncation" in g["detail"].lower()

    gm = grimmer("5.18", "0.54", 16)
    assert gm["possible"] is True
    assert gm["truncation_only"] is True
    assert verdict_of(gm) == "FLAG"
    assert "truncation" in gm["detail"].lower()

    sp_res = sprite("5.18", "0.54", 16, lo=1, hi=7, max_iter=50_000, n_seeds=3)
    assert sp_res["possible"] is True
    assert sp_res["truncation_only"] is True
    assert verdict_of(sp_res) == "FLAG"
    assert "truncation" in sp_res["detail"].lower()

    # Round-half mean "5.19" with same SD -> PASS in all three
    assert verdict_of(grim("5.19", 16)) == "PASS"
    assert verdict_of(grimmer("5.19", "0.54", 16)) == "PASS"
    assert verdict_of(sprite("5.19", "0.54", 16, lo=1, hi=7, max_iter=50_000, n_seeds=3)) == "PASS"

    # Under strict convention="round", truncation-only mean FAILS in all three
    assert verdict_of(grimmer("5.18", "0.54", 16, convention="round")) == "FAIL"
    assert verdict_of(sprite("5.18", "0.54", 16, lo=1, hi=7, convention="round")) == "FAIL"
