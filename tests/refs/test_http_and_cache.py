"""Offline tests for PoliteHttpClient: User-Agent, rate limiting, backoff, cache, fixtures."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from snifftest import __version__
from snifftest.harvest.http import (
    PROJECT_URL_PLACEHOLDER,
    DiskCache,
    FixtureMissError,
    FixtureStore,
    HttpClientError,
    HttpResponse,
    PoliteHttpClient,
    build_user_agent,
    canonicalize_url,
    resolve_contact,
)


def test_user_agent_default_has_no_contact_and_no_browser_spoofing(monkeypatch, tmp_path):
    monkeypatch.delenv("SNIFFTEST_CONTACT", raising=False)
    monkeypatch.chdir(tmp_path)

    assert resolve_contact() is None
    ua = build_user_agent(resolve_contact())
    assert ua == f"snifftest/{__version__} (+{PROJECT_URL_PLACEHOLDER})"
    assert "mailto:" not in ua
    assert "Mozilla" not in ua and "Chrome" not in ua


def test_contact_from_env_and_toml_sets_polite_pool_only_for_crossref_and_openalex(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("SNIFFTEST_CONTACT", "researcher@example.edu")
    seen_calls: List[Tuple[str, str, Dict[str, str]]] = []

    def fake_opener(method, url, headers, timeout):
        seen_calls.append((method, url, dict(headers)))
        return 200, {"content-type": "application/json"}, "{}"

    client = PoliteHttpClient(
        use_cache=False,
        rate_limits={"crossref": 0, "openalex": 0, "arxiv": 0, "semantic_scholar": 0},
        opener=fake_opener,
    )
    assert "mailto:researcher@example.edu" in client.user_agent

    client.get("https://api.crossref.org/works/10.1038/171737a0")
    client.get("https://api.openalex.org/works", params={"search": "entropy"})
    client.get("https://export.arxiv.org/api/query", params={"id_list": "1706.03762"})
    client.get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params={"query": "entropy"},
        headers={"User-Agent": "Mozilla/5.0 Chrome/120.0"},  # must be ignored!
    )

    assert "mailto=researcher%40example.edu" in seen_calls[0][1]
    assert "mailto=researcher%40example.edu" in seen_calls[1][1]
    assert "mailto=" not in seen_calls[2][1]
    assert "mailto=" not in seen_calls[3][1]
    # Spoofed User-Agent header passed by caller must never override SniffTest UA
    assert seen_calls[3][2]["User-Agent"] == client.user_agent
    assert "Chrome" not in seen_calls[3][2]["User-Agent"]

    # Also test reading contact from snifftest.toml when env var is unset
    monkeypatch.delenv("SNIFFTEST_CONTACT", raising=False)
    cfg = tmp_path / "snifftest.toml"
    cfg.write_text('[network]\ncontact = "cfg@example.org"\n', encoding="utf-8")
    assert resolve_contact(config_path=cfg) == "cfg@example.org"


def test_polite_pool_mailto_omitted_when_contact_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("SNIFFTEST_CONTACT", raising=False)
    monkeypatch.chdir(tmp_path)
    seen_urls: List[str] = []

    def fake_opener(method, url, headers, timeout):
        seen_urls.append(url)
        return 200, {"content-type": "application/json"}, "{}"

    client = PoliteHttpClient(use_cache=False, rate_limits={"crossref": 0, "openalex": 0}, opener=fake_opener)
    client.get("https://api.crossref.org/works/10.1038/171737a0")
    client.get("https://api.openalex.org/works", params={"search": "entropy"})

    assert all("mailto=" not in u for u in seen_urls)


def test_per_api_rate_limiting_uses_independent_buckets():
    now = [100.0]
    sleeps: List[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(dt: float) -> None:
        sleeps.append(round(dt, 4))
        now[0] += dt

    def fake_opener(method, url, headers, timeout):
        return 200, {"content-type": "application/json"}, "{}"

    client = PoliteHttpClient(
        use_cache=False,
        rate_limits={"crossref": 0.4, "arxiv": 3.0, "semantic_scholar": 3.5},
        opener=fake_opener,
        clock=fake_clock,
        sleeper=fake_sleep,
    )

    # First crossref call: no sleep
    client.get("https://api.crossref.org/works/a")
    assert sleeps == []

    # Second crossref call immediately after: sleeps 0.4s
    client.get("https://api.crossref.org/works/b")
    assert sleeps == [0.4]

    # First arxiv call immediately after crossref: separate bucket -> no sleep
    client.get("https://export.arxiv.org/api/query", params={"id_list": "1"})
    assert sleeps == [0.4]

    # Second arxiv call 1.0s later: sleeps remaining 2.0s
    now[0] += 1.0
    client.get("https://export.arxiv.org/api/query", params={"id_list": "2"})
    assert sleeps == [0.4, 2.0]


def test_backoff_retries_on_429_with_retry_after_and_5xx():
    sleeps: List[float] = []
    attempts = [0]

    def fake_opener(method, url, headers, timeout):
        attempts[0] += 1
        if attempts[0] == 1:
            return 429, {"retry-after": "2"}, "rate limited"
        if attempts[0] == 2:
            return 503, {}, "service unavailable"
        return 200, {"content-type": "application/json"}, '{"ok": true}'

    client = PoliteHttpClient(
        use_cache=False,
        rate_limits={"crossref": 0.0},
        max_retries=3,
        base_backoff=1.5,
        max_backoff=10.0,
        opener=fake_opener,
        sleeper=lambda dt: sleeps.append(dt),
    )

    resp = client.get("https://api.crossref.org/works/10.1038/171737a0")
    assert resp.status == 200
    assert resp.json() == {"ok": True}
    assert attempts[0] == 3
    # Attempt 1 honored Retry-After=2.0; Attempt 2 used exponential backoff 1.5 * 2^1 = 3.0
    assert sleeps == [2.0, 3.0]


def test_backoff_retries_on_transient_network_error_then_raises():
    sleeps: List[float] = []
    attempts = [0]

    def failing_opener(method, url, headers, timeout):
        attempts[0] += 1
        raise urllib.error.URLError("connection reset")

    client = PoliteHttpClient(
        use_cache=False,
        rate_limits={"crossref": 0.0},
        max_retries=2,
        base_backoff=0.5,
        max_backoff=5.0,
        opener=failing_opener,
        sleeper=lambda dt: sleeps.append(dt),
    )

    with pytest.raises(HttpClientError, match="Network error"):
        client.get("https://api.crossref.org/works/10.1038/171737a0")
    assert attempts[0] == 3
    assert sleeps == [0.5, 1.0]


def test_disk_cache_hits_ignores_mailto_and_skips_429(tmp_path):
    calls = [0]

    def fake_opener(method, url, headers, timeout):
        calls[0] += 1
        if "transient" in url:
            return 429, {}, "too many"
        return 200, {"content-type": "application/json"}, json.dumps({"n": calls[0]})

    cache_dir = tmp_path / "cache" / "http"
    c1 = PoliteHttpClient(
        contact="alice@example.org",
        cache_dir=cache_dir,
        use_cache=True,
        rate_limits={"crossref": 0.0},
        max_retries=0,
        opener=fake_opener,
    )
    r1 = c1.get("https://api.crossref.org/works/10.1038/171737a0")
    assert r1.from_cache is False
    assert calls[0] == 1

    # Different contact email must still hit the exact same disk cache entry
    c2 = PoliteHttpClient(
        contact="bob@example.org",
        cache_dir=cache_dir,
        use_cache=True,
        rate_limits={"crossref": 0.0},
        opener=fake_opener,
    )
    r2 = c2.get("https://api.crossref.org/works/10.1038/171737a0")
    assert r2.from_cache is True
    assert r2.json() == {"n": 1}
    assert calls[0] == 1

    # 429 responses must NEVER be cached
    r_429_a = c1.get("https://api.crossref.org/works/transient")
    r_429_b = c1.get("https://api.crossref.org/works/transient")
    assert r_429_a.status == 429 and r_429_b.status == 429
    assert calls[0] == 3

    # DiskCache TTL expiry & clear
    cache = DiskCache(cache_dir, ttl_seconds=60.0)
    assert cache.get("GET", "https://api.crossref.org/works/10.1038/171737a0", now=1e12) is None
    assert cache.clear() >= 1


def test_fixture_store_record_and_offline_replay(tmp_path):
    store = FixtureStore()

    def fake_opener(method, url, headers, timeout):
        return 200, {"content-type": "application/json"}, '{"recorded": true}'

    rec_client = PoliteHttpClient(
        use_cache=False,
        rate_limits={"crossref": 0.0},
        fixture_store=store,
        fixture_mode="record",
        opener=fake_opener,
    )
    rec_client.get("https://api.crossref.org/works/10.1038/171737a0")
    out_file = tmp_path / "recorded.json"
    store.save(out_file)

    reloaded = FixtureStore.load(out_file)
    replay_client = PoliteHttpClient(
        use_cache=False,
        fixture_store=reloaded,
        fixture_mode="replay",
    )
    resp = replay_client.get("https://api.crossref.org/works/10.1038/171737a0")
    assert resp.from_fixture is True
    assert resp.json() == {"recorded": True}

    with pytest.raises(FixtureMissError):
        replay_client.get("https://api.crossref.org/works/10.9999/not-in-store")


def test_non_http_scheme_rejected():
    client = PoliteHttpClient(use_cache=False)
    with pytest.raises(HttpClientError, match="non-HTTP"):
        client.get("file:///etc/passwd")


def test_canonicalize_url_sorts_params_and_strips_mailto():
    a = canonicalize_url("https://api.openalex.org/works?mailto=x@y.org&per-page=5&search=pca")
    b = canonicalize_url("https://api.openalex.org/works?search=pca&per-page=5")
    assert a == b
