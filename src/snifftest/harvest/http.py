"""Polite, stdlib-only HTTP client with rate limiting, backoff, disk cache, and fixtures.

Operating rules enforced here:
- Honest User-Agent: ``snifftest/<version> (+<project URL placeholder>)``, with
  optional ``mailto:<contact>`` only when configured via ``--contact``,
  ``SNIFFTEST_CONTACT``, or ``snifftest.toml`` (unset by default).
- OpenAlex and Crossref polite-pool ``mailto`` query parameter is sent only
  when a contact is explicitly configured.
- Zero browser User-Agent spoofing, zero proxy/cookie/paywall circumvention.
- Per-API rate limits with ``Retry-After`` compliance and capped exponential
  backoff on HTTP 429 and 5xx responses.
- Optional disk cache under ``~/.cache/snifftest/http`` (or ``SNIFFTEST_CACHE_DIR``).
- Record/replay fixture transport for 100% offline deterministic testing.
"""

from __future__ import annotations

import email.utils
import hashlib
import json
import os
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from .. import __version__

PROJECT_URL_PLACEHOLDER = "https://github.com/todd866/snifftest"

POLITE_POOL_HOSTS = frozenset({"api.crossref.org", "api.openalex.org"})
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
CACHEABLE_STATUS_CODES = frozenset({200, 404, 410})

DEFAULT_RATE_LIMITS: Dict[str, float] = {
    "crossref": 0.4,
    "openalex": 0.15,
    "arxiv": 3.0,
    "biorxiv": 1.0,
    "medrxiv": 1.0,
    "semantic_scholar": 3.5,
    "doi": 0.25,
    "default": 0.5,
}


class HttpClientError(Exception):
    """Base error for SniffTest HTTP client failures."""


class FixtureMissError(HttpClientError):
    """Raised in offline replay mode when a requested URL is not in the fixture store."""


class HttpStatusError(HttpClientError):
    """Raised when an HTTP response returns an unexpected non-2xx status."""

    def __init__(
        self,
        status: int,
        url: str,
        body: str = "",
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.status = status
        self.url = url
        self.body = body
        self.headers = dict(headers or {})
        super().__init__(f"HTTP {status} for {url}")


@dataclass
class HttpResponse:
    """Normalized HTTP response returned by :class:`PoliteHttpClient`."""

    status: int
    body: str
    headers: Dict[str, str] = field(default_factory=dict)
    url: str = ""
    from_cache: bool = False
    from_fixture: bool = False

    def json(self) -> Any:
        """Parse the response body as JSON."""
        return json.loads(self.body)


def default_cache_root() -> Path:
    """Return the default SniffTest disk cache root (``~/.cache/snifftest``)."""
    override = os.environ.get("SNIFFTEST_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "snifftest"


def resolve_contact(
    contact: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Optional[str]:
    """Resolve optional contact email for polite-pool User-Agent and mailto.

    Precedence:
    1. Explicit ``contact`` argument
    2. ``SNIFFTEST_CONTACT`` environment variable
    3. ``snifftest.toml`` (``[network].contact`` or top-level ``contact``)
    4. ``None`` (unset by default)
    """
    if contact is not None:
        cleaned = contact.strip()
        return cleaned or None

    env_val = os.environ.get("SNIFFTEST_CONTACT", "").strip()
    if env_val:
        return env_val

    candidates = [config_path] if config_path is not None else [Path("snifftest.toml")]
    for cfg in candidates:
        if cfg and cfg.is_file():
            try:
                data = tomllib.loads(cfg.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError):
                continue
            net_cfg = data.get("network")
            if isinstance(net_cfg, dict) and isinstance(net_cfg.get("contact"), str):
                val = net_cfg["contact"].strip()
                if val:
                    return val
            if isinstance(data.get("contact"), str):
                val = data["contact"].strip()
                if val:
                    return val
    return None


def build_user_agent(
    contact: Optional[str] = None,
    *,
    version: Optional[str] = None,
    project_url: str = PROJECT_URL_PLACEHOLDER,
) -> str:
    """Construct the honest SniffTest HTTP User-Agent string."""
    ver = version or __version__
    cleaned = contact.strip() if contact else ""
    if cleaned:
        return f"snifftest/{ver} (+{project_url}; mailto:{cleaned})"
    return f"snifftest/{ver} (+{project_url})"


def classify_api(url: str) -> str:
    """Map a target URL's hostname to its rate-limit bucket."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "api.crossref.org":
        return "crossref"
    if host == "api.openalex.org":
        return "openalex"
    if host.endswith("arxiv.org"):
        return "arxiv"
    if host == "api.biorxiv.org":
        return "biorxiv"
    if host == "api.medrxiv.org":
        return "medrxiv"
    if host == "api.semanticscholar.org":
        return "semantic_scholar"
    if host in ("doi.org", "dx.doi.org"):
        return "doi"
    return "default"


def canonicalize_url(url: str, *, strip_mailto: bool = True) -> str:
    """Canonicalize URL query parameter ordering (optionally stripping ``mailto``)."""
    parts = urllib.parse.urlsplit(url)
    query_pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    if strip_mailto:
        query_pairs = [(k, v) for k, v in query_pairs if k.lower() != "mailto"]
    query_pairs.sort(key=lambda kv: (kv[0], kv[1]))
    query_str = urllib.parse.urlencode(query_pairs)
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, query_str, "")
    )


def merge_url_params(
    url: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    contact: Optional[str] = None,
) -> str:
    """Merge query parameters into ``url`` and attach polite ``mailto`` when configured."""
    parts = urllib.parse.urlsplit(url)
    query_pairs = list(urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    existing_keys = {k.lower() for k, _ in query_pairs}

    if params:
        for k, v in params.items():
            if v is None:
                continue
            query_pairs.append((str(k), str(v)))
            existing_keys.add(str(k).lower())

    host = (parts.hostname or "").lower()
    if contact and host in POLITE_POOL_HOSTS and "mailto" not in existing_keys:
        query_pairs.append(("mailto", contact))

    query_str = urllib.parse.urlencode(query_pairs)
    return urllib.parse.urlunsplit(
        (parts.scheme, parts.netloc, parts.path, query_str, parts.fragment)
    )


def _parse_retry_after(header_val: Optional[str], now_epoch: Optional[float] = None) -> Optional[float]:
    """Parse an HTTP ``Retry-After`` header (seconds or HTTP-date) into seconds."""
    if not header_val:
        return None
    val = header_val.strip()
    if not val:
        return None
    try:
        secs = float(val)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = time.time() if now_epoch is None else now_epoch
        return max(0.0, dt.timestamp() - now)
    except (TypeError, ValueError, OverflowError):
        return None


class DiskCache:
    """Simple JSON-envelope disk cache keyed by canonical method + URL."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        ttl_seconds: float = 604800.0,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (default_cache_root() / "http")
        self.ttl_seconds = float(ttl_seconds)

    def _key_path(self, method: str, url: str) -> Path:
        canon = f"{method.upper()} {canonicalize_url(url, strip_mailto=True)}"
        digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def get(self, method: str, url: str, *, now: Optional[float] = None) -> Optional[HttpResponse]:
        if self.ttl_seconds <= 0:
            return None
        path = self._key_path(method, url)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        cached_at = payload.get("cached_at")
        if not isinstance(cached_at, (int, float)):
            return None
        current = time.time() if now is None else now
        if current - cached_at > self.ttl_seconds:
            return None
        return HttpResponse(
            status=int(payload.get("status", 200)),
            body=str(payload.get("body", "")),
            headers=dict(payload.get("headers") or {}),
            url=str(payload.get("url", url)),
            from_cache=True,
            from_fixture=False,
        )

    def put(self, method: str, url: str, response: HttpResponse, *, now: Optional[float] = None) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._key_path(method, url)
        payload = {
            "method": method.upper(),
            "url": canonicalize_url(url, strip_mailto=True),
            "status": response.status,
            "headers": dict(response.headers),
            "body": response.body,
            "cached_at": time.time() if now is None else now,
        }
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path

    def clear(self) -> int:
        if not self.cache_dir.is_dir():
            return 0
        removed = 0
        for p in self.cache_dir.glob("*.json"):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        return removed


class FixtureStore:
    """Tiny record/replay HTTP fixture store backed by readable JSON files."""

    def __init__(self, entries: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        self._entries: Dict[str, Dict[str, Any]] = {}
        if entries:
            for k, v in entries.items():
                self._entries[k] = dict(v)

    @staticmethod
    def make_key(method: str, url: str) -> str:
        return f"{method.upper()} {canonicalize_url(url, strip_mailto=True)}"

    @classmethod
    def load(cls, path: Path) -> "FixtureStore":
        p = Path(path)
        entries: Dict[str, Dict[str, Any]] = {}
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw.get("fixtures", raw)
                if isinstance(data, dict):
                    entries.update(data)
        elif p.is_dir():
            for child in sorted(p.glob("*.json")):
                raw = json.loads(child.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    data = raw.get("fixtures", raw)
                    if isinstance(data, dict):
                        entries.update(data)
        else:
            raise FileNotFoundError(f"Fixture path not found: {p}")
        return cls(entries)

    def lookup(self, method: str, url: str) -> Optional[HttpResponse]:
        key = self.make_key(method, url)
        entry = self._entries.get(key)
        if entry is None:
            return None
        raw_body = entry.get("body", "")
        if isinstance(raw_body, (dict, list)):
            body_str = json.dumps(raw_body, ensure_ascii=False)
        else:
            body_str = str(raw_body)
        return HttpResponse(
            status=int(entry.get("status", 200)),
            body=body_str,
            headers=dict(entry.get("headers") or {}),
            url=canonicalize_url(url, strip_mailto=True),
            from_cache=False,
            from_fixture=True,
        )

    def record(
        self,
        method: str,
        url: str,
        response: HttpResponse,
        *,
        provenance: str = "live-recorded",
    ) -> str:
        key = self.make_key(method, url)
        body_value: Any = response.body
        ctype = response.headers.get("content-type", "").lower()
        if "json" in ctype or (response.body.lstrip().startswith(("{", "["))):
            try:
                body_value = json.loads(response.body)
            except json.JSONDecodeError:
                body_value = response.body
        self._entries[key] = {
            "status": response.status,
            "headers": {k.lower(): v for k, v in response.headers.items() if k.lower() in ("content-type", "retry-after")},
            "body": body_value,
            "provenance": provenance,
            "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        return key

    def save(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema": "snifftest-http-fixtures/1",
            "fixtures": dict(sorted(self._entries.items())),
        }
        p.write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return p

    def __len__(self) -> int:
        return len(self._entries)

    def keys(self):
        return self._entries.keys()


def _default_urlopen(
    method: str,
    url: str,
    headers: Dict[str, str],
    timeout: float,
) -> Tuple[int, Dict[str, str], str]:
    req = urllib.request.Request(url, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", resp.getcode())
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            body = "" if method.upper() == "HEAD" else resp.read().decode("utf-8", "replace")
            return int(status), resp_headers, body
    except urllib.error.HTTPError as ex:
        resp_headers = {k.lower(): v for k, v in ex.headers.items()} if ex.headers else {}
        body = ""
        if method.upper() != "HEAD":
            try:
                body = ex.read().decode("utf-8", "replace")
            except Exception:
                body = ""
        return int(ex.code), resp_headers, body


class PoliteHttpClient:
    """Stdlib HTTP client enforcing polite UA, rate limits, backoff, cache, and fixtures."""

    def __init__(
        self,
        *,
        contact: Optional[str] = None,
        config_path: Optional[Path] = None,
        rate_limits: Optional[Mapping[str, float]] = None,
        max_retries: int = 3,
        base_backoff: float = 1.0,
        max_backoff: float = 30.0,
        timeout: float = 20.0,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        cache_ttl: float = 604800.0,
        fixture_store: Optional[FixtureStore] = None,
        fixture_mode: str = "live",
        opener: Optional[Callable[[str, str, Dict[str, str], float], Tuple[int, Dict[str, str], str]]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if fixture_mode not in ("live", "replay", "record"):
            raise ValueError(f"Unsupported fixture_mode: {fixture_mode!r}")

        self.contact = resolve_contact(contact, config_path=config_path)
        self.user_agent = build_user_agent(self.contact)
        self.rate_limits = dict(DEFAULT_RATE_LIMITS)
        if rate_limits:
            self.rate_limits.update(rate_limits)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff = float(base_backoff)
        self.max_backoff = float(max_backoff)
        self.timeout = float(timeout)
        self.use_cache = use_cache
        self.cache = DiskCache(cache_dir, ttl_seconds=cache_ttl) if use_cache else None
        self.fixture_store = fixture_store
        self.fixture_mode = fixture_mode
        self._opener = opener or _default_urlopen
        self._clock = clock
        self._sleeper = sleeper
        self._last_request_by_api: Dict[str, float] = {}
        self.request_log: list[Dict[str, Any]] = []

    def _wait_rate_limit(self, api: str) -> None:
        delay = self.rate_limits.get(api, self.rate_limits["default"])
        if delay <= 0:
            return
        last = self._last_request_by_api.get(api)
        now = self._clock()
        if last is not None:
            remaining = delay - (now - last)
            if remaining > 0:
                self._sleeper(remaining)
                now = self._clock()
        self._last_request_by_api[api] = now

    def request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: Optional[bool] = None,
        raise_for_status: bool = False,
    ) -> HttpResponse:
        method_up = method.upper()
        parts = urllib.parse.urlsplit(url)
        if parts.scheme.lower() not in ("https", "http"):
            raise HttpClientError(f"Refusing non-HTTP(S) URL scheme: {url!r}")

        full_url = merge_url_params(url, params, contact=self.contact)
        cache_enabled = self.use_cache if use_cache is None else use_cache

        if cache_enabled and self.cache is not None:
            cached = self.cache.get(method_up, full_url)
            if cached is not None:
                self.request_log.append(
                    {"method": method_up, "url": canonicalize_url(full_url), "status": cached.status, "source": "cache"}
                )
                if raise_for_status and cached.status >= 400:
                    raise HttpStatusError(cached.status, full_url, cached.body, cached.headers)
                return cached

        if self.fixture_mode == "replay":
            if self.fixture_store is None:
                raise FixtureMissError("Replay mode enabled without a FixtureStore")
            replayed = self.fixture_store.lookup(method_up, full_url)
            if replayed is None:
                key = FixtureStore.make_key(method_up, full_url)
                raise FixtureMissError(f"Offline fixture miss for key: {key}")
            if cache_enabled and self.cache is not None and replayed.status in CACHEABLE_STATUS_CODES:
                self.cache.put(method_up, full_url, replayed)
            self.request_log.append(
                {"method": method_up, "url": canonicalize_url(full_url), "status": replayed.status, "source": "fixture"}
            )
            if raise_for_status and replayed.status >= 400:
                raise HttpStatusError(replayed.status, full_url, replayed.body, replayed.headers)
            return replayed

        req_headers: Dict[str, str] = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, application/atom+xml, application/xml;q=0.9, */*;q=0.5",
        }
        if headers:
            for k, v in headers.items():
                if k.lower() == "user-agent":
                    # Never allow callers to spoof a browser User-Agent.
                    continue
                req_headers[k] = v

        api = classify_api(full_url)
        last_exc: Optional[Exception] = None
        response: Optional[HttpResponse] = None

        for attempt in range(self.max_retries + 1):
            self._wait_rate_limit(api)
            try:
                status, resp_headers, body = self._opener(method_up, full_url, req_headers, self.timeout)
                response = HttpResponse(
                    status=status,
                    body=body,
                    headers=resp_headers,
                    url=full_url,
                    from_cache=False,
                    from_fixture=False,
                )
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    backoff = min(self.base_backoff * (2 ** attempt), self.max_backoff)
                    self._sleeper(backoff)
                    continue
                raise HttpClientError(f"Network error for {full_url}: {exc}") from exc

            if response.status in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
                if retry_after is not None:
                    delay = min(retry_after, self.max_backoff)
                else:
                    delay = min(self.base_backoff * (2 ** attempt), self.max_backoff)
                self._sleeper(delay)
                continue
            break

        assert response is not None, f"Unexpected empty response ({last_exc})"

        if self.fixture_mode == "record" and self.fixture_store is not None:
            self.fixture_store.record(method_up, full_url, response, provenance="live-recorded")

        if cache_enabled and self.cache is not None and response.status in CACHEABLE_STATUS_CODES:
            self.cache.put(method_up, full_url, response)

        self.request_log.append(
            {"method": method_up, "url": canonicalize_url(full_url), "status": response.status, "source": "live"}
        )

        if raise_for_status and response.status >= 400:
            raise HttpStatusError(response.status, full_url, response.body, response.headers)
        return response

    def get(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: Optional[bool] = None,
        raise_for_status: bool = False,
    ) -> HttpResponse:
        return self.request(
            "GET",
            url,
            params=params,
            headers=headers,
            use_cache=use_cache,
            raise_for_status=raise_for_status,
        )

    def head(
        self,
        url: str,
        *,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: Optional[bool] = None,
    ) -> HttpResponse:
        return self.request(
            "HEAD",
            url,
            headers=headers,
            use_cache=use_cache,
            raise_for_status=False,
        )

    def get_json(
        self,
        url: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        headers: Optional[Mapping[str, str]] = None,
        use_cache: Optional[bool] = None,
    ) -> Any:
        resp = self.get(
            url,
            params=params,
            headers=headers,
            use_cache=use_cache,
            raise_for_status=True,
        )
        return resp.json()
