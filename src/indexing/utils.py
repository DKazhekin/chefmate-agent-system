"""Scraping utilities: async HTTP client, robots.txt, rate limiter, disk cache,
JSON-LD extraction.

Spec: docs/specs/data-collection.md §5.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import logging
import time
from collections.abc import Iterable
from pathlib import Path
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

log = logging.getLogger(__name__)

USER_AGENT = "ChefMate-ITMO-Research/0.1 (+https://github.com/itmo/chefmate)"
REQUEST_TIMEOUT = 20.0
DEFAULT_RATE_LIMIT_SEC = 1.0


class RateLimiter:
    """Simple per-domain rate limiter (min interval between requests)."""

    def __init__(self, min_interval_sec: float = DEFAULT_RATE_LIMIT_SEC) -> None:
        self._min_interval = min_interval_sec
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            elapsed = time.monotonic() - self._last_call
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_call = time.monotonic()


class DiskCache:
    """Gzipped HTML cache keyed by sha1(url)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, url: str) -> Path:
        h = hashlib.sha1(url.encode()).hexdigest()
        return self.root / f"{h[:2]}" / f"{h}.html.gz"

    def get(self, url: str) -> str | None:
        p = self._path(url)
        if p.exists():
            return gzip.decompress(p.read_bytes()).decode("utf-8", errors="replace")
        return None

    def set(self, url: str, html: str) -> None:
        p = self._path(url)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(html.encode("utf-8")))


async def make_robot_parser(
    client: httpx.AsyncClient, base_url: str
) -> RobotFileParser:
    """Fetch and parse robots.txt for a domain."""
    rp = RobotFileParser()
    rp.set_url(f"{base_url.rstrip('/')}/robots.txt")
    try:
        resp = await client.get(rp.url, timeout=10.0)
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
        else:
            log.warning("robots.txt returned %s for %s", resp.status_code, base_url)
    except httpx.HTTPError as e:
        log.warning("failed to fetch robots.txt for %s: %s", base_url, e)
    return rp


def make_client(timeout: float = REQUEST_TIMEOUT) -> httpx.AsyncClient:
    """Create an httpx.AsyncClient with sensible defaults."""
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT, "Accept-Language": "ru,en;q=0.8"},
        timeout=timeout,
        follow_redirects=True,
        http2=False,
        limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
    )


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
)
async def fetch(
    client: httpx.AsyncClient,
    url: str,
    rate_limiter: RateLimiter,
    cache: DiskCache | None = None,
) -> str:
    """Fetch URL with retry, rate limit, and optional disk cache."""
    if cache is not None:
        cached = cache.get(url)
        if cached is not None:
            return cached

    await rate_limiter.wait()
    resp = await client.get(url)
    if resp.status_code in (429, 503):
        log.warning(
            "rate-limit/unavailable %s: %s — backing off 60s", resp.status_code, url
        )
        await asyncio.sleep(60)
        resp.raise_for_status()
    resp.raise_for_status()
    html = resp.text

    if cache is not None:
        cache.set(url, html)
    return html


def _iter_json_objects(raw: str) -> Iterable[object]:
    """Yield every top-level JSON value in a string.

    Handles the case where a single <script> tag contains multiple concatenated
    JSON objects without a separator (common on gastronom.ru: ``}}{"foo":...``).
    """
    decoder = json.JSONDecoder()
    i = 0
    n = len(raw)
    while i < n:
        while i < n and raw[i].isspace():
            i += 1
        if i >= n:
            return
        try:
            obj, end = decoder.raw_decode(raw, i)
        except json.JSONDecodeError:
            return
        yield obj
        i = end


def extract_jsonld_recipes(html: str) -> list[dict]:
    """Pull every JSON-LD block with @type=Recipe (or list containing one)."""
    soup = BeautifulSoup(html, "lxml")
    out: list[dict] = []
    for tag in soup.find_all("script", type="application/ld+json"):
        raw = tag.string or tag.get_text() or ""
        raw = raw.strip()
        if not raw:
            continue
        for data in _iter_json_objects(raw):
            for obj in _walk_jsonld(data):
                if _is_recipe(obj):
                    out.append(obj)
    return out


def _walk_jsonld(data: object) -> Iterable[dict]:
    """Yield all dict nodes from a possibly nested @graph/list JSON-LD blob."""
    if isinstance(data, dict):
        yield data
        for v in data.values():
            yield from _walk_jsonld(v)
    elif isinstance(data, list):
        for item in data:
            yield from _walk_jsonld(item)


def _is_recipe(obj: dict) -> bool:
    t = obj.get("@type")
    if isinstance(t, list):
        return "Recipe" in t
    return t == "Recipe"


def parse_iso_duration_minutes(value: str | None) -> int | None:
    """Parse ISO-8601 PT#H#M duration into minutes. Returns None on failure."""
    if not value or not isinstance(value, str):
        return None
    if not value.startswith("PT"):
        return None
    s = value[2:]
    hours = 0
    minutes = 0
    cur = ""
    for ch in s:
        if ch.isdigit():
            cur += ch
        elif ch == "H":
            hours = int(cur or 0)
            cur = ""
        elif ch == "M":
            minutes = int(cur or 0)
            cur = ""
        else:
            cur = ""
    return hours * 60 + minutes if (hours or minutes) else None


def flatten_instructions(value: object) -> list[str]:
    """Normalize `recipeInstructions` which can be str / list[str] / list[HowToStep]."""
    if value is None:
        return []
    if isinstance(value, str):
        return [s.strip() for s in value.split("\n") if s.strip()]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text") or item.get("name")
                if isinstance(text, str) and text.strip():
                    out.append(text.strip())
        return out
    return []


def flatten_ingredients(value: object) -> list[str]:
    """Normalize recipeIngredient field."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    return []


def compute_recipe_id(source_domain: str, source_path: str) -> str:
    return hashlib.sha1(f"{source_domain}{source_path}".encode()).hexdigest()[:16]
