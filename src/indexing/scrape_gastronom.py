"""Scraper for gastronom.ru recipes via schema.org/Recipe JSON-LD.

Strategy: walk sitemap index → recipe sitemaps → /recipe/* URLs → fetch page →
extract JSON-LD Recipe → produce RawRecipe. Idempotent (disk cache + checkpoint).

Usage:
    python -m src.indexing.scrape_gastronom --limit 100 --out data/recipes_raw/gastronom.jsonl

Spec: docs/specs/data-collection.md §1, §5.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
import orjson
from bs4 import BeautifulSoup
from tqdm.asyncio import tqdm_asyncio

from src.indexing.schemas import RawRecipe
from src.indexing.utils import (
    DiskCache,
    RateLimiter,
    compute_recipe_id,
    extract_jsonld_recipes,
    fetch,
    flatten_ingredients,
    flatten_instructions,
    make_client,
    make_robot_parser,
    parse_iso_duration_minutes,
)

log = logging.getLogger(__name__)

SOURCE_DOMAIN = "gastronom.ru"
BASE_URL = "https://www.gastronom.ru"
SITEMAP_INDEX = f"{BASE_URL}/sitemap.xml"
RECIPE_URL_RE = re.compile(r"/recipe/\d+")

RAW_DIR = Path("data/recipes_raw")
CACHE_DIR = RAW_DIR / SOURCE_DOMAIN / "cache"
DEFAULT_OUT = RAW_DIR / f"{SOURCE_DOMAIN}.jsonl"


async def discover_recipe_urls(
    client: httpx.AsyncClient, rate: RateLimiter
) -> list[str]:
    """Walk sitemap index → recipe sitemaps → collect /recipe/<id> URLs."""
    log.info("fetching sitemap index: %s", SITEMAP_INDEX)
    index_xml = await fetch(client, SITEMAP_INDEX, rate)
    soup = BeautifulSoup(index_xml, "xml")

    sitemap_urls = [loc.text for loc in soup.find_all("loc")]
    log.info("found %d sub-sitemaps", len(sitemap_urls))

    recipe_urls: set[str] = set()
    for sm in sitemap_urls:
        try:
            xml = await fetch(client, sm, rate)
        except httpx.HTTPError as e:
            log.warning("skip sitemap %s: %s", sm, e)
            continue
        sub = BeautifulSoup(xml, "xml")
        for loc in sub.find_all("loc"):
            url = loc.text
            if RECIPE_URL_RE.search(url):
                recipe_urls.add(url)

    log.info("discovered %d recipe URLs", len(recipe_urls))
    return sorted(recipe_urls)


def _to_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        m = re.search(r"\d+", value)
        return int(m.group()) if m else None
    return None


def _to_float(value: object) -> float | None:
    try:
        return float(value) if value is not None else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _extract_nutrition(recipe: dict) -> dict | None:
    n = recipe.get("nutrition")
    if not isinstance(n, dict):
        return None
    keys = ("calories", "proteinContent", "fatContent", "carbohydrateContent")
    out = {k: n.get(k) for k in keys if n.get(k) is not None}
    return out or None


def _extract_image_url(recipe: dict) -> str | None:
    img = recipe.get("image")
    if isinstance(img, str):
        return img
    if isinstance(img, list) and img:
        first = img[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            return first.get("url")
    if isinstance(img, dict):
        return img.get("url")
    return None


def _extract_category(recipe: dict) -> str | None:
    cat = recipe.get("recipeCategory")
    if isinstance(cat, str):
        return cat
    if isinstance(cat, list) and cat:
        return ", ".join(str(c) for c in cat if c)
    return None


def _extract_rating(recipe: dict) -> float | None:
    agg = recipe.get("aggregateRating")
    if isinstance(agg, dict):
        return _to_float(agg.get("ratingValue"))
    return None


def parse_recipe(url: str, html: str) -> RawRecipe | None:
    """Parse JSON-LD from HTML into RawRecipe. Returns None if no Recipe found."""
    recipes = extract_jsonld_recipes(html)
    if not recipes:
        return None
    r = recipes[0]  # first Recipe block

    title = r.get("name") or ""
    if not isinstance(title, str) or not title.strip():
        return None

    path = urlparse(url).path
    return RawRecipe(
        recipe_id=compute_recipe_id(SOURCE_DOMAIN, path),
        source_domain=SOURCE_DOMAIN,
        source_url=url,
        scraped_at=datetime.now(UTC),
        title=title.strip(),
        description=(
            (r.get("description") or None)
            if isinstance(r.get("description"), str)
            else None
        ),
        ingredients_raw=flatten_ingredients(r.get("recipeIngredient")),
        steps_raw=flatten_instructions(r.get("recipeInstructions")),
        servings=_to_int(r.get("recipeYield")),
        cook_time_min=parse_iso_duration_minutes(r.get("cookTime"))
        or parse_iso_duration_minutes(r.get("totalTime")),
        prep_time_min=parse_iso_duration_minutes(r.get("prepTime")),
        image_url=_extract_image_url(r),
        source_category=_extract_category(r),
        nutrition=_extract_nutrition(r),
        rating=_extract_rating(r),
    )


def load_processed_ids(out_path: Path) -> set[str]:
    """Load recipe_ids already written to NDJSON (idempotent re-runs)."""
    if not out_path.exists():
        return set()
    ids: set[str] = set()
    with out_path.open("rb") as f:
        for line in f:
            try:
                obj = orjson.loads(line)
                ids.add(obj["recipe_id"])
            except (orjson.JSONDecodeError, KeyError):
                continue
    return ids


async def scrape_one(
    url: str,
    client: httpx.AsyncClient,
    rate: RateLimiter,
    cache: DiskCache,
) -> RawRecipe | None:
    try:
        html = await fetch(client, url, rate, cache)
    except httpx.HTTPError as e:
        log.warning("fetch failed %s: %s", url, e)
        return None
    try:
        return parse_recipe(url, html)
    except Exception as e:  # noqa: BLE001
        log.warning("parse failed %s: %s", url, e)
        return None


async def run(
    limit: int | None,
    out_path: Path,
    rate_per_sec: float = 1.0,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache = DiskCache(CACHE_DIR)
    rate = RateLimiter(min_interval_sec=1.0 / rate_per_sec)

    async with make_client() as client:
        rp = await make_robot_parser(client, BASE_URL)
        if not rp.can_fetch("*", f"{BASE_URL}/recipe/1"):
            log.error("robots.txt disallows /recipe/* — aborting")
            return 0

        urls = await discover_recipe_urls(client, rate)
        if limit is not None:
            urls = urls[:limit]

        processed = load_processed_ids(out_path)
        todo = [
            u
            for u in urls
            if compute_recipe_id(SOURCE_DOMAIN, urlparse(u).path) not in processed
        ]
        log.info("already processed: %d, remaining: %d", len(processed), len(todo))

        written = 0
        with out_path.open("ab") as f:
            for coro in tqdm_asyncio.as_completed(
                [scrape_one(u, client, rate, cache) for u in todo],
                total=len(todo),
                desc="gastronom",
            ):
                recipe = await coro
                if recipe is None:
                    continue
                f.write(orjson.dumps(recipe.model_dump(mode="json")))
                f.write(b"\n")
                f.flush()
                written += 1

    log.info("wrote %d new recipes to %s", written, out_path)
    return written


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=None, help="cap URL count for testing"
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--rate",
        type=float,
        default=1.0,
        help="requests per second (default 1.0)",
    )
    args = parser.parse_args()

    asyncio.run(run(args.limit, args.out, args.rate))


if __name__ == "__main__":
    main()
