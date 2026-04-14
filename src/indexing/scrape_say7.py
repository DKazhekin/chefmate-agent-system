"""Scraper for say7.info recipes via schema.org/Recipe JSON-LD.

Recipe URLs follow /cook/recipe/<id>-<slug>.html. Discover via sitemap.

Usage:
    python -m src.indexing.scrape_say7 --limit 100 --out data/recipes_raw/say7.jsonl

Spec: docs/specs/data-collection.md §1, §5.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx
import orjson
from bs4 import BeautifulSoup
from tqdm.asyncio import tqdm_asyncio

from src.indexing.schemas import RawRecipe
from src.indexing.scrape_gastronom import (
    load_processed_ids,
)
from src.indexing.scrape_gastronom import (
    parse_recipe as _parse_generic,
)
from src.indexing.utils import (
    DiskCache,
    RateLimiter,
    compute_recipe_id,
    fetch,
    make_client,
    make_robot_parser,
)

log = logging.getLogger(__name__)

SOURCE_DOMAIN = "say7.info"
BASE_URL = "https://www.say7.info"
SITEMAP_INDEX = f"{BASE_URL}/sitemap.xml"
RECIPE_URL_RE = re.compile(r"/cook/recipe/.+\.html$")

RAW_DIR = Path("data/recipes_raw")
CACHE_DIR = RAW_DIR / SOURCE_DOMAIN / "cache"
DEFAULT_OUT = RAW_DIR / f"{SOURCE_DOMAIN}.jsonl"


async def discover_recipe_urls(
    client: httpx.AsyncClient, rate: RateLimiter
) -> list[str]:
    log.info("fetching sitemap index: %s", SITEMAP_INDEX)
    index_xml = await fetch(client, SITEMAP_INDEX, rate)
    soup = BeautifulSoup(index_xml, "xml")

    sub_sitemaps = [loc.text for loc in soup.find_all("loc")]
    # say7 may serve recipes directly in index or via sub-sitemaps
    recipe_urls: set[str] = set()

    # try interpreting index itself as URL list
    for loc in sub_sitemaps:
        if RECIPE_URL_RE.search(loc):
            recipe_urls.add(loc)

    # walk sub-sitemaps
    for sm in sub_sitemaps:
        if RECIPE_URL_RE.search(sm):
            continue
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


def parse_recipe(url: str, html: str) -> RawRecipe | None:
    """Parse say7 JSON-LD. Reuses generic parser but overrides source_domain."""
    recipe = _parse_generic(url, html)
    if recipe is None:
        return None
    # rebind source fields
    path = urlparse(url).path
    return recipe.model_copy(
        update={
            "source_domain": SOURCE_DOMAIN,
            "recipe_id": compute_recipe_id(SOURCE_DOMAIN, path),
        }
    )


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
        if not rp.can_fetch("*", f"{BASE_URL}/cook/recipe/test.html"):
            log.error("robots.txt disallows /cook/recipe/*.html — aborting")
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
                desc="say7",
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
    parser.add_argument("--limit", type=int, default=None)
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
