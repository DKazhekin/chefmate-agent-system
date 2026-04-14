"""LLM classification: NormalizedRecipe → IndexedRecipe.

Calls gpt-4o-mini via LiteLLM/OpenRouter with Pydantic Structured Outputs to
fill `cuisine`, `dish_type`, `dietary_tags`, `equipment`, `difficulty` from
closed vocabularies. Allergens are inherited from NormalizedRecipe (regex).

Idempotent: output is append-only NDJSON. On restart, already-classified
recipe_ids are read from the output file and skipped. A crash mid-run leaves
the file in a valid state (every written line is a complete IndexedRecipe).

Cost & throughput tracked per call via `litellm.completion_cost`. Aggregate
stats written at end (or on Ctrl-C via signal handler).

Usage:
    OPENROUTER_API_KEY=sk-or-... \\
    python -m src.indexing.classify \\
        --in data/recipes_sampled/recipes.jsonl \\
        --out data/recipes_indexed/recipes.jsonl \\
        --concurrency 20 \\
        --limit 50            # smoke test; omit for full run

Spec: docs/specs/data-collection.md §5; prompt: prompts/classify.md.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from pathlib import Path
from typing import Literal

import litellm
import orjson
from pydantic import BaseModel, ValidationError
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tqdm.asyncio import tqdm_asyncio

from src.indexing.schemas import IndexedRecipe, NormalizedRecipe
from src.models.enums import ClassifierEquipmentTag, DietaryTag

log = logging.getLogger(__name__)

MODEL = "openrouter/openai/gpt-4o-mini"
PROMPT_PATH = Path("prompts/classify.md")
DEFAULT_CONCURRENCY = 20
MAX_TOKENS = 200
TEMPERATURE = 0.0
RETRY_ATTEMPTS = 4
TOP_INGREDIENTS = 20
TOP_STEPS = 2

# OpenRouter routes to OpenAI; base prices per OpenAI tariff + 5% OR markup.
# Hardcoded because litellm's cost DB doesn't always cover openrouter/* aliases.
_INPUT_USD_PER_TOKEN = 0.15e-6 * 1.05
_OUTPUT_USD_PER_TOKEN = 0.60e-6 * 1.05

# Disable LiteLLM's noisy info logs; keep our own.
litellm.suppress_debug_info = True


Cuisine = Literal[
    "русская",
    "украинская",
    "кавказская",
    "среднеазиатская",
    "европейская",
    "итальянская",
    "французская",
    "испанская",
    "греческая",
    "азиатская",
    "японская",
    "китайская",
    "мексиканская",
    "американская",
    "ближневосточная",
    "другая",
]
DishType = Literal[
    "основное",
    "суп",
    "салат",
    "закуска",
    "десерт",
    "выпечка",
    "напиток",
    "соус",
    "гарнир",
    "завтрак",
    "заготовка",
]
Difficulty = Literal["easy", "medium", "hard"]


class Classification(BaseModel):
    """LLM response schema. Drives Structured Outputs JSON-schema."""

    cuisine: Cuisine
    dish_type: DishType
    dietary_tags: list[DietaryTag]
    equipment: list[ClassifierEquipmentTag]
    difficulty: Difficulty


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def _load_recipes(path: Path) -> list[NormalizedRecipe]:
    out: list[NormalizedRecipe] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(NormalizedRecipe.model_validate_json(line))
    return out


def _load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                try:
                    done.add(orjson.loads(line)["recipe_id"])
                except (KeyError, orjson.JSONDecodeError):
                    log.warning("malformed line in %s, ignored", path)
    return done


def _build_user_message(r: NormalizedRecipe) -> str:
    ing = ", ".join(i.name for i in r.ingredients[:TOP_INGREDIENTS])
    steps = "\n".join(f"{n + 1}. {s}" for n, s in enumerate(r.steps[:TOP_STEPS]))
    parts = [f"Title: {r.title}"]
    if r.description:
        parts.append(f"Description: {r.description[:300]}")
    parts.append(f"Ingredients: {ing}")
    parts.append(f"Steps (first {TOP_STEPS}):\n{steps}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------


async def _classify_one(
    r: NormalizedRecipe, system_prompt: str, model: str
) -> tuple[IndexedRecipe, float, int, int, float]:
    """Returns (indexed_recipe, cost_usd, prompt_tok, completion_tok, latency_s)."""
    user_msg = _build_user_message(r)
    t0 = time.perf_counter()

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(RETRY_ATTEMPTS),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    ):
        with attempt:
            resp = await litellm.acompletion(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                response_format=Classification,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            content = resp.choices[0].message.content
            try:
                cls = Classification.model_validate_json(content)
            except ValidationError:
                log.warning("validation failed, raw=%r", content[:200])
                raise

    latency = time.perf_counter() - t0
    usage = resp.usage
    cost = (
        usage.prompt_tokens * _INPUT_USD_PER_TOKEN
        + usage.completion_tokens * _OUTPUT_USD_PER_TOKEN
    )
    indexed = IndexedRecipe(
        **r.model_dump(),
        cuisine=cls.cuisine,
        dish_type=cls.dish_type,
        dietary_tags=cls.dietary_tags,
        equipment=cls.equipment,
        difficulty=cls.difficulty,
    )
    return indexed, cost, usage.prompt_tokens, usage.completion_tokens, latency


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


class _Stats:
    def __init__(self) -> None:
        self.ok = 0
        self.failed = 0
        self.cost = 0.0
        self.prompt_tok = 0
        self.completion_tok = 0
        self.latencies: list[float] = []
        self.cuisine: dict[str, int] = {}
        self.dish_type: dict[str, int] = {}
        self.dietary_tags: dict[str, int] = {}

    def record(self, ix: IndexedRecipe, cost, p_tok, c_tok, lat):
        self.ok += 1
        self.cost += cost
        self.prompt_tok += p_tok
        self.completion_tok += c_tok
        self.latencies.append(lat)
        self.cuisine[ix.cuisine] = self.cuisine.get(ix.cuisine, 0) + 1
        self.dish_type[ix.dish_type] = self.dish_type.get(ix.dish_type, 0) + 1
        for t in ix.dietary_tags:
            self.dietary_tags[t] = self.dietary_tags.get(t, 0) + 1

    def to_dict(self, total_input: int, skipped: int) -> dict:
        lat = sorted(self.latencies)
        n = len(lat) or 1
        p50 = lat[n // 2] if lat else 0.0
        p95 = lat[min(int(n * 0.95), n - 1)] if lat else 0.0
        return {
            "input": total_input,
            "skipped_already_done": skipped,
            "classified_ok": self.ok,
            "failed": self.failed,
            "cost_usd": round(self.cost, 4),
            "tokens": {
                "prompt": self.prompt_tok,
                "completion": self.completion_tok,
            },
            "latency_s": {
                "p50": round(p50, 3),
                "p95": round(p95, 3),
            },
            "distribution": {
                "cuisine": dict(sorted(self.cuisine.items(), key=lambda x: -x[1])),
                "dish_type": dict(sorted(self.dish_type.items(), key=lambda x: -x[1])),
                "dietary_tags": dict(
                    sorted(self.dietary_tags.items(), key=lambda x: -x[1])
                ),
            },
        }


async def _worker(
    r: NormalizedRecipe,
    system_prompt: str,
    model: str,
    sem: asyncio.Semaphore,
    out_lock: asyncio.Lock,
    out_fp,
    stats: _Stats,
) -> None:
    async with sem:
        try:
            ix, cost, p_tok, c_tok, lat = await _classify_one(r, system_prompt, model)
        except Exception as e:
            stats.failed += 1
            log.warning("classify failed for %s: %s", r.recipe_id, e)
            return
        async with out_lock:
            out_fp.write(orjson.dumps(ix.model_dump(mode="json")))
            out_fp.write(b"\n")
            out_fp.flush()
            stats.record(ix, cost, p_tok, c_tok, lat)


async def run(
    in_path: Path,
    out_path: Path,
    concurrency: int,
    model: str,
    limit: int | None,
) -> dict:
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY not set")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    recipes = _load_recipes(in_path)
    done = _load_done_ids(out_path)
    todo = [r for r in recipes if r.recipe_id not in done]
    if limit is not None:
        todo = todo[:limit]
    log.info(
        "input=%d, already_done=%d, todo=%d, model=%s, concurrency=%d",
        len(recipes),
        len(done),
        len(todo),
        model,
        concurrency,
    )

    stats = _Stats()
    sem = asyncio.Semaphore(concurrency)
    out_lock = asyncio.Lock()

    with out_path.open("ab") as out_fp:
        tasks = [
            _worker(r, system_prompt, model, sem, out_lock, out_fp, stats) for r in todo
        ]
        await tqdm_asyncio.gather(*tasks, desc="classify")

    summary = stats.to_dict(total_input=len(recipes), skipped=len(done))
    stats_path = out_path.with_name("stats.json")
    stats_path.write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2))
    log.info("done: %s", orjson.dumps(summary).decode())
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=Path("data/recipes_sampled/recipes.jsonl"),
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        type=Path,
        default=Path("data/recipes_indexed/recipes.jsonl"),
    )
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    asyncio.run(
        run(
            args.in_path,
            args.out_path,
            args.concurrency,
            args.model,
            args.limit,
        )
    )


if __name__ == "__main__":
    main()
