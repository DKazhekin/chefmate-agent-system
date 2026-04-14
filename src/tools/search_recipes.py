"""`search_recipes` tool — wraps the 4-stage RetrievalPipeline.

Contract (tools.md §1):
  - `intent` is a short natural-language phrase ("ужин на двоих",
    "лёгкий завтрак с овсянкой"). The rest of the query (ingredients,
    allergens, diet, cuisines, context) is derived from the UserCard
    injected via `InjectedState` — do NOT duplicate it in `intent`.
  - Output is plain text tagged with a status marker the LLM can act on:
        [OK]                normal result, N recipes ranked.
        [WARN:SoftFallback] time cap was dropped to return results.
        [WARN:TooRestrictive] few hits (< soft threshold); suggest loosening.
        [ERROR:NoCandidates] zero hits; agent should fall back to web_search.
        [ERROR:QdrantUnavailable] infra down; degrade gracefully.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.config import settings
from src.retrieval.pipeline import (
    QdrantUnavailable,
    RetrievalPipeline,
    RetrievalStats,
    RetrievalStatus,
    RetrievedRecipe,
)

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_pipeline() -> RetrievalPipeline:
    return RetrievalPipeline()


def _format_ingredient(ing: dict) -> str:
    name = (ing.get("name") or "").strip()
    if ing.get("optional"):
        name += " (опционально)"
    return name


def _format_recipe(i: int, r: RetrievedRecipe) -> str:
    p = r.payload
    cuisine = p.get("cuisine") or "не указано"
    dish_type = p.get("dish_type") or "не указано"
    time_str = (
        f"{p['cook_time_min']} мин" if p.get("cook_time_min") else "время не указано"
    )
    tags = "/".join(p.get("dietary_tags") or []) or "нет"

    ingredients = [
        line
        for line in (_format_ingredient(j) for j in (p.get("ingredients") or []))
        if line
    ]
    ingredients_block = "\n".join(f"   - {line}" for line in ingredients) or "   (нет)"

    steps = [s.strip() for s in (p.get("steps") or []) if (s or "").strip()]
    steps_block = (
        "\n".join(f"   {n}. {s}" for n, s in enumerate(steps, 1)) or "   (нет)"
    )

    return (
        f"{i}. {r.title}\n"
        f"   Кухня: {cuisine} | Тип: {dish_type} | Время: {time_str}\n"
        f"   Диет-теги: {tags}\n"
        f"   Ингредиенты:\n{ingredients_block}\n"
        f"   Приготовление:\n{steps_block}\n"
        f"   recipe_id={r.recipe_id}"
    )


def _format_results(results: list[RetrievedRecipe], stats: RetrievalStats) -> str:
    if stats.status == RetrievalStatus.no_candidates:
        return (
            "[ERROR:NoCandidates] Локальная база не вернула ни одного "
            "подходящего рецепта даже после снятия лимита по времени. "
            'Рекомендация: вызови web_search_cooking с intent="recipe_fallback" '
            "или попроси пользователя смягчить ограничения."
        )

    header: list[str] = []
    if stats.fallback_used:
        header.append(
            "[WARN:SoftFallback] Ограничение по времени снято — "
            "не все рецепты укладываются в желаемый max_time."
        )
    if stats.status == RetrievalStatus.too_restrictive:
        header.append(
            "[WARN:TooRestrictive] Кандидатов мало — предложи пользователю "
            "ослабить фильтры (больше времени, шире техника, убрать редкое "
            "dietary-требование)."
        )
    if stats.low_confidence:
        top_s = f"{stats.top1_score:.2f}" if stats.top1_score is not None else "?"
        header.append(
            f"[WARN:LowConfidence] Top-1 cross-encoder score = {top_s} — "
            "совпадение по смыслу слабое. Предупреди пользователя или "
            'вызови web_search_cooking с intent="recipe_fallback".'
        )
    if not header:
        header.append("[OK]")

    body = [f"Найдено {len(results)} рецептов:"]
    for i, r in enumerate(results, 1):
        body.append(_format_recipe(i, r))
    return "\n".join(header + ["", *body])


def build_queries(intent: str, user_card) -> tuple[str, str]:
    """Compose two queries for the retrieval stages.

    bi_query — symmetric to doc embedding text: intent + user ingredients.
    cross_query — intent + ingredients + dietary + cuisines + prefs + meal
    context. Allergens are intentionally NOT added: they are enforced by
    hard filter, and including them in the ranking query can pull in
    recipes where the allergen is mentioned but not excluded.
    """
    ings = list(user_card.available_ingredients) if user_card is not None else []
    bi_query = f"{intent}\n{', '.join(ings)}" if ings else intent

    cross_lines: list[str] = [intent]
    if ings:
        cross_lines.append(f"Ингредиенты: {', '.join(ings)}")
    if user_card is not None:
        diet = list(user_card.health_restrictions.dietary_required)
        cuisines = list(user_card.cuisine_preferences)
        prefs = list(user_card.preferences)
        if diet:
            cross_lines.append(f"Диета: {', '.join(diet)}")
        if cuisines:
            cross_lines.append(f"Кухни: {', '.join(cuisines)}")
        if prefs:
            cross_lines.append(f"Предпочтения: {', '.join(prefs)}")
        if user_card.meal_context:
            cross_lines.append(f"Контекст: {user_card.meal_context}")
    return bi_query, "\n".join(cross_lines)


@tool
def search_recipes(
    intent: str,
    state: Annotated[dict, InjectedState],
) -> str:
    """Поиск рецептов в локальной базе под намерение пользователя.

    Передавай только короткую фразу-намерение, что хочется приготовить
    (например: "быстрый ужин на двоих", "лёгкий завтрак с овсянкой").
    Ингредиенты, аллергии, диета, кухни и контекст подставляются автоматически
    из UserCard — дублировать их в intent не нужно.

    Возвращает текст с рецептами и маркером статуса в начале:
      [OK] — обычный результат,
      [WARN:SoftFallback] — снято ограничение по времени,
      [WARN:TooRestrictive] — кандидатов мало, предложи смягчить фильтры,
      [ERROR:NoCandidates] — пусто, fallback на web_search_cooking,
      [ERROR:QdrantUnavailable] — база недоступна, сообщи пользователю.
    """
    user_card = state.get("user_card")
    hard_filter = user_card.to_hard_filter() if user_card is not None else None
    bi_query, cross_query = build_queries(intent, user_card)
    pipe = _get_pipeline()

    try:
        results, stats = pipe.search(
            bi_query=bi_query,
            cross_query=cross_query,
            filter=hard_filter,
            k_final=settings.retrieval.k_final,
        )
    except QdrantUnavailable as e:
        log.error("search_recipes: qdrant unavailable: %s", e)
        return (
            "[ERROR:QdrantUnavailable] Локальная база рецептов временно "
            "недоступна. Сообщи пользователю и предложи повторить позже или "
            "используй web_search_cooking для поиска по открытым источникам."
        )

    log.info(
        "search_recipes: intent=%r status=%s hits=%d returned=%d fallback=%s lat=%sms",
        intent,
        stats.status.value,
        stats.qdrant_hits,
        len(results),
        stats.fallback_used,
        stats.latency_ms.get("total"),
    )
    return _format_results(results, stats)
