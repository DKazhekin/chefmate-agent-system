"""Manual smoke check for the updated retrieval pipeline.

Runs a few hand-crafted scenarios against the live Qdrant collection,
prints top-5 results with bi/cross scores and the doc-text that was fed
to the cross-encoder. Use to eyeball quality after reindexing or prompt
tweaks.

Run:  uv run python -m scripts.smoke_retrieval
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models.user_card import (
    CookingCapacity,
    HealthRestrictions,
    UserCard,
)
from src.retrieval.pipeline import RetrievalPipeline, _doc_text_for_rerank
from src.tools.search_recipes import _build_queries


@dataclass
class Case:
    name: str
    intent: str
    ingredients: list[str] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    dietary: list[str] = field(default_factory=list)
    cuisines: list[str] = field(default_factory=list)
    prefs: list[str] = field(default_factory=list)
    meal_context: str | None = None
    max_time_min: int | None = None


CASES: list[Case] = [
    Case(
        name="курица + рис, быстрый ужин",
        intent="быстрый ужин из курицы и риса",
        ingredients=["курица", "рис", "лук", "морковь"],
        meal_context="ужин",
        max_time_min=45,
    ),
    Case(
        name="веганский завтрак",
        intent="лёгкий завтрак",
        ingredients=["овсянка", "банан", "миндальное молоко"],
        dietary=["vegan"],
        meal_context="завтрак",
    ),
    Case(
        name="без глютена, паста-подобное",
        intent="паста на ужин без глютена",
        ingredients=["помидоры", "чеснок", "оливковое масло"],
        allergens=["gluten"],
        meal_context="ужин",
    ),
    Case(
        name="один ингредиент — картошка",
        intent="что-то простое из картошки",
        ingredients=["картошка"],
    ),
    Case(
        name="итальянская кухня, гости",
        intent="что-то итальянское для гостей",
        ingredients=["курица", "сливки", "пармезан", "паста"],
        cuisines=["итальянская"],
        prefs=["люблю сливочные соусы"],
        meal_context="ужин для гостей",
    ),
]


def build_card(c: Case) -> UserCard:
    return UserCard(
        health_restrictions=HealthRestrictions(
            allergens_excluded=c.allergens,
            dietary_required=c.dietary,
        ),
        cooking_capacity=CookingCapacity(max_time_min=c.max_time_min),
        available_ingredients=c.ingredients,
        cuisine_preferences=c.cuisines,
        preferences=c.prefs,
        meal_context=c.meal_context,
    )


def run_case(pipe: RetrievalPipeline, case: Case) -> None:
    card = build_card(case)
    bi_q, cross_q = _build_queries(case.intent, card)
    results, stats = pipe.search(
        bi_query=bi_q,
        cross_query=cross_q,
        filter=card.to_hard_filter(),
        k_final=5,
    )
    print("=" * 80)
    print(f"[CASE] {case.name}")
    print(f"-- bi_query --\n{bi_q}")
    print(f"-- cross_query --\n{cross_q}")
    print(
        f"-- stats -- hits={stats.qdrant_hits} mmr={stats.after_mmr} "
        f"final={stats.after_rerank} fallback={stats.fallback_used} "
        f"lat={stats.latency_ms}"
    )
    for i, r in enumerate(results, 1):
        doc_text = _doc_text_for_rerank(r.payload).replace("\n", " | ")
        print(
            f"\n  {i}. {r.title}\n"
            f"     ce={r.score:.3f}  bi={r.bi_score:.3f}  "
            f"cuisine={r.payload.get('cuisine')} "
            f"dish={r.payload.get('dish_type')} "
            f"time={r.payload.get('cook_time_min')}\n"
            f"     tags={r.payload.get('dietary_tags')}  "
            f"allergens={r.payload.get('allergens')}\n"
            f"     doc: {doc_text[:220]}"
        )
    print()


def main() -> None:
    pipe = RetrievalPipeline()
    for c in CASES:
        run_case(pipe, c)


if __name__ == "__main__":
    main()
