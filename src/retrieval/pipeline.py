"""4-stage retrieval pipeline.

Stage 1 — Hard filter via Qdrant payload (cook_time, equipment subset).
          Dietary/allergen constraints are NOT filtered here; the agent
          handles them via recipe adaptation or exclusion at answer time.
Stage 2 — Bi-encoder cosine search on filtered set, top-`k_bi`.
Stage 3 — MMR diversification on bi-encoder vectors, top-`k_mmr`.
Stage 4 — Cross-encoder rerank on rich doc text (title, cuisine, tags,
          allergens, ingredients, description), top-`k_final`.

All four stage widths, the MMR λ and the soft-fallback threshold come from
`settings.retrieval`. Each stage is wrapped in a Langfuse span (no-op when
Langfuse is not configured).

`RetrievalStats.status` separates three distinct zero/low-yield cases:
  - ok               — normal result.
  - too_restrictive  — fewer than soft_fallback_threshold after hard filter
                       AND time cap was already dropped (no more room to
                       relax from inside the tool).
  - no_candidates    — zero hits even after soft fallback. Agent should
                       call web_search_cooking with intent=recipe_fallback.

Network / server errors from Qdrant raise `QdrantUnavailable`; the tool
layer catches and turns this into a LLM-facing error message.
"""

from __future__ import annotations

import logging
import time
from enum import Enum

import numpy as np
from langfuse import observe
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http import exceptions as qdrant_exc
from qdrant_client.http import models as qm

from src.config import settings
from src.models.enums import EQUIPMENT_VOCAB
from src.retrieval.encoders import (
    BiEncoder,
    CrossEncoder,
    get_bi_encoder,
    get_cross_encoder,
)

log = logging.getLogger(__name__)


class RetrievalStatus(str, Enum):
    ok = "ok"
    too_restrictive = "too_restrictive"
    no_candidates = "no_candidates"


class QdrantUnavailable(RuntimeError):
    """Qdrant network / server error. Caught by the tool layer."""


class HardFilter(BaseModel):
    """Safety-critical + capacity hard filter applied in Qdrant payload.

    Safety (deterministic, governance.md R1):
      - allergens_excluded: recipe payload.allergens must NOT intersect.
      - dietary_required:   drives implied allergen exclusion (vegan → dairy
                            etc.); payload.dietary_tags is NOT hard-matched
                            (coverage ~42%, ranked by cross-encoder instead).

    Capacity:
      - max_cook_time_min:    recipe.cook_time_min ≤ this.
      - available_equipment:  recipe.equipment ⊆ this (None = no constraint).

    Dialogue:
      - exclude_recipe_ids:   recipes the user already rejected this session.

    Empty / None fields skip the corresponding clause.
    """

    max_cook_time_min: int | None = None
    available_equipment: list[str] | None = None
    allergens_excluded: list[str] = []
    dietary_required: list[str] = []
    exclude_recipe_ids: list[str] = []


# Dietary tags that *imply* certain allergens are off-limits. Used to
# compensate for classifier inconsistency: the offline LLM occasionally
# marked a recipe `vegan` while the deterministic allergen regex found
# `dairy` / `eggs` in its ingredients. Without this mapping the hard
# filter would keep such a contradictory recipe when the user only
# declares a dietary style without enumerating allergens.
_IMPLIED_ALLERGENS_BY_DIETARY: dict[str, set[str]] = {
    "vegan": {"dairy", "eggs", "fish", "shellfish"},
    "vegetarian": {"fish", "shellfish"},
    "lactose_free": {"dairy"},
    "gluten_free": {"gluten"},
}


def _effective_excluded_allergens(f: HardFilter) -> set[str]:
    out = set(f.allergens_excluded)
    for tag in f.dietary_required:
        out |= _IMPLIED_ALLERGENS_BY_DIETARY.get(tag, set())
    return out


class RetrievedRecipe(BaseModel):
    recipe_id: str
    title: str
    score: float  # final cross-encoder relevance
    bi_score: float  # cosine from bi-encoder stage
    payload: dict


class RetrievalStats(BaseModel):
    status: RetrievalStatus = RetrievalStatus.ok
    qdrant_hits: int
    after_mmr: int
    after_rerank: int
    fallback_used: bool = False
    low_confidence: bool = False
    top1_score: float | None = None
    bi_query: str | None = None
    cross_query: str | None = None
    latency_ms: dict[str, float]


# ---------------------------------------------------------------------------
# Filter compilation
# ---------------------------------------------------------------------------


def _build_qdrant_filter(f: HardFilter) -> qm.Filter | None:
    musts: list[qm.FieldCondition] = []
    must_nots: list[qm.FieldCondition] = []

    if f.max_cook_time_min is not None:
        musts.append(
            qm.FieldCondition(
                key="cook_time_min",
                range=qm.Range(lte=f.max_cook_time_min),
            )
        )

    if f.available_equipment is not None:
        avail = set(f.available_equipment)
        unavailable = [e for e in EQUIPMENT_VOCAB if e not in avail]
        if unavailable:
            must_nots.append(
                qm.FieldCondition(key="equipment", match=qm.MatchAny(any=unavailable))
            )

    # Safety-critical: exclude any recipe whose payload.allergens intersects
    # the user's excluded list *or* the set implied by declared dietary
    # styles (vegan → dairy/eggs/fish/shellfish etc.). MatchAny covers
    # "any of these tags present".
    excluded = _effective_excluded_allergens(f)
    if excluded:
        must_nots.append(
            qm.FieldCondition(
                key="allergens",
                match=qm.MatchAny(any=sorted(excluded)),
            )
        )

    # Dietary is NOT a hard filter: payload.dietary_tags coverage is ~42% in
    # the corpus, so a hard match drops most recipes. Dietary preference
    # rides via the cross-encoder query (doc payload still carries
    # dietary_tags — ranking signal, not gate).

    if f.exclude_recipe_ids:
        must_nots.append(
            qm.FieldCondition(
                key="recipe_id",
                match=qm.MatchAny(any=list(f.exclude_recipe_ids)),
            )
        )

    if not musts and not must_nots:
        return None

    return qm.Filter(must=musts or None, must_not=must_nots or None)


# ---------------------------------------------------------------------------
# MMR
# ---------------------------------------------------------------------------


def _mmr_select(
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    k: int,
    lambda_: float,
) -> list[int]:
    """Return MMR-ordered indices into doc_embs. Vectors must be L2-normalized."""
    n = doc_embs.shape[0]
    if n == 0:
        return []
    k = min(k, n)
    sim_q = doc_embs @ query_emb  # (n,)
    selected: list[int] = [int(np.argmax(sim_q))]
    remaining = set(range(n)) - {selected[0]}
    while len(selected) < k and remaining:
        rem = list(remaining)
        sim_to_sel = doc_embs[rem] @ doc_embs[selected].T  # (|rem|, |sel|)
        max_sim_sel = sim_to_sel.max(axis=1)
        mmr = lambda_ * sim_q[rem] - (1 - lambda_) * max_sim_sel
        pick = rem[int(np.argmax(mmr))]
        selected.append(pick)
        remaining.discard(pick)
    return selected


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


_DESCRIPTION_MAX_CHARS = 300


def _doc_text_for_rerank(payload: dict) -> str:
    """Doc text for cross-encoder: title, cuisine/dish_type, dietary tags,
    ingredients, description. Allergens are hard-filtered upstream — including
    them here would only add noise to the semantic match.
    """
    title = payload.get("title", "") or ""
    cuisine = payload.get("cuisine") or "-"
    dish_type = payload.get("dish_type") or "-"
    tags = ", ".join(payload.get("dietary_tags") or []) or "нет"
    ings = ", ".join((i.get("name") or "") for i in (payload.get("ingredients") or []))
    description = (payload.get("description") or "").strip()
    if len(description) > _DESCRIPTION_MAX_CHARS:
        description = description[:_DESCRIPTION_MAX_CHARS].rstrip() + "…"

    lines = [
        title,
        f"Кухня: {cuisine} | Тип: {dish_type}",
        f"Диет-теги: {tags}",
        f"Ингредиенты: {ings}",
    ]
    if description:
        lines.append(f"Описание: {description}")
    return "\n".join(lines)


class RetrievalPipeline:
    def __init__(
        self,
        client: QdrantClient | None = None,
        bi: BiEncoder | None = None,
        cross: CrossEncoder | None = None,
        collection: str | None = None,
    ) -> None:
        self.client = client or QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key
        )
        self.bi = bi or get_bi_encoder()
        self.cross = cross or get_cross_encoder()
        self.collection = collection or settings.qdrant_collection

    # ---- stage helpers (instrumented individually) ---------------------

    @observe(name="retrieval.bi_encode")
    def _encode_bi(self, bi_query: str) -> np.ndarray:
        return self.bi.encode([bi_query])[0]

    @observe(name="retrieval.qdrant_search")
    def _qdrant_search(
        self,
        q_vec: np.ndarray,
        q_filter: qm.Filter | None,
        limit: int,
    ) -> list:
        try:
            resp = self.client.query_points(
                collection_name=self.collection,
                query=q_vec.tolist(),
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
                with_vectors=True,
            )
        except (
            qdrant_exc.UnexpectedResponse,
            qdrant_exc.ApiException,
            ConnectionError,
            TimeoutError,
        ) as e:
            log.error("qdrant search failed: %s", e)
            raise QdrantUnavailable(str(e)) from e
        return resp.points

    @observe(name="retrieval.mmr")
    def _mmr(
        self,
        q_vec: np.ndarray,
        doc_embs: np.ndarray,
        k_mmr: int,
        mmr_lambda: float,
    ) -> list[int]:
        return _mmr_select(q_vec, doc_embs, k=k_mmr, lambda_=mmr_lambda)

    @observe(name="retrieval.cross_encode")
    def _cross_encode(self, cross_query: str, docs: list[str]) -> np.ndarray:
        return self.cross.score(cross_query, docs)

    # ---- public entry point --------------------------------------------

    @observe(name="retrieval.pipeline")
    def search(
        self,
        bi_query: str,
        cross_query: str,
        filter: HardFilter | None = None,
        k_bi: int | None = None,
        k_mmr: int | None = None,
        k_final: int | None = None,
    ) -> tuple[list[RetrievedRecipe], RetrievalStats]:
        rs = settings.retrieval
        k_bi = k_bi or rs.k_bi
        k_mmr = k_mmr or rs.k_mmr
        k_final = k_final or rs.k_final
        f = filter or HardFilter()
        timings: dict[str, float] = {}

        # 1. Encode bi-encoder query
        t0 = time.perf_counter()
        q_vec = self._encode_bi(bi_query)
        timings["encode"] = round((time.perf_counter() - t0) * 1000, 1)

        # 2. Qdrant search with hard filter
        t0 = time.perf_counter()
        q_filter = _build_qdrant_filter(f)
        hits = self._qdrant_search(q_vec, q_filter, limit=k_bi)
        fallback_used = False

        # Soft fallback: drop max_cook_time_min if too few hits.
        # Equipment stays — physical constraint (no oven → no cake).
        if len(hits) < rs.soft_fallback_threshold and f.max_cook_time_min is not None:
            relaxed = f.model_copy(update={"max_cook_time_min": None})
            hits = self._qdrant_search(q_vec, _build_qdrant_filter(relaxed), limit=k_bi)
            fallback_used = True
            log.info(
                "soft fallback applied: %d hits after dropping time cap", len(hits)
            )
        timings["qdrant"] = round((time.perf_counter() - t0) * 1000, 1)

        if not hits:
            timings["total"] = round(sum(timings.values()), 1)
            return [], RetrievalStats(
                status=RetrievalStatus.no_candidates,
                qdrant_hits=0,
                after_mmr=0,
                after_rerank=0,
                fallback_used=fallback_used,
                bi_query=bi_query,
                cross_query=cross_query,
                latency_ms=timings,
            )

        status = (
            RetrievalStatus.too_restrictive
            if len(hits) < rs.soft_fallback_threshold
            else RetrievalStatus.ok
        )

        # 3. MMR diversification
        t0 = time.perf_counter()
        doc_embs = np.array([h.vector for h in hits], dtype=np.float32)
        bi_scores = np.array([h.score for h in hits], dtype=np.float32)
        mmr_idx = self._mmr(q_vec, doc_embs, k_mmr=k_mmr, mmr_lambda=rs.mmr_lambda)
        mmr_hits = [hits[i] for i in mmr_idx]
        mmr_bi = [float(bi_scores[i]) for i in mmr_idx]
        timings["mmr"] = round((time.perf_counter() - t0) * 1000, 1)

        # 4. Cross-encoder rerank
        t0 = time.perf_counter()
        docs = [_doc_text_for_rerank(h.payload) for h in mmr_hits]
        ce_scores = self._cross_encode(cross_query, docs)
        order = np.argsort(-ce_scores)[:k_final]
        timings["rerank"] = round((time.perf_counter() - t0) * 1000, 1)

        results = [
            RetrievedRecipe(
                recipe_id=mmr_hits[i].payload["recipe_id"],
                title=mmr_hits[i].payload["title"],
                score=float(ce_scores[i]),
                bi_score=mmr_bi[i],
                payload=mmr_hits[i].payload,
            )
            for i in order
        ]
        timings["total"] = round(sum(timings.values()), 1)

        top1_score = results[0].score if results else None
        low_confidence = (
            top1_score is not None and top1_score < rs.low_confidence_threshold
        )

        return results, RetrievalStats(
            status=status,
            qdrant_hits=len(hits),
            after_mmr=len(mmr_hits),
            after_rerank=len(results),
            fallback_used=fallback_used,
            low_confidence=low_confidence,
            top1_score=top1_score,
            bi_query=bi_query,
            cross_query=cross_query,
            latency_ms=timings,
        )
