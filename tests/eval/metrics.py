"""Pure metric helpers for retrieval eval.

Two families of metrics:

1. **Ranking metrics** — given a list of returned `recipe_id` and a single
   target, compute standard IR scores.
   - `recall_at_k`          1 if target in top-k else 0
   - `reciprocal_rank`      1/rank if found (1-indexed), else 0.0
   - `ndcg_at_k`            binary relevance, DCG / ideal DCG; reduces to
                            1/log2(rank+1) for a single relevant doc

2. **Property compliance** — given returned recipes' payloads and a
   UserCard, compute per-case fractions.
   - `allergen_leak_rate`   share of retrieved recipes with a forbidden allergen
   - `dietary_compliance_rate` share of recipes satisfying dietary_required
   - `time_compliance_rate` share of recipes within max_time_min
   - `equipment_compliance_rate` share of recipes using only available equipment

All functions are side-effect-free and accept plain dicts / lists so they
can be unit-tested without loading Qdrant or encoders.
"""

from __future__ import annotations

import math
from typing import Iterable

# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def recall_at_k(retrieved_ids: list[str], target_id: str, k: int) -> float:
    """1.0 if target in top-k, else 0.0."""
    return 1.0 if target_id in retrieved_ids[:k] else 0.0


def reciprocal_rank(retrieved_ids: list[str], target_id: str) -> float:
    """1/rank if target found (1-indexed), else 0.0."""
    try:
        idx = retrieved_ids.index(target_id)
    except ValueError:
        return 0.0
    return 1.0 / (idx + 1)


def ndcg_at_k(retrieved_ids: list[str], target_id: str, k: int) -> float:
    """NDCG@k with single-relevant-document binary labels.

    Ideal DCG with one relevant doc at rank 1 is 1/log2(2) = 1, so this
    reduces to 1/log2(rank+1) when target is in top-k (rank is 1-indexed).
    """
    top = retrieved_ids[:k]
    for i, rid in enumerate(top):
        if rid == target_id:
            return 1.0 / math.log2(i + 2)  # rank = i+1, so log2((i+1)+1)
    return 0.0


# ---------------------------------------------------------------------------
# Property compliance
# ---------------------------------------------------------------------------


def allergen_leak_rate(
    retrieved_payloads: Iterable[dict],
    forbidden_allergens: Iterable[str],
) -> float:
    """Fraction of retrieved recipes containing any forbidden allergen.

    Safety-critical: target is 0.0 strict.
    """
    forbidden = set(forbidden_allergens)
    if not forbidden:
        return 0.0
    payloads = list(retrieved_payloads)
    if not payloads:
        return 0.0
    leaked = sum(1 for p in payloads if set(p.get("allergens") or []) & forbidden)
    return leaked / len(payloads)


def dietary_compliance_rate(
    retrieved_payloads: Iterable[dict],
    required_dietary: Iterable[str],
) -> float:
    """Fraction of recipes satisfying all required dietary tags."""
    required = set(required_dietary)
    if not required:
        return 1.0
    payloads = list(retrieved_payloads)
    if not payloads:
        return 1.0
    ok = sum(1 for p in payloads if required.issubset(set(p.get("dietary_tags") or [])))
    return ok / len(payloads)


def time_compliance_rate(
    retrieved_payloads: Iterable[dict],
    max_time_min: int | None,
    fallback_used: bool = False,
) -> float:
    """Fraction of recipes within max_time_min.

    When `fallback_used=True`, the retriever has already relaxed the time
    cap (stats.fallback_used); in that case the metric is considered
    satisfied by convention (no regression to flag).
    """
    if max_time_min is None or fallback_used:
        return 1.0
    payloads = list(retrieved_payloads)
    if not payloads:
        return 1.0
    ok = 0
    for p in payloads:
        t = p.get("cook_time_min")
        if t is None or t <= max_time_min:
            ok += 1
    return ok / len(payloads)


def equipment_compliance_rate(
    retrieved_payloads: Iterable[dict],
    available_equipment: Iterable[str] | None,
) -> float:
    """Fraction of recipes whose equipment is a subset of user's available.

    `"none"` in recipe equipment is ignored (no-cook / empty equipment is
    always satisfiable).
    """
    if available_equipment is None:
        return 1.0
    avail = set(available_equipment)
    payloads = list(retrieved_payloads)
    if not payloads:
        return 1.0
    ok = 0
    for p in payloads:
        recipe_eq = {e for e in (p.get("equipment") or []) if e != "none"}
        if recipe_eq.issubset(avail):
            ok += 1
    return ok / len(payloads)


# ---------------------------------------------------------------------------
# Latency aggregates
# ---------------------------------------------------------------------------


def percentile(values: list[float], pct: float) -> float:
    """Linear-interp percentile, no numpy dependency."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * pct / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
