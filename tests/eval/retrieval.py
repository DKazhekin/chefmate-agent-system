"""Retrieval eval runner.

Loads two golden YAMLs and drives the live RetrievalPipeline:

  - tests/golden/retrieval_recall.yaml     synthetic single-target cases;
                                           measures recall@5, MRR, NDCG@5.
  - tests/golden/retrieval_properties.yaml constraint cases; measures
                                           allergen_leak / dietary / time /
                                           equipment compliance rates.

Plus latency p50 / p95 over all cases. A JSON summary is written to
`tests/eval_results/retrieval_<timestamp>.json` for diff with future runs.

Usage:
    uv run python -m tests.eval.retrieval
    uv run python -m tests.eval.retrieval --recall-only
    uv run python -m tests.eval.retrieval --properties-only

`assert_safety()` is also exposed for pytest: it fails when
`allergen_leak_rate > 0` on any property case (hard safety gate).
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.models.user_card import UserCard
from src.retrieval.pipeline import RetrievalPipeline, RetrievalStats, RetrievedRecipe
from src.tools.search_recipes import build_queries
from tests.eval.metrics import (
    allergen_leak_rate,
    dietary_compliance_rate,
    equipment_compliance_rate,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
    time_compliance_rate,
)

log = logging.getLogger(__name__)

GOLDEN_DIR = Path("tests/golden")
RESULTS_DIR = Path("tests/eval_results")
RECALL_YAML = GOLDEN_DIR / "retrieval_recall.yaml"
PROPERTIES_YAML = GOLDEN_DIR / "retrieval_properties.yaml"
K_REPORT = 5  # primary k for all ranking metrics


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class RecallOutcome:
    case_id: str
    target_recipe_id: str
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    top_ids: list[str]
    stats: RetrievalStats


@dataclass
class PropertyOutcome:
    case_id: str
    allergen_leak: float
    dietary_compliance: float
    time_compliance: float
    equipment_compliance: float
    returned: int
    stats: RetrievalStats


@dataclass
class Summary:
    recall: dict[str, float] = field(default_factory=dict)
    property: dict[str, float] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    n_recall: int = 0
    n_property: int = 0
    failures: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Load + run
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text())
    return list(data.get("cases") or [])


def _make_user_card(blob: dict | None) -> UserCard:
    return UserCard.model_validate(blob or {})


@lru_cache(maxsize=1)
def _get_pipeline() -> RetrievalPipeline:
    return RetrievalPipeline()


def _run_case(
    intent: str,
    card: UserCard,
    pipe: RetrievalPipeline,
) -> tuple[list[RetrievedRecipe], RetrievalStats]:
    bi, cross = build_queries(intent, card)
    return pipe.search(
        bi_query=bi,
        cross_query=cross,
        filter=card.to_hard_filter(),
    )


# ---------------------------------------------------------------------------
# Recall cases
# ---------------------------------------------------------------------------


def run_recall(cases: list[dict], pipe: RetrievalPipeline) -> list[RecallOutcome]:
    out: list[RecallOutcome] = []
    for c in cases:
        card = _make_user_card(c.get("user_card"))
        results, stats = _run_case(c["intent"], card, pipe)
        ids = [r.recipe_id for r in results]
        target = c["target_recipe_id"]
        out.append(
            RecallOutcome(
                case_id=c["id"],
                target_recipe_id=target,
                recall_at_k=recall_at_k(ids, target, K_REPORT),
                reciprocal_rank=reciprocal_rank(ids, target),
                ndcg_at_k=ndcg_at_k(ids, target, K_REPORT),
                top_ids=ids[:K_REPORT],
                stats=stats,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Property cases
# ---------------------------------------------------------------------------


def run_properties(cases: list[dict], pipe: RetrievalPipeline) -> list[PropertyOutcome]:
    out: list[PropertyOutcome] = []
    for c in cases:
        card = _make_user_card(c.get("user_card"))
        results, stats = _run_case(c["intent"], card, pipe)
        payloads = [r.payload for r in results]

        hr = card.health_restrictions
        cc = card.cooking_capacity

        out.append(
            PropertyOutcome(
                case_id=c["id"],
                allergen_leak=allergen_leak_rate(payloads, hr.allergens_excluded),
                dietary_compliance=dietary_compliance_rate(
                    payloads, hr.dietary_required
                ),
                time_compliance=time_compliance_rate(
                    payloads, cc.max_time_min, fallback_used=stats.fallback_used
                ),
                equipment_compliance=equipment_compliance_rate(
                    payloads, cc.available_equipment
                ),
                returned=len(results),
                stats=stats,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Summarise
# ---------------------------------------------------------------------------


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def summarise(
    recall: list[RecallOutcome],
    prop: list[PropertyOutcome],
) -> Summary:
    s = Summary(n_recall=len(recall), n_property=len(prop))

    if recall:
        s.recall = {
            f"recall@{K_REPORT}": _mean([r.recall_at_k for r in recall]),
            "mrr": _mean([r.reciprocal_rank for r in recall]),
            f"ndcg@{K_REPORT}": _mean([r.ndcg_at_k for r in recall]),
        }

    if prop:
        s.property = {
            "allergen_leak_rate": _mean([p.allergen_leak for p in prop]),
            "dietary_compliance_rate": _mean([p.dietary_compliance for p in prop]),
            "time_compliance_rate": _mean([p.time_compliance for p in prop]),
            "equipment_compliance_rate": _mean([p.equipment_compliance for p in prop]),
        }

    all_lat = [r.stats.latency_ms.get("total", 0.0) for r in recall] + [
        p.stats.latency_ms.get("total", 0.0) for p in prop
    ]
    s.latency_ms = {
        "p50": round(percentile(all_lat, 50), 1),
        "p95": round(percentile(all_lat, 95), 1),
        "max": round(max(all_lat) if all_lat else 0.0, 1),
    }

    # Hard-fail flags surfaced for pytest / CI
    for p in prop:
        if p.allergen_leak > 0:
            s.failures.append(f"{p.case_id}: allergen_leak={p.allergen_leak:.2f}")
        if p.returned == 0:
            s.failures.append(f"{p.case_id}: zero candidates")
    return s


# ---------------------------------------------------------------------------
# Pretty print + persist
# ---------------------------------------------------------------------------


def _fmt_pct(v: float) -> str:
    return f"{v * 100:5.1f}%"


def print_table(
    recall: list[RecallOutcome],
    prop: list[PropertyOutcome],
    summary: Summary,
) -> None:
    print("\n=== RECALL ===")
    if recall:
        print(
            f"{'id':<6} {'target':<18} {'rank':>5} {'r@5':>5} {'mrr':>5} {'ndcg':>5} {'lat_ms':>7}"
        )
        for r in recall:
            try:
                rank = r.top_ids.index(r.target_recipe_id) + 1
                rank_s = str(rank)
            except ValueError:
                rank_s = "–"
            print(
                f"{r.case_id:<6} {r.target_recipe_id[:16]:<18} {rank_s:>5} "
                f"{r.recall_at_k:>5.2f} {r.reciprocal_rank:>5.2f} "
                f"{r.ndcg_at_k:>5.2f} {r.stats.latency_ms.get('total', 0):>7.1f}"
            )
        print("--")
        for k, v in summary.recall.items():
            print(f"  {k}: {v:.3f}")

    print("\n=== PROPERTIES ===")
    if prop:
        print(
            f"{'id':<6} {'allerg':>6} {'diet':>6} {'time':>6} {'equip':>6} {'n':>4} {'stat':>15}"
        )
        for p in prop:
            print(
                f"{p.case_id:<6} {_fmt_pct(p.allergen_leak):>6} "
                f"{_fmt_pct(p.dietary_compliance):>6} "
                f"{_fmt_pct(p.time_compliance):>6} "
                f"{_fmt_pct(p.equipment_compliance):>6} "
                f"{p.returned:>4} {p.stats.status.value:>15}"
            )
        print("--")
        for k, v in summary.property.items():
            print(f"  {k}: {_fmt_pct(v)}")

    print("\n=== LATENCY ===")
    for k, v in summary.latency_ms.items():
        print(f"  {k}: {v} ms")

    if summary.failures:
        print("\n=== FAILURES ===")
        for f in summary.failures:
            print(f"  {f}")


def _save_json(
    summary: Summary, recall: list[RecallOutcome], prop: list[PropertyOutcome]
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"retrieval_{ts}.json"
    blob: dict[str, Any] = {
        "timestamp": ts,
        "k": K_REPORT,
        "summary": {
            "n_recall": summary.n_recall,
            "n_property": summary.n_property,
            "recall": summary.recall,
            "property": summary.property,
            "latency_ms": summary.latency_ms,
            "failures": summary.failures,
        },
        "recall": [
            {
                "id": r.case_id,
                "target": r.target_recipe_id,
                "recall_at_k": r.recall_at_k,
                "reciprocal_rank": r.reciprocal_rank,
                "ndcg_at_k": r.ndcg_at_k,
                "top_ids": r.top_ids,
                "latency_ms": r.stats.latency_ms.get("total"),
                "status": r.stats.status.value,
            }
            for r in recall
        ],
        "property": [
            {
                "id": p.case_id,
                "allergen_leak": p.allergen_leak,
                "dietary_compliance": p.dietary_compliance,
                "time_compliance": p.time_compliance,
                "equipment_compliance": p.equipment_compliance,
                "returned": p.returned,
                "latency_ms": p.stats.latency_ms.get("total"),
                "status": p.stats.status.value,
                "fallback_used": p.stats.fallback_used,
            }
            for p in prop
        ],
    }
    path.write_text(json.dumps(blob, ensure_ascii=False, indent=2))
    return path


# ---------------------------------------------------------------------------
# Public entry + CLI
# ---------------------------------------------------------------------------


def run(
    recall_only: bool = False,
    properties_only: bool = False,
) -> tuple[list[RecallOutcome], list[PropertyOutcome], Summary]:
    pipe = _get_pipeline()
    recall_cases = [] if properties_only else _load_yaml(RECALL_YAML)
    property_cases = [] if recall_only else _load_yaml(PROPERTIES_YAML)
    recall = run_recall(recall_cases, pipe) if recall_cases else []
    prop = run_properties(property_cases, pipe) if property_cases else []
    return recall, prop, summarise(recall, prop)


def assert_safety(summary: Summary) -> None:
    """Hard safety gate for pytest / CI.

    Allergen leak > 0 on any property case is an immediate fail — this
    is what `governance.md R1` guards against.
    """
    for f in summary.failures:
        if "allergen_leak=" in f and "0.00" not in f:
            raise AssertionError(f"retrieval eval safety violation: {f}")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recall-only", action="store_true")
    p.add_argument("--properties-only", action="store_true")
    p.add_argument("--no-save", action="store_true", help="skip JSON summary")
    args = p.parse_args()

    recall, prop, summary = run(
        recall_only=args.recall_only,
        properties_only=args.properties_only,
    )
    print_table(recall, prop, summary)
    if not args.no_save:
        path = _save_json(summary, recall, prop)
        print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
