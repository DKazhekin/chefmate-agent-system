"""Upsert IndexedRecipe + embeddings into Qdrant collection `recipes_v1`.

Reads:
    data/recipes_indexed/recipes.jsonl       — IndexedRecipe (LLM-enriched)
    data/recipes_indexed/embeddings.npy       — (N, 1024) fp32, L2-normalized
    data/recipes_indexed/embedding_ids.json  — recipe_ids in .npy row order

Pipeline:
    1. Build recipe_id → embedding_row mapping from embedding_ids.json.
    2. For each indexed recipe, look up its row (skip recipes without vector).
    3. (Re)create collection: 1024-dim cosine, on-disk=False (small dataset).
    4. Create payload indexes critical for hard filtering at query time.
    5. Upsert in batches of UPSERT_BATCH points.
    6. Verify final point count.

Point IDs: deterministic UUIDv5 from `recipe_id` so re-runs overwrite the
same point (true idempotency without integer counters drifting).

Usage:
    docker compose up -d qdrant
    uv run python -m src.indexing.build_index
        [--recreate]              # default: recreate collection from scratch
        [--collection recipes_v1]
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path

import numpy as np
import orjson
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from tqdm import tqdm

from src.config import settings
from src.indexing.schemas import IndexedRecipe

log = logging.getLogger(__name__)

UPSERT_BATCH = 256

# Stable namespace so uuid5(NS, recipe_id) is reproducible across machines.
_POINT_ID_NAMESPACE = uuid.UUID("6e1f1f9a-1b2c-4f3d-9e1a-c4efa1e00001")


def _point_id(recipe_id: str) -> str:
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, recipe_id))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_indexed(path: Path) -> list[IndexedRecipe]:
    out: list[IndexedRecipe] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(IndexedRecipe.model_validate_json(line))
    log.info("loaded %d indexed recipes", len(out))
    return out


def _load_embeddings(npy: Path, ids_json: Path) -> tuple[np.ndarray, dict[str, int]]:
    emb = np.load(npy)
    ids: list[str] = json.loads(ids_json.read_text())
    assert emb.shape[0] == len(ids), "embeddings/ids length mismatch"
    assert (
        emb.shape[1] == settings.embed_dim
    ), f"embedding dim {emb.shape[1]} != settings.embed_dim {settings.embed_dim}"
    log.info("loaded embeddings %s", emb.shape)
    return emb, {rid: i for i, rid in enumerate(ids)}


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------


def _build_payload(r: IndexedRecipe) -> dict:
    """Flat payload optimised for filtering + display. Heavy fields (steps,
    full ingredient blobs) included only when needed by the agent."""
    return {
        "recipe_id": r.recipe_id,
        "title": r.title,
        "title_normalized": r.title_normalized,
        "source_url": r.source_url,
        "source_domain": r.source_domain,
        "source_category": r.source_category,
        "image_url": r.image_url,
        "description": r.description,
        # filters
        "cuisine": r.cuisine,
        "dish_type": r.dish_type,
        "dietary_tags": r.dietary_tags,
        "equipment": r.equipment,
        "allergens": r.allergens,
        "difficulty": r.difficulty,
        "cook_time_min": r.cook_time_min,
        "prep_time_min": r.prep_time_min,
        "servings": r.servings,
        "rating": r.rating,
        # for shopping list / display
        "ingredients": [i.model_dump(mode="json") for i in r.ingredients],
        "steps": r.steps,
    }


# ---------------------------------------------------------------------------
# Qdrant ops
# ---------------------------------------------------------------------------


def _ensure_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    exists = client.collection_exists(name)
    if exists and recreate:
        log.info("dropping existing collection %s", name)
        client.delete_collection(name)
        exists = False
    if not exists:
        log.info("creating collection %s", name)
        client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(
                size=settings.embed_dim,
                distance=qm.Distance.COSINE,
                on_disk=False,
            ),
            optimizers_config=qm.OptimizersConfigDiff(default_segment_number=2),
        )


def _create_indexes(client: QdrantClient, name: str) -> None:
    """Payload indexes for hard-filter fields. Without these, Qdrant scans
    every point for `must`/`should` filters — slow at scale."""
    keyword_fields = ["cuisine", "dish_type", "difficulty", "source_domain"]
    keyword_array_fields = ["dietary_tags", "equipment", "allergens"]
    integer_fields = ["cook_time_min", "prep_time_min", "servings"]

    for f in keyword_fields + keyword_array_fields:
        client.create_payload_index(
            collection_name=name,
            field_name=f,
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )
    for f in integer_fields:
        client.create_payload_index(
            collection_name=name,
            field_name=f,
            field_schema=qm.PayloadSchemaType.INTEGER,
        )
    log.info(
        "indexes created: %d keyword + %d integer",
        len(keyword_fields) + len(keyword_array_fields),
        len(integer_fields),
    )


def _upsert(
    client: QdrantClient,
    name: str,
    recipes: list[IndexedRecipe],
    emb: np.ndarray,
    rid_to_row: dict[str, int],
) -> int:
    points: list[qm.PointStruct] = []
    missing = 0
    for r in recipes:
        row = rid_to_row.get(r.recipe_id)
        if row is None:
            missing += 1
            continue
        points.append(
            qm.PointStruct(
                id=_point_id(r.recipe_id),
                vector=emb[row].tolist(),
                payload=_build_payload(r),
            )
        )
    if missing:
        log.warning("%d recipes had no matching embedding row", missing)

    for i in tqdm(range(0, len(points), UPSERT_BATCH), desc="upsert"):
        client.upsert(
            collection_name=name,
            points=points[i : i + UPSERT_BATCH],
            wait=True,
        )
    return len(points)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run(
    recipes_path: Path,
    emb_path: Path,
    ids_path: Path,
    collection: str,
    recreate: bool,
) -> dict:
    recipes = _load_indexed(recipes_path)
    emb, rid_to_row = _load_embeddings(emb_path, ids_path)

    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    _ensure_collection(client, collection, recreate=recreate)
    _create_indexes(client, collection)
    upserted = _upsert(client, collection, recipes, emb, rid_to_row)

    info = client.get_collection(collection)
    final_count = client.count(collection_name=collection, exact=True).count
    stats = {
        "input_recipes": len(recipes),
        "input_embeddings": emb.shape[0],
        "upserted": upserted,
        "collection": collection,
        "qdrant_url": settings.qdrant_url,
        "vector_dim": info.config.params.vectors.size,
        "distance": info.config.params.vectors.distance.value,
        "final_point_count": final_count,
    }
    out_stats = recipes_path.parent / "qdrant_stats.json"
    out_stats.write_bytes(orjson.dumps(stats, option=orjson.OPT_INDENT_2))
    log.info("upsert done: %s", orjson.dumps(stats).decode())
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipes",
        type=Path,
        default=Path("data/recipes_indexed/recipes.jsonl"),
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("data/recipes_indexed/embeddings.npy"),
    )
    parser.add_argument(
        "--ids",
        type=Path,
        default=Path("data/recipes_indexed/embedding_ids.json"),
    )
    parser.add_argument("--collection", type=str, default=settings.qdrant_collection)
    parser.add_argument(
        "--no-recreate",
        dest="recreate",
        action="store_false",
        help="Upsert into existing collection instead of recreating.",
    )
    parser.set_defaults(recreate=True)
    args = parser.parse_args()
    run(args.recipes, args.embeddings, args.ids, args.collection, args.recreate)


if __name__ == "__main__":
    main()
