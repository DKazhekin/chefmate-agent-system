"""Recompute bi-encoder embeddings for indexed recipes.

Doc text formula: `"{title}\n{all ingredient names, comma-separated}"`.
Rationale: bi-encoder is ingredient-composition search; title anchors identity,
full ingredient list (not top-N) is the composition signal. Diet/time/equipment
go through HardFilter and cross-encoder, not the bi-encoder vector.

Input:  data/recipes_indexed/recipes.jsonl
Output: data/recipes_indexed/embeddings.npy  (float32, L2-normalised)
        data/recipes_indexed/embedding_ids.json  (list[str] aligned with rows)

Entry: `uv run python -m src.indexing.reembed`
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import orjson
import torch

from src.indexing.schemas import IndexedRecipe

EMBED_MODEL = "deepvk/USER-bge-m3"
EMBED_BATCH = 64
EMBED_MAX_LEN = 384  # bumped from 256: full ingredient lists are longer

log = logging.getLogger(__name__)


def _doc_text(r: IndexedRecipe) -> str:
    names = ", ".join(i.name for i in r.ingredients)
    return f"{r.title}\n{names}"


def _load(path: Path) -> list[IndexedRecipe]:
    out: list[IndexedRecipe] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(IndexedRecipe.model_validate(orjson.loads(line)))
    return out


def run(recipes_path: Path, out_dir: Path) -> dict:
    from sentence_transformers import SentenceTransformer

    recipes = _load(recipes_path)
    log.info("loaded %d recipes from %s", len(recipes), recipes_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("loading %s on %s", EMBED_MODEL, device)
    model = SentenceTransformer(EMBED_MODEL, device=device)
    model.max_seq_length = EMBED_MAX_LEN

    texts = [_doc_text(r) for r in recipes]
    ids = [r.recipe_id for r in recipes]

    emb = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32, copy=False)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb)
    (out_dir / "embedding_ids.json").write_text(
        json.dumps(ids, ensure_ascii=False), encoding="utf-8"
    )

    stats = {
        "recipes": len(recipes),
        "dim": int(emb.shape[1]),
        "dtype": str(emb.dtype),
        "model": EMBED_MODEL,
        "max_seq_length": EMBED_MAX_LEN,
        "formula": "title\\n{all ingredient names}",
    }
    (out_dir / "reembed_stats.json").write_bytes(
        orjson.dumps(stats, option=orjson.OPT_INDENT_2)
    )
    log.info("saved %s", stats)
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    p = argparse.ArgumentParser()
    p.add_argument(
        "--recipes",
        type=Path,
        default=Path("data/recipes_indexed/recipes.jsonl"),
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/recipes_indexed"))
    args = p.parse_args()
    run(args.recipes, args.out_dir)


if __name__ == "__main__":
    main()
