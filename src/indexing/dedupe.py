"""Deduplicate normalized recipes via 2-stage similarity.

Stage 1 — Jaccard ≥ JACCARD_THRESHOLD on canonical ingredient name sets.
    Candidates retrieved via MinHashLSH (blocking), then exact Jaccard rescore.

Stage 2 — semantic cosine ≥ COSINE_THRESHOLD on USER-bge-m3 embeddings of
    `"{title} | {top-5 ingredient names}"`. Full pairwise on GPU in chunks;
    embeddings cached to disk for later Qdrant upsert.

Edges from both stages feed a single union-find → connected components.
Within each component, keep the recipe with the highest completeness score;
drop the rest (logged to duplicates.jsonl with cluster metadata).

Outputs:
    data/recipes_deduped/recipes.jsonl       — survivors (NormalizedRecipe dumps)
    data/recipes_deduped/duplicates.jsonl    — dropped {recipe_id, cluster_leader, ...}
    data/recipes_deduped/embeddings.npy      — survivor vectors (N, 1024) fp32, L2-normalized
    data/recipes_deduped/embedding_ids.json  — recipe_ids in same order as .npy rows
    data/recipes_deduped/stats.json

Usage:
    python -m src.indexing.dedupe \\
        --in data/recipes_normalized/recipes.jsonl \\
        --out data/recipes_deduped

Spec: docs/specs/data-collection.md §4.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import orjson
import torch
from datasketch import MinHash, MinHashLSH
from tqdm import tqdm

from src.indexing.schemas import NormalizedRecipe

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------
# AND-gate: a pair becomes an edge only if BOTH signals fire above their gate.
# Single-signal thresholds caused chaining (different recipes sharing a base
# ingredient set inflated Jaccard alone).
JACCARD_GATE = 0.80
COSINE_GATE = 0.88

MINHASH_PERM = 128
LSH_BLOCK_THRESHOLD = 0.70  # loose blocking → high recall of jaccard candidates
COSINE_TOPK = 20  # nearest neighbours kept per row as cosine candidates
COSINE_PRESCORE_MIN = 0.70  # ignore cos candidates clearly below COSINE_GATE

EMBED_MODEL = "deepvk/USER-bge-m3"
EMBED_BATCH = 64
EMBED_MAX_LEN = 256
COSINE_CHUNK = 2000  # rows per chunk on GPU
TOP_INGREDIENTS_IN_EMBED_TEXT = 5

# stop modifiers stripped from ingredient names to improve Jaccard recall
_STOP_MODIFIERS = re.compile(
    r"\b(?:свеж\w*|сухо\w*|сушен\w*|молот\w*|т[её]рт\w*|"
    r"крупн\w*|мелк\w*|куриц\w*|куриный|куриная|куриное|куриные|"
    r"очищен\w*|замороженн\w*|охлажд[её]нн\w*)\b",
    re.I | re.U,
)
_NON_WORD = re.compile(r"[^а-яa-z0-9\s]+", re.I | re.U)


def _canon_ingredient(name: str) -> str:
    s = name.lower().strip()
    s = _STOP_MODIFIERS.sub(" ", s)
    s = _NON_WORD.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------


def load_recipes(path: Path) -> list[NormalizedRecipe]:
    recipes: list[NormalizedRecipe] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                recipes.append(NormalizedRecipe.model_validate_json(line))
    log.info("loaded %d normalized recipes from %s", len(recipes), path)
    return recipes


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # path compression
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


def build_ingredient_sets(recipes: list[NormalizedRecipe]) -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    for r in recipes:
        tokens = {_canon_ingredient(i.name) for i in r.ingredients}
        tokens.discard("")
        sets[r.recipe_id] = tokens
    return sets


def jaccard_candidates(ing_sets: dict[str, set[str]]) -> set[tuple[str, str]]:
    """LSH-blocked candidate pairs. Returns sorted (a, b) with a < b."""
    lsh = MinHashLSH(threshold=LSH_BLOCK_THRESHOLD, num_perm=MINHASH_PERM)
    mh: dict[str, MinHash] = {}
    for rid, tokens in tqdm(ing_sets.items(), desc="minhash"):
        m = MinHash(num_perm=MINHASH_PERM)
        for tok in tokens:
            m.update(tok.encode("utf-8"))
        mh[rid] = m
        if tokens:
            lsh.insert(rid, m)

    pairs: set[tuple[str, str]] = set()
    for rid, m in tqdm(mh.items(), desc="lsh-query"):
        for cid in lsh.query(m):
            if cid == rid:
                continue
            pairs.add((rid, cid) if rid < cid else (cid, rid))
    log.info("jaccard LSH candidates: %d", len(pairs))
    return pairs


def embed_texts(recipes: list[NormalizedRecipe]) -> tuple[np.ndarray, list[str]]:
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("loading embedder %s on %s", EMBED_MODEL, device)
    model = SentenceTransformer(EMBED_MODEL, device=device)
    model.max_seq_length = EMBED_MAX_LEN

    texts: list[str] = []
    ids: list[str] = []
    for r in recipes:
        top_ing = ", ".join(
            i.name for i in r.ingredients[:TOP_INGREDIENTS_IN_EMBED_TEXT]
        )
        texts.append(f"{r.title} | {top_ing}")
        ids.append(r.recipe_id)

    emb = model.encode(
        texts,
        batch_size=EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    emb = emb.astype(np.float32, copy=False)
    log.info("embeddings shape: %s", emb.shape)
    return emb, ids


def cosine_candidates(emb: np.ndarray, ids: list[str]) -> set[tuple[str, str]]:
    """Top-K nearest cosine neighbours per row, above COSINE_PRESCORE_MIN."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    e = torch.from_numpy(emb).to(device)
    n = e.shape[0]
    pairs: set[tuple[str, str]] = set()

    for start in tqdm(range(0, n, COSINE_CHUNK), desc="cosine-topk"):
        end = min(start + COSINE_CHUNK, n)
        sims = e[start:end] @ e.T  # (chunk, N)
        # mask self-similarity so it never enters topk
        row_global = torch.arange(start, end, device=device)
        sims[torch.arange(end - start, device=device), row_global] = -1.0
        topk = torch.topk(sims, k=min(COSINE_TOPK, n - 1), dim=1)
        scores = topk.values.cpu().numpy()
        idxs = topk.indices.cpu().numpy()
        for r_local in range(end - start):
            i_global = start + r_local
            for k in range(scores.shape[1]):
                if scores[r_local, k] < COSINE_PRESCORE_MIN:
                    break  # sorted desc → rest is below
                j_global = int(idxs[r_local, k])
                a, b = ids[i_global], ids[j_global]
                pairs.add((a, b) if a < b else (b, a))
    log.info("cosine top-K candidates: %d", len(pairs))
    return pairs


def score_and_gate(
    candidates: set[tuple[str, str]],
    ing_sets: dict[str, set[str]],
    emb: np.ndarray,
    id_to_idx: dict[str, int],
) -> list[tuple[str, str, float, float]]:
    """Compute exact Jaccard + cosine for every candidate; keep AND-gated edges."""
    edges: list[tuple[str, str, float, float]] = []
    for a, b in tqdm(candidates, desc="score-pairs"):
        sa, sb = ing_sets[a], ing_sets[b]
        union = sa | sb
        jac = len(sa & sb) / len(union) if union else 0.0
        cos = float(emb[id_to_idx[a]] @ emb[id_to_idx[b]])
        if jac >= JACCARD_GATE and cos >= COSINE_GATE:
            edges.append((a, b, jac, cos))
    log.info("AND-gated edges: %d (from %d candidates)", len(edges), len(candidates))
    return edges


# ---------------------------------------------------------------------------
# Cluster resolution
# ---------------------------------------------------------------------------


def completeness_key(r: NormalizedRecipe) -> tuple:
    return (
        len(r.steps),
        2 if r.cook_time_min else 0,
        2 if r.image_url else 0,
        1 if r.rating else 0,
        1 if r.description else 0,
        1 if r.source_domain == "gastronom.ru" else 0,  # editorial bias
        # deterministic tiebreaker: smaller recipe_id wins (so invert comparator)
        (
            -int(r.recipe_id, 16)
            if all(c in "0123456789abcdef" for c in r.recipe_id)
            else 0
        ),
    )


def resolve_clusters(
    recipes: list[NormalizedRecipe], uf: UnionFind
) -> tuple[list[NormalizedRecipe], list[dict], dict]:
    clusters: dict[str, list[NormalizedRecipe]] = defaultdict(list)
    for r in recipes:
        clusters[uf.find(r.recipe_id)].append(r)

    survivors: list[NormalizedRecipe] = []
    dropped: list[dict] = []
    size_hist: Counter[int] = Counter()

    for members in clusters.values():
        size_hist[len(members)] += 1
        if len(members) == 1:
            survivors.append(members[0])
            continue
        members.sort(key=completeness_key, reverse=True)
        leader = members[0]
        survivors.append(leader)
        for r in members[1:]:
            dropped.append(
                {
                    "recipe_id": r.recipe_id,
                    "source_url": r.source_url,
                    "title": r.title,
                    "cluster_leader_id": leader.recipe_id,
                    "cluster_leader_title": leader.title,
                    "cluster_size": len(members),
                }
            )
    cluster_stats = {
        "total_clusters": len(clusters),
        "singletons": size_hist[1],
        "multi_clusters": sum(v for k, v in size_hist.items() if k > 1),
        "cluster_size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
    }
    return survivors, dropped, cluster_stats


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run(in_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = load_recipes(in_path)

    ing_sets = build_ingredient_sets(recipes)
    cands_jac = jaccard_candidates(ing_sets)

    emb, emb_ids = embed_texts(recipes)
    id_to_idx = {rid: i for i, rid in enumerate(emb_ids)}
    cands_cos = cosine_candidates(emb, emb_ids)

    candidates = cands_jac | cands_cos
    log.info(
        "total unique candidates: %d (jaccard %d, cosine %d, overlap %d)",
        len(candidates),
        len(cands_jac),
        len(cands_cos),
        len(cands_jac & cands_cos),
    )

    edges = score_and_gate(candidates, ing_sets, emb, id_to_idx)

    uf = UnionFind([r.recipe_id for r in recipes])
    for a, b, _, _ in edges:
        uf.union(a, b)

    # Cluster resolution
    survivors, dropped, cluster_stats = resolve_clusters(recipes, uf)

    # Save survivors
    survivor_ids = {r.recipe_id for r in survivors}
    out_recipes = out_dir / "recipes.jsonl"
    with out_recipes.open("wb") as f:
        for r in survivors:
            f.write(orjson.dumps(r.model_dump(mode="json")))
            f.write(b"\n")

    out_dups = out_dir / "duplicates.jsonl"
    with out_dups.open("wb") as f:
        for d in dropped:
            f.write(orjson.dumps(d))
            f.write(b"\n")

    # Filter embeddings to survivors only (preserve original row order among survivors)
    keep_mask = np.array([i in survivor_ids for i in emb_ids], dtype=bool)
    surv_emb = emb[keep_mask]
    surv_ids = [i for i, keep in zip(emb_ids, keep_mask) if keep]
    np.save(out_dir / "embeddings.npy", surv_emb)
    (out_dir / "embedding_ids.json").write_text(json.dumps(surv_ids))

    stats = {
        "input": len(recipes),
        "survivors": len(survivors),
        "dropped": len(dropped),
        "candidates": {
            "jaccard_lsh": len(cands_jac),
            "cosine_topk": len(cands_cos),
            "union": len(candidates),
            "overlap": len(cands_jac & cands_cos),
        },
        "edges_after_and_gate": len(edges),
        "thresholds": {
            "jaccard_gate": JACCARD_GATE,
            "cosine_gate": COSINE_GATE,
            "lsh_block": LSH_BLOCK_THRESHOLD,
            "cosine_prescore_min": COSINE_PRESCORE_MIN,
            "cosine_topk": COSINE_TOPK,
        },
        "embedder": EMBED_MODEL,
        "clusters": cluster_stats,
    }
    (out_dir / "stats.json").write_bytes(
        orjson.dumps(stats, option=orjson.OPT_INDENT_2)
    )
    log.info("dedupe done: %s", orjson.dumps(stats).decode())
    return stats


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
        default=Path("data/recipes_normalized/recipes.jsonl"),
    )
    parser.add_argument(
        "--out",
        dest="out_dir",
        type=Path,
        default=Path("data/recipes_deduped"),
    )
    args = parser.parse_args()
    run(args.in_path, args.out_dir)


if __name__ == "__main__":
    main()
