"""Stratified sampling of deduped recipes for the PoC index.

Stratify by `source_category` (None → "uncategorized"), allocate `--target`
slots between strata, then take top-N within each stratum by completeness.

Allocation:
    1. Strata with size < SMALL_STRATUM_KEEP_ALL are taken whole (preserves
       long-tail diversity at negligible cost).
    2. "uncategorized" capped at UNCATEGORIZED_CAP_FRAC × target.
    3. Remaining quota distributed proportionally across the rest.
    4. Quota clipped to stratum size; deficit redistributed once.

Outputs:
    data/recipes_sampled/recipes.jsonl       — sampled NormalizedRecipe dumps
    data/recipes_sampled/embeddings.npy      — sliced from deduped .npy
    data/recipes_sampled/embedding_ids.json  — recipe_ids in .npy row order
    data/recipes_sampled/stats.json

Usage:
    python -m src.indexing.sample \\
        --in data/recipes_deduped \\
        --out data/recipes_sampled \\
        --target 7000
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import orjson

from src.indexing.schemas import NormalizedRecipe

log = logging.getLogger(__name__)

SMALL_STRATUM_KEEP_ALL = 20
UNCATEGORIZED_CAP_FRAC = 0.05
UNCATEGORIZED_KEY = "uncategorized"
SHUFFLE_SEED = 42  # deterministic interleave so --limit smoke tests are representative


def _completeness_key(r: NormalizedRecipe) -> tuple:
    """Same ranking as dedupe.completeness_key — kept local to avoid
    importing heavy deps (torch, sentence-transformers) for a fast script."""
    return (
        len(r.steps),
        2 if r.cook_time_min else 0,
        2 if r.image_url else 0,
        1 if r.rating else 0,
        1 if r.description else 0,
        1 if r.source_domain == "gastronom.ru" else 0,
        (
            -int(r.recipe_id, 16)
            if all(c in "0123456789abcdef" for c in r.recipe_id)
            else 0
        ),
    )


def _load_recipes(path: Path) -> list[NormalizedRecipe]:
    out: list[NormalizedRecipe] = []
    with path.open("rb") as f:
        for line in f:
            if line.strip():
                out.append(NormalizedRecipe.model_validate_json(line))
    log.info("loaded %d recipes from %s", len(out), path)
    return out


def _group_by_category(
    recipes: list[NormalizedRecipe],
) -> dict[str, list[NormalizedRecipe]]:
    groups: dict[str, list[NormalizedRecipe]] = defaultdict(list)
    for r in recipes:
        key = r.source_category or UNCATEGORIZED_KEY
        groups[key].append(r)
    return groups


def _allocate_quotas(sizes: dict[str, int], target: int) -> dict[str, int]:
    """Two-pass quota: small strata whole, rest proportional with deficit pass."""
    quotas: dict[str, int] = {}
    remaining_target = target
    remaining_pool = sum(sizes.values())

    # Pass 1: tiny strata taken whole.
    for cat, n in sizes.items():
        if n < SMALL_STRATUM_KEEP_ALL:
            quotas[cat] = n
            remaining_target -= n
            remaining_pool -= n

    # Pass 2: uncategorized cap.
    if UNCATEGORIZED_KEY in sizes and UNCATEGORIZED_KEY not in quotas:
        cap = int(UNCATEGORIZED_CAP_FRAC * target)
        n = sizes[UNCATEGORIZED_KEY]
        take = min(n, cap)
        quotas[UNCATEGORIZED_KEY] = take
        remaining_target -= take
        remaining_pool -= n

    # Pass 3: proportional over the rest.
    big = {c: n for c, n in sizes.items() if c not in quotas}
    if remaining_pool > 0 and remaining_target > 0:
        raw = {c: remaining_target * n / remaining_pool for c, n in big.items()}
        floored = {c: int(v) for c, v in raw.items()}
        # Hand out leftover by largest fractional remainder (largest-remainder
        # method — keeps total exactly equal to remaining_target).
        leftover = remaining_target - sum(floored.values())
        order = sorted(big, key=lambda c: raw[c] - floored[c], reverse=True)
        for c in order[:leftover]:
            floored[c] += 1
        # Clip to stratum size, redistribute overflow once.
        overflow = 0
        for c, q in list(floored.items()):
            if q > big[c]:
                overflow += q - big[c]
                floored[c] = big[c]
        if overflow > 0:
            room = sorted(
                ((big[c] - floored[c], c) for c in big if floored[c] < big[c]),
                reverse=True,
            )
            for free, c in room:
                if overflow == 0:
                    break
                add = min(free, overflow)
                floored[c] += add
                overflow -= add
        quotas.update(floored)

    return quotas


def _select(
    groups: dict[str, list[NormalizedRecipe]], quotas: dict[str, int]
) -> list[NormalizedRecipe]:
    selected: list[NormalizedRecipe] = []
    for cat, members in groups.items():
        q = quotas.get(cat, 0)
        if q <= 0:
            continue
        members_sorted = sorted(members, key=_completeness_key, reverse=True)
        selected.extend(members_sorted[:q])
    return selected


def run(in_dir: Path, out_dir: Path, target: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    recipes = _load_recipes(in_dir / "recipes.jsonl")
    emb = np.load(in_dir / "embeddings.npy")
    emb_ids: list[str] = json.loads((in_dir / "embedding_ids.json").read_text())
    id_to_idx = {rid: i for i, rid in enumerate(emb_ids)}
    assert emb.shape[0] == len(emb_ids), "embeddings/ids mismatch"

    groups = _group_by_category(recipes)
    sizes = {c: len(v) for c, v in groups.items()}
    quotas = _allocate_quotas(sizes, target)

    selected = _select(groups, quotas)
    random.Random(SHUFFLE_SEED).shuffle(selected)
    log.info("selected %d / %d (target %d)", len(selected), len(recipes), target)

    # Write recipes.jsonl
    with (out_dir / "recipes.jsonl").open("wb") as f:
        for r in selected:
            f.write(orjson.dumps(r.model_dump(mode="json")))
            f.write(b"\n")

    # Slice embeddings to selected order
    sel_idx = np.array([id_to_idx[r.recipe_id] for r in selected], dtype=np.int64)
    sel_emb = emb[sel_idx]
    sel_ids = [r.recipe_id for r in selected]
    np.save(out_dir / "embeddings.npy", sel_emb)
    (out_dir / "embedding_ids.json").write_text(json.dumps(sel_ids))

    stats = {
        "input": len(recipes),
        "selected": len(selected),
        "target": target,
        "strata_total": len(sizes),
        "strata_taken_whole": sum(
            1 for c, n in sizes.items() if n < SMALL_STRATUM_KEEP_ALL
        ),
        "uncategorized_cap_frac": UNCATEGORIZED_CAP_FRAC,
        "small_stratum_keep_all": SMALL_STRATUM_KEEP_ALL,
        "per_stratum": {
            c: {"available": sizes[c], "selected": quotas.get(c, 0)}
            for c in sorted(sizes, key=lambda x: -sizes[x])
        },
    }
    (out_dir / "stats.json").write_bytes(
        orjson.dumps(stats, option=orjson.OPT_INDENT_2)
    )
    log.info("sampling done: %d strata, %d selected", len(sizes), len(selected))
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in", dest="in_dir", type=Path, default=Path("data/recipes_deduped")
    )
    parser.add_argument(
        "--out", dest="out_dir", type=Path, default=Path("data/recipes_sampled")
    )
    parser.add_argument("--target", type=int, default=7000)
    args = parser.parse_args()
    run(args.in_dir, args.out_dir, args.target)


if __name__ == "__main__":
    main()
