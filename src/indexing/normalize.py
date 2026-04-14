"""Normalize RawRecipe → NormalizedRecipe + derive allergens (deterministic).

Two quality gates (recipes failing either are written to rejected.jsonl):
  Gate 1 (structural): ≥3 ingredients, ≥2 steps, has cook/prep time, title.
  Gate 2 (parseability): ≥90% of ingredient strings parse to a non-empty name.

Allergen detection is delegated to `src.safety.allergens` — one canonical
vocabulary shared with the online finalize node.

Usage:
    python -m src.indexing.normalize \\
        --in data/recipes_raw \\
        --out data/recipes_normalized

Spec: docs/specs/data-collection.md §2, §4.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import Counter
from pathlib import Path

import orjson
from pydantic import ValidationError
from tqdm import tqdm

from src.indexing.schemas import (
    Ingredient,
    NormalizedRecipe,
    RawRecipe,
)
from src.safety.allergens import detect_allergens

log = logging.getLogger(__name__)

PARSE_RATE_THRESHOLD = 0.9
MIN_INGREDIENTS = 3
MIN_STEPS = 2

# ----------------------------------------------------------------------------
# Units
# ----------------------------------------------------------------------------

# alias (lowercased, dot-stripped where ambiguous) → canonical unit
UNIT_ALIASES: dict[str, str] = {
    # weight
    "г": "г",
    "гр": "г",
    "грамм": "г",
    "грамма": "г",
    "граммов": "г",
    "кг": "кг",
    "килограмм": "кг",
    "килограмма": "кг",
    "килограммов": "кг",
    # volume
    "мл": "мл",
    "миллилитр": "мл",
    "миллилитра": "мл",
    "миллилитров": "мл",
    "л": "л",
    "литр": "л",
    "литра": "л",
    "литров": "л",
    # count
    "шт": "шт",
    "штук": "шт",
    "штука": "шт",
    "штуки": "шт",
    "штучка": "шт",
    # spoons
    "ст.л.": "ст.л.",
    "ст.л": "ст.л.",
    "стл": "ст.л.",
    "ст. л.": "ст.л.",
    "ст. л": "ст.л.",
    "ст ложка": "ст.л.",
    "ст ложки": "ст.л.",
    "ст ложек": "ст.л.",
    "столовая ложка": "ст.л.",
    "столовые ложки": "ст.л.",
    "столовых ложек": "ст.л.",
    "столовой ложки": "ст.л.",
    "ч.л.": "ч.л.",
    "ч.л": "ч.л.",
    "чл": "ч.л.",
    "ч. л.": "ч.л.",
    "ч. л": "ч.л.",
    "чайная ложка": "ч.л.",
    "чайные ложки": "ч.л.",
    "чайных ложек": "ч.л.",
    "чайной ложки": "ч.л.",
    # cups & misc
    "стакан": "стакан",
    "стакана": "стакан",
    "стаканов": "стакан",
    "щепотка": "щепотка",
    "щепотки": "щепотка",
    "щепоть": "щепотка",
    "зубчик": "зубчик",
    "зубчика": "зубчик",
    "зубчиков": "зубчик",
    "пучок": "пучок",
    "пучка": "пучок",
    "пучков": "пучок",
    "долька": "долька",
    "дольки": "долька",
    "долек": "долька",
    "банка": "банка",
    "банки": "банка",
    "банок": "банка",
    "пачка": "пачка",
    "пачки": "пачка",
    "пачек": "пачка",
    "упаковка": "упаковка",
    "упаковки": "упаковка",
    "упаковок": "упаковка",
    "капля": "капля",
    "капли": "капля",
    "капель": "капля",
}

# longest aliases first → so "ст.л." beats "ст" if both were present
_UNIT_KEYS_SORTED = sorted(UNIT_ALIASES.keys(), key=lambda s: -len(s))

# ----------------------------------------------------------------------------
# Ingredient parsing
# ----------------------------------------------------------------------------

OPTIONAL_RE = re.compile(
    r"\(\s*(?:по\s*желани[юя]|опциональн\w*|не\s+обязательн\w*|по\s+вкусу)\s*\)",
    re.I,
)
PAREN_RE = re.compile(r"\([^)]*\)")
TASTE_RE = re.compile(r"\bпо\s+вкусу\b", re.I)

# qty alternatives: fraction "1/2", range "1-2", decimal "1,5" / "1.5" / "100"
QTY_RE = re.compile(
    r"(?P<frac_n>\d+)\s*/\s*(?P<frac_d>\d+)"
    r"|(?P<rng_a>\d+(?:[.,]\d+)?)\s*[-–]\s*(?P<rng_b>\d+(?:[.,]\d+)?)"
    r"|(?P<plain>\d+(?:[.,]\d+)?)"
)


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def _extract_unit(text: str) -> tuple[str | None, int]:
    """Return (canonical unit, length consumed in chars) or (None, 0)."""
    s = text.lstrip()
    leading_skip = len(text) - len(s)
    s_lower = s.lower()
    for alias in _UNIT_KEYS_SORTED:
        if s_lower.startswith(alias):
            # next char must be a word boundary
            tail_idx = len(alias)
            if tail_idx == len(s_lower) or not s_lower[tail_idx].isalnum():
                return UNIT_ALIASES[alias], leading_skip + tail_idx
    return None, 0


def parse_ingredient(raw: str) -> Ingredient | None:
    """Parse a single ingredient line. Returns None if no name can be extracted."""
    original = raw.strip()
    if not original:
        return None

    s = original.lower()

    # optional flag
    optional = bool(OPTIONAL_RE.search(s))

    # strip all parenthetical notes (after detecting optional)
    s = PAREN_RE.sub(" ", s)
    # normalize separators
    s = re.sub(r"[—–~]", "-", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:")

    if not s:
        return None

    # "по вкусу" → unit marker, no quantity
    if TASTE_RE.search(s):
        name = TASTE_RE.sub("", s).strip(" -,.;:")
        if not name:
            return None
        return Ingredient(
            name=name, quantity=None, unit="по_вкусу", raw=original, optional=optional
        )

    # find first quantity occurrence
    m = QTY_RE.search(s)
    if not m:
        # no number → treat whole string as name
        name = s.strip(" -,.;:")
        return Ingredient(name=name, raw=original, optional=optional) if name else None

    if m.group("frac_n") and m.group("frac_d"):
        denom = float(m.group("frac_d"))
        qty: float | None = float(m.group("frac_n")) / denom if denom != 0 else None
    elif m.group("rng_a") and m.group("rng_b"):
        qty = (_to_float(m.group("rng_a")) + _to_float(m.group("rng_b"))) / 2
    elif m.group("plain"):
        qty = _to_float(m.group("plain"))
    else:
        qty = None

    before = s[: m.start()].strip(" -,.;:")
    after = s[m.end() :]

    # unit search immediately after the number
    unit, consumed = _extract_unit(after)
    name_tail = after[consumed:].strip(" -,.;:")

    name_parts = [p for p in (before, name_tail) if p]
    name = " ".join(name_parts).strip(" -,.;:")

    if not name:
        return None
    return Ingredient(
        name=name, quantity=qty, unit=unit, raw=original, optional=optional
    )


# ----------------------------------------------------------------------------
# Recipe-level normalization
# ----------------------------------------------------------------------------


HTML_TAG_RE = re.compile(r"<[^>]+>")
PARAGRAPH_SPLIT_RE = re.compile(r"(?:\r?\n\s*){2,}|\r?\n(?=\d+[.)]\s)")


def _normalize_title(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _clean_step(text: str) -> str:
    """Strip HTML tags and collapse whitespace within a single step."""
    s = HTML_TAG_RE.sub("", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _split_steps(steps_raw: list[str]) -> list[str]:
    """Explode each raw step on paragraph breaks, clean HTML, drop empties."""
    out: list[str] = []
    for item in steps_raw:
        if not item or not item.strip():
            continue
        for para in PARAGRAPH_SPLIT_RE.split(item):
            cleaned = _clean_step(para)
            if cleaned:
                out.append(cleaned)
    return out


def normalize_recipe(
    raw: RawRecipe,
) -> tuple[NormalizedRecipe | None, str | None]:
    """Return (normalized, None) on success or (None, rejection_reason)."""
    title = raw.title.strip()
    if not title:
        return None, "structural:empty_title"

    if len(raw.ingredients_raw) < MIN_INGREDIENTS:
        return None, "structural:few_ingredients"

    steps_clean = _split_steps(raw.steps_raw)
    if len(steps_clean) < MIN_STEPS:
        return None, "structural:few_steps"

    if not raw.cook_time_min and not raw.prep_time_min:
        return None, "structural:no_time"

    parsed = [parse_ingredient(s) for s in raw.ingredients_raw]
    ok = [p for p in parsed if p is not None]
    parse_rate = len(ok) / len(parsed)
    if parse_rate < PARSE_RATE_THRESHOLD:
        return None, "parseability:low_rate"

    allergens = detect_allergens(raw.ingredients_raw)

    try:
        norm = NormalizedRecipe(
            recipe_id=raw.recipe_id,
            source_domain=raw.source_domain,
            source_url=raw.source_url,
            scraped_at=raw.scraped_at,
            title=title,
            title_normalized=_normalize_title(title),
            description=raw.description,
            ingredients=ok,
            steps=steps_clean,
            servings=raw.servings,
            cook_time_min=raw.cook_time_min,
            prep_time_min=raw.prep_time_min,
            image_url=raw.image_url,
            source_category=raw.source_category,
            rating=raw.rating,
            allergens=allergens,
        )
    except ValidationError as e:
        log.warning("validation failed for %s: %s", raw.recipe_id, e)
        return None, "validation_error"
    return norm, None


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------


def iter_raw_recipes(in_dir: Path):
    """Yield (source_file, RawRecipe) pairs from every *.jsonl in in_dir."""
    for path in sorted(in_dir.glob("*.jsonl")):
        with path.open("rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = orjson.loads(line)
                    yield path.name, RawRecipe.model_validate(obj)
                except (orjson.JSONDecodeError, ValidationError) as e:
                    log.warning("skip bad line in %s: %s", path.name, e)


def run(in_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "recipes.jsonl"
    rej_path = out_dir / "rejected.jsonl"

    seen_ids: set[str] = set()
    reasons: Counter[str] = Counter()
    allergen_counts: Counter[str] = Counter()
    n_in = n_out = n_dup = 0

    with out_path.open("wb") as out_f, rej_path.open("wb") as rej_f:
        for src, raw in tqdm(iter_raw_recipes(in_dir), desc="normalize"):
            n_in += 1
            if raw.recipe_id in seen_ids:
                n_dup += 1
                continue
            seen_ids.add(raw.recipe_id)

            norm, reason = normalize_recipe(raw)
            if norm is None:
                reasons[reason or "unknown"] += 1
                rej_f.write(
                    orjson.dumps(
                        {
                            "recipe_id": raw.recipe_id,
                            "source_url": raw.source_url,
                            "title": raw.title,
                            "reason": reason,
                            "source_file": src,
                        }
                    )
                )
                rej_f.write(b"\n")
                continue

            for tag in norm.allergens:
                allergen_counts[tag] += 1
            out_f.write(orjson.dumps(norm.model_dump(mode="json")))
            out_f.write(b"\n")
            n_out += 1

    stats = {
        "in": n_in,
        "out": n_out,
        "rejected": n_in - n_out - n_dup,
        "duplicates_in_input": n_dup,
        "rejection_reasons": dict(reasons.most_common()),
        "allergen_distribution": dict(allergen_counts.most_common()),
    }
    log.info("normalize stats: %s", orjson.dumps(stats).decode())
    (out_dir / "stats.json").write_bytes(
        orjson.dumps(stats, option=orjson.OPT_INDENT_2)
    )
    return stats


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--in", dest="in_dir", type=Path, default=Path("data/recipes_raw")
    )
    parser.add_argument(
        "--out", dest="out_dir", type=Path, default=Path("data/recipes_normalized")
    )
    args = parser.parse_args()
    run(args.in_dir, args.out_dir)


if __name__ == "__main__":
    main()
