"""Canonical closed vocabularies shared by UserCard, retrieval filter,
offline classifier and Qdrant payload.

Single source of truth — change a value here, all consumers move together.
Without this, the classifier's LLM could emit a tag that UserCard rejects
but Qdrant happily stores (silent hard-filter miss at query time).

`EquipmentTag` drives both the user-facing equipment selection and the
retrieval `must_not` filter. The classifier additionally accepts
`"none"` for cold dishes / no-cook recipes (`ClassifierEquipmentTag`);
we never expose `"none"` to the UserCard because a user does not
"own" the absence of equipment.

Runtime tuples (`EQUIPMENT_VOCAB`, `DIETARY_VOCAB`) are derived via
`typing.get_args` so there is no duplication between the type and the
tuple used for filter construction.
"""

from __future__ import annotations

from typing import Literal, get_args

AllergenTag = Literal[
    "gluten",
    "dairy",
    "eggs",
    "nuts",
    "peanuts",
    "fish",
    "shellfish",
    "soy",
    "sesame",
]

EquipmentTag = Literal[
    "oven",
    "stove",
    "multicooker",
    "blender",
    "mixer",
    "grill",
    "microwave",
    "deep_fryer",
]

DietaryTag = Literal[
    "vegan",
    "vegetarian",
    "gluten_free",
    "lactose_free",
    "low_carb",
    "halal",
    "kosher",
    "pescatarian",
]

# Runtime tuples for vocab-driven code (Qdrant filters, iteration, tests).
ALLERGEN_VOCAB: tuple[str, ...] = get_args(AllergenTag)
EQUIPMENT_VOCAB: tuple[str, ...] = get_args(EquipmentTag)
DIETARY_VOCAB: tuple[str, ...] = get_args(DietaryTag)

# Classifier LLM is also allowed to emit "none" for no-cook recipes.
# Flat `Literal[...]` (not Union) keeps the JSON schema a single enum,
# which is what OpenAI Structured Outputs expects.
ClassifierEquipmentTag = Literal[*EQUIPMENT_VOCAB, "none"]
