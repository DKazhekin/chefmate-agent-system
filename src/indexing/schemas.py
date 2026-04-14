"""Pydantic schemas for the indexing pipeline.

Three layers: RawRecipe (scraped) → NormalizedRecipe (parsed/canonical) →
IndexedRecipe (LLM-enriched). Spec: docs/specs/data-collection.md §2.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from src.models.enums import AllergenTag, ClassifierEquipmentTag, DietaryTag

# Re-export for historical import paths; canonical home is src.models.enums.
__all__ = [
    "AllergenTag",
    "Ingredient",
    "IndexedRecipe",
    "NormalizedRecipe",
    "RawRecipe",
]


class RawRecipe(BaseModel):
    """Raw recipe as returned by a source-specific scraper. No normalization."""

    recipe_id: str = Field(description="sha1(source_domain + source_path)")
    source_domain: str
    source_url: str
    scraped_at: datetime

    title: str
    description: str | None = None
    ingredients_raw: list[str] = Field(default_factory=list)
    steps_raw: list[str] = Field(default_factory=list)

    servings: int | None = None
    cook_time_min: int | None = None
    prep_time_min: int | None = None
    image_url: str | None = None
    source_category: str | None = None
    nutrition: dict | None = None
    rating: float | None = None


class Ingredient(BaseModel):
    """Parsed ingredient line."""

    name: str = Field(description="Canonicalized Russian name, lower case")
    quantity: float | None = None
    unit: str | None = Field(
        default=None,
        description="One of: г, мл, шт, ч.л., ст.л., стакан, щепотка, по_вкусу",
    )
    raw: str = Field(description="Original line from source for traceability")
    optional: bool = False


class NormalizedRecipe(BaseModel):
    """Layer 1: deterministic normalization. No LLM calls."""

    recipe_id: str
    source_domain: str
    source_url: str
    scraped_at: datetime

    title: str
    title_normalized: str
    description: str | None = None
    ingredients: list[Ingredient]
    steps: list[str]

    servings: int | None = None
    cook_time_min: int | None = None
    prep_time_min: int | None = None
    image_url: str | None = None
    source_category: str | None = None
    rating: float | None = None

    allergens: list[AllergenTag] = Field(
        default_factory=list,
        description=(
            "Present allergen families detected via regex over ingredient text. "
            "Absence from the list means the family is safe by pattern coverage."
        ),
    )


class IndexedRecipe(NormalizedRecipe):
    """Layer 2: LLM-enriched classification. Allergens inherited from parent."""

    cuisine: str = Field(description="e.g. русская, итальянская, азиатская")
    dish_type: str = Field(description="e.g. основное, суп, салат, десерт, выпечка")
    dietary_tags: list[DietaryTag] = Field(
        default_factory=list,
        description="Closed vocab from src.models.enums.DietaryTag.",
    )
    equipment: list[ClassifierEquipmentTag] = Field(
        default_factory=list,
        description="Closed vocab from src.models.enums.ClassifierEquipmentTag "
        "(EquipmentTag + 'none' for no-cook recipes).",
    )
    difficulty: str = Field(default="medium", description="easy, medium, hard")
