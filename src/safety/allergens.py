"""Canonical allergen lexicon and detectors (EU top-14 derived, 9 families).

Two detectors with different inputs:
  - `detect_allergens(ingredients_raw)` — offline, runs on raw ingredient
    strings during normalization. Drives Qdrant payload, hard filter, safety.
  - `find_allergens_in_text(text, allergens)` — online, runs on the agent's
    final AIMessage body. Catches cases where the LLM synthesised a recipe
    not in the index or paraphrased ingredients past the retrieval filter.

Both share `ALLERGEN_PATTERNS` — one canonical vocabulary.

Negation awareness (online only): phrases like "без молока" / "замени сыр"
must not trip the leak detector. A small regex scans a 20-char window left
of each match for negation stems (без / не / исключ / замен / вместо / убери
/ избегай).
"""

from __future__ import annotations

import re

from src.models.enums import AllergenTag

# ----------------------------------------------------------------------------
# Canonical patterns (raw ingredient text, broad coverage by stem)
# ----------------------------------------------------------------------------

ALLERGEN_PATTERNS: dict[AllergenTag, re.Pattern[str]] = {
    "gluten": re.compile(
        r"\b(?:"
        r"мук[аиуеоы]|пшениц|пшенич|ржан[аоые]|ячмен|манк|полб|спельт"
        r"|макарон|спагетт|лапш|вермишел|лаваш|пит[ауеы]\b|тортиль"
        r"|хлеб|батон|булк|багет|сухар|панир|гренк|круасс?ан|рогалик"
        r"|печень[её]|пряник|кекс|бисквит|тесто|дрожж|опар"
        r"|кускус|кус-кус|булгур|фрик[еа]\b"
        r")",
        re.I | re.U,
    ),
    "dairy": re.compile(
        r"\b(?:"
        r"молок|молочн|молочк|кисломолочн"
        r"|сливк|сливочн"
        r"|сыр\b|сыр[аеоуы]\b|сыров|сырам|сырах|сырн"
        r"|твор[оаиу]г|творож"
        r"|йогурт|кефир|ряженк|варенец|простокваш|сметан|айран|каймак|тан\b"
        r"|сгущ[её]нк|сгущ"
        r"|моцарелл|маскарпон|рикотт|пармезан|чеддер|бри\b|камамбер"
        r"|фет[аы]\b|фете\b|брынз|пармез|грюйер|эмменталь|горгонзол"
        r"|гхи\b|панир\s+\(сыр|курт\b|ласси"
        r"|казеин|сыворотк|лактоз"  # hidden dairy derivatives
        r")",
        re.I | re.U,
    ),
    "eggs": re.compile(
        r"\b(?:"
        r"яйц[оаеу]|яиц|яич|яичниц"
        r"|желт(?:ок|ка|ки|ков|кам|ках)"
        r"|меланж"
        r")",
        re.I | re.U,
    ),
    "nuts": re.compile(
        r"\b(?:"
        r"оре[ха]|орехи|орехов|ореш|орешк"
        r"|фундук|миндал|кешью|пекан|фисташ|макадами|бразильск\w+\s+орех"
        r"|грецк\w+\s+орех|лещин|пралине|марципан|нутелл"
        r")",
        re.I | re.U,
    ),
    "peanuts": re.compile(
        r"\bараxис|\bарахис|\barachis|\bпинат",
        re.I | re.U,
    ),
    "fish": re.compile(
        r"\b(?:"
        r"рыб[аыуео]|рыбн|форель|лосос|сёмг|семг|сельд|селёдк|селедк"
        r"|тунц[ауе]|тунец|треск|пикш|сайд|минта|хек\b|хека\b"
        r"|карп|щук|судак|сом\b|сома\b|осетр|стерлядь|кижуч|нерк|горбуш|кет[аыу]\b"
        r"|анчоус|сардин|шпрот|килька|мойв|скумбри|камбал|палтус|зубатк"
        r"|икр[аы]\s+(?:красн|чёрн|черн|щук|трес|лосос|форел|кет)"
        r")",
        re.I | re.U,
    ),
    "shellfish": re.compile(
        r"\b(?:"
        r"креветк|кревет|омар|лангуст|краб[аыоу]?\b|крабов"
        r"|мидии|мидий|устриц|кальмар|осьминог|каракатиц|гребешк"
        r"|лангустин|раков\s+шейк|раки\b|лобстер|морепродукт"
        r")",
        re.I | re.U,
    ),
    "soy": re.compile(
        r"\b(?:"
        r"со[ия]\b|соевый|соева|соево|соевую|соевой|соевом|соевых|соевые"
        r"|тофу|темпе\b|мисо\b|эдамаме|натто"
        r"|соус\s+соевый|соевый\s+соус"
        r")",
        re.I | re.U,
    ),
    "sesame": re.compile(
        r"\b(?:кунжут|сезам|тхин[аы]|тахин[аы])",
        re.I | re.U,
    ),
}


# ----------------------------------------------------------------------------
# Offline detector — called during normalization per recipe
# ----------------------------------------------------------------------------


def detect_allergens(ingredients_raw: list[str]) -> list[AllergenTag]:
    """Return sorted list of allergen families present in the ingredient text."""
    text = " ".join(ingredients_raw)
    present: list[AllergenTag] = []
    for tag, pat in ALLERGEN_PATTERNS.items():
        if pat.search(text):
            present.append(tag)
    return present


# ----------------------------------------------------------------------------
# Online detector — called after the agent emits a final answer
# ----------------------------------------------------------------------------

_NEGATION_RE = re.compile(
    r"(?:без|не\s|исключ|замен|вместо|убер[иь]|избега)",
    re.I | re.U,
)

_NEGATION_WINDOW_CHARS = 20


def find_allergens_in_text(
    text: str,
    allergens: list[AllergenTag],
    ignore_negations: bool = True,
) -> list[AllergenTag]:
    """Scan free-form text for mentions of the given allergens.

    Used by the finalize node to catch leaks where the agent produced a
    recipe outside the retrieval filter (hallucinated, substituted, or
    web-sourced). Each allergen pattern is run against the text; matches
    that fall inside a negation phrase ("без молока") are ignored.

    Returns the subset of `allergens` that have at least one non-negated
    mention.
    """
    if not text or not allergens:
        return []
    found: list[AllergenTag] = []
    for tag in allergens:
        pat = ALLERGEN_PATTERNS.get(tag)
        if pat is None:
            continue
        for m in pat.finditer(text):
            if ignore_negations:
                left = text[max(0, m.start() - _NEGATION_WINDOW_CHARS) : m.start()]
                if _NEGATION_RE.search(left):
                    continue
            found.append(tag)
            break
    return found
