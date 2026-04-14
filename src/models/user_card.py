"""UserCard — structured user profile collected over a multi-turn dialogue.

Field descriptions are intentionally user-facing (Russian): they are
serialised into the JSON schema that the LLM sees inside the
`update_user_card` tool, and drive what the agent decides to save.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.models.enums import AllergenTag, DietaryTag, EquipmentTag


class HealthRestrictions(BaseModel):
    """Ограничения по здоровью и диете. Заполняй, если пользователь упомянул."""

    allergens_excluded: list[AllergenTag] = Field(
        default_factory=list,
        description=(
            "Аллергены, которые нельзя есть. Фиксированный словарь из 9 "
            "семей: gluten, dairy, eggs, nuts, peanuts, fish, shellfish, "
            "soy, sesame. Используется в hard-filter — рецепты с этими "
            "аллергенами не попадут в выдачу."
        ),
    )
    dietary_required: list[DietaryTag] = Field(
        default_factory=list,
        description=(
            "Диетические стили, которые ДОЛЖНЫ соблюдаться. Фиксированный "
            "словарь из 8: vegan, vegetarian, gluten_free, lactose_free, "
            "low_carb, halal, kosher, pescatarian. Используется как "
            "сигнал для ранжирования + неявно расширяет список "
            "запрещённых аллергенов (vegan → исключаются dairy/eggs/fish/"
            "shellfish автоматически)."
        ),
    )


class CookingCapacity(BaseModel):
    """Ограничения по времени и доступной технике."""

    max_time_min: int | None = Field(
        default=None,
        ge=5,
        le=1440,
        description=(
            "Максимум минут на приготовление (5..1440, т.е. до 24 часов — "
            "под slow-cooking, маринование, ферментацию). Используется как "
            "hard-filter: рецепты дольше этого значения отсекаются. Если "
            "пользователь не сказал — оставь None."
        ),
    )
    available_equipment: list[EquipmentTag] | None = Field(
        default=None,
        description=(
            "Доступная техника. Фиксированный словарь: oven, stove, "
            "multicooker, blender, mixer, grill, microwave, deep_fryer. "
            "None = пользователь не сказал; [] = совсем нет техники. "
            "Используется как hard-filter: рецепты, требующие технику, "
            "которой нет, отсекаются."
        ),
    )


class UserCard(BaseModel):
    """Карточка пользователя. Заполняется через update_user_card, читается в
    каждом системном промпте. Любая релевантная информация из сообщения —
    в карточку ДО следующего search_recipes."""

    health_restrictions: HealthRestrictions = Field(
        default_factory=HealthRestrictions,
        description="Аллергены и диетические стили пользователя.",
    )
    cooking_capacity: CookingCapacity = Field(
        default_factory=CookingCapacity,
        description="Ограничения по времени и технике.",
    )
    servings: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description=(
            "Число порций на сколько человек готовим. Сохраняй, только "
            "если пользователь сказал явно ('на двоих', '4 порции'). "
            "'Готовлю для семьи' — не сохраняй, уточни."
        ),
    )
    available_ingredients: list[str] = Field(
        default_factory=list,
        description=(
            "Ингредиенты, которые есть у пользователя дома. Свободный "
            "список (не enum), названиями на русском в начальной форме "
            "('курица', 'рис', 'лук'). Используется в bi-encoder query и "
            "для shopping list (что докупить)."
        ),
    )
    shopping_willingness: bool | None = Field(
        default=None,
        description=(
            "Готов ли пользователь докупить недостающее. true — можно "
            "предлагать рецепты с покупкой ингредиентов и собирать "
            "shopping list. false — только из имеющегося, недостающее "
            "заменяем. None — не знаем, лучше уточнить."
        ),
    )
    meal_context: str | None = Field(
        default=None,
        description=(
            "Контекст приёма пищи одной фразой — 'ужин для гостей', "
            "'обед на работу', 'перекус для ребёнка'. Сохраняй если "
            "пользователь упомянул повод."
        ),
    )
    cuisine_preferences: list[str] = Field(
        default_factory=list,
        description=(
            "Любимые кухни пользователя. Свободный список строк на "
            "русском ('азиатская', 'итальянская', 'кавказская'). "
            "Сохраняй сразу, как только услышал: 'хочу что-нибудь "
            "азиатского' → ['азиатская']. Используется в cross-encoder "
            "query для ранжирования."
        ),
    )
    preferences: list[str] = Field(
        default_factory=list,
        description=(
            "Freeform предпочтения: любимые и нелюбимые ингредиенты, "
            "вкусовые пожелания, стиль готовки. Примеры: 'острое', "
            "'не ест грибы', 'без варёного лука', 'любит хрустящее', "
            "'не любит жирное'. Сохраняй каждое упоминание — влияет "
            "на ранжирование и адаптацию рецепта."
        ),
    )
    dialogue_summary: str | None = Field(
        default=None,
        description=(
            "Краткая сводка диалога для длинных сессий. Обновляй при "
            "смене темы или каждые 6+ turns, чтобы не держать всю "
            "историю в контексте."
        ),
    )
    rejected_recipe_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Список recipe_id, которые пользователь уже отверг в этой "
            "сессии. Добавляй, когда пользователь говорит 'первый не "
            "нравится' или 'предложи другой'. Эти рецепты исключаются "
            "из выдачи search_recipes через hard-filter."
        ),
    )
    selected_recipe_id: str | None = Field(
        default=None,
        description=(
            "recipe_id рецепта, который пользователь выбрал. Ставь, "
            "когда пользователь говорит 'беру второй' / 'готовлю этот'. "
            "Используется UI и для follow-up ответов (доп. вопросы "
            "по выбранному рецепту)."
        ),
    )

    def to_hard_filter(self):
        """Project user card into a retrieval HardFilter.

        Imported lazily to avoid pulling Qdrant/torch from this module.
        """
        from src.retrieval.pipeline import HardFilter

        return HardFilter(
            max_cook_time_min=self.cooking_capacity.max_time_min,
            available_equipment=(
                list(self.cooking_capacity.available_equipment)
                if self.cooking_capacity.available_equipment is not None
                else None
            ),
            allergens_excluded=list(self.health_restrictions.allergens_excluded),
            dietary_required=list(self.health_restrictions.dietary_required),
            exclude_recipe_ids=list(self.rejected_recipe_ids),
        )

    def render_for_prompt(self) -> str:
        """Compact human-readable serialization for system-prompt injection."""
        lines = ["## Текущая UserCard"]
        hr = self.health_restrictions
        if hr.allergens_excluded:
            lines.append(f"- Аллергены (исключить): {', '.join(hr.allergens_excluded)}")
        if hr.dietary_required:
            lines.append(f"- Диета (обязательно): {', '.join(hr.dietary_required)}")
        cc = self.cooking_capacity
        if cc.max_time_min is not None:
            lines.append(f"- Макс. время готовки: {cc.max_time_min} мин")
        if cc.available_equipment is not None:
            eq = ", ".join(cc.available_equipment) or "(ничего)"
            lines.append(f"- Доступная техника: {eq}")
        if self.servings is not None:
            lines.append(f"- Порций: {self.servings}")
        if self.available_ingredients:
            lines.append(
                f"- Имеющиеся ингредиенты: {', '.join(self.available_ingredients)}"
            )
        if self.meal_context:
            lines.append(f"- Контекст приёма пищи: {self.meal_context}")
        if self.shopping_willingness is not None:
            lines.append(
                f"- Готов докупать: {'да' if self.shopping_willingness else 'нет'}"
            )
        if self.cuisine_preferences:
            lines.append(
                f"- Предпочтения по кухням: {', '.join(self.cuisine_preferences)}"
            )
        if self.preferences:
            lines.append(f"- Прочее: {', '.join(self.preferences)}")
        if self.rejected_recipe_ids:
            lines.append(
                f"- Отвергнутые рецепты: {', '.join(self.rejected_recipe_ids)}"
            )
        if self.selected_recipe_id:
            lines.append(f"- Выбранный рецепт: {self.selected_recipe_id}")
        if self.dialogue_summary:
            lines.append(f"- Сводка диалога: {self.dialogue_summary}")
        if len(lines) == 1:
            lines.append("(пустая, ничего ещё не известно)")
        return "\n".join(lines)
