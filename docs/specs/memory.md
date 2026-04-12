# Memory & State Spec

**Модуль:** `src/chefmate/orchestrator/state.py`
**Назначение:** описать модель памяти агента — какие уровни памяти существуют, что в них хранится, как формируется контекст LLM и какой context budget.

---

## 1. Уровни памяти

| Уровень | Срок жизни | Хранилище | Содержимое |
|---|---|---|---|
| **Turn** | Один вызов LLM | Локальная переменная внутри `agent_node` | Прочитанный UserCard snapshot, текущее сообщение, tool-call стек |
| **Session** | Время сессии Streamlit | `AgentState` в памяти процесса | Полная история messages, UserCard, cost и step accumulators |
| **Long-term** | ❌ (PoC) | — | **Не реализуется в PoC.** Future Work — Postgres с persistent user profile |

**Обоснование:** Session-only memory достаточно для PoC и снимает приватно-правовые вопросы (не храним health data за пределами сессии). Long-term — отдельная архитектурная задача.

---

## 2. AgentState (session-level)

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_card: UserCard
    cost_accumulator: float       # USD
    step_count: int
    web_search_calls: int
    session_id: str               # для Langfuse trace grouping
```

### Инициализация
```python
initial_state = AgentState(
    messages=[SystemMessage(content=SYSTEM_PROMPT)],
    user_card=UserCard.empty(),
    cost_accumulator=0.0,
    step_count=0,
    web_search_calls=0,
    session_id=uuid4().hex,
)
```

### Инвариант
- `messages[0]` — всегда `SystemMessage` с инструкциями агента
- `user_card` — единственный источник правды о пользователе; никаких копий в messages или других полях
- `cost_accumulator` — инкрементируется ТОЛЬКО в `agent_node` после LLM call (tools не трекают cost в state, но логируют отдельно)

---

## 3. UserCard (полная схема)

```python
from enum import Enum
from pydantic import BaseModel, Field

class DietaryStyle(str, Enum):
    none = "none"
    vegetarian = "vegetarian"
    vegan = "vegan"
    gluten_free = "gluten_free"
    keto = "keto"
    low_carb = "low_carb"

class Allergen(str, Enum):
    gluten = "gluten"
    dairy = "dairy"
    eggs = "eggs"
    nuts = "nuts"
    peanuts = "peanuts"
    soy = "soy"
    fish = "fish"
    shellfish = "shellfish"

class Equipment(str, Enum):
    skillet = "skillet"
    oven = "oven"
    slow_cooker = "slow_cooker"
    blender = "blender"
    grill = "grill"
    microwave = "microwave"
    steamer = "steamer"
    no_equipment = "no_equipment"

class MealContext(str, Enum):
    breakfast = "breakfast"
    lunch = "lunch"
    dinner = "dinner"
    snack = "snack"
    any = "any"

class SkillLevel(str, Enum):
    beginner = "beginner"
    intermediate = "intermediate"
    advanced = "advanced"

# ── Вложенные секции ───────────────────────────────────────────
class HealthRestrictions(BaseModel):
    allergens: list[Allergen] = Field(default_factory=list)
    notes: str | None = None          # свободный текст, напр. "низкий натрий"

class CookingCapacity(BaseModel):
    time_min: int | None = Field(default=None, ge=5, le=300)
    equipment: list[Equipment] = Field(default_factory=list)
    skill_level: SkillLevel = SkillLevel.intermediate

class ShoppingPreferences(BaseModel):
    willing_to_buy: bool = True
    budget_note: str | None = None    # "минимум докупок", "не против сходить за парой вещей"

class TastePreferences(BaseModel):
    cuisines_liked: list[str] = Field(default_factory=list)
    cuisines_disliked: list[str] = Field(default_factory=list)
    spice_level: str | None = None    # mild/medium/hot
    textures_disliked: list[str] = Field(default_factory=list)
    avoid_ingredients: list[str] = Field(default_factory=list)

class DialogueContext(BaseModel):
    rejected_recipe_ids: list[str] = Field(default_factory=list)
    selected_recipe_id: str | None = None
    turns: int = 0                    # кол-во пользовательских сообщений в сессии

# ── Корень ─────────────────────────────────────────────────────
class UserCard(BaseModel):
    # MUST-ASK (без них search_recipes не вызывается)
    health: HealthRestrictions = Field(default_factory=HealthRestrictions)
    cooking: CookingCapacity = Field(default_factory=CookingCapacity)
    servings: int | None = Field(default=None, ge=1, le=20)
    available_ingredients: list[str] = Field(default_factory=list)

    # SHOULD-ASK (запрашиваются по ходу диалога, если контекст требует)
    dietary_style: DietaryStyle | None = None
    meal_context: MealContext | None = None
    shopping: ShoppingPreferences = Field(default_factory=ShoppingPreferences)

    # AUTO (накапливается неявно)
    preferences: TastePreferences = Field(default_factory=TastePreferences)
    dialogue: DialogueContext = Field(default_factory=DialogueContext)

    @classmethod
    def empty(cls) -> "UserCard":
        return cls()

    def missing_must_ask(self) -> list[str]:
        missing = []
        if not self.health.allergens and self.health.notes is None:
            # health может быть "никаких" — это тоже ответ
            missing.append("health")
        if self.cooking.time_min is None:
            missing.append("cooking_time")
        if not self.cooking.equipment:
            missing.append("equipment")
        if self.servings is None:
            missing.append("servings")
        if not self.available_ingredients:
            missing.append("ingredients")
        return missing
```

---

## 4. Стратификация полей: MUST-ASK / SHOULD-ASK / AUTO

| Категория | Поля | Политика сбора |
|---|---|---|
| **MUST-ASK** | `health`, `cooking.time_min`, `cooking.equipment`, `servings`, `available_ingredients` | Агент обязан спросить до первого `search_recipes`. Если пропущены — блокирует retrieval |
| **SHOULD-ASK** | `dietary_style`, `meal_context`, `shopping.willing_to_buy` | Агент задаёт, только если контекст оправдан (пользователь сказал «диета» — спросить конкретно; сказал «ужин» — meal_context уже заполнен) |
| **AUTO** | `preferences.*`, `dialogue.*` | Извлекаются LLM-ом неявно из фраз пользователя и сохраняются через `update_user_card` |

**Почему:** если спрашивать всё сразу, пользователь уйдёт. MUST-ASK это ядро безопасности и релевантности. SHOULD-ASK — опциональные тюны. AUTO — фон, собирается «между делом».

**Как спрашивать:** агент задаёт **batches of 2–4 вопроса** вежливым тоном, не анкета по одному вопросу.

---

## 5. Контекст LLM (per agent_node call)

### Структура prompt
```
┌─────────────────────────────────────────────────────┐
│ SystemMessage                                        │  ~1200 токенов
│ - роль, стиль общения                                │
│ - описание tools                                     │
│ - политика MUST-ASK, guardrails                      │
├─────────────────────────────────────────────────────┤
│ HumanMessage / AIMessage / ToolMessage ...           │  ~1000—4000 токенов
│ (полная история диалога)                             │
├─────────────────────────────────────────────────────┤
│ [Внутри system prompt или последнего message:]       │
│ UserCard snapshot (JSON)                              │  ~300 токенов
├─────────────────────────────────────────────────────┤
│ Tool definitions (OpenAI function schema)             │  ~800 токенов
└─────────────────────────────────────────────────────┘
```

### Context budget (GPT-4o-mini, 128k context window)

| Компонент | Типичный размер | Верхний предел |
|---|---|---|
| System prompt | 1200 токенов | 1500 |
| Tool schemas | 800 токенов | 1200 |
| UserCard snapshot | 300 токенов | 500 |
| Диалог (user + agent messages) | 1500 токенов | 4000 |
| Tool results в истории | 1500 токенов | 3000 |
| **Input total (p50)** | **5300 токенов** | **10000** |
| Output (agent response) | 300 токенов | 2000 |

**Защита от раздувания:**
- Tool result `search_recipes` — возвращает только top-3 с обрезанными `instructions` (первые 500 символов в истории агента; полные — в UI)
- `web_search_cooking` — snippets truncate до 300 символов
- История messages не фильтруется в PoC (сессии коротки), но при > 20 messages вводится summarization (Future Work)

### Экономика context
- Cost per LLM call (p50): ~5300 × $0.15/1M + 300 × $0.60/1M = $0.001
- После `search_recipes` в истории появляется ~2К токенов (10 кандидатов), финальный agent call обходится ~$0.0015
- На типичный run 3–8 итераций агента: ~$0.004–0.010
- Внутренних LLM в retriever нет (rewriter и judge удалены, см. [system-design §ADR-003](../system-design.md))
- **Итого per user request: ~$0.005–0.012** (нормальный run), cost cap $0.05 даёт запас на сложные сценарии с web_search и доспросами

---

## 6. Подача UserCard в контекст LLM

**Read-доступ — через prompt injection, не через tool.** Write-доступ — только через `update_user_card` с `InjectedState` (см. [tools.md §3](tools.md#3-update_user_card)). Никакого `get_user_card` tool нет — UserCard всегда видна агенту «бесплатно».

### Паттерн: two-message split

Каждый вызов `agent_node` композирует messages так:

1. **Стабильный `SystemMessage`** — роль, политика, описание tools. Не меняется между ходами → попадает в prompt cache prefix у OpenAI (−50% input cost при hit).
2. **Динамический `SystemMessage`** — JSON-рендер текущей UserCard + список `missing_must_ask`. Меняется при каждом `update_user_card` → не кешируется, но это ~300 токенов дельта.
3. **История диалога** — `HumanMessage` / `AIMessage` / `ToolMessage` без модификаций.

````python
def compose_messages(
    base_prompt: str,
    card: UserCard,
    history: list[BaseMessage],
) -> list[BaseMessage]:
    card_block = (
        "## Текущая карточка пользователя (UserCard)\n"
        f"```json\n{card.model_dump_json(indent=2, exclude_defaults=False)}\n```\n\n"
        f"## Незаполненные MUST-ASK поля\n{card.missing_must_ask() or 'нет — можно искать рецепты'}"
    )
    return [
        SystemMessage(content=base_prompt),   # stable → cacheable prefix
        SystemMessage(content=card_block),    # dynamic UserCard snapshot
        *history,                             # dialog messages
    ]
````

### Почему не единый system prompt

Конкатенация `base_prompt + card` в одно сообщение ломает prompt cache: любое изменение карты инвалидирует весь префикс. Two-message split сохраняет кеш на стабильной части, которая обычно >1200 токенов (минимум для OpenAI cache = 1024).

### Почему не tool `get_user_card`

- Read нужен **каждый** agent-шаг → tool call каждый ход = лишние 200–400ms и лишний оборот через `ToolNode`.
- Инжекция гарантирует, что LLM **не забудет** проверить карту (tool можно и не вызвать).
- Единственный источник правды, никакой двойственности.

### Почему не XML-теги

Для GPT-4o-mini JSON/markdown ≈ эквивалентны XML по attention. XML рекомендуется для Claude 4+. Если в будущем перейдём на Claude — обернуть `card_block` в `<user_card>...</user_card>`.

---

## 7. Политика работы с sensitive data

| Данные | Политика |
|---|---|
| `health.allergens`, `health.notes` | Логируются в Langfuse (для eval), но только при opt-in checkbox в UI. По умолчанию — redacted в traces |
| `available_ingredients` | Не sensitive, логируются свободно |
| `session_id` | UUID, не связан с личностью; используется для группировки traces |

Детали — в [../governance.md](../governance.md).

---

## 8. Persistence (Future Work)

Для production понадобится:
- **Postgres** с таблицей `user_profiles` (user_id → UserCard)
- **Redis** для горячего кеша активных сессий
- Политика **expiry**: dietary preferences хранить долго, available_ingredients — только текущая сессия
- **Export/import** профиля пользователем (GDPR compliance)

---

## Связь с другими документами
- Tool contracts (update_user_card) — [tools.md](tools.md)
- Orchestrator (как state управляется) — [orchestrator.md](orchestrator.md)
- Data flow — [../diagrams/data-flow.md](../diagrams/data-flow.md)
- Governance (privacy, PII) — [../governance.md](../governance.md)
