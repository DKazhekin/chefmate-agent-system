# Memory & State Spec

**Модули:** `src/agents/state.py`, `src/models/user_card.py`, `src/models/enums.py`.
**Назначение:** зафиксировать модель памяти агента — какие уровни памяти есть, что хранится в `AgentState` / `UserCard`, как эта память подаётся в LLM и какие инварианты держат её чистой.

Ключевые файлы:
- `src/agents/state.py` — `AgentState` (TypedDict, reducers).
- `src/models/user_card.py` — `UserCard`, `HealthRestrictions`, `CookingCapacity`, `render_for_prompt`, `to_hard_filter`.
- `src/models/enums.py` — closed vocabs `AllergenTag` / `DietaryTag` / `EquipmentTag` (+ `ClassifierEquipmentTag`).
- `src/tools/update_user_card.py` — write-only tool, deep-merge + Pydantic-валидация.
- `src/agents/orchestrator.py` — two-message split (`_build_system_message`, `_load_system_prompt`).
- `prompts/agent_system.md` — policy сбора (MUST-ASK / SHOULD-ASK / NICE-ASK).

---

## 1. Уровни памяти

| Уровень         | Срок жизни              | Хранилище                               | Содержимое                                                    |
| --------------- | ----------------------- | --------------------------------------- | ------------------------------------------------------------- |
| **Turn**        | Один вызов `agent_node` | Локальные переменные ноды               | Построенный `messages = [system(stable), system(card), *history]`, ответ LLM, cost за вызов |
| **Session**     | Время жизни графа / Streamlit-сессии | `AgentState` (TypedDict) в памяти процесса | Полная история `messages`, актуальная `UserCard`, счётчики (`step_count`, `cost_usd`, `web_search_calls`, `finalize_retries`), `session_id` |
| **Long-term**   | ❌ (PoC)                | —                                       | Не реализовано. Future Work — Postgres `user_profiles` + Redis hot cache (см. §10) |

Session-only память достаточна для PoC и снимает приватно-правовые вопросы: health-данные не покидают процесс. Long-term профиль — отдельная задача (GDPR, expiry по типу поля, экспорт/импорт).

---

## 2. `AgentState` (session-level)

```python
import operator
from typing import Annotated, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from src.models.user_card import UserCard


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_card: UserCard
    session_id: str
    step_count: int
    cost_usd: float
    web_search_calls: Annotated[int, operator.add]   # sum-reducer
    finalize_retries: int
```

Поля:

- **`messages`** — стандартный `add_messages` reducer. Только HumanMessage / AIMessage / ToolMessage; `SystemMessage` в history не кладётся (инжектится two-message split'ом в `agent_node`, см. §6).
- **`user_card`** — Pydantic-модель (`UserCard`, §3), единственный источник правды о пользователе. Никаких дублирующих копий в messages или сторонних полях.
- **`session_id`** — UUID, прокидывается в Langfuse (`propagate_attributes`), объединяет multi-turn трассы.
- **`step_count`** — количество invocation'ов `agent_node` за текущий run. Инкрементируется `agent_node`; lim — `settings.agent.max_steps`.
- **`cost_usd`** — накопленная USD-стоимость LLM-вызовов (OpenRouter отдаёт в `response_metadata.usage.cost`). Инкрементируется только в `agent_node`; cap — `settings.llm.cost_cap_usd`. Tools cost не трекают в state.
- **`web_search_calls`** — sum-reducer (`operator.add`). Tool `web_search_cooking` возвращает `Command(update={"web_search_calls": 1, ...})`; reducer складывает дельты. Scalar-write без reducer'а поставил бы LangGraph в состояние `INVALID_CONCURRENT_GRAPH_UPDATE`, если в одном шаге tool и agent обновят одно и то же поле.
- **`finalize_retries`** — счётчик bounce-back'ов из `finalize_node`. Инкрементируется только при обнаружении утечки аллергена (post-LLM guardrail), cap — `settings.agent.max_finalize_retries`. Подробнее в [orchestrator.md §4.1](orchestrator.md#41-finalize_node--post-llm-allergen-guardrail).

### `initial_state(user_message, session_id=None)`

Helper в `orchestrator.py`:

```python
def initial_state(user_message: str, session_id: str | None = None) -> AgentState:
    return {
        "messages": [HumanMessage(content=user_message)],
        "user_card": UserCard(),
        "session_id": session_id or str(uuid.uuid4()),
        "step_count": 0,
        "cost_usd": 0.0,
        "web_search_calls": 0,
        "finalize_retries": 0,
    }
```

Пустая `UserCard()` — это буквально конструктор по умолчанию; никакого `UserCard.empty()` classmethod'а нет (Pydantic сам создаёт дефолты).

### Инварианты

- `messages` не содержит `SystemMessage` — system-блок собирается на лету в `agent_node` (§6).
- `cost_usd` монотонно возрастает внутри одного run'а.
- `step_count` и `finalize_retries` — scalar-write (не reducer): инкрементируется только из одного источника (`agent_node` / `finalize_node`), race невозможен.
- `web_search_calls` обновляется ТОЛЬКО через `Command` из tool-ноды — scalar-write из других мест поломает sum-reducer семантику.

---

## 3. `UserCard` — flat-схема

Карточка пользователя — Pydantic-модель с плоской структурой (два небольших вложенных группировщика для health и capacity, остальное — top-level). Flat выбран вместо глубоких `TastePreferences` / `DialogueContext` / `ShoppingPreferences` по трём причинам:

1. **JSON schema для LLM проще.** Flat поля отдельными ветвями tool-schema → меньше путаницы у gpt-4o-mini при partial update.
2. **Patch легче.** `updates.model_dump(exclude_unset=True)` на flat-уровне даёт ровно те ключи, что назвал LLM.
3. **Render компактнее.** Bullet list на one-hop полях короче, чем JSON-дерево — меньше токенов в system-блоке.

```python
from pydantic import BaseModel, Field
from src.models.enums import AllergenTag, DietaryTag, EquipmentTag


class HealthRestrictions(BaseModel):
    allergens_excluded: list[AllergenTag] = Field(default_factory=list, description=...)
    dietary_required: list[DietaryTag] = Field(default_factory=list, description=...)


class CookingCapacity(BaseModel):
    max_time_min: int | None = Field(default=None, ge=5, le=1440, description=...)
    available_equipment: list[EquipmentTag] | None = Field(default=None, description=...)


class UserCard(BaseModel):
    health_restrictions: HealthRestrictions = Field(default_factory=HealthRestrictions, description=...)
    cooking_capacity: CookingCapacity = Field(default_factory=CookingCapacity, description=...)
    servings: int | None = Field(default=None, ge=1, le=20, description=...)
    available_ingredients: list[str] = Field(default_factory=list, description=...)
    shopping_willingness: bool | None = Field(default=None, description=...)
    meal_context: str | None = Field(default=None, description=...)
    cuisine_preferences: list[str] = Field(default_factory=list, description=...)
    preferences: list[str] = Field(default_factory=list, description=...)
    dialogue_summary: str | None = Field(default=None, description=...)
    rejected_recipe_ids: list[str] = Field(default_factory=list, description=...)
    selected_recipe_id: str | None = Field(default=None, description=...)
```

### Назначение полей

| Поле                                    | Тип                                  | Смысл                                                                                          |
| --------------------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------- |
| `health_restrictions.allergens_excluded`| `list[AllergenTag]` (closed)         | Аллергены, которые нельзя есть. Используется в Qdrant hard-filter + `finalize_node` сканирует финальный ответ на эти аллергены. |
| `health_restrictions.dietary_required`  | `list[DietaryTag]` (closed)          | Диетические стили (vegan, halal, …). Cross-encoder ranking signal + implied allergens (vegan → dairy/eggs/fish/shellfish). |
| `cooking_capacity.max_time_min`         | `int \| None`, 5–1440                | Верхняя граница `cook_time_min` в hard-filter. Диапазон допускает slow-cooking (до 24 ч).      |
| `cooking_capacity.available_equipment`  | `list[EquipmentTag] \| None` (closed)| Доступная техника. `must_not(equipment ∈ unavailable)` в Qdrant. `None` = не спрашивали; `[]` = совсем без техники. |
| `servings`                              | `int \| None`, 1–20                  | На сколько человек. Агент использует для масштабирования, не для фильтра.                      |
| `available_ingredients`                 | `list[str]` (freeform)               | Имеющиеся дома продукты, на русском в начальной форме. Часть `bi_query` + база для shopping list. |
| `shopping_willingness`                  | `bool \| None`                       | Готов ли докупать. `true/None` — можно собирать shopping list; `false` — только из имеющегося. |
| `meal_context`                          | `str \| None` (freeform)             | «ужин для гостей», «обед на работу». Сигнал для `cross_query`.                                 |
| `cuisine_preferences`                   | `list[str]` (freeform)               | Любимые кухни. Свободный список — в бэкенде нет жёсткого cuisine-vocab.                        |
| `preferences`                           | `list[str]` (freeform)               | Вкусовые пожелания и нелюбимые ингредиенты — «острое», «не ест грибы», «не любит жирное».     |
| `dialogue_summary`                      | `str \| None`                        | Краткая сводка для длинных сессий (обновляется при смене темы / каждые 6+ turns).              |
| `rejected_recipe_ids`                   | `list[str]`                          | Рецепты, от которых пользователь отказался в сессии. `must_not(recipe_id)` в Qdrant.           |
| `selected_recipe_id`                    | `str \| None`                        | Выбранный рецепт. UI использует для follow-up вопросов по конкретному блюду.                   |

### Важное — `Field(description=...)`

Каждое поле несёт русский `description` с **примерами фраз пользователя**, по которым LLM должна заполнить это поле. Эти описания попадают в JSON schema аргумента `updates` у `update_user_card` — фактически это инструкция для LLM «как меня заполнять». Канонические тексты — в `src/models/user_card.py`; любая правка тональности prompt'а в этой части отражается в работающем tool-schema.

### `to_hard_filter()`

Проекция UserCard в `HardFilter` для ретривера (lazy import, чтобы не тянуть Qdrant/torch в каждом месте, где используется UserCard):

```python
def to_hard_filter(self) -> HardFilter:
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
```

### Методов, которых нет

Спецификация намеренно не декларирует:

- `UserCard.empty()` — использовать `UserCard()` напрямую (Pydantic сам ставит дефолты).
- `UserCard.missing_must_ask()` — gate на MUST-ASK поля реализован не в модели, а в system prompt'е: LLM видит `render_for_prompt()` + инструкцию «без MUST-ASK не зови `search_recipes`» и сама решает, что спросить. Детерминированный чекер хрупок (например, `allergens_excluded=[]` одновременно значит «не спрашивали» и «нет аллергенов»); эту двузначность сейчас разруливает диалог.
- `model_dump_json()` рендер для промпта — используется markdown (`render_for_prompt`, §6), JSON выключен.
- Счётчик `dialogue.turns` — не нужен, количество turn'ов агент видит по длине `messages`.

---

## 4. Closed vocabs (`src/models/enums.py`)

Single source of truth для тегов, которые должны совпадать в четырёх местах: UserCard, offline classifier, Qdrant payload, hard-filter. Расхождение даёт silent miss — LLM сохранила `"diary"` вместо `"dairy"`, Pydantic отверг бы, но если бы vocab жил локально в каждом модуле — отверг бы только там, где проверка включена.

Оформлены как `typing.Literal` (не `Enum`): JSON schema плоский `enum`, что идеально для OpenAI Structured Outputs и для partial-update семантики.

```python
from typing import Literal, get_args

AllergenTag = Literal[
    "gluten", "dairy", "eggs", "nuts", "peanuts",
    "fish", "shellfish", "soy", "sesame",
]  # 9 семей

EquipmentTag = Literal[
    "oven", "stove", "multicooker", "blender",
    "mixer", "grill", "microwave", "deep_fryer",
]  # 8 тегов

DietaryTag = Literal[
    "vegan", "vegetarian", "gluten_free", "lactose_free",
    "low_carb", "halal", "kosher", "pescatarian",
]  # 8 стилей

ALLERGEN_VOCAB  = get_args(AllergenTag)   # runtime tuple for filter construction
EQUIPMENT_VOCAB = get_args(EquipmentTag)
DIETARY_VOCAB   = get_args(DietaryTag)

# Offline-классификатор дополнительно допускает "none" для блюд без готовки.
# Flat Literal (не Union) — чтобы JSON schema был единым enum.
ClassifierEquipmentTag = Literal[*EQUIPMENT_VOCAB, "none"]
```

`"none"` в `ClassifierEquipmentTag` живёт **только** в offline-пайплайне (`src/indexing/classify.py`) и в payload Qdrant — он не экспонируется в UserCard: пользователь «не владеет отсутствием» техники; отсутствие — это пустой список `available_equipment=[]`.

### Enforcement

LLM не может записать невалидное значение в `allergens_excluded` / `dietary_required` / `available_equipment` — Pydantic-валидация внутри `update_user_card` отвергнет merge, tool вернёт `ToolMessage` с текстом ошибки, state **не изменится**. Это защищает от:

- опечаток (`"lactos_free"`);
- галлюцинаций закрытого vocab (`"paleo"`, `"pescatarian-light"`);
- расширения списков «на лету» без фикса во всех четырёх местах, где vocab используется.

---

## 5. Стратификация полей: MUST-ASK / SHOULD-ASK / NICE-ASK

Политика сбора — в [`prompts/agent_system.md`](../../prompts/agent_system.md), здесь — цели категорий:

| Категория     | Поля (техн. имена)                                                                                        | Цель                                                                                                   |
| ------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| **MUST-ASK**  | `health_restrictions.*`, `cooking_capacity.max_time_min`, `cooking_capacity.available_equipment`, `available_ingredients` | Ядро safety + capacity. Без них `search_recipes` вернёт либо небезопасный, либо нерелевантный результат. |
| **SHOULD-ASK**| `servings`, `shopping_willingness`, `meal_context`                                                        | Поля, напрямую влияющие на результат (масштаб, допустимость докупки, контекст выдачи), но не safety-critical — поиск сработает и без них. |
| **NICE-ASK**  | `cuisine_preferences`, `preferences`, `dialogue_summary`                                                  | Поля, которые улучшают ранжирование (cross-encoder signal) и последующие turn'ы. Собираются «между делом». |
| **AUTO**      | `rejected_recipe_ids`, `selected_recipe_id`                                                               | Не спрашивают — фиксируются, когда пользователь отверг / выбрал рецепт.                                |

Конкретные формулировки вопросов, темп их задавания, правило «один уточняющий вопрос за реплику» и триггеры auto-save — в system prompt'е. Модель (`UserCard`) про стратификацию ничего не знает и проверок «всё ли MUST-ASK заполнено» не делает (см. §3 — «методов, которых нет»).

---

## 6. Подача UserCard в LLM: two-message split

Read-доступ к UserCard — через prompt injection, не через tool. Write — только через `update_user_card` (§7).

Почему не `get_user_card` tool:

- Карта нужна **каждый** agent-шаг. Tool call на ход = лишние 200–400 мс круга через `ToolNode` и лишний токен-трафик.
- Инжекция гарантирует, что LLM физически не может «забыть» проверить карту.
- Единый источник правды — нет двух копий состояния (в state и в tool response).

### Паттерн

`agent_node` собирает prompt так:

```python
@lru_cache(maxsize=1)
def _load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def _build_system_message(state: AgentState) -> list[SystemMessage]:
    card_block = state["user_card"].render_for_prompt()
    return [
        SystemMessage(content=_load_system_prompt()),                     # stable
        SystemMessage(content=f"## Текущий снимок UserCard\n\n{card_block}"),  # dynamic
    ]


# внутри agent_node:
messages = [*_build_system_message(state), *state["messages"]]
```

Два раздельных `SystemMessage`:

1. **Stable** — `prompts/agent_system.md`, загружен один раз через `@lru_cache(maxsize=1)`. Этот префикс стабилен между ходами → попадает в prompt cache у провайдера (OpenRouter/OpenAI, минимум ~1024 токенов для кэша).
2. **Dynamic** — `UserCard.render_for_prompt()`, меняется при каждом `update_user_card`. Не кэшируется, но это ~100–300 токенов дельта, а не инвалидация всего префикса.

Сама история (`state["messages"]`) идёт **после** system-блока; UserCard в history не попадает. Это важно для prompt cache (history тоже мутируется reducer'ом, но не на каждый `update_user_card`) и для чистоты трейсов: в Langfuse history виден как истинный ход диалога, без «шумных» snapshot'ов карты.

### `render_for_prompt()` — markdown bullet list

```python
def render_for_prompt(self) -> str:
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
        lines.append(f"- Имеющиеся ингредиенты: {', '.join(self.available_ingredients)}")
    # ... аналогично для meal_context, shopping_willingness,
    #     cuisine_preferences, preferences, rejected/selected, dialogue_summary.
    if len(lines) == 1:
        lines.append("(пустая, ничего ещё не известно)")
    return "\n".join(lines)
```

Ключевые правила:

- **Markdown, не JSON.** Bullet list экономит токены и лучше читается в трейсах. JSON-рендер (`model_dump_json(indent=2)`) намеренно не используется.
- **Пустые поля пропускаются.** `None`/`[]`/`""` не печатаются вовсе; полностью пустая карта печатает одну строку `(пустая, ничего ещё не известно)`.
- **Различение None / [] для `available_equipment`.** `None` печатает «Доступная техника: (ничего)» или не печатает вообще? — печатает: `None` фильтруется check'ом `is not None`, `[]` печатает «Доступная техника: (ничего)». Это разный сигнал для LLM: «не спрашивали» vs «совсем без техники».

---

## 7. `update_user_card` — запись

Write-only tool. Полный контракт — в [tools.md §2](tools.md), здесь — memory-аспекты.

### Сигнатура

```python
@tool
def update_user_card(
    updates: UserCard,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command: ...
```

LLM передаёт `updates: UserCard` целиком — тот же класс, что лежит в state. Это осмысленно:

- **Schema-first.** `UserCard` с `Field(description=...)` разворачивается в JSON schema tool'а, LLM видит все поля и их семантику в одном месте.
- **`dict[str, Any]`** как аргумент был бы хуже — у gpt-4o-mini есть баг (langchain-ai/langchain#9375), где schemaless object flatten'ится в top-level kwargs; именованный Pydantic keeps the composite shape intact (в orchestrator'е есть fallback `_normalize_tool_calls`, но он — страховка, а не основной путь).
- **Closed-vocab enforcement.** Поля `allergens_excluded` / `dietary_required` / `available_equipment` типизированы как `Literal`, Pydantic отвергнет неверное значение на валидации merge.

### Partial update через `exclude_unset`

```python
patch: dict[str, Any] = updates.model_dump(exclude_unset=True)
```

`exclude_unset=True` оставляет только те поля, которые LLM **явно** назвала в tool call. Пустой payload → `ToolMessage("Пустой патч — нечего обновлять.")`, state не трогается.

### Deep merge

```python
def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out

merged = _deep_merge(current_card.model_dump(), patch)
new_card = UserCard.model_validate(merged)
```

Deep-merge, а не `Model.copy(update=...)`:

- Позволяет обновить одно вложенное поле, не затирая остальные в той же группе. Пример: LLM отправляет `{"health_restrictions": {"allergens_excluded": ["dairy"]}}` — `dietary_required` в `health_restrictions` **не** сбросится. Shallow update подмёл бы его.
- `UserCard.model_validate(merged)` в конце валидирует итог целиком — если merge породил невалидное состояние (не должен, но на всякий случай), `ValidationError` → `ToolMessage(error)`, state не меняется.
- Списки при коллизии **перезаписываются**, не объединяются. Это сознательно: если пользователь сказал «мне вообще никаких аллергенов», LLM отправляет `allergens_excluded=[]`, и старый список затирается. Append-семантика сделала бы невозможным «забыть» раньше заявленный аллерген.

### Commit в state

```python
return Command(
    update={
        "user_card": new_card,
        "messages": [ToolMessage(
            content=f"UserCard обновлена. Изменённые поля: {', '.join(patch.keys())}.",
            tool_call_id=tool_call_id,
        )],
    }
)
```

`Command(update=...)` — LangGraph commit'ит новую карту и ToolMessage атомарно. Следующий вызов `agent_node` увидит `render_for_prompt()` новой карты во втором system-сообщении без дополнительных действий.

### Validation errors

`pydantic.ValidationError` ловится внутри tool'а и превращается в `ToolMessage` с ошибкой — state остаётся прежним, LLM видит feedback в истории и может переотправить корректный patch.

---

## 8. Контекст LLM — бюджет per agent_node call

### Структура prompt'а

```
┌─────────────────────────────────────────────────────────┐
│ SystemMessage #1 (stable, prompts/agent_system.md)       │  ~1800 токенов
│ - роль, стиль, MUST-ASK / SHOULD-ASK policy             │
│ - описание тулов и формата финального ответа            │
├─────────────────────────────────────────────────────────┤
│ SystemMessage #2 (dynamic, UserCard snapshot)            │  ~100–300 токенов
│ - render_for_prompt(), только непустые поля             │
├─────────────────────────────────────────────────────────┤
│ HumanMessage / AIMessage / ToolMessage...                │  ~1500–6000 токенов
│ (полная история без фильтрации)                          │
├─────────────────────────────────────────────────────────┤
│ Tool definitions (OpenAI function schema)                │  ~1000 токенов
│ - update_user_card со всеми Field(description=...)      │
└─────────────────────────────────────────────────────────┘
```

### Бюджет (GPT-4o-mini, 128k context window)

| Компонент                       | Типично    | Верхний предел |
| ------------------------------- | ---------- | -------------- |
| Stable system prompt            | 1800       | 2200           |
| UserCard snapshot               | 200        | 400            |
| Tool schemas                    | 1000       | 1300           |
| История (user + agent)          | 2000       | 5000           |
| Tool-результаты в истории       | 2000       | 5000           |
| **Input total (p50)**           | **~7000**  | **~14000**     |
| Output (AI response)            | 400        | 2000           |

Защита от раздувания:

- `search_recipes` output — это `str`, top-7 рецептов с **полными** шагами (без truncate — агент адаптирует), без `servings`/quantity/url/image_url (UI достаёт сам из payload).
- `web_search_cooking` — snippets truncate до 300 символов внутри самого тула.
- При > 20 messages будущая опция — summarization с записью в `dialogue_summary` (Future Work, сейчас не активно: сессии PoC коротки).

### Экономика

- LLM call (p50): ~7000 input × $0.15/1M + 400 output × $0.60/1M ≈ $0.0013.
- После `search_recipes` в истории появляется ~2–3 К токенов (top-7 рецептов полностью), следующий agent call ~$0.002.
- Типичный run — 3–8 итераций: ~$0.005–0.012.
- **Cost cap** `settings.llm.cost_cap_usd` (default $0.05 для cheap profile, $0.20 для quality) даёт запас на сложные сессии с web_search и доспросами.

---

## 9. Политика sensitive data

| Данные                                    | Политика                                                                                                     |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `health_restrictions.allergens_excluded`  | Логируются в Langfuse (input/output через `set_trace_io`). На PoC трассы живут в self-hosted Langfuse; при облачном деплое — redact behind opt-in flag. |
| `health_restrictions.dietary_required`    | То же.                                                                                                       |
| `available_ingredients`                   | Не sensitive, логируются без ограничений.                                                                    |
| `session_id`                              | UUID, не связан с личностью. Используется для группировки трасс в Langfuse.                                  |
| `preferences` / `cuisine_preferences`     | Не sensitive.                                                                                                |

Подробнее — [`../governance.md`](../governance.md).

---

## 10. Persistence (Future Work)

Для production понадобится:

- **Postgres** — таблица `user_profiles` (`user_id → UserCard` JSONB). Миграция из `model_dump` в JSONB тривиальна, т.к. flat-схема.
- **Redis** — горячий кеш активных сессий (AgentState целиком), TTL = сессия.
- **Политика expiry по типу поля**:
  - `health_restrictions` — хранить долго (стабильная медицина / религия).
  - `preferences`, `cuisine_preferences` — средний срок, деградировать без подтверждения.
  - `available_ingredients` — только текущая сессия.
  - `rejected_recipe_ids` / `selected_recipe_id` — сессия или короткий TTL.
- **Export/Import профиля** — для GDPR compliance.

До миграции на Postgres — session-only, `UserCard()` свежая на каждую Streamlit-сессию.

---

## 11. Known limitations

- **Нет детерминированного MUST-ASK gate'а.** Решает LLM по системе промпта; если модель «забудет» — будет поиск по пустой карте. Mitigation: строгая формулировка в `prompts/agent_system.md` + `finalize_node` allergen-guard как backstop.
- **Лист-перезапись, а не append.** Patch со списком затирает старое значение. Поведение документировано (§7), но LLM может случайно «забыть» аллерген, отправив частичный список. Mitigation: в system prompt'е явное правило «если есть предыдущий список — перечисли полностью».
- **`available_equipment=None` vs `[]`** — две семантики в одном поле. Намеренно (нужно различать «не спросили» и «нет техники»), но добавляет сложности для LLM. Mitigation: формулировка в `Field(description=...)`.
- **Shopping list без канонической IKB.** Сейчас собирает LLM, не set-difference. Расхождения возможны. Future Work — canonical ingredient KB с нормализацией.
- **Session-only.** Long-term профиль — §10.

---

## Связь с другими документами

- Orchestrator (как state мутируется) — [orchestrator.md](orchestrator.md)
- Tool контракты (`update_user_card`, `search_recipes`, `web_search_cooking`) — [tools.md](tools.md)
- Retriever (`UserCard.to_hard_filter` → `HardFilter` → Qdrant) — [retriever.md](retriever.md)
- System prompt (policy сбора MUST-ASK / SHOULD-ASK / NICE-ASK) — [`../../prompts/agent_system.md`](../../prompts/agent_system.md)
- Observability (что из UserCard утекает в трассы) — [observability.md](observability.md)
- Governance / privacy — [`../governance.md`](../governance.md)
