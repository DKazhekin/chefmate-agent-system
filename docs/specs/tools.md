# Tools Spec

**Модуль:** `src/tools/`
**Назначение:** описание трёх инструментов, доступных LLM-агенту.

Инструменты (порядок регистрации в `ALL_TOOLS`):

1. `[search_recipes](#1-search_recipes)` — поиск рецептов в локальной Qdrant базе
2. `[update_user_card](#2-update_user_card)` — обновление профиля пользователя
3. `[web_search_cooking](#3-web_search_cooking)` — поиск в интернете (Tavily → DDG fallback)

**Read-доступ к UserCard** — не tool. Текущая карточка инжектится в промпт как отдельный `SystemMessage` на каждой итерации `agent_node` (two-message split, `UserCard.render_for_prompt()`). Это экономит tool call, сохраняет prompt cache prefix и убирает неоднозначность «где источник правды».

---

## Общие принципы

- Все tool функции оборачиваются `@tool` из `langchain_core.tools`; аргументы валидируются Pydantic на уровне schema декоратора (инфериться из аннотаций + `Field(description=...)` на полях вложенных моделей).
- **Output shape различается по инструменту** — не все возвращают Pydantic:
  - `search_recipes` → `str` с маркером статуса в первой строке.
  - `web_search_cooking` → `Command(update={...})` (инкремент `web_search_calls` + `ToolMessage`).
  - `update_user_card` → `Command(update={...})` (новая `user_card` + `ToolMessage`).
- Инструменты, мутирующие `AgentState` (`update_user_card`, `web_search_cooking`), используют `InjectedState` + `InjectedToolCallId` — эти параметры скрыты от LLM в JSON schema.
- Первая строка docstring инструмента — короткая подсказка «зачем и когда вызывать» (то, что LLM видит в tool list). Описание конкретных полей — в `Field(description=...)` на Pydantic-модели аргумента (best-practice LangChain, без дублирования в docstring).
- Ошибки исполнения возвращаются как `ToolMessage` content (или `Command` с error `ToolMessage`), **не** поднимаются. `ToolNode` со своим дефолтным `handle_tool_errors` ловит **только** `ToolInvocationError` (Pydantic-валидация аргументов); любое другое исключение из тела tool'а положит граф — поэтому в коде нет «голых» `raise` и небезопасных индексаций.
- Логирование — stdlib `logging` (`log = logging.getLogger(__name__)`). Langfuse-трейсинг приходит автоматически: для `search_recipes` — через `@observe`-спаны внутри `RetrievalPipeline`; для остальных — через `ToolNode`.

---

## 1. `search_recipes`

### Назначение

Найти релевантные рецепты в локальной Qdrant-базе, применив hard-фильтр из UserCard (safety + capacity + уже отвергнутые рецепты) и ранжируя через 4-stage pipeline. Детали ретривера — [retriever.md](retriever.md).

### Сигнатура

```python
from typing import Annotated
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

@tool
def search_recipes(
    intent: str,
    state: Annotated[dict, InjectedState],
) -> str: ...
```

- `intent` — короткая фраза на русском, что хочется приготовить («быстрый ужин с курицей», «лёгкий завтрак с овсянкой»). Ингредиенты, аллергии, диета, кухни и контекст **не дублируются** — они подставляются автоматически из `state["user_card"]`.
- Других параметров нет: `constraints`, `ingredients`, `max_results`, `k_final` и т.п. в сигнатуре **отсутствуют**. Всё — из UserCard и `settings.retrieval`.
- Внутри `build_queries(intent, user_card)` компонует два разных запроса:
  - `bi_query = intent + available_ingredients` (для bi-encoder, симметрично doc embedding).
  - `cross_query = intent + ingredients + dietary + cuisines + preferences + meal_context` (для cross-encoder reranking). Аллергены намеренно не добавляются — они уже отсечены hard-фильтром.

### Инициализация

`RetrievalPipeline` создаётся лениво как singleton через `@lru_cache(maxsize=1)` (`_get_pipeline()`). Первый вызов tool'а прогружает bi-/cross-энкодеры и Qdrant-клиент; последующие переиспользуют инстанс.

### Hard filter

Собирается `UserCard.to_hard_filter()` → `HardFilter`, компилируется в `qm.Filter` (см. `_build_qdrant_filter` в `retrieval/pipeline.py`):

- `must` по `cook_time_min ≤ max_cook_time_min` (capacity; может быть снят при soft fallback).
- `must_not` по `equipment ∈ unavailable` — рецепты с техникой, которой нет у пользователя.
- `must_not` по `payload.allergens ∩ effective_excluded`, где `effective_excluded = allergens_excluded ∪ implied(dietary_required)` (vegan → dairy/eggs/fish/shellfish и т.д. — см. `_IMPLIED_ALLERGENS_BY_DIETARY`).
- `must_not` по `recipe_id ∈ UserCard.rejected_recipe_ids` — пользователь уже отверг эти варианты в сессии.

Dietary теги **не** являются hard-матчем (покрытие ~42% в корпусе); они уходят в cross-encoder query как ranking signal.

### Output format

Возвращает **plain text** (ToolNode обернёт его в `ToolMessage`). Первая строка (или несколько) — маркеры статуса, далее — список рецептов:

```
[OK]

Найдено N рецептов:

1. <Название>
   Кухня: <cuisine> | Тип: <dish_type> | Время: <N> мин
   Диет-теги: <tags или "нет">
   Ингредиенты:
   - <название ингредиента>
   - <название> (опционально)
   Приготовление:
   1. <шаг>
   2. <шаг>
   ...
   recipe_id=<id>

2. ...
```

Отсутствуют намеренно:

- `servings`, числовые количества и единицы (`quantity`, `unit`) — агент пересчитывает пропорции при переработке рецепта.
- `source_url`, `image_url`, `allergens` — первые не нужны, последние уже отсечены hard-фильтром.

Шаги `steps` идут **полностью**, без усечения (никакого `instructions[:400]`) — LLM нужен весь текст для адаптации.

`recipe_id` передаётся как технический handle — LLM использует его в `update_user_card(rejected_recipe_ids=[...])` / `selected_recipe_id=...`, но **не показывает** пользователю в финальном ответе.

### Статус-маркеры

Маркеры кумулятивны: если сработало несколько условий (например, `SoftFallback` + `LowConfidence`), в header идут оба блока. `[OK]` добавляется только когда других маркеров нет.


| Маркер                      | Когда                                                                                                            | Что делает агент                                                                                          |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `[OK]`                      | нормальный результат, до `k_final` рецептов                                                                      | использует выдачу для адаптации под пользователя                                                          |
| `[WARN:SoftFallback]`       | `stats.fallback_used` — `max_cook_time_min` был сброшен (hard filter вернул < `soft_fallback_threshold`)         | предупредить пользователя о превышении времени                                                            |
| `[WARN:TooRestrictive]`     | `stats.status == too_restrictive` — кандидатов мало даже после fallback                                          | предложить смягчить фильтры                                                                               |
| `[WARN:LowConfidence]`      | `stats.low_confidence` — cross-encoder top-1 score `< settings.retrieval.low_confidence_threshold` (default 0.3) | предупредить пользователя о слабом совпадении либо вызвать `web_search_cooking(intent="recipe_fallback")` |
| `[ERROR:NoCandidates]`      | 0 рецептов даже после fallback                                                                                   | fallback на `web_search_cooking(intent="recipe_fallback")`                                                |
| `[ERROR:QdrantUnavailable]` | поймано `QdrantUnavailable`                                                                                      | сообщить пользователю, предложить позже / использовать `web_search_cooking`                               |


### Side effects

- Никакой записи в state — pure retrieval.
- Langfuse spans: `retrieval.pipeline` (parent), `retrieval.bi_encode`, `retrieval.qdrant_search`, `retrieval.mmr`, `retrieval.cross_encode`.
- Stdlib-log строки: `search_recipes: intent=... status=... hits=... returned=... fallback=... lat=...ms`.

### Таймауты


| Параметр               | Значение                                                              |
| ---------------------- | --------------------------------------------------------------------- |
| Qdrant search          | ~2s (default SDK); при ошибке → `QdrantUnavailable`                   |
| Cross-encoder (GPU)    | ~1s для `k_mmr` кандидатов                                            |
| End-to-end (warm, GPU) | p50 ~179 ms, p95 ~231 ms (см. `tests/eval_results/tuning_summary.md`) |


Внутренних LLM-вызовов нет (query-rewriting и judge вынесены на агента — `ADR-003`).

---

## 2. `update_user_card`

### Назначение

Обновить поля `AgentState.user_card`. Вызывается агентом при каждом получении новой информации от пользователя (ингредиенты, ограничения, предпочтения, отказ от рецепта, выбор) — и всегда **до** следующего `search_recipes`.

### Сигнатура

```python
from typing import Annotated
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.models.user_card import UserCard

@tool
def update_user_card(
    updates: UserCard,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command: ...
```

- `updates` — инстанс **той же** `UserCard` Pydantic-модели, что и в state (никакого отдельного `UserCardPatch`). Передавай только изменившиеся поля — невыставленные отсекаются через `model_dump(exclude_unset=True)`.
- Выбор полноценной `UserCard` вместо `dict[str, Any]` намеренный: `dict` превращается в schemaless `{"type": "object"}`, который gpt-4o-mini флэттенит в top-level kwargs (`langchain-ai/langchain#9375`). Именованная Pydantic-модель сохраняет композитную форму. Дополнительный workaround в `_normalize_tool_calls` оборачивает обратно в `{"updates": ...}` на случай, если LLM всё равно сплющил аргументы.
- Семантика каждого поля — в `Field(description=...)` самой `UserCard` и её вложенных моделей (`HealthRestrictions`, `CookingCapacity`). Docstring tool'а их не дублирует — только объясняет, *когда* вызывать.
- Deep-merge: вложенные объекты (`health_restrictions`, `cooking_capacity`) сливаются рекурсивно через `_deep_merge`, списки/скаляры — replace.
- Enum-значения (`AllergenTag`, `DietaryTag`, `EquipmentTag`) валидируются Pydantic на уровне schema декоратора до входа в тело tool'а.

### Output

Возвращает `Command(update=...)`, который:

- Записывает в `AgentState.user_card` результат `UserCard.model_validate(merged)`.
- Добавляет `ToolMessage`: `"UserCard обновлена. Изменённые поля: health_restrictions, cooking_capacity."`.

### Ошибки

- Пустой патч (`exclude_unset=True` дал `{}`) → `Command` c `ToolMessage("Пустой патч — нечего обновлять.")`, state не меняется.
- `ValidationError` при merge → `Command` c `ToolMessage("Ошибка валидации UserCard: ... Проверь имена полей и допустимые значения enum.")`, state не меняется. LLM переформулирует следующий вызов.

### Side effects

- Мутирует `AgentState.user_card` (атомарно через `Command.update`, вместе с `ToolMessage`).
- Log: `user_card updated: [<list of keys>]`.

---

## 3. `web_search_cooking`

### Назначение

Поиск в интернете кулинарной информации — замены ингредиентов (особенно когда аллерген спрятан в шагах), техники, справка по продукту, fallback при пустой локальной выдаче.

### Сигнатура

```python
from typing import Annotated, Literal
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

Intent = Literal["substitution", "technique", "recipe_fallback"]

@tool
def web_search_cooking(
    query: str,
    intent: Intent,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command: ...
```

- `query` — короткая фраза на русском.
- `intent` — закрытый enum; определяет количество результатов:
  - `"substitution"` → 3 результата; «чем заменить сливочное масло в выпечке».
  - `"technique"` → 3 результата; «как темперировать шоколад».
  - `"recipe_fallback"` → 5 результатов; fallback, когда `search_recipes` вернул `[ERROR:NoCandidates]` или `[WARN:LowConfidence]`.

### Провайдеры

- **Tavily** — primary, если установлен `settings.tavily_api_key`.
- **DuckDuckGo** (`ddgs`) — всегда доступен как fallback, zero-config.

Провайдеры перебираются в порядке приоритета; первый, вернувший непустой список hits, побеждает. Ошибки отдельных провайдеров логируются (`web_search provider <name> failed: ...`) и не поднимаются — переходим к следующему.

### Output

Возвращает `Command(update={"web_search_calls": 1, "messages": [ToolMessage(...)]})`. Reducer `AgentState.web_search_calls` инкрементирует счётчик сессии.

Текст `ToolMessage` при успехе:

```
Веб-поиск (intent=<intent>, провайдер=tavily|ddg):

1. <title>
   <snippet, ≤ 300 символов>
   URL: <url>

...

Примечание: информация из открытых источников — сверь ингредиенты с аллергиями пользователя перед рекомендацией.
```

Fallback-сообщения:

- Провайдер ответил, но результатов нет: `"Веб-поиск (<provider>) не вернул результатов. Попробуй переформулировать или опирайся на локальную базу."`
- Все провайдеры упали: `"Веб-поиск недоступен: <reason>. Попробуй переформулировать или опирайся на локальную базу."`

### Лимит

`settings.agent.max_web_search_calls = 5` на сессию. Проверка встроена в сам tool через `web_search_limit_exceeded(current_calls)`: при превышении инструмент **short-circuits** — возвращает `Command` с `ToolMessage(LIMIT_MESSAGE_WEB_SEARCH)` без обращения к провайдерам и **без** инкремента счётчика. Динамического удаления tool'а из `bind_tools` нет — так LLM видит явное сообщение о лимите вместо «молчаливо пропавшего» инструмента.

### Side effects

- Инкремент `AgentState.web_search_calls` на 1 (через reducer; не при short-circuit).
- Stdlib log: `web_search_cooking: intent=<i> provider=<p> query=<q> hits=<n>` или `budget exhausted`.

### Таймауты


| Параметр     | Значение                                                                 |
| ------------ | ------------------------------------------------------------------------ |
| Tavily / DDG | `settings.web_search_timeout_s = 8.0` (применяется к каждому провайдеру) |
| Snippet cap  | `_SNIPPET_MAX = 300` символов                                            |


---

## 4. Регистрация инструментов

```python
# src/tools/__init__.py
from src.tools.search_recipes import search_recipes
from src.tools.update_user_card import update_user_card
from src.tools.web_search import web_search_cooking

ALL_TOOLS = [search_recipes, update_user_card, web_search_cooking]
```

В `src/agents/orchestrator.py`:

```python
llm = ChatOpenAI(...).bind_tools(ALL_TOOLS)
graph.add_node("tools", ToolNode(ALL_TOOLS))
```

**Динамического tool set нет** (`tools_for_agent(state)` не существует) — граф компилируется один раз, `bind_tools` один раз. Web-search budget enforced внутри самого tool'а (short-circuit при лимите), а не через удаление из `bind_tools`. Это упрощает LangGraph (один compile, не ребинд каждый шаг) и даёт агенту явную обратную связь при исчерпании бюджета.

---

## 5. Ошибки tool_call от LLM

Pydantic через `@tool`-декоратор строго валидирует аргументы (в том числе `Literal` / enum значения). Если LLM сгенерирует невалидные аргументы:

1. Pydantic возбуждает `ValidationError`, которая оборачивается в `ToolInvocationError`.
2. LangGraph `ToolNode` с дефолтным `handle_tool_errors` ловит её и возвращает `ToolMessage(status="error", content=...)`.
3. LLM видит ошибку в следующей итерации и корректирует вызов.

Default handler ловит **только** `ToolInvocationError` (invalid arguments). Любой другой exception из тела tool'а поднимется наверх и остановит граф — поэтому в коде tool'ов:

- `QdrantUnavailable` в `search_recipes` ловится явно → `[ERROR:QdrantUnavailable]`.
- `ValidationError` в `update_user_card` ловится явно → `ToolMessage` с описанием.
- Исключения провайдеров в `web_search_cooking` перехватываются в цикле по провайдерам.

Никаких «голых» `raise` из тела tool'ов быть не должно.

---

## 6. Связь с другими документами

- Retriever детально — [retriever.md](retriever.md)
- Memory / UserCard — [memory.md](memory.md)
- Orchestrator (граф + guardrails) — [orchestrator.md](orchestrator.md)
- Observability (логирование) — [observability.md](observability.md)

