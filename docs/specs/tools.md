# Tools Spec

**Модуль:** `src/chefmate/tools/`
**Назначение:** описание всех инструментов, доступных LLM-агенту. Контракты (Pydantic), ошибки, таймауты, побочные эффекты, защита.

Инструменты агента:

1. `[search_recipes](#1-search_recipes)` — поиск рецептов в локальной Qdrant базе
2. `[web_search_cooking](#2-web_search_cooking)` — поиск в интернете (Tavily → DDG fallback)
3. `[update_user_card](#3-update_user_card)` — обновление профиля пользователя

**Read-доступ к UserCard** — не tool. Текущая карточка инжектится в промпт как отдельный `SystemMessage` на каждой итерации `agent_node` (two-message split, см. [memory.md §6](memory.md#6-подача-usercard-в-контекст-llm)). Это экономит tool call, сохраняет prompt cache prefix и убирает неоднозначность «где источник правды».

---

## Общие принципы

- **Все tool функции** оборачиваются `@tool` из LangChain/LangGraph, принимают Pydantic-модель как аргумент (строгая валидация).
- **Все tool возвращают** сериализуемую в JSON структуру (для попадания в `ToolMessage.content`).
- **Таймауты** enforced на уровне вызова (через `asyncio.wait_for` или SDK timeout).
- **Идемпотентность**: `search_recipes` и `web_search_cooking` — pure (одни и те же входы → одинаковый выход в рамках короткого окна). `update_user_card` — меняет state, но детерминирован по входу.
- **Логирование**: каждый вызов оборачивается Langfuse span с args, result, latency, error.

---

## 1. `search_recipes`

### Назначение

Найти релевантные рецепты из локальной Qdrant базы по ингредиентам пользователя и его ограничениям. Реализация описана в [retriever.md](retriever.md).

### Input schema

```python
from pydantic import BaseModel, Field

class Constraints(BaseModel):
    allergens: list[str] = Field(default_factory=list, description="Список аллергенов пользователя")
    max_time_min: int | None = Field(default=None, ge=5, le=300)
    equipment: list[str] = Field(default_factory=list)
    dietary_style: str | None = None   # vegan, vegetarian, gluten_free, keto, ...

class SearchRecipesInput(BaseModel):
    query: str = Field(
        ...,
        min_length=10,
        max_length=300,
        description=(
            "Семантический запрос для vector search. Агент сам формулирует его "
            "одним предложением на основе UserCard и контекста диалога. "
            "Пример: 'Острое азиатское блюдо на ужин с курицей и рисом для двоих, "
            "30 минут, сковорода, без глютена'."
        ),
    )
    ingredients: list[str] = Field(..., min_length=1, description="Доступные пользователю продукты — используются для hard filter и scoring")
    constraints: Constraints
    exclude_recipe_ids: list[str] = Field(default_factory=list, description="ID уже отклонённых рецептов (из UserCard.dialogue.rejected_recipe_ids)")
    max_results: int = Field(
        default=10,
        ge=3,
        le=20,
        description="Сколько кандидатов вернуть агенту после cross-encoder. Финальный выбор top-3 делает сам агент",
    )
```

Поле `query` — **обязательное**. Агент видит полную UserCard через prompt injection и историю диалога, поэтому пишет query точнее любого внутреннего rewriter (см. [system-design.md §ADR-003](../system-design.md)). Внутренний LLM-rewriter удалён.

### Output schema

```python
class RecipeCandidate(BaseModel):
    recipe_id: str
    title: str
    ingredients: list[str]                # все ингредиенты рецепта
    instructions: str                     # truncated до 400 символов
    time_min: int
    allergens: list[str]                  # классифицированные на этапе индексации
    dietary_tags: list[str]
    cuisine: str
    cross_encoder_score: float            # для агента — сигнал качества матча

class SearchRecipesOutput(BaseModel):
    recipes: list[RecipeCandidate]        # до max_results штук
    total_candidates_after_hard_filter: int
    low_confidence: bool = False          # True если top-1 cross_encoder_score < 0.3
```

Нет `shopping_list`, `rationale`, `reasoning` — всё это формирует **агент** в финальном AIMessage, имея:

- кандидатов из tool,
- UserCard через prompt injection,
- историю диалога,
- возможность вызвать `web_search_cooking` за заменой/уточнением.

### Ошибки


| Код                 | Условие                                                    | Что делает агент                                   |
| ------------------- | ---------------------------------------------------------- | -------------------------------------------------- |
| `TooRestrictive`    | < 20 рецептов после Stage 1                                | Предложить пользователю ослабить ограничение       |
| `NoCandidates`      | 0 рецептов после Stage 1                                   | Fallback на `web_search_cooking`                   |
| `QdrantUnavailable` | Qdrant не отвечает                                         | Сообщить о проблеме, предложить retry / web_search |
| `ValidationError`   | Pydantic отверг input (например, слишком короткий `query`) | Агент регенерирует tool_call с правильным форматом |


### Таймауты и retries


| Параметр      | Значение               |
| ------------- | ---------------------- |
| Total timeout | 5s                     |
| Qdrant search | 2s, 1 retry            |
| Cross-encoder | 3s (на CPU), без retry |


Внутренних LLM-вызовов в tool больше нет — соответствующие таймауты/retries удалены.

### Side effects

- Никакой записи в state — pure retrieval
- Langfuse span: args, stage latencies, кандидаты

### Защита

- Input валидируется Pydantic (длины списков, enum значения, min_length `query`)
- `ingredients` truncate до 30 элементов
- `allergens` проверяется против whitelist (`{gluten, dairy, eggs, nuts, soy, fish, shellfish, peanuts}`), неизвестные логируются и игнорируются
- `instructions` в response truncate до 400 символов (полные инструкции — в UI через recipe_id)

---

## 2. `web_search_cooking`

### Назначение

Поиск в интернете кулинарной информации: замены ингредиентов, техники, справка по продукту, fallback при пустой выдаче.

### Input schema

```python
class WebSearchCookingInput(BaseModel):
    query: str = Field(..., min_length=3, max_length=200)
    intent: str = Field(..., description="substitute | technique | product_info | recipe_fallback")
    max_results: int = Field(default=5, ge=1, le=10)
```

### Output schema

```python
class WebSearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    source: str                  # "tavily" или "duckduckgo"

class WebSearchCookingOutput(BaseModel):
    results: list[WebSearchResult]
    used_fallback: bool          # True если пришлось идти в DDG
```

### Ошибки


| Код                   | Условие                  | Что делает агент                                      |
| --------------------- | ------------------------ | ----------------------------------------------------- |
| `RateLimit`           | Tavily 429               | Попробовать DDG, затем сообщить пользователю          |
| `BothProvidersFailed` | Tavily + DDG недоступны  | Агент продолжает без web, использует LLM knowledge    |
| `EmptyResults`        | Оба провайдера вернули 0 | Агент переформулирует query или сообщает пользователю |


### Таймауты


| Параметр       | Значение                              |
| -------------- | ------------------------------------- |
| Tavily timeout | 5s                                    |
| DDG timeout    | 5s                                    |
| Total budget   | 8s (если Tavily медленный — fallback) |


### Side effects

- Инкремент `AgentState.web_search_calls`
- Если `web_search_calls >= 5` — tool недоступен на следующих итерациях (убирается из bind_tools)

### Защита

- `query` sanitize: убрать SQL/prompt injection паттерны (heuristic)
- Domain allow-list не используется (слишком ограничивающе), но логируется domain каждого результата для анализа
- Snippets truncate до 300 символов
- Никогда не фетчим полное содержимое страниц (только snippets) — меньше риска prompt injection

---

## 3. `update_user_card`

### Назначение

Обновить поля UserCard. Используется при каждом получении новой информации от пользователя (ингредиенты, ограничения, предпочтения, отказ от рецепта).

### Input schema

```python
class UpdateUserCardInput(BaseModel):
    # Все поля опциональны — обновление через partial merge
    allergens: list[str] | None = None
    max_time_min: int | None = Field(default=None, ge=5, le=300)
    equipment: list[str] | None = None
    dietary_style: str | None = None
    servings: int | None = Field(default=None, ge=1, le=20)
    available_ingredients: list[str] | None = None
    ingredients_to_add: list[str] | None = None       # append к текущим
    ingredients_to_remove: list[str] | None = None    # remove из текущих
    meal_context: str | None = None                   # breakfast/lunch/dinner/snack
    cuisines_liked: list[str] | None = None
    rejected_recipe_ids: list[str] | None = None
    selected_recipe_id: str | None = None
```

### Output schema

```python
class UpdateUserCardOutput(BaseModel):
    updated_fields: list[str]
    current_card: UserCard       # снапшот после обновления
```

### Ошибки


| Код                 | Условие                                                     | Что делает агент          |
| ------------------- | ----------------------------------------------------------- | ------------------------- |
| `InvalidEnum`       | `dietary_style` вне whitelist                               | Агент переформирует вызов |
| `ConflictingUpdate` | `ingredients_to_add` и `ingredients_to_remove` пересекаются | Агент разрешает конфликт  |


### Side effects

- **Мутирует** `AgentState.user_card`
- Log: `updated_fields` в Langfuse event

### Защита

- Все enum поля валидируются Pydantic
- `available_ingredients` dedupe + нормализация (lowercase, strip)
- `allergens` validated против whitelist
- Merge-политика:
  - Если передан `available_ingredients` → replace
  - Если `ingredients_to_add/remove` → merge
  - Конфликт (replace + merge одновременно) → отдать приоритет replace, warning

---

## 4. Регистрация инструментов в LangGraph

```python
from typing import Annotated
from langgraph.prebuilt import ToolNode, InjectedState
from langchain_core.tools import tool

@tool(args_schema=SearchRecipesInput)
def search_recipes(...) -> SearchRecipesOutput: ...

@tool(args_schema=WebSearchCookingInput)
def web_search_cooking(...) -> WebSearchCookingOutput: ...

@tool
def update_user_card(
    patch: UpdateUserCardInput,
    state: Annotated[AgentState, InjectedState],   # невидимо для LLM
) -> UpdateUserCardOutput:
    """Обновляет UserCard; читает текущий state для merge/validation."""
    ...

TOOLS = [search_recipes, web_search_cooking, update_user_card]

def tools_for_agent(state: AgentState) -> list:
    """Dynamic tool set: убираем web_search при достижении лимита."""
    if state["web_search_calls"] >= 5:
        return [t for t in TOOLS if t.name != "web_search_cooking"]
    return TOOLS

tool_node = ToolNode(TOOLS)
```

`InjectedState` — SOTA-паттерн LangGraph: tool получает текущий state автоматически, параметр **не попадает в JSON-schema**, которую видит LLM. Это даёт `update_user_card` доступ к существующей карточке для корректного merge, без лишнего tool call на чтение.

---

## 5. Промптинг инструментов в system prompt

Фрагмент system prompt агента (выжимка):

> У тебя 3 инструмента:
>
> - `update_user_card(...)` — сохрани любую новую информацию от пользователя сразу. Не держи в памяти, пиши в карточку.
> - `search_recipes(...)` — вызывай ТОЛЬКО когда все MUST-ASK поля (health, time, equipment, servings, ingredients) заполнены. Иначе задай compact вопрос пользователю.
> - `web_search_cooking(...)` — используй для: замен ингредиентов, техник, когда RAG не дал результатов. Максимум 5 раз за запрос.
>
> Текущая карточка пользователя (UserCard) и список незаполненных MUST-ASK полей видны в отдельном system message — читай их, не вызывая tool.
>
> Политика:
>
> - Перед `search_recipes` обязательно `update_user_card` с новой информацией
> - Задавай вопросы пакетами (2–4 за раз), не анкету
> - Если пользователь отказался от рецепта — `update_user_card(rejected_recipe_ids=[...])`

---

## 6. Обработка невалидных tool_call от LLM

Если LLM генерирует tool_call с невалидными аргументами (например, `max_time_min=-5`):

1. Pydantic падает с `ValidationError`
2. `ToolNode` оборачивает ошибку в `ToolMessage(content="ValidationError: ...")`
3. LLM видит ошибку в следующей итерации и корректирует вызов

При этом step_count инкрементируется — если LLM повторно ошибается, отработают guardrails и force-stop.

---

## Связь с другими документами

- Retriever детально — [retriever.md](retriever.md)
- Memory / UserCard — [memory.md](memory.md)
- Orchestrator (как tools используются) — [orchestrator.md](orchestrator.md)
- Observability (логирование tools) — [observability.md](observability.md)

