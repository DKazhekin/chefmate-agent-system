# Orchestrator Spec

**Модуль:** `src/agents/`
**Назначение:** описать LangGraph агент — граф, узлы, переходы, условия остановки, retry/fallback политики, finalize-гвардрейл.

---

## 1. Общая схема

Pure ReAct loop на LangGraph + post-LLM safety node:

```
START
  ↓
agent_node ── tool_calls? ──► ToolNode ──► agent_node ──► ...
  ↓ (no tool_calls)             ▲
finalize_node                   │
  ↓ leak?                       │
  ├── yes ──► agent_node ───────┘
  └── no  ──► END
```

- Единственная точка принятия решений — `agent_node` (LLM).
- Все внешние действия — через `ToolNode` (`search_recipes`, `web_search_cooking`, `update_user_card`).
- `finalize_node` — пост-LLM safety check: сканирует финальный ответ на утечку аллергенов из `UserCard.health_restrictions.allergens_excluded`. При утечке — bounce-back в агента, при исчерпании бюджета ретраев — force-stop.
- Нет отдельных узлов под retrieval / UserCard-сбор — всё решает LLM через tools.

---

## 2. LLM profiles и провайдер

LLM доступна через **OpenRouter** (`base_url = https://openrouter.ai/api/v1`). Ключ — `settings.openrouter_api_key`. Стоимость одного вызова читается из `response_metadata.usage.cost` (включается `extra_body={"usage": {"include": True}}`).

| profile   | model                  | cost cap / turn |
|-----------|------------------------|-----------------|
| `cheap`   | `openai/gpt-4o-mini`   | `$0.05`         |
| `quality` | `openai/gpt-4o`        | `$0.20`         |

Профиль переключается через `LLM__PROFILE=quality`. `settings.llm.cost_cap_usd` возвращает cap в зависимости от профиля — cost-guardrail остаётся осмысленным для каждого тира.

`ChatOpenAI` параметры:

| param                   | default                | settings path          |
|-------------------------|------------------------|------------------------|
| `temperature`           | `0.3`                  | `llm.temperature`      |
| `max_retries`           | `3`                    | `llm.max_retries`      |
| `timeout`               | `10s`                  | `llm.timeout_s`        |
| `model_kwargs`          | `parallel_tool_calls=False` | (hard-coded)     |
| `extra_body`            | `{"usage":{"include":True}}` | (hard-coded)  |

---

## 3. AgentState

```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_card: UserCard
    session_id: str
    step_count: int
    cost_usd: float
    web_search_calls: Annotated[int, operator.add]   # sum-reducer
    finalize_retries: int
```

- `messages` — стандартный `add_messages` reducer.
- `user_card` — Pydantic-модель, мутируется `update_user_card`.
- `cost_usd` — накопленная стоимость LLM-вызовов в USD.
- `web_search_calls` — sum-reducer (`operator.add`), чтобы параллельные инкременты из tool-ветки не падали с `INVALID_CONCURRENT_GRAPH_UPDATE`.
- `finalize_retries` — счётчик bounce-back'ов из `finalize_node`.
- `session_id` — прокидывается в Langfuse, объединяет multi-turn трассы.

### `initial_state(user_message, session_id=None)`

Хелпер-конструктор: свежий state c одним `HumanMessage`, новой `UserCard()`, нулевыми счётчиками и сгенерированным `session_id`.

---

## 4. Построение графа

```python
def build_graph(model: str | None = None) -> CompiledStateGraph:
    llm = ChatOpenAI(
        model=model or settings.llm.model,
        api_key=settings.openrouter_api_key,
        base_url=settings.llm.base_url,
        temperature=settings.llm.temperature,
        max_retries=settings.llm.max_retries,
        timeout=settings.llm.timeout_s,
        model_kwargs={"parallel_tool_calls": False},
        extra_body={"usage": {"include": True}},
    ).bind_tools(ALL_TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "finalize": "finalize"}
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "finalize", route_after_finalize, {"agent": "agent", "end": END}
    )
    return graph.compile()
```

`llm` биндится один раз — никакого `rebind` при лимитах web-search (блокировка делается внутри самого tool'а).

### `agent_node`

```python
def agent_node(state: AgentState) -> dict:
    if step_limit_exceeded(state["step_count"]):
        return {"messages": [AIMessage(content=LIMIT_MESSAGE_STEPS)]}
    if cost_limit_exceeded(state["cost_usd"]):
        return {"messages": [AIMessage(content=LIMIT_MESSAGE_COST)]}
    if web_search_limit_exceeded(state.get("web_search_calls", 0)):
        log.info("web_search budget exhausted")   # soft notice only

    messages = [*_build_system_message(state), *state["messages"]]
    response = llm.invoke(messages)
    _normalize_tool_calls(response)

    call_cost = extract_call_cost_usd(response.response_metadata)
    return {
        "messages": [response],
        "step_count": state["step_count"] + 1,
        "cost_usd": state["cost_usd"] + call_cost,
    }
```

Force-stop при step/cost лимите — **не best-effort**, просто одна `AIMessage(LIMIT_MESSAGE_*)`. Попытки реконструировать «лучший ответ» из истории убраны: граф отдаёт честное сообщение о лимите и завершается.

### Two-message split (system prompt)

На каждом шаге в начало messages подставляются **два** `SystemMessage`:

1. Stable system prompt из `prompts/agent_system.md`. Путь строится как `Path(__file__).resolve().parents[2] / "prompts" / "agent_system.md"`. Файл загружается один раз через `@lru_cache(maxsize=1)` — сохраняет prompt-cache префикс у провайдера.
2. Dynamic UserCard snapshot: `state["user_card"].render_for_prompt()`, обёрнутый заголовком `## Текущий снимок UserCard`.

Сама история (`state["messages"]`) идёт **после** system-блока. UserCard в history не попадает — значит её обновления не мутируют writable history, что нужно для prompt-cache и чистоты трейсов.

### `_normalize_tool_calls` (workaround)

`gpt-4o-mini` иногда flatten'ит `{"updates": {...}}` args для `update_user_card` в top-level kwargs (issue langchain-ai/langchain#9375). Хелпер проверяет: если имя tool'а `update_user_card` и в args нет ключа `updates` — оборачивает текущие args в `{"updates": args}`. Мутирует AIMessage in place до ToolNode.

### Routing

```python
def route_after_agent(state) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "finalize"
```

---

### 4.1 `finalize_node` — post-LLM allergen guardrail

Нода вызывается, когда `agent_node` вернул `AIMessage` без `tool_calls`. Сканирует текст ответа на аллергены, заявленные в `UserCard.health_restrictions.allergens_excluded`.

```python
def finalize_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or last.tool_calls:
        return {}

    allergens = state["user_card"].health_restrictions.allergens_excluded
    if not allergens:
        return {}

    leaked = find_allergens_in_text(last.content or "", allergens)
    if not leaked:
        return {}

    retries = state.get("finalize_retries", 0)
    if finalize_retries_exhausted(retries):
        return {"messages": [AIMessage(content=LIMIT_MESSAGE_FINALIZE)]}

    return {
        "messages": [_leak_warning(leaked)],
        "finalize_retries": retries + 1,
    }
```

Поведение:

- **Чистый ответ** → `{}`, `route_after_finalize → "end"`.
- **Утечка, бюджет не исчерпан** → добавить синтетический `HumanMessage` с перечнем утёкших аллергенов и инструкцией «убери рецепт или запроси замену через `web_search_cooking`». Инкрементить `finalize_retries`. `route_after_finalize` возвращает `"agent"` — агент получает второй шанс.
- **Утечка, `finalize_retries >= settings.agent.max_finalize_retries`** → force-stop с `LIMIT_MESSAGE_FINALIZE` («Не получается собрать ответ без аллергенов…»). Утёкший контент **не** показывается пользователю.

Детектор — `src.safety.allergens.find_allergens_in_text`: канонический лексикон (тот же, что в offline-пайплайне), детерминированный, negation-aware.

```python
def route_after_finalize(state) -> str:
    return "agent" if isinstance(state["messages"][-1], HumanMessage) else "end"
```

---

## 5. Условия остановки

| Условие                             | Реализация                             | Результат                                     |
|-------------------------------------|----------------------------------------|-----------------------------------------------|
| LLM не вернул tool_calls, нет утечки| `route_after_agent → finalize → end`   | UI отображает `AIMessage.content`             |
| `step_count >= settings.agent.max_steps` | `agent_node` → `AIMessage(LIMIT_MESSAGE_STEPS)` | Force-stop, без «лучшего ответа»     |
| `cost_usd >= settings.llm.cost_cap_usd`  | `agent_node` → `AIMessage(LIMIT_MESSAGE_COST)`  | Force-stop                          |
| `finalize_retries >= settings.agent.max_finalize_retries` | `finalize_node` → `AIMessage(LIMIT_MESSAGE_FINALIZE)` | Утёкший контент скрыт |
| `recursion_limit` LangGraph         | `settings.agent.recursion_limit` (default 40) | LangGraph raises GraphRecursionError   |
| Ошибка LLM после retry              | Exception всплывает из node            | Streamlit показывает ошибку, предлагает retry |

`web_search_limit_exceeded` — **soft notice** в `agent_node` (лог + продолжение) + **hard block short-circuit внутри самого tool'а `web_search_cooking`**. Активный tool-set НЕ ребиндится, LLM по-прежнему видит `web_search_cooking` в схеме — при попытке вызова tool возвращает `ToolMessage` с ошибкой-лимитом.

---

## 6. Политика retry

| Уровень              | Политика                                                                 |
|----------------------|--------------------------------------------------------------------------|
| **OpenRouter LLM**   | `ChatOpenAI(max_retries=settings.llm.max_retries)` (default 3), `timeout=settings.llm.timeout_s` |
| **Qdrant search**    | 1 retry (1s) на network error; fail fast                                 |
| **Tavily**           | 1 retry (1s); затем fallback на DDG                                      |
| **Cross-encoder**    | Без retry (локальный, детерминированный); падение — bug, нужен alert     |
| **Agent loop**       | Исключение из node не ретраится. Агент увидит ошибку как `ToolMessage`  |
| **finalize**         | До `settings.agent.max_finalize_retries` bounce-back'ов, затем force-stop |

---

## 7. Fallback логика

| Сценарий                                    | Fallback                                                   |
|---------------------------------------------|------------------------------------------------------------|
| `search_recipes` → `[ERROR:NoCandidates]`   | Агент зовёт `web_search_cooking(intent="recipe_fallback")` |
| `search_recipes` → `[WARN:TooRestrictive]`  | Агент в диалоге предлагает ослабить одно ограничение       |
| Qdrant недоступен                           | Tool возвращает ошибку; агент может уйти в web             |
| Tavily недоступен                           | Tool внутренне fallback на DuckDuckGo                      |
| OpenRouter недоступен после retry           | Исключение → Streamlit «Сервис временно недоступен»        |
| Финальный ответ утёк аллерген               | `finalize_node` bounce-back → агент правит ответ           |

---

## 8. Runner (`src/agents/runner.py`)

Тонкая обёртка над графом: один Langfuse root span на turn.

```python
def run_agent(user_message, state=None, session_id=None) -> tuple[AgentState, str | None]:
    sid = session_id or (state or {}).get("session_id") or str(uuid.uuid4())
    state = state or initial_state(user_message, session_id=sid)
    state.setdefault("session_id", sid)

    graph = build_graph()
    client = get_langfuse_client()
    handler = get_callback_handler()
    base_config = {
        "recursion_limit": settings.agent.recursion_limit,
        "callbacks": [handler] if handler is not None else [],
    }

    if client is None:
        return graph.invoke(state, config=base_config), None

    with client.start_as_current_observation(
        as_type="span", name="chefmate.run_agent", input=user_message,
    ) as root:
        with propagate_attributes(session_id=sid, tags=list(trace_tags(state, ""))):
            out = graph.invoke(state, config=base_config)
        final_content = final_ai_content(out)
        root.update(
            output=final_content,
            metadata=run_metadata(out) | {"tags": trace_tags(out, final_content)},
        )
        root.set_trace_io(input=user_message, output=final_content)

    trace_url = get_trace_url(getattr(handler, "last_trace_id", None))
    return out, trace_url
```

Ключевые моменты:

- `start_as_current_observation(as_type="span", name="chefmate.run_agent", input=user_message)` — один root span per turn. LangChain callback вешает все graph/node/LLM спаны как детей → нет дубликатов top-level LangGraph-спанов.
- `propagate_attributes(session_id=sid, tags=...)` — атрибуты распространяются на все вложенные observation'ы.
- После invoke: `root.update(output=..., metadata=run_metadata(out) | {"tags": ...})` и `root.set_trace_io(input, output)` — трасса в Langfuse получает корректные I/O и операционные счётчики (step_count, cost_usd, web_search_calls, finalize_retries).
- `recursion_limit = settings.agent.recursion_limit` (default 40) — последняя линия обороны LangGraph (agent + tool ≈ 2 ноды на шаг; при 20 agent-шагах ≈ 40 нод).

---

## 9. System prompt

Живёт отдельным файлом `prompts/agent_system.md` — загружается один раз через `@lru_cache`. Это позволяет:

- держать стабильный префикс для prompt cache;
- править промпт без перекомпиляции графа;
- подставлять динамическую UserCard вторым system-сообщением, не ломая кэш.

Содержит роли / инструменты / MUST-ASK / SHOULD-ASK / правила адаптации рецепта / формат ответа. Канон — см. сам файл.

---

## 10. Наблюдаемость и метрики

Все операционные метрики агрегируются в **Langfuse UI** (dashboards, session view) — в коде отдельных агрегаторов/дашбордов нет. На trace каждого turn попадают:

| Метрика                | Источник                    |
|------------------------|-----------------------------|
| `step_count`           | `run_metadata(out)`         |
| `cost_usd`             | `run_metadata(out)`         |
| `web_search_calls`     | `run_metadata(out)`         |
| `finalize_retries`     | `run_metadata(out)`         |
| tool latency / errors  | LangChain callback spans    |
| input / output         | `root.set_trace_io`         |

Target (анализируется в Langfuse):

- Avg `step_count` ≤ 8; P95 ≤ 15.
- Step-limit hits < 1%.
- Cost cap violations 0%.
- Tool error rate < 5%.

---

## Связь с другими документами

- Tools — [tools.md](tools.md)
- UserCard — [memory.md](memory.md)
- Retriever — [retriever.md](retriever.md)
- Safety / allergens — `src/safety/allergens.py`
- Observability — [observability.md](observability.md)
- System prompt — [../../prompts/agent_system.md](../../prompts/agent_system.md)
