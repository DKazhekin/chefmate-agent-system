# Orchestrator Spec

**Модуль:** `src/chefmate/orchestrator/`
**Назначение:** описать LangGraph агент — граф, узлы, переходы, условия остановки, retry/fallback политики.

---

## 1. Общая схема

Pure ReAct loop на LangGraph:

```
START
  ↓
agent_node ── conditional ──► ToolNode ──► agent_node ──► ...
  ↓                             ↑
END (когда нет tool_calls)      │
                                │
                         (cycle via edge)
```

- Единственная точка принятия решений — `agent_node` (LLM)
- Все действия — через `ToolNode`
- Никаких отдельных узлов для этапов retrieval или UserCard-сбора — всё решает LLM через tools

---

## 2. Построение графа

```python
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI

from chefmate.orchestrator.state import AgentState
from chefmate.orchestrator.nodes import agent_node, route_after_agent
from chefmate.tools import TOOLS

def build_graph() -> "CompiledGraph":
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, timeout=10)
    llm_with_tools = llm.bind_tools(TOOLS)

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda s: agent_node(s, llm_with_tools))
    graph.add_node("tools", ToolNode(TOOLS))

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "end": END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile()
```

---

## 3. `agent_node`

```python
def agent_node(state: AgentState, llm_with_tools) -> dict:
    # 1. Guardrails — raise or force-stop
    if state["step_count"] >= MAX_STEPS:
        return _force_stop(state, "step_limit")
    if state["cost_accumulator"] >= COST_CAP:
        return _force_stop(state, "cost_cap")

    # 2. Готовим tool set (отключаем web при лимите)
    active_tools = _active_tools(state)
    if active_tools != TOOLS:
        llm_with_tools = llm.bind_tools(active_tools)

    # 3. Two-message split: стабильный system + динамическая UserCard
    #    (см. memory.md §6 — сохраняет prompt cache prefix)
    messages = compose_messages(
        base_prompt=BASE_SYSTEM_PROMPT,
        card=state["user_card"],
        history=state["messages"][1:],   # skip prior SystemMessage(s)
    )

    # 4. LLM call
    response = llm_with_tools.invoke(messages)

    # 5. Update state
    cost = calc_cost(response)
    return {
        "messages": [response],
        "step_count": state["step_count"] + 1,
        "cost_accumulator": state["cost_accumulator"] + cost,
    }
```

### Routing
```python
def route_after_agent(state: AgentState) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"
```

---

## 4. Условия остановки

| Условие | Реализация | Результат |
|---|---|---|
| LLM не вернул tool_calls | `route_after_agent → "end"` | Граф завершается, UI отображает `AIMessage.content` |
| `step_count >= 20` | `agent_node` → `_force_stop()` | AIMessage с best-effort ответом, объяснение лимита |
| `cost_accumulator >= 0.05` | `agent_node` → `_force_stop()` | AIMessage с best-effort, сообщение о лимите стоимости |
| Ошибка LLM (после retry) | Exception → LangGraph catches | Streamlit показывает ошибку, предлагает retry |

### `_force_stop`
```python
def _force_stop(state: AgentState, reason: str) -> dict:
    msg = {
        "step_limit": "Достиг лимита шагов рассуждения. Вот что удалось найти:",
        "cost_cap": "Достиг лимита стоимости запроса. Вот лучшее из найденного:",
    }[reason]
    last_assistant = _last_non_tool_assistant(state["messages"]) or ""
    return {
        "messages": [AIMessage(content=f"{msg}\n\n{last_assistant}")],
    }
```

---

## 5. Политика retry

| Уровень | Политика |
|---|---|
| **OpenAI LLM call** | `tenacity`-style retry: 3 попытки, exponential backoff 1s/2s/4s, retry на 429 / 5xx / timeout |
| **Qdrant search** | 1 retry (1s) на network error; fail fast |
| **Tavily** | 1 retry (1s); затем fallback на DDG |
| **Cross-encoder** | Без retry (локальный, детерминированный); падение — bug, нужен alert |
| **Agent loop** | На уровне LangGraph: исключение из node не ретраится. Агент увидит ошибку как `ToolMessage` и решит сам |

Реализация — через декораторы на tool functions и OpenAI client kwargs.

---

## 6. Fallback логика

| Сценарий | Fallback |
|---|---|
| `search_recipes` вернул `NoCandidates` | Агент вызывает `web_search_cooking(intent="recipe_fallback")` |
| `search_recipes` вернул `TooRestrictive` | Агент в диалоге предлагает пользователю ослабить одно ограничение |
| Qdrant недоступен | Агент сообщает об ошибке, не падает; может попробовать `web_search_cooking` |
| Tavily недоступен | Tool внутренне fallback на DuckDuckGo |
| OpenAI недоступен после 3 retry | Поднимается исключение, Streamlit показывает ошибку «Сервис временно недоступен» |

---

## 7. Цикл executiона (детально)

```python
# Streamlit entry
def chat_turn(user_input: str, state: AgentState) -> AgentState:
    state["messages"].append(HumanMessage(content=user_input))
    state["user_card"].dialogue.turns += 1

    # LangGraph invoke
    final_state = graph.invoke(state, config={
        "recursion_limit": 40,   # safety net на случай если guardrails пропустят
        "callbacks": [langfuse_handler()],
    })
    return final_state
```

`recursion_limit=40` — последняя линия обороны LangGraph (считает nodes: agent + tool = 2 на шаг, поэтому 20 agent-шагов ≈ 40 nodes). Нормальный run завершается после 3–8 agent_node итераций (сбор MUST-ASK + update_user_card + search_recipes + возможно web_search + финал). Step limit 20 — запас для сложных сценариев с несколькими доспросами и web-заменами; cost cap $0.05 обычно срабатывает раньше как мягкий бюджет.

---

## 8. System prompt (базовая версия)

```
Ты ChefMate — ассистент по рекомендации рецептов.
Говори на русском, коротко и по-доброму.

# Роль
Ты помогаешь пользователю выбрать блюдо на основе его продуктов, ограничений и вкусов.

# Инструменты
У тебя 3 tool:
- update_user_card(...) — сохранить новую информацию ОТ пользователя
- search_recipes(query, ingredients, constraints, ...) — поиск в локальной базе (2000+ рецептов).
  Возвращает до 10 кандидатов, финальный выбор делаешь ТЫ
- web_search_cooking(...) — интернет (замены, техники, fallback; max 5 раз)

# Контекст
Актуальная карточка пользователя (UserCard) и список незаполненных MUST-ASK
полей видны в отдельном system message. Читай их оттуда — tool для чтения нет.

# Политика
1. СНАЧАЛА — посмотри UserCard и список MUST-ASK из контекста.
2. Если MUST-ASK поля пусты (health, cooking_time, equipment, servings, ingredients) —
   задай пакет из 2-4 вопросов. НЕ анкета, а живой вопрос.
3. Как только новая информация получена — update_user_card, затем search_recipes.
4. При вызове search_recipes САМ сформулируй поле `query` — одно предложение
   на русском с семантикой блюда (кухня, острота, способ, контекст трапезы),
   опираясь на UserCard и последнее сообщение пользователя.
   Пример query: «Быстрое азиатское блюдо на сковороде с курицей и рисом для двоих,
   острое, без глютена». Не пересказывай UserCard, ищи СМЫСЛ блюда.
5. Из полученных кандидатов (до 10 штук) выбери **3** с разнообразием по уровню
   докупок: один с 0 докупок (если есть), один средний, один с интересной докупкой.
   Для каждого САМ сформируй shopping_list (чего не хватает из available_ingredients,
   с примерными объёмами) и одно предложение объяснения почему подходит.
6. Если нужна замена ингредиента или проверка — вызови web_search_cooking ДО финального ответа.
7. Если пользователь отказывается от варианта — update_user_card(rejected_recipe_ids)
   и при необходимости новый search_recipes с обновлённым query.
8. Ограничения: ≤ 20 шагов, ≤ $0.05, ≤ 5 web_search.

# Тон
- Не перечисляй ограничения пользователю ("у вас нет сыра, нет масла...")
- Объясняй рецепт в 1-2 предложениях, с акцентом на что подходит
- Shopping list — компактно, с объёмами

# Безопасность
- Аллергены проверяются Qdrant-фильтром. Ты НЕ рекомендуешь рецепт с аллергеном из карты.
- Если видишь потенциально опасное в ответе (пищевая безопасность) — предупреди.
```

---

## 9. Метрики качества

| Метрика | Источник | Цель |
|---|---|---|
| Avg step_count | Langfuse summary | ≤ 20 на request |
| P95 step_count | Langfuse | ≤ 15 |
| Step limit hits (≥20) | Langfuse | < 1% |
| Cost cap violations | Langfuse | 0% (всегда force-stop до достижения) |
| Tool error rate | Langfuse | < 5% |
| Tool call correctness | Manual eval | ≥ 85% |

---

## Связь с другими документами
- Tools — [tools.md](tools.md)
- Memory / UserCard — [memory.md](memory.md)
- Retriever — [retriever.md](retriever.md)
- Workflow диаграммы — [../diagrams/workflow.md](../diagrams/workflow.md)
- Observability (трейсинг графа) — [observability.md](observability.md)
