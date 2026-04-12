# Workflow Diagrams — ChefMate

**Назначение:** пошаговое выполнение пользовательского запроса, multi-turn сбор UserCard, ветви ошибок, guardrails.

Конкретные пороги guardrails и код — [../specs/orchestrator.md](../specs/orchestrator.md).
Ветвление retrieval pipeline — [../specs/retriever.md](../specs/retriever.md).

---

## 1. Общий workflow (happy path + основные ветви)

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','actorBkg':'#e3f2fd','actorBorder':'#1565c0','actorTextColor':'#0d47a1','actorLineColor':'#455a64','signalColor':'#37474f','signalTextColor':'#212121','labelBoxBkgColor':'#f3e5f5','labelBoxBorderColor':'#7b1fa2','labelTextColor':'#4a148c','loopTextColor':'#4a148c','noteBkgColor':'#fff8e1','noteTextColor':'#bf360c','noteBorderColor':'#f9a825','activationBkgColor':'#e8f5e9','activationBorderColor':'#2e7d32','sequenceNumberColor':'#ffffff'}}}%%
sequenceDiagram
    actor U as Пользователь
    participant UI as Streamlit UI
    participant A as agent_node
    participant G as Guardrails
    participant T as ToolNode
    participant R as Retriever

    U->>UI: Сообщение
    UI->>A: HumanMessage + history

    A->>G: Pre-check (step / cost / web)
    alt Лимит превышен
        G--xA: force-stop
        A-->>UI: Best-effort ответ
        UI-->>U: Finish
    else OK
        G-->>A: proceed
    end

    A->>A: UserCard: все MUST-ASK заполнены?
    opt Не хватает полей
        A-->>UI: Compact batch вопросов
        UI-->>U: Вопросы
        U->>UI: Ответы
        UI->>A: HumanMessage
        A->>T: update_user_card(...)
        T-->>A: ToolMessage(ok)
    end

    A->>T: search_recipes(query, filters)
    T->>R: 4-stage pipeline
    Note over R: filter → bi-encoder → MMR → cross-encoder
    R-->>T: кандидаты

    alt hits = 0
        T-->>A: пусто
        A->>T: web_search_cooking (fallback)
        T-->>A: web results
    else Есть кандидаты
        T-->>A: до 10 RecipeCandidate
    end

    A->>A: Выбор top-3 + shopping_list + объяснение
    A-->>UI: Финальный AIMessage
    UI-->>U: Рецепты + shopping list
```

---

## 2. Multi-turn UserCard collection

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','actorBkg':'#e3f2fd','actorBorder':'#1565c0','actorTextColor':'#0d47a1','actorLineColor':'#455a64','signalColor':'#37474f','signalTextColor':'#212121','labelBoxBkgColor':'#f3e5f5','labelBoxBorderColor':'#7b1fa2','labelTextColor':'#4a148c','loopTextColor':'#4a148c','noteBkgColor':'#fff8e1','noteTextColor':'#bf360c','noteBorderColor':'#f9a825','activationBkgColor':'#e8f5e9','activationBorderColor':'#2e7d32','sequenceNumberColor':'#ffffff'}}}%%
sequenceDiagram
    actor U as Пользователь
    participant UI as Streamlit UI
    participant A as agent_node
    participant T as ToolNode
    participant UC as UserCard (in state)

    U->>UI: "Хочу ужин за 30 минут"
    UI->>A: HumanMessage
    A->>A: UserCard empty → MUST-ASK missing

    A->>UI: compact batch вопросов (health, equipment, servings, ingredients)
    UI->>U: вопросы
    U->>UI: "Без глютена. Сковорода, духовка. На 2. Курица, рис, лук, яйца."
    UI->>A: HumanMessage

    A->>T: update_user_card(...)
    T->>UC: merge
    T-->>A: ToolMessage(ok)

    A->>A: MUST-ASK заполнено

    A->>T: search_recipes(...)
    T-->>A: top-3 + shopping + reasoning

    A->>UI: "Нашёл 3 варианта: ..."
    UI->>U: результат
```

---

## 3. Ветви ошибок и graceful degradation

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','actorBkg':'#e3f2fd','actorBorder':'#1565c0','actorTextColor':'#0d47a1','actorLineColor':'#455a64','signalColor':'#37474f','signalTextColor':'#212121','labelBoxBkgColor':'#f3e5f5','labelBoxBorderColor':'#7b1fa2','labelTextColor':'#4a148c','loopTextColor':'#4a148c','noteBkgColor':'#fff8e1','noteTextColor':'#bf360c','noteBorderColor':'#f9a825','activationBkgColor':'#e8f5e9','activationBorderColor':'#2e7d32','sequenceNumberColor':'#ffffff'}}}%%
sequenceDiagram
    participant A as agent_node
    participant T as ToolNode
    participant OAI as OpenAI
    participant Q as Qdrant
    participant TV as Tavily
    participant R as Retriever

    Note over A,R: Каждый блок — независимый сценарий деградации

    Note over A,OAI: Сценарий 1. LLM недоступен
    A->>OAI: LLM call
    OAI--xA: timeout / 429
    A->>OAI: Retry (exponential backoff)
    alt Повторный сбой
        OAI--xA: fail
        A-->>A: Сообщить пользователю
    else OK
        OAI-->>A: response
    end

    Note over A,Q: Сценарий 2. Qdrant down
    A->>T: search_recipes
    T->>Q: vector search
    Q--xT: error
    T-->>A: ToolMessage(error)
    A->>T: web_search_cooking (fallback)

    Note over A,TV: Сценарий 3. Tavily down → DDG fallback
    A->>T: web_search_cooking
    T->>TV: search
    TV--xT: error
    T->>T: Fallback на DuckDuckGo
    alt DDG успешен
        T-->>A: results
    else DDG тоже упал
        T-->>A: ToolMessage(error)
        A-->>A: Продолжить без web
    end

    Note over A,R: Сценарий 4. Пустая выдача retriever
    A->>T: search_recipes
    T->>R: 4-stage pipeline
    R-->>T: hits = 0
    T-->>A: пусто
    A-->>A: Ослабить фильтры или web_search
```

Retry-политики по компонентам — [../specs/orchestrator.md §5](../specs/orchestrator.md#5-политика-retry).

---

## 4. Guardrails runtime

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','actorBkg':'#e3f2fd','actorBorder':'#1565c0','actorTextColor':'#0d47a1','actorLineColor':'#455a64','signalColor':'#37474f','signalTextColor':'#212121','labelBoxBkgColor':'#f3e5f5','labelBoxBorderColor':'#7b1fa2','labelTextColor':'#4a148c','loopTextColor':'#4a148c','noteBkgColor':'#fff8e1','noteTextColor':'#bf360c','noteBorderColor':'#f9a825','activationBkgColor':'#e8f5e9','activationBorderColor':'#2e7d32','sequenceNumberColor':'#ffffff'}}}%%
sequenceDiagram
    participant A as agent_node
    participant G as Guardrails
    participant OAI as OpenAI

    Note over A,G: Pre-check выполняется перед каждым LLM call

    A->>G: step_count < 20?
    opt step_count ≥ 20
        G--xA: Force-stop (step limit)
        Note over A: Best-effort ответ → UI
    end

    A->>G: cost_accumulator < $0.05?
    opt cost ≥ $0.05
        G--xA: Force-stop (cost cap)
        Note over A: Best-effort ответ → UI
    end

    A->>G: web_calls < 5?
    alt web_calls ≥ 5
        G-->>A: Убрать web_search из tool set
    else web_calls < 5
        G-->>A: Full tool set
    end

    A->>OAI: LLM call с актуальным tool set
    OAI-->>A: AIMessage
```

Конкретные пороги (20 шагов, $0.05, 5 web) — [../specs/orchestrator.md §4](../specs/orchestrator.md#4-условия-остановки).

---

## 5. Смена контекста в середине диалога

Пользователь может обновить UserCard в любой момент — архитектура это обрабатывает корректно.

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','actorBkg':'#e3f2fd','actorBorder':'#1565c0','actorTextColor':'#0d47a1','actorLineColor':'#455a64','signalColor':'#37474f','signalTextColor':'#212121','labelBoxBkgColor':'#f3e5f5','labelBoxBorderColor':'#7b1fa2','labelTextColor':'#4a148c','loopTextColor':'#4a148c','noteBkgColor':'#fff8e1','noteTextColor':'#bf360c','noteBorderColor':'#f9a825','activationBkgColor':'#e8f5e9','activationBorderColor':'#2e7d32','sequenceNumberColor':'#ffffff'}}}%%
sequenceDiagram
    actor U as Пользователь
    participant A as agent_node
    participant T as ToolNode
    participant UC as UserCard

    U->>A: Запрос с ограничениями
    A->>T: update_user_card
    T->>UC: merge fields
    A->>T: search_recipes
    T-->>A: top-3
    A-->>U: 3 рецепта

    Note over U: Пользователь добавляет ингредиент

    U->>A: Сообщение с новым ингредиентом
    A->>T: update_user_card (merge cheese)
    T->>UC: update ingredients
    A->>T: search_recipes (перезапуск)
    T-->>A: обновлённый top-3
    A-->>U: новые рекомендации

    Note over A,T: UserCard — единый source of truth, retrieval пересчитывается
```

**Ключевое свойство:** всё состояние живёт в `UserCard` в `AgentState`. Нет скрытого состояния в LLM контексте. Модель state — [../specs/memory.md](../specs/memory.md).

---

## Связь с другими документами
- C4 — [c4-context.md](c4-context.md), [c4-container.md](c4-container.md), [c4-component.md](c4-component.md)
- Data flow — [data-flow.md](data-flow.md)
- Orchestrator — [../specs/orchestrator.md](../specs/orchestrator.md)
- Retriever — [../specs/retriever.md](../specs/retriever.md)
