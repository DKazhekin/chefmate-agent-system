# C4 Component Diagram — ChefMate Core

**Уровень:** C4 Level 3 (Components)
**Назначение:** показать внутреннее устройство ключевых контейнеров — Agent Orchestrator и Retrieval Service.

Код узлов, state, system prompt — в [../specs/orchestrator.md](../specs/orchestrator.md).
Код pipeline stages и промпты — в [../specs/retriever.md](../specs/retriever.md).

---

## Диаграмма

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','lineColor':'#37474f','textColor':'#212121'}}}%%
flowchart TB
    UI[Streamlit UI]

    subgraph orch [Agent Orchestrator LangGraph]
        direction TB
        AN[agent_node]
        G[Guardrails: step / cost / web pre-check]
        TN[ToolNode: dispatch tool_calls]
        AS[AgentState: messages + user_card + telemetry]
    end

    subgraph tools [Tool Layer]
        direction LR
        TS[search_recipes]
        TW[web_search_cooking]
        TU[update_user_card InjectedState]
    end

    subgraph ret [Retriever: 4-stage pure retrieval]
        direction LR
        R1[1 Hard Filter] --> R2[2 Bi-encoder top-50]
        R2 --> R3[3 MMR top-15]
        R3 --> R4[4 Cross-encoder top-10]
    end

    subgraph ext [External and Infra]
        direction TB
        OAI[OpenAI GPT-4o-mini]
        MDL[Local models: bi + cross encoder]
        QD[(Qdrant)]
        TV[Tavily API]
        LF[(Langfuse)]
    end

    UI -->|HumanMessage| AN
    AN -->|final AIMessage| UI

    AN -->|pre-check| G
    G -->|proceed or force-stop| AN

    AN -->|prompt| OAI
    OAI -->|completion| AN

    AS -->|snapshot| AN
    AN -->|write AIMessage| AS
    TN -->|write ToolMessage| AS

    AN -->|tool_calls| TN
    TN --> TS
    TN --> TW
    TN --> TU

    TS --> R1
    R4 -->|candidates| TN

    TW -->|query| TV
    TV -->|results| TN

    TU -->|merge user_card| AS

    R1 -->|payload filter| QD
    R2 -->|vector search| QD
    R2 -->|embed query| MDL
    R4 -->|rerank| MDL

    AN -.->|span| LF
    TN -.->|span| LF
    R4 -.->|span| LF

    classDef ui fill:#e3f2fd,stroke:#1565c0,stroke-width:1.5px,color:#0d47a1
    classDef llm fill:#f3e5f5,stroke:#7b1fa2,stroke-width:1.5px,color:#4a148c
    classDef tool fill:#e8f5e9,stroke:#2e7d32,stroke-width:1.5px,color:#1b5e20
    classDef stage fill:#e0f7fa,stroke:#00838f,stroke-width:1.5px,color:#006064
    classDef state fill:#fff8e1,stroke:#f9a825,stroke-width:1.5px,color:#bf360c
    classDef guard fill:#fff8e1,stroke:#f9a825,stroke-width:1.5px,color:#bf360c
    classDef ext fill:#fff3e0,stroke:#ef6c00,stroke-width:1.5px,color:#e65100
    classDef storage fill:#efebe9,stroke:#5d4037,stroke-width:1.5px,color:#3e2723

    class UI ui
    class AN llm
    class TN tool
    class G guard
    class AS state
    class TS,TW,TU tool
    class R1,R2,R3,R4 stage
    class OAI,TV,MDL ext
    class QD,LF storage
```

---

## Компоненты Orchestrator

| Компонент | Роль |
|---|---|
| `agent_node` | LLM call + tool selection; перед вызовом проверяет guardrails; композирует prompt как two-message split (stable + UserCard snapshot) |
| `ToolNode` | Диспатчит tool_calls из AIMessage, возвращает ToolMessage. `update_user_card` получает state через `InjectedState` |
| `conditional_edge` | Маршрутизация: `tools` если есть tool_calls, иначе `end` |
| `Guardrails` | Step limit (≤20), cost cap (≤$0.05), web search count (≤5) |
| `AgentState` | `messages + user_card + cost_accumulator + step_count + web_search_calls` |

Реализация — [../specs/orchestrator.md §2-4](../specs/orchestrator.md#2-построение-графа).
Схема state — [../specs/memory.md §2](../specs/memory.md#2-agentstate-session-level).

---

## Компоненты Retrieval Service

Четыре стадии pure retrieval (внутренних LLM нет — query формулирует агент, финальный выбор top-3 и shopping_list тоже делает агент):

| Stage | Технология |
|---|---|
| 1. Hard Filter | Qdrant payload filter |
| 2. Bi-encoder | `deepvk/USER-bge-m3` + Qdrant vector search (top-50) |
| 3. MMR | numpy, λ=0.5 (top-15) |
| 4. Cross-encoder | `BAAI/bge-reranker-v2-m3` (top-10, возвращается агенту) |

Код этапов, параметры, latency — [../specs/retriever.md](../specs/retriever.md). Обоснование выноса query-rewriting и judge на агента — [../system-design.md §ADR-003](../system-design.md).

---

## Поток данных через ядро (single ReAct iteration)

```
user msg
  ↓
agent_node ── LLM ──► OpenAI
  ↓
AIMessage(tool_calls=[search_recipes(...)])
  ↓
conditional (tool_calls present) → tool_node
  ↓
ToolNode → search_recipes → 4-stage retrieval pipeline → SearchRecipesOutput
  ↓
ToolMessage(result)
  ↓
agent_node ── LLM ──► OpenAI
  ↓
AIMessage(final content)
  ↓
conditional (no tool_calls) → END → UI
```

---

## Раскладка Python-модулей

```
src/chefmate/
├── app.py                      # Streamlit entrypoint
├── orchestrator/               # StateGraph, nodes, prompts → specs/orchestrator.md
├── tools/                      # search_recipes, web_search, user_card → specs/tools.md
├── retriever/                  # pipeline, filters, encoders, mmr → specs/retriever.md
├── indexer/                    # offline CLI + classifier → specs/retriever.md §2
├── config.py                   # Pydantic Settings → specs/serving.md
└── observability/              # Langfuse integration → specs/observability.md
```

---

## Связь с другими документами
- Контейнеры — [c4-container.md](c4-container.md)
- Workflow — [workflow.md](workflow.md)
- Data flow — [data-flow.md](data-flow.md)
- Orchestrator — [../specs/orchestrator.md](../specs/orchestrator.md)
- Retriever — [../specs/retriever.md](../specs/retriever.md)
