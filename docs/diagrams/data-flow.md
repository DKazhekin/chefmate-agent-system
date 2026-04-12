# Data Flow Diagram — ChefMate

**Назначение:** показать, какие данные между какими компонентами передаются, где они хранятся и что логируется. Схемы самих данных — в соответствующих specs.

---

## 1. Данные по каждому каналу

| Канал | Что передаётся | Схема данных |
|---|---|---|
| User → UI | Plain text (русский) | — |
| UI → Orchestrator | `HumanMessage` + history | LangChain messages |
| Orchestrator state | `AgentState` | [memory.md §2](../specs/memory.md#2-agentstate-session-level) |
| State.user_card | `UserCard` | [memory.md §3-4](../specs/memory.md#3-usercard-полная-схема) |
| Orchestrator → search_recipes | `SearchRecipesInput` | [tools.md §1](../specs/tools.md#1-search_recipes) |
| search_recipes → Orchestrator | `SearchRecipesOutput` | [tools.md §1](../specs/tools.md#1-search_recipes) |
| Retriever → Qdrant | vector query + payload filter | [retriever.md](../specs/retriever.md) |
| Qdrant → Retriever | hits (vector + payload) | [retriever.md §2](../specs/retriever.md#2-индекс) — payload schema |
| Orchestrator → web_search | `WebSearchCookingInput` | [tools.md §2](../specs/tools.md#2-web_search_cooking) |
| Orchestrator → update_user_card | `UpdateUserCardInput` | [tools.md §3](../specs/tools.md#3-update_user_card) |

---

## 2. Что где хранится

| Данные | Хранилище | Срок жизни | Источник схемы |
|---|---|---|---|
| User messages | AgentState (RAM) | Сессия | [memory.md](../specs/memory.md) |
| UserCard | AgentState (RAM) | Сессия. Future Work: Postgres | [memory.md](../specs/memory.md) |
| Recipe vectors + payload | Qdrant (Docker volume) | Постоянно | [retriever.md §2](../specs/retriever.md#2-индекс) |
| Model weights | `~/.cache/huggingface` | Постоянно (после первой загрузки) | — |
| API keys | `.env` (gitignored) | Постоянно | [serving.md §4](../specs/serving.md#4-конфигурация-секреты-и-настройки) |
| Config (модели, лимиты) | `config.toml` | Постоянно | [serving.md §4](../specs/serving.md#4-конфигурация-секреты-и-настройки) |
| Traces | Langfuse (PG + CH) | По retention политике | [observability.md §4](../specs/observability.md#4-что-логируется) |
| Raw recipes | `data/recipes.jsonl` | Постоянно | — |

---

## 3. Offline indexing flow

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px','lineColor':'#37474f','textColor':'#212121'}}}%%
flowchart LR
    SRC[recipes.jsonl] --> PARSE[Parse: normalize + dedupe]
    PARSE --> CLS[LLM classification via OpenAI]
    PARSE --> ENC[Bi-encoder encode: USER-bge-m3]

    CLS --> PL[Payload JSON: tags + allergens + time + equipment]
    ENC --> VEC[Dense vector 1024d]

    PL --> UPS[Qdrant upsert]
    VEC --> UPS
    UPS --> DB[(recipes_v1 collection)]

    classDef proc fill:#e0f7fa,stroke:#00838f,stroke-width:1.5px,color:#006064
    classDef data fill:#fff3e0,stroke:#ef6c00,stroke-width:1.5px,color:#e65100
    classDef storage fill:#efebe9,stroke:#5d4037,stroke-width:1.5px,color:#3e2723

    class PARSE,CLS,ENC,UPS proc
    class SRC,PL,VEC data
    class DB storage
```

Стоимость, производительность, схема payload — [../specs/retriever.md §2](../specs/retriever.md#2-индекс).

---

## Связь с другими документами
- Workflow — [workflow.md](workflow.md)
- C4 — [c4-context.md](c4-context.md), [c4-container.md](c4-container.md), [c4-component.md](c4-component.md)
- Memory schema — [../specs/memory.md](../specs/memory.md)
- Observability — [../specs/observability.md](../specs/observability.md)
