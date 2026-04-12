# C4 Container Diagram — ChefMate

**Уровень:** C4 Level 2 (Containers)
**Назначение:** разбить систему ChefMate на отдельные запускаемые/развёртываемые единицы и показать коммуникации между ними.

Технологии, порты, команды запуска и docker-compose — в [../specs/serving.md](../specs/serving.md).

---

## Диаграмма

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
C4Container
    title ChefMate — Container Diagram (C4 Level 2)

    Person(user, "Домашний повар", "Взаимодействие через браузер")

    System_Boundary(chefmate, "ChefMate (локальный запуск, Docker Compose)") {
        Container(ui, "Streamlit UI", "Python, Streamlit", "Чат-интерфейс")
        Container(orchestrator, "Agent Orchestrator", "Python, LangGraph", "ReAct loop, guardrails, routing")
        Container(retriever, "Retrieval Service", "Python module", "4-stage pure retrieval: hard filter → bi-encoder → MMR → cross-encoder")
        ContainerDb(qdrant, "Qdrant", "Docker, Rust", "Vector DB: embeddings + payload")
        Container(indexer, "Offline Indexer", "Python CLI", "Разовая классификация + embedding + upsert")
        Container(models, "Local Model Runtime", "sentence-transformers / transformers", "Bi-encoder + cross-encoder, локальный инференс")
        ContainerDb(langfuse_local, "Langfuse", "Docker: Web + Postgres + Clickhouse", "Traces и evals (опционально)")
    }

    System_Ext(openai, "OpenAI API", "GPT-4o-mini")
    System_Ext(tavily, "Tavily API", "Web Search")
    System_Ext(hf, "HuggingFace Hub", "Model weights (one-time)")

    Rel(user, ui, "Чат", "HTTPS / WebSocket")
    Rel(ui, orchestrator, "Передача сообщения, получение ответа", "In-process")

    Rel(orchestrator, retriever, "Вызов search_recipes", "In-process")
    Rel(orchestrator, openai, "LLM reasoning, tool selection", "HTTPS")
    Rel(orchestrator, tavily, "Вызов web_search_cooking", "HTTPS")
    Rel(orchestrator, langfuse_local, "Traces (опционально)", "HTTPS")

    Rel(retriever, qdrant, "Hard filter + vector search", "gRPC")
    Rel(retriever, models, "Encode / rerank", "In-process")

    Rel(indexer, qdrant, "Upsert vectors + payload", "gRPC")
    Rel(indexer, openai, "Классификация рецепта", "HTTPS")
    Rel(indexer, models, "Encode текста рецепта", "In-process")

    Rel(models, hf, "Загрузка весов (one-time)", "HTTPS")

    UpdateElementStyle(user, $bgColor="#1565c0", $fontColor="#ffffff", $borderColor="#0d47a1")
    UpdateElementStyle(ui, $bgColor="#1565c0", $fontColor="#ffffff", $borderColor="#0d47a1")
    UpdateElementStyle(orchestrator, $bgColor="#7b1fa2", $fontColor="#ffffff", $borderColor="#4a148c")
    UpdateElementStyle(retriever, $bgColor="#00838f", $fontColor="#ffffff", $borderColor="#006064")
    UpdateElementStyle(qdrant, $bgColor="#5d4037", $fontColor="#ffffff", $borderColor="#3e2723")
    UpdateElementStyle(indexer, $bgColor="#00838f", $fontColor="#ffffff", $borderColor="#006064")
    UpdateElementStyle(models, $bgColor="#2e7d32", $fontColor="#ffffff", $borderColor="#1b5e20")
    UpdateElementStyle(langfuse_local, $bgColor="#5d4037", $fontColor="#ffffff", $borderColor="#3e2723")
    UpdateElementStyle(openai, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")
    UpdateElementStyle(tavily, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")
    UpdateElementStyle(hf, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")

    UpdateRelStyle(user, ui, $textColor="#0d47a1", $lineColor="#1565c0")
    UpdateRelStyle(ui, orchestrator, $textColor="#4a148c", $lineColor="#7b1fa2")
    UpdateRelStyle(orchestrator, retriever, $textColor="#006064", $lineColor="#00838f")
    UpdateRelStyle(orchestrator, openai, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(orchestrator, tavily, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(orchestrator, langfuse_local, $textColor="#3e2723", $lineColor="#5d4037")
    UpdateRelStyle(retriever, qdrant, $textColor="#3e2723", $lineColor="#5d4037")
    UpdateRelStyle(retriever, models, $textColor="#1b5e20", $lineColor="#2e7d32")
    UpdateRelStyle(indexer, qdrant, $textColor="#3e2723", $lineColor="#5d4037")
    UpdateRelStyle(indexer, openai, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(indexer, models, $textColor="#1b5e20", $lineColor="#2e7d32")
    UpdateRelStyle(models, hf, $textColor="#e65100", $lineColor="#ef6c00")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

---

## Контейнеры (назначение)

| # | Контейнер | Назначение | Детали |
|---|---|---|---|
| 1 | Streamlit UI | Чат, отображение рецептов и shopping list | [serving.md](../specs/serving.md) |
| 2 | Agent Orchestrator | ReAct loop + guardrails + state management | [orchestrator.md](../specs/orchestrator.md) |
| 3 | Retrieval Service | 4-stage pure retrieval pipeline | [retriever.md](../specs/retriever.md) |
| 4 | Qdrant | Хранение векторов и payload | [retriever.md §2](../specs/retriever.md#2-индекс) |
| 5 | Offline Indexer | Разовая классификация и загрузка рецептов | [retriever.md §2](../specs/retriever.md#2-индекс) |
| 6 | Local Model Runtime | Инференс bi/cross-encoder | [retriever.md](../specs/retriever.md) |
| 7 | Langfuse | Observability | [observability.md](../specs/observability.md) |

---

## Коммуникации (runtime)

| От | К | Протокол | Тип |
|---|---|---|---|
| User | UI | HTTPS / WebSocket | Sync |
| UI | Orchestrator | In-process | Sync |
| Orchestrator | OpenAI | HTTPS | Sync |
| Orchestrator | Retriever | In-process | Sync |
| Orchestrator | Tavily | HTTPS | Sync |
| Orchestrator | Langfuse | HTTPS | Async fire-and-forget |
| Retriever | Qdrant | gRPC | Sync |
| Retriever | Models | In-process | Sync |
| Retriever | OpenAI | HTTPS | Sync |
| Indexer | Qdrant / OpenAI | gRPC / HTTPS | Sync |
| Models | HuggingFace Hub | HTTPS | One-time |

---

## Deployment topology (PoC)

Монолит-процесс (Streamlit + orchestrator + retriever + models in-process) + внешние Docker-сервисы (Qdrant обязательно, Langfuse опционально).

Конкретика — docker-compose, порты, volumes, healthchecks — в [../specs/serving.md](../specs/serving.md).

---

## Связь с другими документами
- Уровень выше (контекст) — [c4-context.md](c4-context.md)
- Уровень ниже (компоненты) — [c4-component.md](c4-component.md)
- Workflow — [workflow.md](workflow.md)
- Модульные спеки — [../specs/](../specs/)
