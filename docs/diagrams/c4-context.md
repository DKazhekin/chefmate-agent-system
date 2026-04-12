# C4 Context Diagram — ChefMate

**Уровень:** C4 Level 1 (System Context)
**Назначение:** показать ChefMate как единую систему-«чёрный ящик», её пользователей и внешние сервисы, от которых она зависит.

---

## Диаграмма

```mermaid
%%{init: {'theme':'base','themeVariables':{'fontFamily':'-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
C4Context
    title ChefMate — System Context (C4 Level 1)

    Person(user, "Домашний повар", "Пользователь с набором продуктов, ограничениями (аллергии, время, оборудование) и целью — получить рекомендацию блюда и список докупок")

    System(chefmate, "ChefMate", "Агентная система рекомендации рецептов. Принимает ингредиенты и ограничения, возвращает top-3 рецепта с объяснениями и shopping list")

    System_Ext(openai, "OpenAI API", "GPT-4o-mini: agent reasoning (ReAct), offline классификация рецептов")
    System_Ext(tavily, "Tavily API", "Web Search для замен ингредиентов, кулинарных техник, fallback при пустой выдаче")
    System_Ext(hf, "HuggingFace Hub", "Загрузка весов bi-encoder (deepvk/USER-bge-m3) и cross-encoder (BAAI/bge-reranker-v2-m3) — используются локально после загрузки")
    System_Ext(langfuse, "Langfuse", "Observability: трейсы ReAct шагов, latency/cost метрики, evals. Self-hosted Docker или Cloud")

    Rel(user, chefmate, "Диалог на русском: перечисляет продукты, ограничения; уточняет, выбирает рецепт", "Streamlit Chat UI")
    Rel(chefmate, openai, "LLM-вызовы: agent reasoning (ReAct), offline indexing", "HTTPS / REST, API key")
    Rel(chefmate, tavily, "Web search запросы (≤ 5 на пользовательский запрос)", "HTTPS / REST, API key")
    Rel(chefmate, hf, "Одноразовая загрузка моделей при старте", "HTTPS")
    Rel(chefmate, langfuse, "Отправка traces, spans, metrics", "HTTPS / SDK")

    UpdateElementStyle(user, $bgColor="#1565c0", $fontColor="#ffffff", $borderColor="#0d47a1")
    UpdateElementStyle(chefmate, $bgColor="#7b1fa2", $fontColor="#ffffff", $borderColor="#4a148c")
    UpdateElementStyle(openai, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")
    UpdateElementStyle(tavily, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")
    UpdateElementStyle(hf, $bgColor="#ef6c00", $fontColor="#ffffff", $borderColor="#e65100")
    UpdateElementStyle(langfuse, $bgColor="#00838f", $fontColor="#ffffff", $borderColor="#006064")

    UpdateRelStyle(user, chefmate, $textColor="#0d47a1", $lineColor="#1565c0")
    UpdateRelStyle(chefmate, openai, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(chefmate, tavily, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(chefmate, hf, $textColor="#e65100", $lineColor="#ef6c00")
    UpdateRelStyle(chefmate, langfuse, $textColor="#006064", $lineColor="#00838f")

    UpdateLayoutConfig($c4ShapeInRow="3", $c4BoundaryInRow="1")
```

---

## Акторы и внешние системы

### Пользователь

| Параметр | Значение |
|---|---|
| Роль | Домашний повар без специализированных кулинарных знаний |
| Язык интерфейса | Русский |
| Интерфейс | Web UI (Streamlit), чат |
| Входные данные | Список ингредиентов на естественном языке, ограничения (аллергии, время, оборудование, диета) |
| Ожидаемый результат | 3 рекомендации рецептов с объяснениями, shopping list, ответы на уточняющие вопросы |

### ChefMate (система)

Единый контур PoC, запускаемый локально (Docker Compose). Внутри: Streamlit UI, LangGraph ReAct orchestrator, Qdrant, bi/cross-encoder (локальный инференс на CPU/GPU), recipe index. С точки зрения контекста — чёрный ящик.

### OpenAI API

| Параметр | Значение |
|---|---|
| Модель | `gpt-4o-mini` (основная), возможно `gpt-4o` для offline indexing в будущем |
| Использование | Agent reasoning (ReAct, включая формирование query и финальный выбор top-3 + shopping_list), offline классификация рецептов |
| Риски | Rate limits, сетевая латентность, cost |
| Mitigations | Cost cap ≤ $0.05/request, step limit ≤ 20, retry с backoff |

### Tavily API

| Параметр | Значение |
|---|---|
| Использование | `web_search_cooking` tool — замены ингредиентов, техники, fallback при пустой выдаче RAG |
| Ограничения | ≤ 5 вызовов на пользовательский запрос |
| Fallback | DuckDuckGo (при недоступности Tavily) |

### HuggingFace Hub

| Параметр | Значение |
|---|---|
| Роль | Источник весов моделей |
| Модели | `deepvk/USER-bge-m3`, `BAAI/bge-reranker-v2-m3` |
| Режим | Загрузка один раз при первом старте, далее — локальный инференс. Runtime-запросы в HF Hub не идут |

### Langfuse

| Параметр | Значение |
|---|---|
| Роль | Observability |
| Что логируется | ReAct steps, tool calls, latency, token usage, cost, evals |
| Deployment | Self-hosted Docker Compose (PoC) или Langfuse Cloud |

---

## Связь с другими документами

- Детализация контейнеров — [c4-container.md](c4-container.md)
- Компоненты ядра — [c4-component.md](c4-component.md)
- Сценарий выполнения — [workflow.md](workflow.md)
- Движение данных — [data-flow.md](data-flow.md)
- Архитектурные решения и ADR — [../system-design.md](../system-design.md)
