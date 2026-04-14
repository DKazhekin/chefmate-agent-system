# ChefMate — Кулинарный Советник

> Агентная система, которая подбирает рецепты по содержимому холодильника, адаптирует их под диетические ограничения и формирует список докупок.

**Статус:** PoC · Milestone 2 (system design)
**Дедлайн:** 2026-05-12
**Курс:** ИТМО AI Talent Hub · Agent Systems

---

## О проекте

ChefMate решает ежедневный вопрос «что приготовить из того, что есть». Пользователь в чате перечисляет продукты и ограничения (время, оборудование, аллергии, диета), а агент — LangGraph ReAct-loop поверх RAG по базе рецептов — возвращает top-3 варианта с объяснением и shopping list. Обоснование идеи, сценарии, метрики успеха — в [продуктовом предложении](docs/product-proposal.md).

---

## Документация

### Основное

- [Продуктовое предложение](docs/product-proposal.md) — проблема, ЦА, сценарии, scope, архитектурный контур
- [System Design](docs/system-design.md) — модульная декомпозиция, ADR, обоснование ключевых решений
- [Governance](docs/governance.md) — риски, политика логирования, безопасность, privacy

### Диаграммы

- [C4 Context](docs/diagrams/c4-context.md) — система в окружении (Level 1)
- [C4 Container](docs/diagrams/c4-container.md) — контейнеры и коммуникации (Level 2)
- [C4 Component](docs/diagrams/c4-component.md) — внутреннее устройство Orchestrator и Retriever (Level 3)
- [Workflow](docs/diagrams/workflow.md) — happy path, multi-turn UserCard, ветви ошибок, guardrails
- [Data Flow](docs/diagrams/data-flow.md) — поток данных runtime + offline indexing

### Модульные спеки

- [Orchestrator](docs/specs/orchestrator.md) — LangGraph StateGraph, nodes, prompts, guardrails
- [Retriever](docs/specs/retriever.md) — 4-stage pure retrieval pipeline (filter → bi-encoder → MMR → cross-encoder)
- [Tools](docs/specs/tools.md) — `search_recipes`, `web_search_cooking`, `update_user_card`
- [Memory](docs/specs/memory.md) — AgentState, UserCard schema, multi-turn collection
- [Observability](docs/specs/observability.md) — Langfuse traces, metrics, privacy
- [Serving](docs/specs/serving.md) — docker-compose, конфигурация, секреты

