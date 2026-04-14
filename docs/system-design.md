# ChefMate — System Design

Документ фиксирует **архитектурные решения** PoC ChefMate. Для данных, схем и кода — см. соответствующие specs.

**Навигация:**
- Диаграммы: [diagrams/](diagrams/) — C4, workflow, data-flow
- Модульные спеки: [specs/](specs/) — retriever, tools, memory, orchestrator, serving, observability
- Продуктовая часть: [product-proposal.md](product-proposal.md)
- Политика: [governance.md](governance.md)

---

## 1. Architectural Decisions (ADRs)

### ADR-001: Pure ReAct agent на LangGraph (не pipeline)

**Context.** Задача подбора рецептов может быть решена как детерминированный pipeline или как агент с ReAct loop. Pipeline проще, но не является агентом по существу.

**Decision.** ReAct-агент на LangGraph. LLM принимает решения о вызовах tools, повторных поисках, уточнениях и финальном ответе. Граф минимален: `agent → conditional → tool_node → agent`.

**Consequences.**
- Multi-step reasoning: после retrieval агент может вызвать web_search для замен, уточнить UserCard, повторить поиск.
- Поведение менее детерминировано → требуются guardrails (step/cost/web limits).

**Alternatives considered.** Pure Python + OpenAI SDK (не нативно для курса AI System Design); Google ADK (молодой, Google Cloud lock-in); LangGraph pipeline без tool-calling (теряет агентность).

### ADR-002: Qdrant как vector DB (не ChromaDB)

**Context.** ChefMate требует rich payload filtering (allergens, time, equipment, dietary tags) на retrieval-этапе.

**Decision.** Qdrant как vector DB для PoC и прода.

**Rationale.** Нативный payload filter с complex conditions; hybrid search (dense + sparse) для Phase 2; Rust-runtime; распространён в RU-проде (Sber, VK, Yandex); local Docker и managed cloud.

### ADR-003: Retriever — pure retrieval (4 stages), reasoning на стороне агента

**Context.** Наивный retrieval (bi-encoder top-k) даёт дубликаты и игнорирует rich query сигналы. Первоначальный вариант включал Stage 2 (LLM query-rewriter) и Stage 6 (LLM-as-judge) **внутри** tool, но это нарушает принцип «tools — primitives, reasoning — у агента» (см. [LLM Skills vs Tools](https://www.abstractalgorithms.dev/llm-skills-vs-tools-in-agent-design), [Agentic RAG — ByteByteGo](https://blog.bytebytego.com/p/how-agentic-rag-works)).

**Decision.** Четырёхстадийный pipeline как pure retrieval: **hard filter → bi-encoder → MMR → cross-encoder**. Ни одного LLM внутри tool.

- **Query формулирует сам агент** — у него есть UserCard через prompt injection и полная история диалога, поэтому он пишет query точнее изолированного rewriter'а (который видел бы только `SearchRecipesInput`).
- **Финальный выбор top-3** делает агент из 10 кандидатов (cross-encoder output). Агент может учесть динамический контекст: свежее сообщение пользователя, `rejected_recipe_ids`, diversity по уровню докупок.
- **Shopping list и rationale** — тоже агент (см. ADR-004).

**Consequences.**
- Tool становится идемпотентным и дешёвым: ~1.6s на CPU, $0 cost.
- Меньше LLM-вызовов на запрос (убрали rewriter $0.00005 и judge $0.002).
- Агент «реально агентный» — сам решает, что искать и как синтезировать ответ.
- Контекст агента растёт на ~2K токенов (10 кандидатов) — всё ещё в рамках бюджета.

Детали этапов и код — [specs/retriever.md](specs/retriever.md).

**Alternatives considered.** Убрать cross-encoder (теряется качество на rich queries); оставить rewriter внутри tool (агент всегда видит больше контекста — избыточно); composite scoring со stratification (переусложнение); canonical IKB для set-based scoring (Future Work при 10K+ рецептов).

### ADR-004: Shopping list формирует агент в финальном ответе (не set arithmetic)

**Decision.** На PoC shopping list генерирует **основной агент** в финальном AIMessage — не LLM-judge внутри tool и не детерминированный set arithmetic.

**Rationale.** Агент имеет полный контекст (UserCard, история, выбранные рецепты) и формирует shopping list как часть reasoning. LLM-judge внутри retrieval tool был бы antipattern (см. ADR-003).

**Trade-off accepted.** Небольшой риск галлюцинаций по количествам и единицам измерения (mitigated: явная инструкция в system prompt, UserCard `available_ingredients` как baseline). Production-grade версия требует canonical Ingredient KB — Future Work. Качество достаточное для демо при нулевой новой инфраструктуре.

### ADR-005: Offline recipe classification вместо online per-ingredient parsing

**Context.** Для hard-фильтра нужны структурированные метаданные. Парсить в рантайме невозможно (200 LLM-вызовов на retrieval).

**Decision.** Один LLM-вызов классификации на рецепт **при индексации**. Retrieval-время: чистый payload filter, 0 LLM-вызовов на ранжирование. Cost: ~$1–2 на 5000 рецептов. Схема классификатора — [specs/retriever.md](specs/retriever.md#offline-indexing-pipeline).

### ADR-006: Модели — deepvk/USER-bge-m3 (bi) + BAAI/bge-reranker-v2-m3 (cross)

**Context.** Русскоязычные рецепты, PoC без GPU.

**Decision.**
- Bi-encoder `deepvk/USER-bge-m3` — RU-tuned multilingual, SOTA для русского среди open-source.
- Cross-encoder `BAAI/bge-reranker-v2-m3` — multilingual SOTA (MIRACL 69.32), 568M параметров, CPU-friendly на top-15.

**Alternatives considered.** Qwen3-Reranker (новый SOTA, но RU-тесты недостаточны, 4B тяжёл для CPU); text-embedding-3-small (платно, хуже на русском, vendor lock).

### ADR-007: Web search (Tavily) как auxiliary tool, не primary retrieval

**Decision.** Web search — вспомогательный tool для замен, техник, справки, fallback. Primary retrieval остаётся RAG.

**Rationale.** База обеспечивает safety (pre-classified allergens), стабильное качество, низкую latency. Web вносит неопределённость (SEO-спам, разнородные форматы, невозможно pre-filter). Но web нужен для специфики — делает агент действительно агентным. **Guardrail:** max 5 вызовов на запрос.

### ADR-008: UserCard multi-turn collection, не one-shot анкета

**Decision.** Агент спрашивает **минимум MUST-ASK полей** перед первым поиском, остальное дозапрашивает по контексту или выводит пассивно.

Стратификация полей и политика сбора — [specs/memory.md](specs/memory.md#3-стратификация-полей-must-ask--should-ask--auto).

### ADR-009: Langfuse для observability

**Decision.** Langfuse — open-source, self-hosted возможен, нативная интеграция с LangGraph.

**Rationale.** Переиспользуемый опыт для RU-прода (no vendor lock). LangSmith — закрытый, LangChain Cloud lock-in. Custom — лишняя работа на PoC.

---

## 2. Modules (обзор)

Восемь модулей: шесть online, один offline, один cross-cutting. Каждый модуль подробно описан в соответствующем spec.

| # | Модуль | Тип | Spec |
|---|---|---|---|
| 2.1 | Agent Orchestrator (LangGraph) | Online, core | [orchestrator.md](specs/orchestrator.md) |
| 2.2 | Recipe Indexer | Offline, batch | [retriever.md §indexing](specs/retriever.md#2-индекс) |
| 2.3 | Recipe Retriever (`search_recipes`) | Online, tool (pure retrieval) | [retriever.md](specs/retriever.md), [tools.md §1](specs/tools.md#1-search_recipes) |
| 2.4 | Cross-encoder Reranker | Online, внутри Retriever | [retriever.md §stage-4](specs/retriever.md) |
| 2.5 | Web Search (`web_search_cooking`) | Online, tool | [tools.md §2](specs/tools.md#2-web_search_cooking) |
| 2.6 | UserCard Manager (`update_user_card` + prompt-injected read) | Online, tool + state injection | [tools.md §3](specs/tools.md#3-update_user_card), [memory.md §6](specs/memory.md#6-подача-usercard-в-контекст-llm) |
| 2.7 | UI Layer (Streamlit) | Online, frontend | [serving.md](specs/serving.md) |
| 2.8 | Observability (Langfuse) | Cross-cutting | [observability.md](specs/observability.md) |

---

## 3. Execution Workflow (высокий уровень)

ReAct loop с UserCard-сбором перед retrieval'ом:

```
1. User message → Streamlit → LangGraph invoke
2. agent_node: LLM видит messages + UserCard + system prompt
3. LLM решает:
   a. UserCard incomplete → ask clarification → END turn
   b. UserCard complete → call search_recipes
   c. Results insufficient → call web_search_cooking или search_recipes повторно
   d. Enough info → final answer (3 recipes + shopping lists + explanation)
4. tool_node выполняет tool call, возвращает результат
5. agent_node повторно (до 20 шагов или cost cap)
6. END → ответ через Streamlit
7. State checkpoint → следующее user message продолжает с этим state
```

Пошаговые диаграммы и примеры трасс — [diagrams/workflow.md](diagrams/workflow.md).

### Edge cases в workflow

| # | Ситуация | Обработка |
|---|---|---|
| EC-1 | Empty RAG results | Retry с relaxed constraints → fallback на `web_search_cooking` |
| EC-2 | Conflicting constraints ("веганский стейк") | LLM объясняет конфликт, предлагает альтернативы |
| EC-3 | Step limit (≥20) | Force END, best-effort ответ, `warning: step_limit_hit` |
| EC-4 | Cost cap (≥$0.05) | Force END, аналогично EC-3 |
| EC-5 | Unknown exotic ingredient | `web_search_cooking(ingredient_info)` для справки |
| EC-6 | Prompt injection | Input sanitization + system prompt hardening (см. [governance.md §4](governance.md)) |

Детальные branch-диаграммы — [diagrams/workflow.md §3](diagrams/workflow.md).

---

## 4. State & Memory (обзор)

Три уровня:

| Уровень | Время жизни | Хранилище |
|---|---|---|
| Turn state | Один user message | LangGraph in-memory |
| Session state | Сессия | `InMemorySaver` (PoC) / `PostgresSaver` (prod) |
| Long-term state | Cross-session | ❌ PoC; Future Work |

Полная схема UserCard, AgentState, стратификация MUST-ASK/SHOULD-ASK/AUTO, context budget, политика conversation history — [specs/memory.md](specs/memory.md).

---

## 5. Retrieval Pipeline (обзор)

Четыре этапа, pure retrieval без LLM внутри. Query формулирует агент на основе UserCard и диалога; финальный выбор top-3 + shopping list + rationale — тоже агент (см. ADR-003, ADR-004).

| Этап | Что делает | Источник сигналов |
|---|---|---|
| 1. Hard filter (Qdrant payload) | Строгая фильтрация | `SearchRecipesInput.constraints` (allergens, time_max, equipment, dietary_style) |
| 2. Bi-encoder retrieval | Top-150 семантически близких | `SearchRecipesInput.query` (агент) |
| 3. MMR | Диверсификация top-10 | λ=0.9 |
| 4. Cross-encoder rerank | Top-`max_results` по rich query (default 10) | `SearchRecipesInput.query` (агент) |

Код каждого этапа, MMR реализация, offline indexing — [specs/retriever.md](specs/retriever.md).

---

## 6. Tools (обзор)

Три инструмента: `search_recipes`, `web_search_cooking`, `update_user_card`. Read UserCard — через prompt injection (two-message split), не отдельным tool. Полные Pydantic-контракты, ошибки, таймауты, защита — [specs/tools.md](specs/tools.md); обоснование паттерна — [specs/memory.md §6](specs/memory.md#6-подача-usercard-в-контекст-llm).

---

## 7. Failure Modes & Guardrails (обзор)

### Agent loop guardrails
Step limit (≤20), cost cap (≤$0.05), web search count (≤5), token budget (≤8K per LLM call), time budget (p95 ≤15s). Конкретные пороги и реализация — [specs/orchestrator.md](specs/orchestrator.md#4-условия-остановки).

### Safety-critical guardrails

| Риск | Mitigation |
|---|---|
| Галлюцинация рецепта с аллергеном | Hard filter в Qdrant payload (pre-retrieval programmatic, не LLM) |
| Unknown allergen | Fallback-prompt: LLM warns "проверьте состав" |
| Prompt injection | Input sanitization + system prompt hardening |
| PII leak | В PoC PII не собираются; логирование опционально и opt-in (см. [governance.md](governance.md)) |
| Substitution hallucination | Cross-check через web_search при замене критических ингредиентов |

### Retry & fallback
OpenAI — 3× exponential backoff; Qdrant — 3× backoff, затем hard error; Tavily — 2× retry → DDG fallback; Cross-encoder — skip rerank при crash; Langfuse — silent fail. Детали — [specs/orchestrator.md §5](specs/orchestrator.md#5-политика-retry).

### Graceful degradation
- Empty RAG → relaxed constraints → web_search fallback.
- All candidates filtered → prompt "хочешь смягчить ограничения?".
- Cross-encoder недоступен → top-5 после MMR.
- Langfuse недоступен → local structlog.

---

## 8. Technical Constraints

| Метрика | Target |
|---|---|
| Latency p50 | ≤ 5s |
| Latency p95 | ≤ 15s |
| Cost per user request | ≤ $0.05 |
| Offline indexing (5K recipes) | ~$1–2 one-time |
| Uptime (PoC демо) | ≥ 95% |
| Recipe base size (PoC) | 2000–5000 |
| Vector DB size | ~50 MB (5000 × 1024-dim) |
| Concurrent users (PoC) | до 5 |

Методики измерения и SLO для каждого компонента — [specs/observability.md §6](specs/observability.md#6-метрики-агрегаты-для-мониторинга).

---

## 9. Future Work

Upgrade paths после PoC:

1. **Canonical Ingredient KB (IKB)** — structured shopping list через set arithmetic; coverage-based scoring; точная проверка аллергенов per-ingredient. Критично при 10K+ рецептов.
2. **Persistent user profiles** — cross-session UserCard, auth + GDPR.
3. **Multi-day meal planning** — optimization слой для balance по нутрициям.
4. **Cost estimation** — интеграция с API магазинов (Яндекс.Еда, X5).
5. **Eval pipeline с automated scoring** — golden dataset, LLM-judge, MRR/NDCG, regression tracking.
6. **Hybrid search (dense + sparse)** — Qdrant BM25 для exact ingredient match.
7. **Qwen3-Reranker upgrade** при наличии GPU.
8. **Voice input** — Whisper + mobile UI.
9. **Feedback loop** — лайки → активное обучение или fine-tune embedder.
10. **Multi-agent decomposition** — если scope растёт (recipe finder + adapter + explainer под supervisor).

---

## 10. References

- [product-proposal.md](product-proposal.md) — продуктовое предложение
- [governance.md](governance.md) — риски, логирование, безопасность
- [diagrams/](diagrams/) — C4, workflow, data-flow
- [specs/](specs/) — retriever, tools, memory, orchestrator, serving, observability
