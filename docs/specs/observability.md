# Observability Spec

**Модуль:** `src/observability/`
**Инструмент:** Langfuse Cloud (v4 SDK)
**Назначение:** зафиксировать, что и как логируется во время одного пользовательского turn, как строится trace-дерево вокруг LangGraph-графа и какие метрики выводятся в дашборд.

---

## 1. Цели

| Цель                          | Как достигается                                                |
| ----------------------------- | -------------------------------------------------------------- |
| Дебаг многошаговых диалогов   | Полное дерево spans агента, tools, retrieval stages, LLM calls |
| Контроль cost                 | Per-LLM-call cost (auto via LangChain callback) + trace total  |
| Контроль latency              | Per-span timing (auto)                                         |
| Воспроизводимость             | Tool inputs/outputs сохранены в spans                          |
| Regression detection          | Сравнение runs по tags/metadata в Langfuse UI                  |
| Graceful degradation          | Без ключей вся цепочка — no-op, граф крутится как обычно       |

---

## 2. Модуль `src/observability/`

Состав:
- `langfuse_client.py` — фабрики `get_langfuse_client()` и `get_callback_handler()`. Обе через `@lru_cache(maxsize=1)` — один клиент и один handler на процесс. Handler не держит per-turn state: `session_id` и `tags` прокидываются через `propagate_attributes` на каждом turn.
- `langchain_callback.py` — `FilteredCallbackHandler(langfuse.langchain.CallbackHandler)`: override `on_chain_start` / `on_chain_end` убирает ключ `messages` из inputs/outputs LangGraph-node-spans. Без этого preview в Session view забивается накопленной историей сообщений, а дубли делают trace нечитаемым. Полный prompt/completion LLM всё равно остаётся виден в дочернем `generation` span ноды `agent`. Паттерн — из [Langfuse discussion #7801](https://github.com/orgs/langfuse/discussions/7801).
- `tracing.py` — чистые функции над `AgentState`: `final_ai_content`, `used_tools`, `trace_tags`, `run_metadata`. Никаких вызовов клиента — runner сам решает, что писать в root span.
- `__init__.py` — reexport вышеперечисленного.

---

## 3. Langfuse v4 API

Используется только v4-поверхность:

```python
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
```

Старый v2-стиль (`langfuse.decorators`, `langfuse.callback`, `langfuse_context`) в коде запрещён.

Клиент создаётся явно через `Langfuse(public_key=..., secret_key=..., host=...)` в `get_langfuse_client()`. При отсутствии ключей фабрика возвращает `None`, и весь runner работает без instrumentation.

---

## 4. Runner — единый root span per turn

`src/agents/runner.py::run_agent` оборачивает каждый пользовательский turn одним явным root span `chefmate.run_agent`:

```python
with client.start_as_current_observation(
    as_type="span",
    name="chefmate.run_agent",
    input=user_message,
) as root:
    with propagate_attributes(session_id=sid, tags=list(trace_tags(state, ""))):
        out = graph.invoke(state, config={"callbacks": [handler], ...})

    final_content = final_ai_content(out)
    root.update(
        output=final_content,
        metadata=run_metadata(out) | {"tags": trace_tags(out, final_content)},
    )
    root.set_trace_io(input=user_message, output=final_content)
```

Ключевые моменты:
- `start_as_current_observation` создаёт root наружу от `graph.invoke` — LangChain callback прикрепляет всё дерево графа как children, верхнеуровневых дубликатов LangGraph-span не возникает.
- `propagate_attributes` внутри контекста пробрасывает `session_id` и `tags` в child-spans, которые создаёт handler.
- `set_trace_io(input=user_message, output=final_content)` задаёт I/O на уровне trace — Session view показывает только осмысленную пару «вопрос пользователя → финальный ответ», без LangGraph-мусора.
- При `client is None` runner делает прямой `graph.invoke(state, config={"recursion_limit": ..., "callbacks": []})` и возвращает `trace_url=None`.

---

## 5. Trace / span иерархия

```
Trace (1 user turn)
└── chefmate.run_agent                      [root span, созданный runner'ом]
    └── LangGraph                           [chain, от LangChain callback]
        ├── agent                           [chain — ReAct-нода]
        │   └── ChatOpenAI                  [generation: model, prompt,
        │                                    completion, tokens, cost]
        ├── tools                           [chain, только если были tool_calls]
        │   ├── search_recipes              [tool span]
        │   │   └── retrieval.pipeline      [@observe]
        │   │       ├── retrieval.bi_encode
        │   │       ├── retrieval.qdrant_search
        │   │       ├── retrieval.mmr
        │   │       └── retrieval.cross_encode
        │   ├── update_user_card            [tool span]
        │   └── web_search_cooking          [tool span]
        └── finalize                        [chain — safety-check нода]
```

Ноды `agent` / `tools` / `finalize` и tool spans инструментируются автоматически `FilteredCallbackHandler`. Retrieval-стадии — через `@observe` (v4 decorator) в `src/retrieval/pipeline.py`.

---

## 6. Что кладётся на root span

`trace_tags(state, final_content)` — список tags (пишется и на trace через `propagate_attributes`, и в metadata root span как `metadata["tags"]` для консистентности):

- Базовые: `chefmate`, `poc`.
- `used_web_search` — если `state["web_search_calls"] > 0`.
- `finalize_bounced` — если `state["finalize_retries"] > 0`.
- `force_stopped` — если в финальном `AIMessage.content` найден маркер принудительной остановки (`"достигнут лимит"`, `"исчерпан"`, `"не удалось найти безопасные"`).

`run_metadata(state)` — операционные счётчики на root span:

| Поле               | Источник                    |
| ------------------ | --------------------------- |
| `step_count`       | `state["step_count"]`       |
| `cost_usd`         | `round(state["cost_usd"], 5)` |
| `web_search_calls` | `state["web_search_calls"]` |
| `finalize_retries` | `state["finalize_retries"]` |
| `tools_used`       | отсортированный `set(ToolMessage.name)` |
| `messages_total`   | `len(state["messages"])`    |
| `session_id`       | `state["session_id"]`       |

Trace I/O: `input = user_message`, `output = final_ai_content(state)` (последний `AIMessage` без `tool_calls`).

---

## 7. Automatic instrumentation (LangChain callback)

`FilteredCallbackHandler` покрывает:
- LangGraph ноды (`agent`, `tools`, `finalize`) — chain spans.
- Tool calls через `ToolNode` — tool spans с input/output.
- LLM calls через `ChatOpenAI` — generation spans: `model`, `prompt`, `completion`, `usage` (input/output tokens), `cost_usd` (из Langfuse pricing table), `latency_ms`.

Фильтрация: ключ `messages` выкидывается из chain-level inputs/outputs. Generation child-span ноды `agent` содержит полный prompt/completion, так что информация не теряется.

После `graph.invoke` runner читает `handler.last_trace_id` и формирует clickable URL через `client.get_trace_url(trace_id=...)` (см. `get_trace_url` в `langfuse_client.py`).

---

## 8. Retrieval-инструментация (`@observe`)

В `src/retrieval/pipeline.py` стадии обёрнуты `@observe` из `langfuse` (v4 decorator):

| Span                        | Содержимое |
| --------------------------- | ---------- |
| `retrieval.pipeline`        | Parent для всех стадий; вход — bi/cross queries, HardFilter; выход — список recipe_ids + `RetrievalStats` |
| `retrieval.bi_encode`       | Латентность энкода запроса |
| `retrieval.qdrant_search`   | Qdrant query latency, число hits |
| `retrieval.mmr`             | MMR selection latency |
| `retrieval.cross_encode`    | Cross-encoder scoring latency |

Без Langfuse-клиента `@observe` — no-op.

---

## 9. Логирование stdout

Stdlib `logging.getLogger(__name__)` во всех модулях observability и runner. Формат — дефолтный logging, никакого structlog. Ключевые события:

- `runner`: `log.info("langfuse trace: %s", url)` после invoke (если trace_url есть).
- `langfuse_client`: `log.debug("langfuse disabled (missing keys)")`, `log.warning("langfuse trace url resolution failed: %s", e)`.
- Retrieval: предупреждения о soft-fallback и ошибках Qdrant живут в `src/retrieval/pipeline.py`.

Stdout-лог нужен для локальной разработки и для случаев, когда Langfuse недоступен.

---

## 10. Что НЕ логируется

| Что                                  | Почему                                                  |
| ------------------------------------ | ------------------------------------------------------- |
| Полный массив `state["messages"]` в chain span preview | Отфильтровано `FilteredCallbackHandler` (дубли в Session view). Полный prompt виден в generation span. |
| Полный текст `instructions` рецептов | Раздувает traces; доступно по `recipe_id` → Qdrant      |
| Raw embeddings                       | Тяжёлые и бессмысленные для анализа                     |
| API keys в headers                   | `redact_secrets=True` в Langfuse SDK (default)          |

Redaction allergens / health notes на PoC не реализован — при необходимости будет добавлен в `FilteredCallbackHandler`.

---

## 11. Настройки (`src/config/settings.py`)

Все поля уже есть в `Settings`:

| Env                      | Поле                     | Default                        |
| ------------------------ | ------------------------ | ------------------------------ |
| `LANGFUSE_PUBLIC_KEY`    | `langfuse_public_key`    | `None`                         |
| `LANGFUSE_SECRET_KEY`    | `langfuse_secret_key`    | `None`                         |
| `LANGFUSE_HOST`          | `langfuse_host`          | `https://cloud.langfuse.com`   |

Self-hosted Langfuse (Docker) в PoC не используется: cloud-only, host зафиксирован на `cloud.langfuse.com`. Self-host поднимается одной переменной `LANGFUSE_HOST=http://localhost:3000`, но это не входит в текущий `docker-compose.yml`.

---

## 12. Дашборд и SLO

Метрики собираются и фильтруются в Langfuse UI поверх tags / metadata. В коде alerting не реализован.

| Метрика                       | Источник                                  | SLO      |
| ----------------------------- | ----------------------------------------- | -------- |
| P50 / P95 trace latency       | auto                                      | ≤ 5s / ≤ 15s |
| Avg / P95 cost per trace      | auto (from LLM generations)               | ≤ $0.02 / ≤ $0.04 |
| Avg `step_count`              | metadata                                  | ≤ 5      |
| `force_stopped` rate          | tag `force_stopped`                       | < 2%     |
| `finalize_bounce_rate`        | tag `finalize_bounced` / metadata `finalize_retries` | < 5% |
| `low_confidence_rate`         | (future) tag `low_confidence` из `RetrievalStats.low_confidence` | < 15% |
| Web search usage rate         | tag `used_web_search` / metadata `web_search_calls` | ≤ 30% |
| Tool error rate               | span status                               | < 5%     |

---

## 13. Evals (отдельно от Langfuse)

Retrieval-eval лежит в `tests/eval/retrieval.py` и пишет результаты в JSON под `tests/eval_results/`. Post-hoc upload scores через `langfuse.score(...)` в PoC не используется — если потребуется, добавится как отдельный шаг runner'а eval'ов.

---

## Связь с другими документами
- Orchestrator (где встраиваются callbacks) — [orchestrator.md](orchestrator.md)
- Retriever (spans стадий) — [retriever.md](retriever.md)
- Governance / privacy — [../governance.md](../governance.md)
