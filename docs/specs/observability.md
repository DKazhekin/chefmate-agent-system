# Observability Spec

**Модуль:** `src/chefmate/observability/`
**Инструмент:** Langfuse (self-hosted Docker или Cloud)
**Назначение:** описать что логируется, как трейсятся шаги агента, какие метрики собираются и какие evals запускаются.

---

## 1. Цели observability


| Цель                        | Как достигается                                 |
| --------------------------- | ----------------------------------------------- |
| Дебаг многошаговых диалогов | Полные traces агентских шагов в Langfuse UI     |
| Контроль cost               | Per-LLM-call cost → aggregated на trace         |
| Контроль latency            | Per-span timing                                 |
| Eval качества               | Langfuse Evals на закреплённых датасетах        |
| Воспроизводимость           | Каждый tool call сохранён с args + result       |
| Regression detection        | Сравнение метрик между версиями промтов/моделей |


---

## 2. Модель данных Langfuse

```
Trace (1 user turn)
├── Span: agent_node iteration 1
│   └── Generation: LLM call (model, prompt, completion, tokens, cost)
├── Span: tool — search_recipes  (pure retrieval, no LLM inside)
│   ├── Span: stage_1_hard_filter (qdrant)
│   ├── Span: stage_2_bi_encoder (latency)
│   ├── Span: stage_3_mmr
│   └── Span: stage_4_cross_encoder (latency)
├── Span: agent_node iteration 2
│   └── Generation: LLM call
└── Score: eval results (set post-hoc)
```

---

## 3. Интеграция

### Auto-instrumentation через LangGraph callback

```python
from langfuse.callback import CallbackHandler

def langfuse_handler(session_id: str) -> CallbackHandler:
    return CallbackHandler(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        session_id=session_id,
        tags=["chefmate", "poc"],
    )

graph.invoke(state, config={"callbacks": [langfuse_handler(state["session_id"])]})
```

Langfuse SDK автоматически трейсит:

- LLM calls (если используется `langchain-openai`)
- LangGraph node executions (через callback hooks)

### Manual instrumentation в retriever

```python
from langfuse.decorators import observe, langfuse_context

@observe(name="search_recipes_pipeline")
def search_recipes_pipeline(input: SearchRecipesInput) -> SearchRecipesOutput:
    langfuse_context.update_current_observation(
        input=input.model_dump(exclude={"ingredients_text"}),
    )
    # ... stages ...
    langfuse_context.update_current_observation(
        output=result.model_dump(),
        metadata={"hard_filter_count": n_after_s1, "returned_candidates": len(result.recipes)},
    )
    return result
```

---

## 4. Что логируется

### Trace-level (1 user turn)


| Поле                          | Значение                                                       |
| ----------------------------- | -------------------------------------------------------------- |
| `session_id`                  | UUID сессии Streamlit                                          |
| `user_id`                     | `None` в PoC (анонимно)                                        |
| `input`                       | Последний HumanMessage пользователя                            |
| `output`                      | Финальный AIMessage                                            |
| `total_cost_usd`              | Сумма по всем LLM calls                                        |
| `total_latency_ms`            | От enter graph до exit                                         |
| `step_count`                  | Кол-во agent_node итераций                                     |
| `tags`                        | `["chefmate", "poc", "<env>"]`                                 |
| `metadata.user_card_snapshot` | UserCard в момент завершения (redacted allergens если opt-out) |


### Span (per tool call)


| Поле             | Значение                                                                   |
| ---------------- | -------------------------------------------------------------------------- |
| `name`           | `tool:search_recipes`, `tool:web_search_cooking`, ...                      |
| `input`          | Pydantic input как JSON                                                    |
| `output`         | Pydantic output как JSON (для recipes — только ids + titles, не full text) |
| `latency_ms`     |                                                                            |
| `metadata.error` | Если была ошибка                                                           |


### Generation (per LLM call)

Обрабатывается автоматически OpenAI SDK + Langfuse:

- `model`: `gpt-4o-mini`
- `prompt`: список messages
- `completion`: text + tool_calls
- `usage`: input_tokens, output_tokens
- `cost_usd` (автоматически из pricing table Langfuse)
- `latency_ms`

---

## 5. Что НЕ логируется (privacy / storage)


| Что                                  | Почему                                                     |
| ------------------------------------ | ---------------------------------------------------------- |
| Полный текст `instructions` рецептов | Раздувает traces, доступно через `recipe_id` → Qdrant      |
| Raw embeddings                       | Бессмысленны для анализа, тяжёлые                          |
| API keys в headers                   | `redact_secrets=True` в SDK                                |
| `health.allergens` / `health.notes`  | Redacted по умолчанию, unredacted при opt-in checkbox в UI |


---

## 6. Метрики (агрегаты для мониторинга)

Langfuse dashboard собирает:


| Метрика                               | SLO          | Alert на |
| ------------------------------------- | ------------ | -------- |
| P50 trace latency                     | ≤ 5s         | > 8s     |
| P95 trace latency                     | ≤ 15s        | > 20s    |
| Avg cost per trace                    | ≤ $0.02      | > $0.035 |
| P95 cost per trace                    | ≤ $0.04      | > $0.05  |
| Tool error rate                       | < 5%         | > 10%    |
| Avg step_count                        | ≤ 5          | > 8      |
| Force-stop rate                       | < 2%         | > 5%     |
| Empty retrieval rate (`NoCandidates`) | < 10%        | > 20%    |
| Web search usage rate                 | ≤ 30% traces | > 50%    |


В PoC alerts не подключены (только dashboards). Для production — Langfuse webhooks → Slack.

---

## 7. Evals

### Golden dataset

`data/eval/golden_v1.jsonl` — 50 сценариев вида:

```json
{
  "scenario_id": "s_0001",
  "user_card_input": {
    "health": {"allergens": ["gluten"]},
    "cooking": {"time_min": 30, "equipment": ["skillet"]},
    "servings": 2,
    "available_ingredients": ["chicken", "rice", "onion"]
  },
  "user_messages": ["Что приготовить на ужин?"],
  "expected_recipe_ids_any_of": ["r_0042", "r_0128", "r_0201"],
  "must_not_contain_allergen": "gluten",
  "tags": ["happy_path", "gluten_free"]
}
```

### Eval runner

`scripts/eval.py`:

1. Для каждого scenario — запустить graph
2. Собрать:
  - `recall@3`: intersection(returned_recipe_ids, expected_ids) / min(3, len(expected))
  - `constraint_compliance`: 0/1 (любой рецепт содержит allergen → fail)
  - `ingredient_utilization`: avg доля user ingredients в returned recipes
  - `latency_p50`, `latency_p95`
  - `cost_p50`
3. Залить scores обратно в Langfuse: `langfuse.score(trace_id=..., name="recall@3", value=...)`

### Run регулярно

- Перед изменениями промтов/моделей — baseline
- После — сравнение с baseline в Langfuse UI

### Manual eval

- 50 сценариев проходятся асессором (команда или сам автор) — оценка релевантности и качества объяснений
- Результаты записываются в Langfuse как scores с именем `human_relevance`, `human_explanation_quality`

---

## 8. Логирование в stdout (для локальной отладки)

В дополнение к Langfuse — structlog в stdout:

```python
import structlog
logger = structlog.get_logger()

logger.info("agent_node.enter", session_id=sid, step=step_count, cost=cost_acc)
logger.info("tool_call", tool="search_recipes", args_truncated=str(args)[:200])
logger.warning("retriever.too_restrictive", hard_filter_count=n, user_card_missing=missing)
logger.error("llm_call.failed", model="gpt-4o-mini", attempt=2, error=str(e))
```

Формат — JSON в production, console-friendly в dev. Полезно когда Langfuse недоступен или нужно быстро посмотреть.

## Связь с другими документами

- Что логируется по данным — [../diagrams/data-flow.md](../diagrams/data-flow.md)
- Privacy policy — [../governance.md](../governance.md)
- Serving (Langfuse Docker setup) — [serving.md](serving.md)
- Orchestrator (интеграция callbacks) — [orchestrator.md](orchestrator.md)

