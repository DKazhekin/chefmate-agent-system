# Retriever Spec

**Модуль:** `src/chefmate/retriever/`
**Назначение:** по запросу агента вернуть top-3 рецепта, отвечающих жёстким ограничениям пользователя и максимально релевантных его предпочтениям. Выделен как отдельный модуль, вызываемый через tool `search_recipes`.

---

## 1. Источники данных

### Recipe dataset


| Параметр                                                                           | Значение                                                                                                      |
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Объём (PoC)                                                                        | 2000–5000 рецептов                                                                                            |
| Язык                                                                               | Русский                                                                                                       |
| Источники                                                                          | Открытые датасеты (HuggingFace: `IlyaGusev/ru_recipes` и аналоги), этичный парсинг открытых кулинарных сайтов |
| Формат                                                                             | JSONL: `{recipe_id, title, ingredients_text, instructions, source_url}`                                       |
| Хранилище сырого — `data/recipes.jsonl` (gitignored), проиндексированного — Qdrant |                                                                                                               |


### Что используется при retrieval

- **Dense vector** (dim=1024, от `deepvk/USER-bge-m3`) — основа семантического поиска
- **Payload** (метаданные) — `allergens`, `dietary_tags`, `time_min`, `equipment`, `cuisine`, `dish_type`, `servings`, `title`, `ingredients_text`, `instructions`

---

## 2. Индекс

### Qdrant collection


| Параметр                  | Значение                                                                                    |
| ------------------------- | ------------------------------------------------------------------------------------------- |
| Collection                | `recipes_v1`                                                                                |
| Vector size               | 1024                                                                                        |
| Distance                  | Cosine                                                                                      |
| Quantization              | не используется для PoC (размер БД мал)                                                     |
| Индекс для payload filter | `allergens`, `dietary_tags`, `time_min`, `equipment` — добавлены как indexed payload fields |
| Deployment                | Docker: `qdrant/qdrant:latest`, порт 6333 (REST) / 6334 (gRPC)                              |


### Offline indexing pipeline

```
recipes.jsonl
  ↓
Parser (normalize, dedupe by title+source)
  ↓
For each recipe:
  ├── LLM classification (gpt-4o-mini, 1 call):
  │     {dietary_tags, allergens, time_min, equipment, cuisine, dish_type}
  └── Bi-encoder embedding: encode(title + ingredients + instructions[:500])
  ↓
Qdrant.upsert(id=recipe_id, vector=embedding, payload={...})
```

**Промт классификатора (выжимка):**

> Ты классификатор рецептов. Проанализируй рецепт и верни JSON строго по схеме:
>
> - dietary_tags: подмножество [vegan, vegetarian, gluten_free, lactose_free, keto, low_carb]
> - allergens: подмножество [gluten, dairy, eggs, nuts, soy, fish, shellfish, peanuts]
> - time_min: int — общее время приготовления
> - equipment: подмножество [skillet, oven, slow_cooker, blender, grill, microwave, steamer, no_equipment]
> - cuisine: одно из [russian, italian, asian, mexican, middle_eastern, european, other]
> - dish_type: одно из [soup, main, salad, side, dessert, breakfast, snack]

**Стоимость:** ~$0.0002 на рецепт × 5000 = ~$1. Время: ~10 минут с параллельностью.

**Идемпотентность:** Upsert по `recipe_id` — повторный запуск не создаст дубликаты.

---

## 3. Search pipeline (4 stages)

Retriever — **pure retrieval layer**, без LLM внутри. Reasoning (выбор финального top-3, shopping list, rationale) выполняет агент после получения кандидатов. Обоснование — see system-design §ADR-003.

### Stage 1. Hard Filter (Qdrant payload)

```python
qdrant_filter = Filter(
    must_not=[
        FieldCondition(key="allergens", match=MatchAny(any=input.constraints.allergens))
    ],
    must=[
        FieldCondition(key="time_min", range=Range(lte=input.constraints.max_time_min)),
        FieldCondition(key="equipment", match=MatchExcept(
            except_=[e for e in ALL_EQUIPMENT if e not in input.constraints.equipment]
        )),
    ]
)
if input.constraints.dietary_style:
    qdrant_filter.must.append(
        FieldCondition(key="dietary_tags", match=MatchValue(value=input.constraints.dietary_style))
    )
```

- Возвращает **все** подходящие рецепты (не top-N) как базу для семантического поиска
- Если < 20 результатов — tool возвращает ошибку `TooRestrictive`, агент решает ослабить (например, убрать `time_min`)

### Stage 2. Bi-encoder retrieval

Query приходит от агента готовым (`SearchRecipesInput.query`) — агент сам формулирует его из UserCard и контекста диалога. Внутреннего LLM-rewriter нет, see [system-design.md §ADR-003](../system-design.md).

```python
query_vec = bi_encoder.encode(input.query, normalize_embeddings=True)
hits = qdrant.search(
    collection_name="recipes_v1",
    query_vector=query_vec,
    query_filter=qdrant_filter,   # из Stage 1
    limit=50,
    with_payload=True,
    with_vectors=True,            # нужны для MMR на следующем этапе
)
```

- Модель: `deepvk/USER-bge-m3`
- Latency: ~50ms на CPU для одного encode, Qdrant search < 20ms при 5k точек

### Stage 3. MMR diversification

```python
def mmr_select(
    candidates: list[Hit],
    query_vector: np.ndarray,
    k: int = 15,
    lambda_mult: float = 0.5,
) -> list[Hit]:
    selected, pool = [], list(candidates)
    while len(selected) < k and pool:
        best_score, best_idx = -float("inf"), -1
        for i, cand in enumerate(pool):
            relevance = cand.score
            if not selected:
                diversity_penalty = 0.0
            else:
                diversity_penalty = max(
                    cosine_sim(cand.vector, s.vector) for s in selected
                )
            mmr = lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty
            if mmr > best_score:
                best_score, best_idx = mmr, i
        selected.append(pool.pop(best_idx))
    return selected
```

- λ=0.5 — баланс релевантность/разнообразие
- Цель: избежать 10 вариаций одного и того же плова в выдаче

### Stage 4. Cross-encoder reranking

```python
pairs = [(input.query, format_recipe(r)) for r in mmr_candidates]
scores = cross_encoder.predict(pairs)  # batch=15
reranked = sorted(zip(mmr_candidates, scores), key=lambda x: -x[1])[:input.max_results]
```

- Модель: `BAAI/bge-reranker-v2-m3` (568M params, multilingual SOTA)
- `format_recipe(r)` = `f"{r.title}. Ингредиенты: {r.ingredients_text}. {r.instructions[:300]}"`
- Возвращает `input.max_results` кандидатов (default 10, range 3–20) — **это финальный выход tool**
- Latency: ~1.5s на CPU для 15 пар, ~300ms на GPU

### Финальный выход tool

Список `RecipeCandidate` с полями: `recipe_id`, `title`, `ingredients`, `instructions` (truncated до 400 символов в tool response; полные — остаются в Qdrant для UI), `time_min`, `allergens`, `dietary_tags`, `cuisine`, `cross_encoder_score`. Никакого `shopping_list` и `rationale` — это формирует агент в финальном AIMessage на основе UserCard и выбранных кандидатов.

---

## 4. Ограничения и edge cases


| Случай                                              | Обработка                                                                                                                            |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| < 20 рецептов после hard filter                     | Возвращается `TooRestrictive` с подсказкой: «ослабь time_min или убери dietary_style». Агент в диалоге предлагает пользователю выбор |
| Пустой результат после hard filter                  | Возвращается `NoCandidates` — агент предлагает web_search_cooking                                                                    |
| Cross-encoder выдал низкие скоры (< 0.3 у top-1)    | В response указывается флаг `low_confidence=true` — агент учитывает это в финальном объяснении или запрашивает web_search            |
| Пользователь указал ингредиент, которого нет в base | Не проблема для bi-encoder (семантика); агент при составлении `query` нормализует синонимы на основе контекста диалога               |
| Повторный запрос (тот же контекст)                  | Используется `exclude_recipe_ids` из `UserCard.dialogue.rejected_recipes` чтобы не предлагать отклонённые                            |


---

## 5. Производительность


| Stage                  | CPU latency (p50) | GPU latency (p50) | Cost |
| ---------------------- | ----------------- | ----------------- | ---- |
| 1. Hard filter         | 15ms              | —                 | —    |
| 2. Bi-encoder + Qdrant | 70ms              | 30ms              | —    |
| 3. MMR (numpy)         | 10ms              | —                 | —    |
| 4. Cross-encoder       | 1500ms            | 300ms             | —    |
| **Total (tool)**       | **~1.6s**         | **~0.35s**        | **$0** |


Tool стал существенно дешевле и быстрее после выноса query-rewriting и judge на агента. Один дополнительный agent_node вызов (~$0.001–0.002, ~1.5s) суммарно даёт такую же economics как раньше, но с преимуществами separation of concerns (см. [system-design.md §ADR-003](../system-design.md)).

Укладываемся в SLO p50 ≤ 5s (в рамках одного tool call; с учётом agent overhead общий p50 ≤ 5s тоже достижим).

---

## 6. Ограничения (known limitations)

- Нет канонической базы ингредиентов → shopping list генерирует LLM (может ошибиться в единицах измерения). Future Work — IKB.
- Нет персонализации по истории сессий (session-only) → Future Work — long-term profile.
- Cross-encoder на CPU добавляет ~1.5s; если перейдём на managed GPU — сократится до ~300ms.
- База 2–5k рецептов — для production нужно ≥ 50k.

---

## Связь с другими документами

- Tool contract — [tools.md](tools.md)
- Архитектурные решения — [../system-design.md](../system-design.md)
- Pipeline диаграмма — [../diagrams/workflow.md](../diagrams/workflow.md)

