# Retriever Spec

**Модуль:** `src/retrieval/`
**Назначение:** по намерению пользователя вернуть top-`k_final` рецептов, отвечающих жёстким safety-ограничениям и максимально релевантных предпочтениям. Выделен как отдельный pure-retrieval слой, вызываемый через tool `search_recipes`. Reasoning (финальный выбор, адаптация, shopping list) — на стороне агента.

Ключевые файлы:

- `src/retrieval/pipeline.py` — `RetrievalPipeline`, `HardFilter`, `RetrievalStats`, `QdrantUnavailable`.
- `src/retrieval/encoders.py` — lazy singletons `BiEncoder`, `CrossEncoder`.
- `src/tools/search_recipes.py` — tool wrapper, `build_queries`, `_format_recipe`.
- `src/config/settings.py` → `RetrievalSettings` — все knob'ы.

---

## 1. Источники данных

### Recipe dataset


| Параметр    | Значение                                                                                                                                                                                                                                                     |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Объём (PoC) | 2000–5000 рецептов                                                                                                                                                                                                                                           |
| Язык        | Русский                                                                                                                                                                                                                                                      |
| Источники   | Открытые датасеты (HuggingFace: `IlyaGusev/ru_recipes` и аналоги), этичный парсинг                                                                                                                                                                           |
| Формат      | JSONL `IndexedRecipe`: `{recipe_id, title, ingredients[], steps[], cook_time_min, prep_time_min, servings, cuisine, dish_type, dietary_tags, allergens, equipment, difficulty, source_url, source_domain, description, image_url, rating, title_normalized}` |
| Хранилище   | Сырое — `data/recipes_raw/` (gitignored); проиндексированное — `data/recipes_indexed/recipes.jsonl` + Qdrant                                                                                                                                                 |


### Что используется при retrieval

- **Dense vector** (dim=1024, от `deepvk/USER-bge-m3`) — основа семантического поиска.
- **Payload** (метаданные) — `allergens`, `dietary_tags`, `equipment`, `cook_time_min`, `prep_time_min`, `servings`, `cuisine`, `dish_type`, `difficulty`, `source_domain`, `title`, `ingredients`, `steps`, `description`.

---

## 2. Индекс

### Qdrant collection


| Параметр                  | Значение                                                                                        |
| ------------------------- | ----------------------------------------------------------------------------------------------- |
| Collection                | `recipes_v1` (`settings.qdrant_collection`)                                                     |
| Vector size               | 1024 (`settings.embed_dim`)                                                                     |
| Distance                  | Cosine                                                                                          |
| Quantization              | не используется на PoC                                                                          |
| Point ID                  | `uuid5(NAMESPACE, recipe_id)` — детерминистичный, переупсерт идемпотентен                       |
| Payload indexes (keyword) | `cuisine`, `dish_type`, `difficulty`, `source_domain`, `dietary_tags`, `equipment`, `allergens` |
| Payload indexes (integer) | `cook_time_min`, `prep_time_min`, `servings`                                                    |
| Deployment                | Docker: `qdrant/qdrant:latest`, REST 6333 / gRPC 6334                                           |


### Offline indexing pipeline

```
data/recipes_raw/
  ↓  (normalize, dedupe, allergen regex)
data/recipes_indexed/recipes.jsonl  (IndexedRecipe)
  ↓  embeddings.npy + embedding_ids.json  (USER-bge-m3, L2-normalized)
  ↓  src.indexing.build_index
Qdrant.upsert(point_id=uuid5(recipe_id), vector, payload)
```

Детали этапов — `src/indexing/CLAUDE.md`. Allergens проставляются детерминистично (regex) на Normalize; LLM-классификатор их не переписывает (defense in depth, см. §6).

---

## 3. Search pipeline (4 stages)

Retriever — **pure retrieval layer**, без LLM внутри. Формирование двух запросов и парсинг результата — в `src/tools/search_recipes.py`.

### Two queries (формируются tool'ом)

`build_queries(intent, user_card)` возвращает пару:

- `**bi_query`** = `intent` + список `available_ingredients`. Симметрично тексту, которым эмбеддился рецепт — этого достаточно для bi-encoder'а.
- `**cross_query**` = `intent` + ingredients + `Диета: ...` + `Кухни: ...` + `Предпочтения: ...` + `Контекст: ...`. **Allergens НЕ включаются** — hard filter их уже отсёк, а упоминание «без орехов» в запросе только шумит (cross-encoder может подтянуть рецепты, где орехи явно упомянуты в тексте).

### Stage 1. Hard Filter (Qdrant payload)

`HardFilter` (Pydantic) проецируется из `UserCard.to_hard_filter()`:

```python
class HardFilter(BaseModel):
    max_cook_time_min: int | None = None
    available_equipment: list[str] | None = None
    allergens_excluded: list[str] = []
    dietary_required: list[str] = []       # ranking signal + implied allergens
    exclude_recipe_ids: list[str] = []     # from UserCard.rejected_recipe_ids
```

Scope — **safety-critical + capacity**:

1. **Allergens** (safety). `payload.allergens ∩ effective_excluded == ∅`, где
  `effective_excluded = user.allergens_excluded ∪ implied(user.dietary_required)`.
   `_IMPLIED_ALLERGENS_BY_DIETARY`: `vegan → {dairy, eggs, fish, shellfish}`, `vegetarian → {fish, shellfish}`, `lactose_free → {dairy}`, `gluten_free → {gluten}`. Это компенсирует drift offline-классификатора: если LLM пометила рецепт `vegan`, но regex нашёл `dairy`, веган-пользователь без явного списка аллергенов всё равно не получит этот рецепт.
2. **Cook time** (capacity). `FieldCondition(key="cook_time_min", range=Range(lte=max_cook_time_min))`.
3. **Equipment** (capacity). `must_not(MatchAny(any=[e for e in EQUIPMENT_VOCAB if e not in user.available_equipment]))` — рецепт отсекается, если требует технику, которой у пользователя нет.
4. **Rejected recipes** (dialogue). `must_not(FieldCondition(key="recipe_id", match=MatchAny(any=exclude_recipe_ids)))`.

**Dietary НЕ в hard filter.** Покрытие `payload.dietary_tags` в corpus ≈ 42% — жёсткий match выбрасывает большинство пригодных рецептов. Dietary работает как ranking signal через cross-encoder (в `doc_text` — `Диет-теги: ...`, в `cross_query` — `Диета: ...`) + через implied allergens выше.

Пустые / `None` поля пропускают соответствующую клаузу.

### Stage 2. Bi-encoder retrieval

```python
q_vec = bi_encoder.encode([bi_query])[0]          # (1024,), L2-normalized
hits  = qdrant.query_points(
    collection_name="recipes_v1",
    query=q_vec.tolist(),
    query_filter=hard_filter,
    limit=k_bi,                                   # default 150
    with_payload=True,
    with_vectors=True,                            # нужно для MMR
).points
```

Модель: `deepvk/USER-bge-m3` (1024d, RU-tuned). Сетевые ошибки → `QdrantUnavailable` (ловится в tool).

### Stage 2b. Soft fallback (двухступенчатый)

- Если `len(hits) < soft_fallback_threshold` (20) **и** `max_cook_time_min is not None` → повторяем Qdrant search без time cap. `stats.fallback_used = True`.
- Если после ослабления всё ещё `< threshold` → `status = too_restrictive`.
- Если `len(hits) == 0` (даже после ослабления) → `status = no_candidates`, ранний выход.

Equipment при fallback НЕ ослабляется — это физическое ограничение (нет духовки → нет запечённого).

### Stage 3. MMR diversification

`_mmr_select(q_vec, doc_embs, k=k_mmr, lambda_=mmr_lambda)` — чистый numpy на L2-normalized векторах:

```
score(d) = λ · sim(q, d) − (1 − λ) · max_{s ∈ selected} sim(d, s)
```

Default `k_mmr = 10`, `mmr_lambda = 0.9` — MMR мягко срезает near-duplicates, почти следуя порядку bi-encoder.

### Stage 4. Cross-encoder reranking

```python
docs   = [_doc_text_for_rerank(h.payload) for h in mmr_hits]
scores = cross_encoder.score(cross_query, docs)
order  = np.argsort(-scores)[:k_final]
```

Модель: `BAAI/bge-reranker-v2-m3` (multilingual SOTA).

`_doc_text_for_rerank` (НЕ truncate'им ingredients/steps; только `description` — до 300 символов):

```
{title}
Кухня: {cuisine} | Тип: {dish_type}
Диет-теги: {tags}
Ингредиенты: {names, ...}
[Описание: {description[:300]}]
```

**Allergens в doc_text НЕ включаются** — hard filter их уже отсёк, их упоминание в cross-encoder только размывает сигнал.

### Финальный выход pipeline

`(list[RetrievedRecipe], RetrievalStats)`:

```python
class RetrievedRecipe(BaseModel):
    recipe_id: str
    title: str
    score: float        # final cross-encoder relevance
    bi_score: float     # cosine from bi-encoder stage
    payload: dict       # full payload incl. steps, ingredients, cuisine, ...

class RetrievalStats(BaseModel):
    status: RetrievalStatus       # ok | too_restrictive | no_candidates
    qdrant_hits: int
    after_mmr: int
    after_rerank: int
    fallback_used: bool = False
    low_confidence: bool = False
    top1_score: float | None = None
    bi_query: str | None = None
    cross_query: str | None = None
    latency_ms: dict[str, float]  # encode / qdrant / mmr / rerank / total
```

`low_confidence = top1_score < low_confidence_threshold` (default 0.3) — сигнал агенту о слабом совпадении.

---

## 4. Tool contract `search_recipes`

Декоратор `@tool` из `langchain_core.tools`. Сигнатура намеренно минимальна:

```python
@tool
def search_recipes(intent: str, state: Annotated[dict, InjectedState]) -> str: ...
```

- `intent` — короткая фраза намерения ("быстрый ужин на двоих", "лёгкий завтрак с овсянкой"). Всё остальное (ingredients, allergens, diet, cuisines, context, rejected_ids) подставляется из `UserCard` через `InjectedState` — дублировать в `intent` не нужно.
- `max_results` **не exposed** наружу; `k_final` управляется через `settings.retrieval`.
- Pipeline — lazy singleton через `@lru_cache(maxsize=1)` в `_get_pipeline()`.

**Возвращает `str`** с маркером статуса в первой строке:


| Маркер                      | Когда                                                                                       | Что делать агенту                                    |
| --------------------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `[OK]`                      | Нормальный результат, ≥ soft_fallback_threshold кандидатов, top1_score ≥ 0.3                | Показать рецепты                                     |
| `[WARN:SoftFallback]`       | Time cap был снят (`stats.fallback_used`)                                                   | Показать, но предупредить, что не всё укладывается   |
| `[WARN:TooRestrictive]`     | После fallback всё ещё < threshold                                                          | Предложить пользователю ослабить фильтры             |
| `[WARN:LowConfidence]`      | `top1_score < low_confidence_threshold` (0.3)                                               | Предупредить или вызвать `web_search_cooking`        |
| `[ERROR:NoCandidates]`      | 0 hits даже после fallback                                                                  | Fallback на `web_search_cooking` с `recipe_fallback` |
| `[ERROR:QdrantUnavailable]` | `QdrantUnavailable` перехвачен (`UnexpectedResponse`/`ApiException`/`Connection`/`Timeout`) | Сообщить пользователю, degrade gracefully            |


Маркеры могут комбинироваться (`[WARN:SoftFallback]` + `[WARN:LowConfidence]`), выводятся в шапке ответа.

### Формат каждого рецепта (`_format_recipe`)

```
{i}. {title}
   Кухня: {cuisine} | Тип: {dish_type} | Время: {cook_time_min} мин
   Диет-теги: {tags}
   Ингредиенты:
      - {name} [(опционально)]
      ...
   Приготовление:
      1. {step}
      2. ...
   recipe_id={recipe_id}
```

Принципиальные моменты:

- Ингредиенты — **только названия**, без `quantity`/`unit`/`servings`. Количество — safety preference пользователя (готовим от имеющегося, масштаб считает агент).
- Шаги приготовления — **полные, без truncate**: агент переписывает рецепт своими словами, ему нужен полный контекст.
- `recipe_id` — технический handle для `update_user_card` (`rejected_recipe_ids`, `selected_recipe_id`).
- `source_url`, `image_url`, `servings` — **не выводятся** в tool output (UI достаёт их из payload отдельно).

---

## 5. Настройки (`settings.retrieval`)

Tuned defaults (см. `tests/eval_results/tuning_summary.md`):


| Параметр                   | Default | Смысл                                                                 |
| -------------------------- | ------- | --------------------------------------------------------------------- |
| `k_bi`                     | 150     | Ширина bi-encoder'а. Переживает strict hard-filter сценарии.          |
| `k_mmr`                    | 10      | Пул для cross-encoder'а. Расширение ухудшает MRR/NDCG.                |
| `k_final`                  | 7       | Финальный top для tool output (headroom над 3, что показывает агент). |
| `mmr_lambda`               | 0.9     | MMR почти следует bi-encoder'у, только срезает near-duplicates.       |
| `soft_fallback_threshold`  | 20      | Порог для снятия time cap.                                            |
| `low_confidence_threshold` | 0.3     | Порог top1 cross-encoder score для `[WARN:LowConfidence]`.            |


Env-override через `RETRIEVAL__K_FINAL=5` и т.д.

### Baseline measurements (golden set, GPU)

- recall@5 = **0.767**
- MRR = **0.499**
- NDCG@5 = **0.562**
- latency p50 = **172 ms**, p95 = **206 ms**

Baseline (50/0.5 перед tuning'ом): recall@5 = 0.600, p50 = 655 ms.

---

## 6. Defense in depth для allergen safety

Три независимых слоя:

1. **Offline** — `src/safety/allergens.py::detect_allergens` (regex по ингредиентам) → `payload.allergens` при индексировании. LLM-классификатор не может перезаписать.
2. **Retrieval** (этот модуль) — hard filter с `effective_excluded` (явные + implied по dietary).
3. **Post-answer** — `src/agents/finalize.py` сканирует финальный `AIMessage` и отбрасывает обратно агенту, если обнаружен утечённый аллерген. 

---

## 7. Ограничения и edge cases


| Случай                                           | Обработка                                                                                          |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| < 20 рецептов после hard filter + time cap задан | Soft fallback: retry без `max_cook_time_min`, `fallback_used=True`.                                |
| < 20 и после fallback                            | `status = too_restrictive` → `[WARN:TooRestrictive]`, агент предлагает ослабить фильтры.           |
| 0 рецептов после всех попыток                    | `status = no_candidates` → `[ERROR:NoCandidates]`, агент вызывает `web_search_cooking`.            |
| Низкий top-1 cross-encoder score (< 0.3)         | `low_confidence=True` → `[WARN:LowConfidence]`.                                                    |
| Пользователь указал ингредиент не из базы        | Bi-encoder справляется семантически; агент нормализует синонимы при формулировке `intent`.         |
| Повторный запрос после отказа                    | `UserCard.rejected_recipe_ids` → `HardFilter.exclude_recipe_ids` → `must_not(recipe_id)` в Qdrant. |
| Qdrant недоступен                                | `QdrantUnavailable` (custom exception) → `[ERROR:QdrantUnavailable]`.                              |


---

## 8. Производительность


| Stage                | CPU latency (p50) | GPU latency (p50)               |
| -------------------- | ----------------- | ------------------------------- |
| 1. Bi-encoder encode | ~50 ms            | ~15 ms                          |
| 2. Qdrant search     | ~20 ms            | ~20 ms                          |
| 3. MMR (numpy)       | ~5 ms             | ~5 ms                           |
| 4. Cross-encoder     | ~1500 ms          | ~130 ms                         |
| **Total**            | ~1.6 s            | **~172 ms (p50), 206 ms (p95)** |


Укладываемся в SLO: p50 ≤ 700 ms, p95 ≤ 900 ms (GPU, warm cache).

---

## 9. Observability

Каждая стадия обёрнута в `@observe` (Langfuse v4). Spans:

- `retrieval.pipeline` — parent, весь tool call.
- `retrieval.bi_encode`
- `retrieval.qdrant_search`
- `retrieval.mmr`
- `retrieval.cross_encode`

No-op, если Langfuse keys не сконфигурированы. `RetrievalStats.latency_ms` — локальный fallback для метрик.

---

## 10. Known limitations

- Нет канонической базы ингредиентов (IKB) → shopping list формирует LLM (может ошибиться в единицах). Future Work.
- Session-only персонализация (через `UserCard`) → long-term profile — Future Work.
- Cross-encoder на CPU добавляет ~1.5 s; managed GPU сокращает до ~130 ms.
- Corpus 2–5k рецептов — production нужно ≥ 50k.

---

## Связь с другими документами

- Tool contract — [tools.md](tools.md)
- Архитектурные решения — [../system-design.md](../system-design.md)
- Pipeline диаграмма — [../diagrams/workflow.md](../diagrams/workflow.md)
- Data collection — [data-collection.md](data-collection.md)
- Retrieval-tuning baseline — `tests/eval_results/tuning_summary.md`

