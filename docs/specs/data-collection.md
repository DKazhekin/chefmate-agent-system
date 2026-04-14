# Data Collection Spec

**Модуль:** `src/indexing/`
**Назначение:** собрать корпус русскоязычных рецептов, нормализовать, дедуплицировать, стратифицированно сэмплировать, разметить через LLM и загрузить в Qdrant. Pipeline — **offline, идемпотентный**, запускается один раз на версию датасета.

Ключевые файлы:
- `src/indexing/schemas.py` — `RawRecipe`, `NormalizedRecipe`, `IndexedRecipe`, `Ingredient`.
- `src/indexing/scrape_gastronom.py`, `src/indexing/scrape_say7.py` — JSON-LD scrapers.
- `src/indexing/utils.py` — HTTP client, robots.txt, rate limiter, disk cache, JSON-LD helpers, `compute_recipe_id`.
- `src/indexing/normalize.py` — ingredient parser, units, allergens regex, quality gates.
- `src/indexing/dedupe.py` — Jaccard LSH + USER-bge-m3 cosine, AND-gate, union-find.
- `src/indexing/sample.py` — stratified sample by `source_category`, large-remainder allocation.
- `src/indexing/classify.py` — gpt-4o-mini via OpenRouter + Pydantic Structured Outputs.
- `src/indexing/reembed.py` — рефреш embeddings по финальному корпусу.
- `src/indexing/build_index.py` — Qdrant upsert с payload indexes.
- `src/safety/allergens.py` — canonical allergen lexicon (shared с finalize node).
- `src/models/enums.py` — closed vocabs (`AllergenTag`, `DietaryTag`, `EquipmentTag`, `ClassifierEquipmentTag`).
- `prompts/classify.md` — system-prompt классификатора.

---

## 1. Источники

| # | Источник | Метод | Формат | Rate | Yield после дедупа |
|---|----------|-------|--------|------|--------------------|
| 1 | gastronom.ru | `scrape_gastronom.py` — sitemap walker + JSON-LD | schema.org/Recipe (полный) | 1 req/s | ≈ 20k |
| 2 | say7.info | `scrape_say7.py` — sitemap walker + JSON-LD | schema.org/Recipe (полный) | 1 req/s | ≈ 2k |

Общий scraping-протокол (`src/indexing/utils.py`):

- **User-Agent:** `ChefMate-ITMO-Research/0.1 (+https://github.com/itmo/chefmate)` — идентифицируемый.
- **robots.txt** проверяется через `urllib.robotparser.RobotFileParser` перед обходом (`make_robot_parser`).
- **Rate limit:** `RateLimiter(min_interval_sec=1.0)` — одна глобальная per-domain блокировка.
- **Retry:** `tenacity.retry` — 3 попытки, exponential backoff 2–30s, ретраятся только `httpx.HTTPError` / `TimeoutException`. На `429/503` — дополнительная пауза 60s и raise (внешний retry подхватит).
- **Disk cache:** `DiskCache` — gzipped HTML, ключ `sha1(url)`, путь `data/recipes_raw/<domain>/cache/<aa>/<hex>.html.gz`. Повторный re-parse не ходит в сеть.
- **Output:** NDJSON `data/recipes_raw/<domain>.jsonl`, по одному `RawRecipe` на строку (orjson).
- **Атрибуция:** `source_url` хранится в Qdrant payload, агент цитирует источник в финальном ответе.
- **Не-редистрибуция:** `data/recipes_raw/` в `.gitignore`.

`povarenok.ru`, `eda.ru`, `food.ru` исключены: UGC-шум / SPA / нет JSON-LD.

---

## 2. Layered schema

Три Pydantic-слоя, по одному на этап pipeline. Каждый сохраняется на диск (`data/recipes_*/recipes.jsonl`) и служит чекпоинтом для рестарта.

### 2.1 `RawRecipe` — слой 0 (scraped)

Сырые поля JSON-LD + метаданные источника. Без нормализации.

```python
class RawRecipe(BaseModel):
    recipe_id: str                 # sha1(source_domain + source_path)[:16]
    source_domain: str
    source_url: str
    scraped_at: datetime
    title: str
    description: str | None = None
    ingredients_raw: list[str] = []
    steps_raw: list[str] = []
    servings: int | None = None
    cook_time_min: int | None = None
    prep_time_min: int | None = None
    image_url: str | None = None
    source_category: str | None = None
    nutrition: dict | None = None
    rating: float | None = None
```

`recipe_id` — `sha1(source_domain + source_path)[:16]` (16 hex), see `utils.compute_recipe_id`. 16 hex дают ~2^64 id-пространство, коллизий на 7k рецептов ожидается 0.

### 2.2 `NormalizedRecipe` — слой 1 (parsed + allergens)

Добавляет: распарсенные `ingredients: list[Ingredient]`, очищенные `steps: list[str]`, `title_normalized`, и — критично — **`allergens: list[AllergenTag]`**, проставленные детерминистически regex'ом в этой же стадии.

```python
class Ingredient(BaseModel):
    name: str               # canonical russian, lower-case
    quantity: float | None
    unit: str | None        # one of canonical units (см. §3)
    raw: str                # original line for traceability
    optional: bool = False
```

### 2.3 `IndexedRecipe` — слой 2 (LLM-classified)

Наследует все поля `NormalizedRecipe` и добавляет LLM-разметку: `cuisine`, `dish_type`, `dietary_tags`, `equipment`, `difficulty`.

**`allergens` наследуются без изменений** — LLM-классификатор не имеет к ним доступа и не может перезаписать. Это жёсткий defense-in-depth слой для safety-critical сигнала (см. retriever.md §6).

---

## 3. Units normalization

Канонический словарь (`normalize.UNIT_ALIASES`) сводит написания единиц к набору:

```
г, кг, мл, л, шт, ст.л., ч.л., стакан, щепотка, зубчик, пучок,
долька, банка, пачка, упаковка, капля, по_вкусу
```

Матчинг — по longest-prefix (отсортировано по длине alias desc, см. `_UNIT_KEYS_SORTED`) с проверкой word boundary. Количество — фракция `1/2`, диапазон `1-2` (берётся среднее), десятичное `1,5`/`1.5`/`100`.

**Density-conversion стаканов → граммы не делается** — источник данных неоднороден, per-ingredient-density-таблица дала бы больше ложной точности, чем пользы. Стаканы/ложки сохраняются как есть; в финальном tool output количеств нет (см. retriever.md §4).

---

## 4. Normalize quality gates (`src/indexing/normalize.py`)

Рецепт проходит **два gate'а**, иначе уходит в `data/recipes_normalized/rejected.jsonl` с причиной.

### Gate 1 — structural

- `title` непустой.
- `len(ingredients_raw) ≥ MIN_INGREDIENTS` (`= 3`).
- `len(steps_clean) ≥ MIN_STEPS` (`= 2`). `steps_clean` — после split по параграфам, снятия HTML, удаления пустых.
- Присутствует хотя бы одно из `cook_time_min` / `prep_time_min`.

### Gate 2 — parseability

`≥ PARSE_RATE_THRESHOLD = 0.9` строк ингредиентов успешно парсятся `parse_ingredient` в непустое `name`. Это ловит скопированные без форматирования блоки («Сырые ингредиенты по вкусу» и т.п.).

### Allergen detection (deterministic)

```python
allergens = detect_allergens(raw.ingredients_raw)
```

`src.safety.allergens.detect_allergens` прогоняет **9 canonical regex-паттернов** (по одному на семью: `gluten`, `dairy`, `eggs`, `nuts`, `peanuts`, `fish`, `shellfish`, `soy`, `sesame`) по конкатенированному тексту ингредиентов. Паттерны покрывают скрытые синонимы (`казеин`, `сыворотка`, `лактоза` → dairy; `меланж` → eggs; `тахина` → sesame; и т.д.).

Тот же лексикон используется online в `finalize_node` — одна канонической точка правды, drift между offline и online исключён.

### Output

- `data/recipes_normalized/recipes.jsonl` — NDJSON `NormalizedRecipe`.
- `data/recipes_normalized/rejected.jsonl` — `{recipe_id, source_url, title, reason, source_file}`.
- `data/recipes_normalized/stats.json` — `{in, out, rejected, duplicates_in_input, rejection_reasons, allergen_distribution}`.

Типичный rejection breakdown на gastronom + say7: ~30–40% отсев (в основном по `structural:few_ingredients` и `structural:no_time` для статей/коллекций).

---

## 5. Dedupe (`src/indexing/dedupe.py`)

Двухстадийный **AND-gate**: пара рецептов признаётся дубликатом, только если выполнены оба условия. Один порог для всех пар — per-source (`same-domain` / `cross-domain`) дифференциации нет.

### 5.1 Тюнинги

| Knob | Default | Смысл |
|------|---------|-------|
| `JACCARD_GATE` | `0.80` | Exact ingredient-Jaccard порог |
| `COSINE_GATE` | `0.88` | Cosine USER-bge-m3 порог |
| `LSH_BLOCK_THRESHOLD` | `0.70` | Loose blocking для recall кандидатов |
| `MINHASH_PERM` | `128` | Перестановок в MinHash |
| `COSINE_TOPK` | `20` | Top-K соседей на строку для cosine candidates |
| `COSINE_PRESCORE_MIN` | `0.70` | Skip candidates clearly ниже gate |
| `EMBED_MODEL` | `deepvk/USER-bge-m3` | Bi-encoder (тот же, что online) |
| `EMBED_MAX_LEN` | `256` | На dedupe — только title + top-5 ingredients |
| `TOP_INGREDIENTS_IN_EMBED_TEXT` | `5` | Сколько ингредиентов попадает в текст для dedupe-embedding |
| `COSINE_CHUNK` | `2000` | Строк на chunk при pairwise cosine (GPU) |

### 5.2 Pipeline

```
NormalizedRecipe[]
  ↓  _canon_ingredient (stop-modifiers + non-word strip)
ingredient token sets
  ├─► MinHashLSH(threshold=0.70) → jaccard candidate pairs
  └─► embed(title + top-5 ingredients) → USER-bge-m3
       ↓
       top-K nearest cosine per row (≥ 0.70) → cosine candidate pairs
  ↓
score_and_gate: exact_jaccard(a,b) ≥ 0.80 AND cosine(a,b) ≥ 0.88
  ↓
edges → UnionFind → connected components (clusters)
```

**Зачем AND-gate.** Single-signal thresholds вызывали chaining: разные рецепты, шарящие базовый набор ингредиентов (мука+яйца+сахар), получали высокий Jaccard и сливались в один cluster. Cosine alone притягивал стилистически похожие, но семантически разные тексты. Пересечение двух сигналов оставляет только настоящие дубли.

### 5.3 Cluster leader (tie-breaker)

Внутри кластера выживает один — по **completeness score** (`dedupe.completeness_key`, sort desc):

```python
(len(steps),
 2 if cook_time_min else 0,
 2 if image_url else 0,
 1 if rating else 0,
 1 if description else 0,
 1 if source_domain == "gastronom.ru" else 0,   # editorial bias
 -int(recipe_id, 16))                            # deterministic tiebreaker
```

### 5.4 Outputs

- `data/recipes_deduped/recipes.jsonl` — выжившие `NormalizedRecipe`.
- `data/recipes_deduped/duplicates.jsonl` — `{recipe_id, cluster_leader_id, cluster_leader_title, cluster_size, ...}` для выбывших.
- `data/recipes_deduped/embeddings.npy` — (N, 1024) fp32 L2-normalized для выживших.
- `data/recipes_deduped/embedding_ids.json` — `recipe_id` в порядке строк `.npy`.
- `data/recipes_deduped/stats.json` — candidates, edges, clusters histogram.

Typical: 22k → 22k (≈ 0.3% duplicates на текущем корпусе). Дедуп-embeddings на слое dedupe — технический артефакт под cosine-scoring, финальные indexing-embeddings будут пересобраны на слое reembed (см. §7).

---

## 6. Sample (`src/indexing/sample.py`)

Стратифицированный sample корпуса deduped до `--target` рецептов (default = 7000). Стратификация — по **`source_category`** (категория, проставленная источником в JSON-LD: «Супы», «Выпечка», «Салаты» и т.д.).

Почему не по `cuisine` / `dish_type`: sample идёт **до** LLM-классификации, кухня и тип блюда ещё не размечены. `source_category` — единственный осмысленный сигнал распределения на этой стадии.

### 6.1 Алгоритм (`_allocate_quotas`)

1. **Tiny strata** (`size < SMALL_STRATUM_KEEP_ALL = 20`) берутся целиком — сохраняет long-tail diversity при копеечной стоимости.
2. **`uncategorized`** (рецепты без категории) капится на `UNCATEGORIZED_CAP_FRAC * target = 0.05 * target` (т.е. 5% от цели).
3. **Остаток** распределяется пропорционально размерам оставшихся страт (largest-remainder method — даёт точное равенство с remaining target).
4. **Overflow pass**: если pro-rata квота превышает размер страты, излишек отдаётся стратам с свободным местом.

Внутри страты берутся top-N по тому же `completeness_key`, что и в dedupe (полный порядок, детерминированный).

Финальный shuffle — `random.Random(SHUFFLE_SEED=42)` — чтобы `--limit` smoke-тесты получали репрезентативный срез.

### 6.2 Outputs

- `data/recipes_sampled/recipes.jsonl` — выбранные `NormalizedRecipe`.
- `data/recipes_sampled/embeddings.npy` / `embedding_ids.json` — срез dedupe-embeddings в том же порядке.
- `data/recipes_sampled/stats.json` — `per_stratum = {available, selected}`, `strata_total`, `strata_taken_whole`.

Sanity gate «≥ 50 рецептов на `cuisine/dish_type`» **не применяется** — эти поля ещё не заполнены. Marginals-rejection по cuisine/dish_type тоже не делается: распределение «в природе» выводим из самого корпуса, не навязываем.

---

## 7. Classify (`src/indexing/classify.py`)

Вызов `openrouter/openai/gpt-4o-mini` через LiteLLM c Pydantic Structured Outputs.

### 7.1 Контракт

```python
class Classification(BaseModel):
    cuisine: Cuisine                              # Literal[16 values]
    dish_type: DishType                           # Literal[11 values]
    dietary_tags: list[DietaryTag]                # from enums.py
    equipment: list[ClassifierEquipmentTag]       # from enums.py + "none"
    difficulty: Difficulty                        # Literal["easy", "medium", "hard"]
```

`Cuisine`, `DishType`, `Difficulty` — локальные `Literal` (семантика классификатора только). `DietaryTag` и `ClassifierEquipmentTag` — **shared closed vocabs** из `src/models/enums.py`, теми же типами валидируется `UserCard`. Drift LLM ловится на уровне Pydantic `response_format` (provider возвращает 4xx при невалидном JSON).

**Allergens в Classification нет** — они inherited из `NormalizedRecipe.allergens` и записываются в `IndexedRecipe` без изменений.

### 7.2 Конфигурация вызова

| Param | Value |
|-------|-------|
| `model` | `openrouter/openai/gpt-4o-mini` |
| `response_format` | `Classification` (Pydantic) |
| `temperature` | `0.0` |
| `max_tokens` | `200` |
| `concurrency` | `20` (asyncio.Semaphore) |
| retry | `tenacity.AsyncRetrying`, `stop_after_attempt(4)`, exponential 1–20s |

Prompt — `prompts/classify.md` (v1, версионируется). User-message содержит: `title`, первые 300 символов `description`, список first-20 ингредиентов, первые 2 шага.

### 7.3 Idempotency

Output — **append-only NDJSON** `data/recipes_indexed/recipes.jsonl`. На рестарт `_load_done_ids` читает уже записанные `recipe_id` и пропускает их. Краш в середине run'а оставляет файл в валидном состоянии: каждая строка — полный `IndexedRecipe`.

### 7.4 Cost tracking

Cost считается локально по hardcoded ставкам OpenAI + 5% OpenRouter markup:

```python
_INPUT_USD_PER_TOKEN  = 0.15e-6 * 1.05
_OUTPUT_USD_PER_TOKEN = 0.60e-6 * 1.05
```

**Target budget:** ~$3.5 на 7k classify-вызовов (≈ $0.0005/recipe; измеренный факт — $3.20 на 7k корпусе, ~2780 токенов/рецепт). В `stats.json` пишутся `cost_usd`, `tokens.{prompt, completion}`, `latency_s.{p50, p95}`, `distribution.{cuisine, dish_type, dietary_tags}`.

---

## 8. Reembed (`src/indexing/reembed.py`)

Отдельный скрипт для пересборки bi-encoder embeddings на финальном корпусе. Нужен, потому что:

- dedupe-embeddings рассчитывались на `title + top-5 ingredients` (короткий текст, `max_len=256`) — это композиция под dedupe-cosine, не под retrieval.
- При смене `EMBED_MODEL` или пересэмплировании хочется перегнать вектора, не гоняя заново classify.

### 8.1 Doc text formula

```
{title}\n{all ingredient names, comma-separated}
```

Rationale:
- Title — anchor identity.
- Full ingredient list (не top-N) — основная композиционная подпись рецепта.
- Diet / time / equipment **не входят** в bi-encoder текст: они работают через HardFilter + cross-encoder (см. retriever.md §3).

### 8.2 Параметры

| Param | Value |
|-------|-------|
| `EMBED_MODEL` | `deepvk/USER-bge-m3` |
| `EMBED_BATCH` | `64` |
| `EMBED_MAX_LEN` | `384` (bumped with 256 — полные списки ингредиентов длиннее) |
| `normalize_embeddings` | `True` (L2) |
| `dtype` | `float32` |

### 8.3 Outputs

- `data/recipes_indexed/embeddings.npy` — (N, 1024) fp32, L2-normalized.
- `data/recipes_indexed/embedding_ids.json` — `recipe_id` в порядке строк.
- `data/recipes_indexed/reembed_stats.json` — `{recipes, dim, dtype, model, max_seq_length, formula}`.

---

## 9. Build Index (`src/indexing/build_index.py`)

Upsert в Qdrant collection `recipes_v1`. Вход — `recipes.jsonl` (IndexedRecipe) + `embeddings.npy` + `embedding_ids.json`.

### 9.1 Collection

```python
VectorParams(size=1024, distance=Distance.COSINE, on_disk=False)
OptimizersConfigDiff(default_segment_number=2)
```

`on_disk=False` потому что 7k × 1024 × 4B ≈ 28 MB — тривиально в RAM.

### 9.2 Point ID

```python
uuid.uuid5(_POINT_ID_NAMESPACE, recipe_id)
_POINT_ID_NAMESPACE = UUID("6e1f1f9a-1b2c-4f3d-9e1a-c4efa1e00001")
```

Детерминированный. Re-upsert того же рецепта гарантированно перезаписывает тот же point — true idempotency без integer counters.

### 9.3 Payload indexes

Критичны для hard filter на query time (без них Qdrant сканирует коллекцию):

| Поле | Schema |
|------|--------|
| `cuisine`, `dish_type`, `difficulty`, `source_domain` | `KEYWORD` |
| `dietary_tags`, `equipment`, `allergens` (arrays) | `KEYWORD` |
| `cook_time_min`, `prep_time_min`, `servings` | `INTEGER` |

`recipe_id` — индекс не нужен, matching идёт через `MatchAny` на payload keyword field (см. retriever.md §3.1).

### 9.4 Payload layout (`_build_payload`)

Flat dict, без вложений. Включает: identity (`recipe_id`, `title`, `title_normalized`, `source_url`, `source_domain`, `source_category`, `image_url`, `description`), filters (`cuisine`, `dish_type`, `dietary_tags`, `equipment`, `allergens`, `difficulty`, `cook_time_min`, `prep_time_min`, `servings`, `rating`), rendering (`ingredients` dump, `steps`).

### 9.5 Batching

`UPSERT_BATCH = 256`, `wait=True`. На 7k — 28 батчей, ≈ 10–15s на локальном Qdrant.

---

## 10. Pipeline orchestration (порядок)

```
scrape_gastronom ─┐
                  ├─► data/recipes_raw/*.jsonl        (RawRecipe)
scrape_say7     ──┘
        ↓
    normalize      → data/recipes_normalized/recipes.jsonl   (NormalizedRecipe + allergens)
        ↓                                 └ rejected.jsonl, stats.json
    dedupe         → data/recipes_deduped/recipes.jsonl      (NormalizedRecipe; leader of each cluster)
        ↓                                 └ duplicates.jsonl, embeddings.npy (dedupe-scoped), stats.json
    sample --target 7000
                   → data/recipes_sampled/recipes.jsonl      (stratified by source_category)
        ↓                                 └ embeddings.npy (sliced), stats.json
    classify       → data/recipes_indexed/recipes.jsonl      (IndexedRecipe; append-only NDJSON)
        ↓                                 └ stats.json
    reembed        → data/recipes_indexed/embeddings.npy
        ↓                                 └ embedding_ids.json, reembed_stats.json
    build_index    → Qdrant collection recipes_v1 (uuid5 point IDs)
                                          └ data/recipes_indexed/qdrant_stats.json
```

Каждый этап идемпотентен — чекпоинт на диске, можно перезапускать с любого места. CLI-команды:

```bash
uv run python -m src.indexing.scrape_gastronom
uv run python -m src.indexing.scrape_say7
uv run python -m src.indexing.normalize --in data/recipes_raw --out data/recipes_normalized
uv run python -m src.indexing.dedupe    --in data/recipes_normalized/recipes.jsonl --out data/recipes_deduped
uv run python -m src.indexing.sample    --in data/recipes_deduped --out data/recipes_sampled --target 7000
OPENROUTER_API_KEY=sk-or-... uv run python -m src.indexing.classify \
    --in data/recipes_sampled/recipes.jsonl --out data/recipes_indexed/recipes.jsonl --concurrency 20
uv run python -m src.indexing.reembed     # рефреш embeddings перед build_index
docker compose up -d qdrant
uv run python -m src.indexing.build_index
```

---

## 11. Closed vocabs (`src/models/enums.py`)

Single source of truth для всех потребителей (UserCard, retrieval hard filter, classifier, Qdrant payload).

```python
AllergenTag           = Literal["gluten","dairy","eggs","nuts","peanuts","fish","shellfish","soy","sesame"]
EquipmentTag          = Literal["oven","stove","multicooker","blender","mixer","grill","microwave","deep_fryer"]
DietaryTag            = Literal["vegan","vegetarian","gluten_free","lactose_free","low_carb","halal","kosher","pescatarian"]
ClassifierEquipmentTag = Literal[*EQUIPMENT_VOCAB, "none"]
```

Alternative `Literal` lists в consumers запрещены — импортировать из `enums.py`, иначе vocab drift.

`ClassifierEquipmentTag` расширяет `EquipmentTag` значением `"none"` для no-cook рецептов (салаты, тартары). UserCard его не использует — пользователь не «владеет отсутствием» техники.

`Cuisine` и `DishType` — локальные в `classify.py` (потребляются только классификатором и retriever'ом через payload string match).

---

## 12. Corpus snapshot (текущий)

| Stage | Recipes | File |
|-------|---------|------|
| Normalized | 22 049 | `data/recipes_normalized/recipes.jsonl` |
| Deduped | 22 008 | `data/recipes_deduped/recipes.jsonl` |
| Sampled | 7 000 | `data/recipes_sampled/recipes.jsonl` |
| Indexed (LLM-classified) | 7 000 | `data/recipes_indexed/recipes.jsonl` |
| In Qdrant `recipes_v1` | 7 000 points | collection |

Язык — русский. `scraped_at` сохраняется per-recipe в payload.

---

## 13. Known data-quality issue: dietary ↔ allergens contradiction

На текущем корпусе **~363 рецепта** имеют семантическое противоречие: LLM выставил `vegan` / `vegetarian` / `lactose_free` при том, что regex-детектор нашёл конфликтующий аллерген в ингредиентах (например `vegan` + `dairy`, `lactose_free` + `dairy`).

Это drift LLM — классификатор не всегда надёжно различает следы dairy в сложносоставных ингредиентах. Офлайн-валидатор для auto-correct пока не реализован (Future Work).

**Компенсируется на query-time** через `_IMPLIED_ALLERGENS_BY_DIETARY` в retriever:

```python
vegan        → {dairy, eggs, fish, shellfish}
vegetarian   → {fish, shellfish}
lactose_free → {dairy}
gluten_free  → {gluten}
```

Hard filter применяет `effective_excluded = user.allergens_excluded ∪ implied(user.dietary_required)`. Веган-пользователь без явного списка аллергенов всё равно не получит рецепт с dairy, даже если тот помечен `vegan` в payload (см. retriever.md §3.1).

---

## 14. Что не реализовано (и не в spec'е)

- **Per-source dedupe thresholds** (0.88 same-domain / 0.92 cross-domain) — не нужны: AND-gate на общем пороге уже даёт precision, отдельные пороги только усложняют диагностику без измеримого профита.
- **`jaccard_steps ≥ 0.6`** как дополнительный signal — используется только ingredient Jaccard. Steps-Jaccard шумный (разные авторы пересказывают один рецепт разными словами), не прошёл ablation.
- **Marginals-rejection** по cuisine / dish_type — не применяется, т.к. sample идёт до classify, и раздельное пересэмплирование post-classify удорожает pipeline без явной пользы на целевом объёме 7k.
- **Sanity gate ≥ 50 рецептов на cuisine/dish_type** — аналогично, на post-classify стадии корпус уже зафиксирован.
- **Density table** стаканов → граммы — отложено; источник данных слишком неоднороден.
- **`scripts/smoke.py`**, **`scripts/download_models.py`**, **`data/sample_recipes.jsonl`** — не нужны для текущего pipeline.
- **Offline dietary-vs-allergens validator** — Future Work (сейчас чинится implied-allergens на retrieval-стороне, см. §13).

---

## 15. Ограничения

- Два источника → narrow domain coverage (домашние RU-рецепты «средней полосы»). Production нужно ≥ 5 источников и ≥ 50k рецептов.
- LLM-классификация на gpt-4o-mini — ~93% agreement с ручным sample. Drift по cuisine (особенно `другая` vs конкретная национальная кухня) — см. промпт `prompts/classify.md` §Примеры.
- Allergen regex — recall-oriented; возможны false positives на сложных описаниях. False negatives редки благодаря широкому охвату стемов.
- Весь pipeline на одной машине (GPU желателен для dedupe+reembed: ~2 min vs ~20 min на CPU).

---

## Связь с другими документами

- Индекс и search pipeline — [retriever.md](retriever.md)
- Safety / allergens (online layer) — `src/safety/allergens.py`, [orchestrator.md §4.1](orchestrator.md#41-finalize_node--post-llm-allergen-guardrail)
- User data model (shared vocabs) — [memory.md](memory.md)
- Classification prompt — [../../prompts/classify.md](../../prompts/classify.md)
- Governance & ethics — [../governance.md](../governance.md)
