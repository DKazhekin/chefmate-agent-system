# Serving Spec

**Назначение:** описать запуск, конфигурацию, управление секретами и зависимости для локального PoC — от чистого клонa до работающего UI на `:8501`.

Ключевые файлы:

- `src/ui/app.py` — Streamlit entrypoint.
- `src/agents/runner.py` — тонкая обёртка над графом (единственный legal путь для UI).
- `src/config/settings.py` — единый `pydantic-settings` слой (env-only, `__`-delimiter для nested).
- `pyproject.toml` — uv-управляемые зависимости, `package = false`.
- `docker-compose.yml` — два сервиса: `qdrant` + `streamlit`.
- `Dockerfile` — образ Streamlit-приложения (python:3.11-slim + uv).
- `.dockerignore` — исключает `data/`, `.venv/`, `tests/`, `docs/` из build context.
- `.streamlit/config.toml` — runtime-настройки Streamlit (watcher off).
- `.env.example` — шаблон секретов.

---

## 1. Развёртывание (PoC)

### Топология

```
┌──────────────────────────────────────────────────────────────────┐
│  Host                                                             │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  docker compose                                             │ │
│  │                                                             │ │
│  │  ┌───────────────────────┐    ┌──────────────────────────┐  │ │
│  │  │  streamlit   :8501    │    │  qdrant   :6333 REST     │  │ │
│  │  │   └── agents.runner   │───▶│           :6334 gRPC     │  │ │
│  │  │        ├── LangGraph  │    │   volume:                │  │ │
│  │  │        ├── Retrieval  │    │   ./data/qdrant_storage  │  │ │
│  │  │        └── Tools      │    │                          │  │ │
│  │  └───────────────────────┘    └──────────────────────────┘  │ │
│  │    volume: hf_cache  (deepvk/USER-bge-m3, bge-reranker)     │ │
│  └─────────────────────────────────────────────────────────────┘ │
│           │                                                       │
│           ├── OpenRouter   (LLM, cloud)                           │
│           ├── Tavily       (web search, cloud, optional)          │
│           └── Langfuse     (observability, cloud, optional)       │
└──────────────────────────────────────────────────────────────────┘
```

Docker-compose поднимает оба сервиса одной командой. LLM-провайдер (OpenRouter), web search (Tavily) и observability (Langfuse) — cloud, подключаются env-ключами. Self-host Langfuse в PoC не разворачивается (Future Work).

### Запуск с чистого клонa

**Вариант A — Docker**

```bash
# 1. Секреты
cp .env.example .env
# отредактировать .env: OPENROUTER_API_KEY обязателен, остальные — по желанию

# 2. Оффлайн-индекс (разово, пока Qdrant пустой)
docker compose up -d qdrant
uv run python -m src.indexing.build_index \
    --source data/recipes_indexed/recipes.jsonl \
    --collection recipes_v1

# 3. Весь стек одной командой
docker compose up -d
```

Первый старт `streamlit`-контейнера дольше: скачиваются HF-модели (~2.5 GB) в volume `hf_cache`. Последующие запуски — мгновенные.

**Вариант B — локально (удобнее при разработке UI)**

```bash
cp .env.example .env

docker compose up -d qdrant          # только Qdrant

uv sync

uv run python -m src.indexing.build_index \
    --source data/recipes_indexed/recipes.jsonl \
    --collection recipes_v1

uv run streamlit run src/ui/app.py
```

Открыть `http://localhost:8501`.

---

## 2. Структура репозитория

```
ITMO_Agent_System_Project/
├── pyproject.toml               # uv-deps, package = false
├── uv.lock
├── Dockerfile                   # образ streamlit-сервиса
├── .dockerignore
├── docker-compose.yml           # qdrant + streamlit
├── .env.example                 # шаблон секретов (в репо)
├── .env                         # реальные ключи (gitignored)
├── .gitignore                   # исключает .env, .env.* кроме .env.example
├── .streamlit/
│   └── config.toml              # server.fileWatcherType = "none"
├── README.md
├── docs/                        # product, system-design, specs, diagrams
├── src/
│   ├── agents/                  # LangGraph orchestrator, runner
│   ├── retrieval/               # pipeline, encoders
│   ├── tools/                   # search_recipes, web_search, update_user_card
│   ├── ui/
│   │   ├── __init__.py
│   │   └── app.py               # Streamlit entrypoint
│   ├── config/
│   │   └── settings.py          # pydantic-settings (env-only)
│   ├── observability/           # langfuse_client, filtered callback, tracing
│   ├── indexing/                # classify, normalize, dedupe, build_index
│   ├── models/                  # UserCard, IndexedRecipe, AgentState
│   └── safety/                  # allergen guard, finalize-check helpers
├── data/
│   ├── recipes_raw/             # сырые рецепты (gitignored)
│   ├── recipes_indexed/         # после классификации + dedup
│   └── qdrant_storage/          # Docker volume Qdrant (gitignored)
├── tests/
│   ├── golden/                  # yaml-сценарии
│   ├── eval/                    # retrieval.py и другие eval runner'ы
│   └── ...                      # unit / integration
└── notebooks/                   # data collection, ad-hoc анализ
```

Пакеты не устанавливаются editable (`[tool.uv] package = false` в `pyproject.toml`). Импорт `from src.*` работает через `pythonpath = ["."]` в `pytest`-секции и `sys.path`-workaround в `src/ui/app.py` (см. §6).

---

## 3. `pyproject.toml` — зависимости и тулинг

```toml
[project]
name = "chefmate"
version = "0.1.0"
description = "Culinary advisor agent system (ITMO AI Talent Hub)"
requires-python = ">=3.11"
dependencies = [
    # Core
    "pydantic>=2.7",
    "pydantic-settings>=2.5",
    "pyyaml>=6.0",
    "orjson>=3.10",
    "tenacity>=9.0",
    "numpy>=1.26",
    "torch>=2.2",
    "httpx>=0.27",

    # Retrieval
    "qdrant-client>=1.12",
    "sentence-transformers>=3.0",

    # Agent framework
    "langgraph>=0.2.50",
    "langchain-core>=0.3",
    "langchain-openai>=0.2",
    "litellm>=1.50",
    "langfuse>=4.2",

    # Web search (Tavily — через httpx напрямую, без tavily-python)
    "ddgs>=9.0",

    # Indexing
    "beautifulsoup4>=4.12",
    "lxml>=5.0",
    "datasketch>=1.6",
    "tqdm>=4.66",
    "python-dotenv>=1.0",

    # UI
    "streamlit>=1.56",
]

[dependency-groups]
dev = [
    "black>=24.0",
    "ruff>=0.6",
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "jupyter>=1.0",
    "ipykernel>=6.29",
]

[tool.black]
line-length = 88
target-version = ["py311"]

[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "PL"]
ignore = ["PLR0913"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
pythonpath = ["."]

[tool.uv]
package = false
```

Комментарии к выбору:

- `openai` как прямая зависимость **не нужен** — `langchain-openai` тянет его сам.
- `tavily-python` **не используется** — Tavily вызывается через `httpx.post("https://api.tavily.com/search", ...)` в `src/tools/web_search.py` (одна зависимость меньше, полный контроль таймаута).
- `FlagEmbedding` **не используется** — cross-encoder берётся через `sentence_transformers.CrossEncoder("BAAI/bge-reranker-v2-m3")`.
- `duckduckgo-search` устарел и переименован — используем `ddgs>=9.0` (новое имя пакета).
- `mypy` в dev-deps **отсутствует**: type hints пишутся, но runtime-валидация — Pydantic, статический чекер на PoC — overkill.
- `package = false` + `pythonpath = ["."]` — самый лёгкий способ избежать editable install при таком layout. Последствие — см. §6 про `sys.path`-workaround.

### Python 3.14

На `requires-python = ">=3.11"` проект запускается и на 3.14. Pydantic v1 fragments в `langchain-core` дают неблокирующий `DeprecationWarning` — фильтруется pytest-конфигом / игнорируется в рантайме.

---

## 4. Конфигурация — env-only через `pydantic-settings`

**Единственный источник истины — environment (`.env` или реальные env vars)**. TOML / YAML-configs для runtime-параметров **не используются**: всё, что нужно крутить без деплоя, ложится в `.env`.

### Nested settings — delimiter `__`

`SettingsConfigDict(env_nested_delimiter="__")` распаковывает плоский env в иерархию Pydantic-моделей:

```
LLM__PROFILE=quality          → settings.llm.profile
AGENT__MAX_STEPS=15           → settings.agent.max_steps
RETRIEVAL__K_FINAL=5          → settings.retrieval.k_final
```

### Схема (`src/config/settings.py`)


| Путь                                 | Тип    | Default                        | Назначение                                                              |
| ------------------------------------ | ------ | ------------------------------ | ----------------------------------------------------------------------- |
| `llm.profile`                        | `cheap | quality`                       | `cheap`                                                                 |
| `llm.temperature`                    | float  | `0.3`                          | `ChatOpenAI.temperature`                                                |
| `llm.base_url`                       | str    | `https://openrouter.ai/api/v1` | OpenRouter OpenAI-compatible endpoint                                   |
| `llm.max_retries`                    | int    | `3`                            | Retries на стороне SDK                                                  |
| `llm.timeout_s`                      | float  | `10.0`                         | Таймаут одного LLM-вызова                                               |
| `agent.max_steps`                    | int    | `20`                           | Hard-limit ReAct-шагов                                                  |
| `agent.max_web_search_calls`         | int    | `5`                            | Бюджет `web_search_cooking` на сессию                                   |
| `agent.max_finalize_retries`         | int    | `1`                            | Bounce-back'ов из `finalize_node`                                       |
| `agent.recursion_limit`              | int    | `40`                           | `graph.invoke(config={"recursion_limit": ...})`                         |
| `retrieval.k_bi`                     | int    | `150`                          | top-K bi-encoder                                                        |
| `retrieval.k_mmr`                    | int    | `10`                           | top-K после MMR                                                         |
| `retrieval.k_final`                  | int    | `7`                            | top-K после cross-encoder                                               |
| `retrieval.mmr_lambda`               | float  | `0.9`                          | Relevance vs diversity                                                  |
| `retrieval.soft_fallback_threshold`  | int    | `20`                           | Порог soft-fallback на hard filter                                      |
| `retrieval.low_confidence_threshold` | float  | `0.3`                          | top-1 cross score → `LowConfidence`                                     |
| `openrouter_api_key`                 | str?   | `None`                         | **Required** для LLM                                                    |
| `tavily_api_key`                     | str?   | `None`                         | Optional; без него — DDG fallback                                       |
| `qdrant_url`                         | str    | `http://localhost:6333`        | Docker-service                                                          |
| `qdrant_api_key`                     | str?   | `None`                         | Только если защитили instance                                           |
| `qdrant_collection`                  | str    | `recipes_v1`                   | Qdrant collection name                                                  |
| `web_search_timeout_s`               | float  | `8.0`                          | Таймаут на провайдера (Tavily / DDG)                                    |
| `langfuse_public_key`                | str?   | `None`                         | Optional: без ключей tracing — no-op                                    |
| `langfuse_secret_key`                | str?   | `None`                         | ^                                                                       |
| `langfuse_host`                      | str    | `https://cloud.langfuse.com`   | Cloud-only в PoC                                                        |
| `embed_model`                        | str    | `deepvk/USER-bge-m3`           | Bi-encoder HF id                                                        |
| `embed_dim`                          | int    | `1024`                         | Должен совпадать с `dedupe.EMBED_MODEL` и Qdrant collection vector_size |


### LLM profiles (derived)

Профили объявлены как `Enum` и развёртываются в модель + cost cap через `@property` на `LLMSettings`:


| profile   | `settings.llm.model` | `settings.llm.cost_cap_usd` |
| --------- | -------------------- | --------------------------- |
| `cheap`   | `openai/gpt-4o-mini` | `$0.05` (default)           |
| `quality` | `openai/gpt-4o`      | `$0.20`                     |


Оба варианта идут через OpenRouter (`llm.base_url`). Переключается одной переменной `LLM__PROFILE=quality`.

### Обоснование env-only

- Pydantic-settings делает валидацию + типизацию на старте; любая опечатка в env ловится до первого запроса.
- Нет риска рассинхрона между `config.toml` и env — одна точка.

---

## 5. `.env.example` (шаблон, в репо)

```bash
# Copy this to `.env` and fill in your keys.
# Pydantic-settings reads .env at import time (see src/config/settings.py).
# Nested settings use `__` delimiter: LLM__PROFILE, AGENT__MAX_STEPS, etc.

# ─────────────────────────────────────────────────────────────────────────────
# REQUIRED — LLM routing
# ─────────────────────────────────────────────────────────────────────────────

# OpenRouter forwards to OpenAI GPT-4o / GPT-4o-mini (pick profile below).
# Get key at https://openrouter.ai/keys
OPENROUTER_API_KEY=

# LLM profile — cost/quality tradeoff.
#   cheap   → openai/gpt-4o-mini, cost_cap=$0.05   (default)
#   quality → openai/gpt-4o,      cost_cap=$0.20
# LLM__PROFILE=cheap

# ─────────────────────────────────────────────────────────────────────────────
# RECOMMENDED — web search for substitutions / fallback
# ─────────────────────────────────────────────────────────────────────────────

# Tavily: LLM-tuned web search (~$0.001/q, 1000 free/month).
# Without this key the agent falls back to DuckDuckGo.
TAVILY_API_KEY=

# ─────────────────────────────────────────────────────────────────────────────
# OPTIONAL — observability (Langfuse)
# ─────────────────────────────────────────────────────────────────────────────

# Without these keys, tracing is no-op and the graph runs uninstrumented.
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com

# ─────────────────────────────────────────────────────────────────────────────
# INFRASTRUCTURE — Qdrant (local docker; leave defaults unless moved)
# ─────────────────────────────────────────────────────────────────────────────

QDRANT_URL=http://localhost:6333
# QDRANT_API_KEY=
# QDRANT_COLLECTION=recipes_v1

# ─────────────────────────────────────────────────────────────────────────────
# ADVANCED — retrieval / agent tuning (defaults chosen by tuning_summary.md)
# ─────────────────────────────────────────────────────────────────────────────

# RETRIEVAL__K_BI=150
# RETRIEVAL__K_MMR=10
# RETRIEVAL__K_FINAL=7
# RETRIEVAL__MMR_LAMBDA=0.9
# RETRIEVAL__SOFT_FALLBACK_THRESHOLD=20

# AGENT__MAX_STEPS=20
# AGENT__MAX_WEB_SEARCH_CALLS=5
# AGENT__MAX_FINALIZE_RETRIES=1
# AGENT__RECURSION_LIMIT=40
```

`.gitignore` включает:

```
.env
.env.*
!.env.example
```

— реальные ключи никогда не попадают в git, шаблон всегда есть.

---

## 6. Streamlit UI (`src/ui/app.py`)

Тонкая оболочка: вся агентная логика — в `src.agents.runner.run_agent`. UI только композирует state и отрисовывает результат.

### Поведение

- `st.chat_message` / `st.chat_input` — стандартный Streamlit-chat.
- `st.session_state`:
  - `session_id` — короткий UUID, живёт до «Сбросить сессию».
  - `agent_state: AgentState | None` — аккумулируется между turn'ами, feed'ится в `run_agent` целиком; граф сам решает, что добавить (через reducers).
  - `turns` — list of `{role, content, trace_url}` для рендера истории.
- Каждый submit: `_build_next_state(user_msg)` добавляет `HumanMessage` к накопленному state'у → `run_agent(...)` → достаём последний `AIMessage` без `tool_calls` → рендер.

### Sidebar

Только read-only информация (никаких setting-toggle'ов — всё через `.env`):


| Блок         | Содержимое                                                                                                  |
| ------------ | ----------------------------------------------------------------------------------------------------------- |
| Конфигурация | `LLM profile`, `model`, `cost_cap`, `Qdrant collection`, retrieval params (`k_bi`, `k_mmr`, `k_final`, `λ`) |
| Сессия       | `session_id`, `step_count`, `cost_usd`, `web_search_calls`, `finalize_retries`                              |
| UserCard     | `state.user_card.model_dump(exclude_defaults=True, exclude_none=True)` как `st.json`                        |
| Trace URL    | Langfuse URL на каждый turn (под сообщением ассистента + в истории)                                         |
| Reset        | Кнопка «Сбросить сессию» — очищает `session_state` и зовёт `st.rerun()`                                     |


### `sys.path`-workaround

В начале `src/ui/app.py`:

```python
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
```

**Почему это нужно:** `streamlit run src/ui/app.py` кладёт на `sys.path` директорию файла (`src/ui/`), а не корень проекта. Поскольку `[tool.uv] package = false` — editable install тоже нет, и `from src.agents.runner import run_agent` падает с `ModuleNotFoundError`. Прямое добавление корня в `sys.path` — самый лёгкий fix; альтернативы (`streamlit run -m`, переключение layout на `chefmate/src/...`) либо ломают uv, либо требуют перестройки всей доки. Решение локализовано в одном entrypoint-файле и снабжено комментарием.

---

## 7. `.streamlit/config.toml`

```toml
[server]
fileWatcherType = "none"

[browser]
gatherUsageStats = false
```

**Почему watcher выключен.** Default Streamlit-watcher обходит `__path__` каждого загруженного модуля, включая lazy-submodules `transformers.`*. Пробинг lazy-атрибута триггерит реальный импорт — например, `transformers.models.segformer.image_processing_segformer` подтягивает `torchvision`, которого у нас в зависимостях нет (используем только text-энкодеры). Итог — на каждом chat-submit в stdout летит `ModuleNotFoundError: No module named 'torchvision'` трейсбэками. Hot-reload на Streamlit + PyTorch — известная проблема (issues 3218 / 3360 / 4842 / 4896 / 12003 на github.com/streamlit/streamlit), канонический workaround — `fileWatcherType = "none"`.

Побочный эффект — нет hot-reload на изменениях исходников. Для e2e-запусков это не мешает; для разработки UI — перезапустить streamlit вручную.

`gatherUsageStats = false` — отключить анонимную телеметрию Streamlit.

---

## 8. `docker-compose.yml` (PoC)

```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.12.4
    container_name: chefmate-qdrant
    ports:
      - "6333:6333"   # REST
      - "6334:6334"   # gRPC
    volumes:
      - ./data/qdrant_storage:/qdrant/storage
    environment:
      QDRANT__LOG_LEVEL: INFO
    restart: unless-stopped

  streamlit:
    build: .
    container_name: chefmate-ui
    ports:
      - "8501:8501"
    env_file:
      - .env
    environment:
      # Override localhost with docker service name for internal networking.
      QDRANT_URL: http://qdrant:6333
    volumes:
      - hf_cache:/app/.cache/huggingface
    depends_on:
      - qdrant
    restart: unless-stopped

volumes:
  hf_cache:
```

- Qdrant: bind-mount в `./data/qdrant_storage/` (gitignored), индекс переживает `docker compose down`.
- Streamlit: secrets берутся из `.env` (`env_file`); `QDRANT_URL` переопределяется на внутренний docker-hostname `qdrant`. `HF_HOME=/app/.cache/huggingface` задан в `Dockerfile` — named volume `hf_cache` кешует модели между пересборками.
- Langfuse self-host **не разворачивается** — используется Langfuse Cloud. Self-host — Future Work.
- Версия Qdrant pinned (`v1.12.4`, не `:latest`) — детерминированное поведение фильтров / scoring'а.

Запуск / остановка:

```bash
docker compose up -d               # весь стек
docker compose up -d qdrant        # только Qdrant (для локальной разработки)
docker compose logs -f streamlit   # следить за загрузкой моделей при первом старте
docker compose down                # индекс и hf_cache остаются
docker compose down -v             # wipe всех volumes
```

---

## 9. Команды разработки


| Команда                                                                   | Что делает                                             |
| ------------------------------------------------------------------------- | ------------------------------------------------------ |
| `uv sync`                                                                 | Установить deps из `pyproject.toml` + `uv.lock`        |
| `docker compose up -d`                                                    | Поднять весь стек (Qdrant + Streamlit UI)              |
| `docker compose up -d qdrant`                                             | Только Qdrant (для локальной разработки)               |
| `uv run streamlit run src/ui/app.py`                                      | UI локально на `:8501` (вариант B)                     |
| `uv run pytest tests/`                                                    | Unit + integration тесты                               |
| `uv run pytest tests/ -k "not integration"`                               | Только unit                                            |
| `uv run black src/ tests/`                                                | Формат                                                 |
| `uv run ruff check src/ tests/`                                           | Линт                                                   |
| `uv run python -m tests.eval.retrieval`                                   | Retrieval eval (MRR@5, NDCG@5, allergen leak, latency) |
| `uv run python -m src.indexing.build_index --source ... --collection ...` | Офлайн-пересборка Qdrant-индекса                       |


Jupyter:

```bash
uv run --with jupyter jupyter lab notebooks/
```

---

## 10. Версионирование моделей и сервисов


| Компонент                 | Pin                          | Обоснование                                  |
| ------------------------- | ---------------------------- | -------------------------------------------- |
| `deepvk/USER-bge-m3`      | HF revision `main` (PoC)     | Зафиксировать SHA при выходе в прод          |
| `BAAI/bge-reranker-v2-m3` | HF revision `main` (PoC)     | Аналогично                                   |
| `openai/gpt-4o-mini`      | stable alias                 | Версионирование на стороне OpenAI/OpenRouter |
| `openai/gpt-4o`           | stable alias                 | Аналогично                                   |
| Qdrant                    | `v1.12.4`                    | Pinned в `docker-compose.yml`                |
| Langfuse SDK              | `langfuse>=4.2`              | v4 API (v2 запрещён, см. observability.md)   |
| Langfuse backend          | Cloud (`cloud.langfuse.com`) | Self-host — Future Work                      |


Прогрев HF-кеша делается первым запуском `search_recipes` (или `tests/eval/retrieval.py`); `SentenceTransformer` / `CrossEncoder` кладут веса в `~/.cache/huggingface`. Отдельного `scripts/download_models.py` нет — достаточно одного вызова pipeline.

---

## 11. Логирование

Stdlib `logging` — никаких `structlog` / json-structured логов на PoC:

```python
import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)
```

- `src/ui/app.py` настраивает root logger при старте.
- Каждый модуль использует `logging.getLogger(__name__)`.
- Ошибки в `run_agent` ловятся в UI через `logging.exception(...)` и показываются пользователю как `⚠️ Ошибка: ...`.
- Structured traces живут в Langfuse (см. observability.md).

---

## 12. Healthcheck и smoke

Нет отдельного `scripts/smoke.py` — проверка идёт через существующие команды:

1. **Qdrant up** — `curl http://localhost:6333/readyz` или `docker compose ps`.
2. **Keys валидны** — `uv run python -c "from src.config import settings; assert settings.openrouter_api_key"`.
3. **Retrieval live** — `uv run python -m tests.eval.retrieval` (прогон golden-сета; пишет JSON в `tests/eval_results/`).
4. **E2E** — открыть `http://localhost:8501`, отправить «лёгкий ужин из курицы и риса», проверить, что пришли top-3 рецепта + trace URL.

---

## 13. Production readiness (вне scope PoC)


| Что нужно добавить                      | Сейчас                         |
| --------------------------------------- | ------------------------------ |
| Auth (OAuth / JWT)                      | Нет                            |
| Rate limiting per user/IP               | Нет                            |
| Persistent UserCard (Postgres)          | Session-only                   |
| Multi-user session isolation            | Один streamlit-процесс на демо |
| Secret management (Vault / SOPS)        | `.env`                         |
| Kubernetes deployment                   | Только docker-compose          |
| Managed Qdrant                          | Self-host docker               |
| Self-host Langfuse                      | Cloud                          |
| SLO / alerting (Prometheus / PagerDuty) | Метрики в Langfuse UI вручную  |


Все пункты — отдельные Future Work задачи в `docs/system-design.md`.

---

## Связь с другими документами

- Observability setup — [observability.md](observability.md)
- Tools (env-keys для Tavily / Langfuse, провайдерная логика) — [tools.md](tools.md)
- Retriever (Qdrant collection, параметры из `settings.retrieval`) — [retriever.md](retriever.md)
- Orchestrator (LLM profiles, guardrails) — [orchestrator.md](orchestrator.md)
- Governance / privacy / секреты — [../governance.md](../governance.md)

