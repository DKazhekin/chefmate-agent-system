# Serving Spec

**Назначение:** описать запуск, конфигурацию, управление секретами и версионирование моделей для локального PoC.

---

## 1. Развёртывание (PoC)

### Топология
```
┌────────────────────────────────────────────────────────────┐
│  Host (разработческая машина / сервер)                     │
│                                                             │
│  ┌──────────────┐   ┌──────────────────────────────────┐  │
│  │  uv venv     │   │  docker compose (background)      │  │
│  │              │   │                                    │  │
│  │  Streamlit   │   │  qdrant            :6333          │  │
│  │  + orchestr. │───│  langfuse-web      :3000 (opt)    │  │
│  │  + retriever │   │  langfuse-db       (postgres)     │  │
│  │  + models    │   │  langfuse-ch       (clickhouse)   │  │
│  │  :8501       │   │                                    │  │
│  └──────────────┘   └──────────────────────────────────┘  │
└────────────────────────────────────────────────────────────┘
```

### Запуск

```bash
# 1. Инфраструктура
docker compose up -d qdrant langfuse-web langfuse-db langfuse-ch

# 2. Зависимости Python
uv sync

# 3. Offline indexing (разово)
uv run python -m chefmate.indexer --source data/recipes.jsonl

# 4. Старт UI
uv run streamlit run src/chefmate/app.py
```

---

## 2. Структура репозитория

```
ITMO_Agent_System_Project/
├── pyproject.toml            # uv-управляемые зависимости
├── uv.lock
├── docker-compose.yml
├── .env.example              # шаблон секретов
├── .env                      # gitignored
├── config.toml               # runtime config (не-секреты)
├── CLAUDE.md
├── README.md
├── data/
│   ├── recipes.jsonl         # raw (gitignored, большой)
│   └── sample_recipes.jsonl  # 20 рецептов для тестов
├── docs/                     # (уже есть)
├── src/chefmate/
│   ├── app.py
│   ├── config.py             # Pydantic Settings
│   ├── orchestrator/
│   ├── tools/
│   ├── retriever/
│   ├── indexer/
│   └── observability/
├── tests/
└── scripts/
    └── download_models.py    # прогрев HF кеша
```

---

## 3. `pyproject.toml` (ключевые зависимости)

```toml
[project]
name = "chefmate"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    # Agent
    "langgraph>=0.2.0",
    "langchain-core>=0.3.0",
    "langchain-openai>=0.2.0",
    # Vector DB
    "qdrant-client>=1.11.0",
    # Models
    "sentence-transformers>=3.0.0",
    "FlagEmbedding>=1.2.0",   # для bge-reranker
    "torch>=2.2.0",
    # LLM provider
    "openai>=1.40.0",
    # Web search
    "tavily-python>=0.5.0",
    "duckduckgo-search>=6.0.0",
    # UI
    "streamlit>=1.38.0",
    # Data
    "pydantic>=2.8.0",
    "pydantic-settings>=2.4.0",
    # Observability
    "langfuse>=2.50.0",
    # Util
    "tenacity>=9.0.0",
    "numpy>=1.26.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
    "black>=24.8",
    "ruff>=0.6",
    "mypy>=1.11",
]

[tool.black]
line-length = 88
target-version = ["py311"]
```

---

## 4. Конфигурация: секреты и настройки

### `.env.example` (в репозитории)
```bash
# OpenAI
OPENAI_API_KEY=sk-...

# Tavily (optional, DDG работает как fallback)
TAVILY_API_KEY=tvly-...

# Langfuse (optional — self-hosted или cloud)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000

# Qdrant (для local Docker auth не нужен)
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=
```

### `config.toml` (runtime параметры, не секреты)
```toml
[app]
name = "ChefMate"
language = "ru"

[orchestrator]
llm_model = "gpt-4o-mini"
llm_temperature = 0.2
llm_timeout_s = 10
max_steps = 20
cost_cap_usd = 0.05
max_web_searches = 5
recursion_limit = 40

[orchestrator.retry]
openai_max_attempts = 3
openai_backoff_s = [1, 2, 4]

[retriever]
qdrant_url = "http://localhost:6333"
collection = "recipes_v1"
bi_encoder_model = "deepvk/USER-bge-m3"
cross_encoder_model = "BAAI/bge-reranker-v2-m3"
hard_filter_min_results = 20
bi_encoder_top_k = 50          # Stage 2 output
mmr_k = 15                     # Stage 3 output
mmr_lambda = 0.5
max_results_default = 10       # Stage 4 output — сколько кандидатов tool возвращает агенту
max_results_cap = 20           # верхняя граница SearchRecipesInput.max_results
low_confidence_threshold = 0.3 # top-1 cross_encoder_score ниже → low_confidence=true

# Внутренних LLM в retriever больше нет (query rewriter и judge вынесены на агента,
# см. system-design.md §ADR-003)

[indexer]
classifier_model = "gpt-4o-mini"
classifier_max_retries = 2
batch_size = 32

[web_search]
primary = "tavily"
fallback = "duckduckgo"
max_results = 5
total_timeout_s = 8
```

### `src/chefmate/config.py` (Pydantic Settings)
```python
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str
    tavily_api_key: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "http://localhost:3000"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None

settings = Settings()
```

Runtime-параметры (`config.toml`) читаются через `tomllib` один раз при старте, валидируются Pydantic-моделями.

---

## 5. `docker-compose.yml` (PoC)

```yaml
version: "3.9"

services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "wget", "--spider", "-q", "http://localhost:6333/healthz"]
      interval: 30s
      retries: 3

  langfuse-db:
    image: postgres:16
    environment:
      POSTGRES_USER: langfuse
      POSTGRES_PASSWORD: langfuse
      POSTGRES_DB: langfuse
    volumes:
      - langfuse_pg:/var/lib/postgresql/data
    restart: unless-stopped
    profiles: ["observability"]

  langfuse-ch:
    image: clickhouse/clickhouse-server:latest
    volumes:
      - langfuse_ch:/var/lib/clickhouse
    restart: unless-stopped
    profiles: ["observability"]

  langfuse-web:
    image: langfuse/langfuse:2
    depends_on:
      - langfuse-db
      - langfuse-ch
    environment:
      DATABASE_URL: postgresql://langfuse:langfuse@langfuse-db:5432/langfuse
      NEXTAUTH_URL: http://localhost:3000
      NEXTAUTH_SECRET: ${NEXTAUTH_SECRET:-dev-secret-change-me}
      CLICKHOUSE_URL: http://langfuse-ch:8123
    ports:
      - "3000:3000"
    restart: unless-stopped
    profiles: ["observability"]

volumes:
  qdrant_data:
  langfuse_pg:
  langfuse_ch:
```

Langfuse за profile `observability` — запускается по желанию: `docker compose --profile observability up -d`.

---

## 6. Версионирование моделей

| Компонент | Pin | Обоснование |
|---|---|---|
| `deepvk/USER-bge-m3` | revision `main` (PoC) | для production закрепить SHA |
| `BAAI/bge-reranker-v2-m3` | revision `main` | аналогично |
| `gpt-4o-mini` | `gpt-4o-mini` (stable alias) | OpenAI сами версионируют под капотом |
| Qdrant | tag `latest` (PoC) → `v1.x.y` в prod | |
| Langfuse | tag `2` | |

Прогрев моделей (первый запуск может занять минуты):
```bash
uv run python scripts/download_models.py
```
Скрипт просто делает `SentenceTransformer(model_name)` для bi и cross — HF положит в `~/.cache/huggingface`.

---

## 7. Команды разработки

```bash
# Форматирование
uv run black src/ tests/

# Линтинг
uv run ruff check src/ tests/

# Type check
uv run mypy src/

# Тесты
uv run pytest tests/ -v

# Переиндексация
uv run python -m chefmate.indexer --source data/recipes.jsonl --reset

# UI
uv run streamlit run src/chefmate/app.py
```

---

## 8. Healthchecks и smoke tests

Смоук-скрипт `scripts/smoke.py`:
1. Проверить, что Qdrant отвечает и collection существует
2. Проверить, что OpenAI API key валиден (тестовый embed или пустой chat call)
3. Проверить, что модели загружаются
4. Прогнать 1 end-to-end сценарий (hardcoded UserCard)

Запускается в CI и перед демо.

---

## 9. Production readiness (не PoC, но для планирования)

Что нужно было бы добавить для production:
- Auth (OAuth для пользователей)
- Rate limiting (per user / per IP)
- Kubernetes deployment (Helm charts)
- Managed Qdrant (облако)
- Persistent UserCard (Postgres)
- Multi-user session management
- CDN для статики Streamlit (или миграция на React)
- SLO monitoring + alerting (Prometheus + Grafana + PagerDuty)

Не в scope PoC.

---

## Связь с другими документами
- Observability setup — [observability.md](observability.md)
- Governance (безопасность секретов) — [../governance.md](../governance.md)
- Конфигурация pipeline — [retriever.md](retriever.md), [orchestrator.md](orchestrator.md)
