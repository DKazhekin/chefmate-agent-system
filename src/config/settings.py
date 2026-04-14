"""Project-wide settings loaded from env / .env via pydantic-settings.

Single source of truth for service URLs, API keys, collection names, and
runtime budgets. Imported as `from src.config import settings`.

Nested settings use the `__` delimiter in env vars:
    LLM__PROFILE=quality
    AGENT__MAX_STEPS=15
    RETRIEVAL__K_FINAL=5

Flat fields (OPENROUTER_API_KEY, QDRANT_URL, ...) stay unprefixed for
backward compatibility with existing .env files and test fixtures.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProfile(str, Enum):
    """Two cost/quality points. The cap is calibrated per profile so the
    agent's cost-limit guardrail stays meaningful for each model tier."""

    cheap = "cheap"  # gpt-4o-mini — ~$0.001/call, cap $0.05
    quality = "quality"  # gpt-4o — ~$0.015/call, cap $0.20


_MODEL_BY_PROFILE: dict[LLMProfile, str] = {
    LLMProfile.cheap: "openai/gpt-4o-mini",
    LLMProfile.quality: "openai/gpt-4o",
}

_COST_CAP_BY_PROFILE: dict[LLMProfile, float] = {
    LLMProfile.cheap: 0.05,
    LLMProfile.quality: 0.20,
}


class LLMSettings(BaseModel):
    profile: LLMProfile = LLMProfile.cheap
    temperature: float = 0.3
    base_url: str = "https://openrouter.ai/api/v1"
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout_s: float = Field(default=10.0, ge=1.0, le=120.0)

    @property
    def model(self) -> str:
        return _MODEL_BY_PROFILE[self.profile]

    @property
    def cost_cap_usd(self) -> float:
        return _COST_CAP_BY_PROFILE[self.profile]


class AgentSettings(BaseModel):
    max_steps: int = Field(default=20, ge=1, le=100)
    max_web_search_calls: int = Field(default=5, ge=0, le=20)
    max_finalize_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description="How many times the finalize node may bounce a leaked "
        "answer back to the agent before force-stopping.",
    )
    recursion_limit: int = Field(default=40, ge=10, le=200)


class RetrievalSettings(BaseModel):
    # Tuned defaults (see tests/eval_results/tuning_summary.md):
    # k_mmr=10 and mmr_lambda=0.9 give recall@5=0.767 (baseline 50/0.5 → 0.600)
    # and cut latency p50 from 655ms to 172ms. k_bi=150 keeps a wide bi-encoder
    # net for strict-filter scenarios; k_final=7 leaves headroom over the 3
    # recipes the agent typically shows.
    k_bi: int = Field(default=150, ge=10, le=500)
    k_mmr: int = Field(default=10, ge=5, le=200)
    k_final: int = Field(default=7, ge=1, le=20)
    mmr_lambda: float = Field(default=0.9, ge=0.0, le=1.0)
    soft_fallback_threshold: int = Field(
        default=20,
        ge=1,
        description="If hard filter yields < this many hits, drop max_time "
        "and retry (equipment stays as a hard constraint).",
    )
    low_confidence_threshold: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="If the cross-encoder score of the top-1 result is below "
        "this value, RetrievalStats.low_confidence=True and the tool surfaces "
        "[WARN:LowConfidence] so the agent can suggest a fallback.",
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        env_nested_delimiter="__",
    )

    # Nested groups
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)

    # LLM provider credentials
    openrouter_api_key: str | None = None

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "recipes_v1"

    # Web search
    tavily_api_key: str | None = None
    web_search_timeout_s: float = 8.0

    # Langfuse observability
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # Embedder — must match dedupe.EMBED_MODEL (precomputed vectors depend on it)
    embed_model: str = "deepvk/USER-bge-m3"
    embed_dim: int = 1024


settings = Settings()
