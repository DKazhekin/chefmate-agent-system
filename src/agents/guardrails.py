"""Guardrails for the ReAct loop — read all limits from `settings`.

Pre-LLM checks (called from agent_node before each model invocation):
  - step_limit_exceeded         hard step cap, prevents infinite tool loops.
  - cost_limit_exceeded         per-turn USD cap (depends on llm.profile).
  - web_search_limit_exceeded   blocks further web_search_cooking calls.

Post-LLM check (called from finalize_node on the agent's final answer):
  - lives in src/agents/finalize.py — uses src.safety.allergens.

Cost extraction utility:
  - extract_call_cost_usd       parses OpenRouter usage.cost from
                                AIMessage.response_metadata.
"""

from __future__ import annotations

from src.config import settings

LIMIT_MESSAGE_STEPS = (
    "Достигнут лимит шагов рассуждения. Если хочешь — переформулируй "
    "запрос покороче или уточни, что именно нужно."
)
LIMIT_MESSAGE_COST = (
    "Достигнут лимит стоимости запроса. Попробуй задать вопрос конкретнее, "
    "чтобы я управился за меньшее число шагов."
)
LIMIT_MESSAGE_WEB_SEARCH = (
    "Лимит обращений к веб-поиску в этом запросе исчерпан — "
    "опираюсь на найденное и локальную базу."
)
LIMIT_MESSAGE_FINALIZE = (
    "Не получается собрать ответ без аллергенов из твоего профиля. "
    "Попробуй смягчить ограничения или сменить набор ингредиентов."
)


def step_limit_exceeded(step_count: int) -> bool:
    return step_count >= settings.agent.max_steps


def cost_limit_exceeded(cost_usd: float) -> bool:
    return cost_usd >= settings.llm.cost_cap_usd


def web_search_limit_exceeded(web_search_calls: int) -> bool:
    return web_search_calls >= settings.agent.max_web_search_calls


def finalize_retries_exhausted(finalize_retries: int) -> bool:
    return finalize_retries >= settings.agent.max_finalize_retries


def extract_call_cost_usd(response_metadata: dict | None) -> float:
    """Pull USD cost of one LLM call from OpenRouter's usage payload.

    OpenRouter returns `usage.cost` in USD when the request is made with
    `extra_body={"usage": {"include": True}}`. LangChain's ChatOpenAI
    surfaces it in AIMessage.response_metadata — the exact key path differs
    by version, so check both top-level and nested `token_usage`. Returns
    0.0 if absent.
    """
    if not response_metadata:
        return 0.0
    for container in (response_metadata, response_metadata.get("token_usage") or {}):
        if isinstance(container, dict) and container.get("cost") is not None:
            return float(container["cost"])
    return 0.0
