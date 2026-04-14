"""Finalize node — safety check on the agent's final answer.

When agent_node emits an AIMessage without tool_calls, the graph routes
into finalize. We scan the message body for allergens declared in the
user's UserCard.health_restrictions and:

  - return {} (no-op) if the answer is clean → graph ends.
  - bounce a synthetic HumanMessage warning back into agent on first leak.
    The agent then has a chance to drop the offending recipe or use
    web_search_cooking to find a substitution.
  - return a polite force-stop message when retries are exhausted, so the
    user sees an honest "no safe recipes" instead of the leaked content.

Detection delegates to src.safety.allergens.find_allergens_in_text — same
canonical lexicon as the offline pipeline (deterministic, negation-aware).
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage

from src.agents.guardrails import (
    LIMIT_MESSAGE_FINALIZE,
    finalize_retries_exhausted,
)
from src.agents.state import AgentState
from src.safety.allergens import find_allergens_in_text

log = logging.getLogger(__name__)


def _leak_warning(leaked: list[str]) -> HumanMessage:
    return HumanMessage(
        content=(
            f"[SYSTEM] В финальном ответе обнаружены запрещённые аллергены: "
            f"{', '.join(leaked)}. Убери эти рецепты из выдачи или предложи "
            f"замену через web_search_cooking. Не повторяй ответ дословно."
        )
    )


def finalize_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    if not isinstance(last, AIMessage) or getattr(last, "tool_calls", None):
        return {}

    allergens = state["user_card"].health_restrictions.allergens_excluded
    if not allergens:
        return {}

    leaked = find_allergens_in_text(last.content or "", allergens)
    if not leaked:
        return {}

    retries = state.get("finalize_retries", 0)
    if finalize_retries_exhausted(retries):
        log.warning(
            "finalize: retries exhausted (%d), force-stopping with allergens=%s",
            retries,
            leaked,
        )
        return {"messages": [AIMessage(content=LIMIT_MESSAGE_FINALIZE)]}

    log.info("finalize: leak detected %s, bouncing back to agent", leaked)
    return {
        "messages": [_leak_warning(leaked)],
        "finalize_retries": retries + 1,
    }


def route_after_finalize(state: AgentState) -> str:
    """Decide whether finalize bounced the answer back or let it through.

    If the most recent message is a HumanMessage (the synthetic warning we
    just appended), we re-enter the agent. Otherwise the graph ends.
    """
    last = state["messages"][-1]
    return "agent" if isinstance(last, HumanMessage) else "end"
