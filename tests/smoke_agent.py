"""End-to-end smoke test for the ChefMate agent.

Runs two scenarios:
  1. Filled UserCard → agent should call search_recipes immediately.
  2. Empty UserCard → agent should ask a clarifying question, no tools.

Usage:
    uv run python -m tests.smoke_agent

Prints cost, step_count, final assistant message, and Langfuse trace URL
(if keys configured).
"""

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage

from src.agents.runner import run_agent
from src.models.user_card import (
    CookingCapacity,
    HealthRestrictions,
    UserCard,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _filled_card() -> UserCard:
    return UserCard(
        health_restrictions=HealthRestrictions(
            allergens_excluded=[], dietary_required=[]
        ),
        cooking_capacity=CookingCapacity(
            max_time_min=30, available_equipment=["stove", "oven"]
        ),
        available_ingredients=["курица", "рис", "лук", "морковь"],
        servings=2,
    )


def _print(label: str, state, trace_url: str | None) -> None:
    last = state["messages"][-1]
    content = getattr(last, "content", "") or ""
    tool_calls = getattr(last, "tool_calls", None) or []
    print(f"\n=== {label} ===")
    print(f"steps={state['step_count']}  cost=${state['cost_usd']:.5f}")
    print(f"tool_calls_in_last={[tc['name'] for tc in tool_calls]}")
    print(f"trace={trace_url or '(langfuse off)'}")
    print(f"final_content:\n{content[:1000]}")


def scenario_filled() -> None:
    from src.agents.orchestrator import initial_state

    state = initial_state("Что приготовить на ужин?")
    state["user_card"] = _filled_card()
    out, url = run_agent("Что приготовить на ужин?", state=state)
    _print("filled card", out, url)


def scenario_empty() -> None:
    out, url = run_agent("Хочу что-нибудь приготовить")
    _print("empty card", out, url)


if __name__ == "__main__":
    scenario_filled()
    scenario_empty()
