"""End-to-end smoke test for the ChefMate agent.

Sends one synthetic user message that already contains enough info for
the agent to either (a) call update_user_card + search_recipes and produce
a final answer, or (b) ask one short clarification. Either is acceptable —
we just check that the graph runs to completion, tools fire, and the
final message is a non-empty AIMessage.

Skipped if Qdrant is down or OPENROUTER_API_KEY is missing.
"""

from __future__ import annotations

import os

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.config import settings


def _qdrant_alive() -> bool:
    try:
        return (
            httpx.get(f"{settings.qdrant_url}/healthz", timeout=2.0).status_code == 200
        )
    except Exception:
        return False


pytestmark = [
    pytest.mark.skipif(not _qdrant_alive(), reason="Qdrant unreachable"),
    pytest.mark.skipif(
        not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set"
    ),
]


def test_agent_end_to_end_quick_chicken():
    from src.agents.orchestrator import build_graph, initial_state

    graph = build_graph()
    state = initial_state(
        "Привет! Хочу что-то быстрое из курицы и риса на ужин на 2 порции. "
        "У меня аллергия на молоко, есть только плита."
    )
    result = graph.invoke(state, config={"recursion_limit": 30})

    final = result["messages"][-1]
    assert isinstance(final, AIMessage), f"final not AIMessage: {type(final).__name__}"
    assert (
        final.content and len(final.content) > 20
    ), f"final too short: {final.content!r}"
    assert not getattr(final, "tool_calls", None), "final still requesting tools"

    used_tools = {m.name for m in result["messages"] if isinstance(m, ToolMessage)} | {
        tc["name"]
        for m in result["messages"]
        if isinstance(m, AIMessage)
        for tc in (getattr(m, "tool_calls", None) or [])
    }
    assert used_tools, "agent never used any tool"

    card = result["user_card"]

    print("\n=== TRACE ===")
    for i, m in enumerate(result["messages"]):
        kind = type(m).__name__
        if isinstance(m, AIMessage):
            tcs = getattr(m, "tool_calls", None) or []
            if tcs:
                for tc in tcs:
                    print(
                        f"[{i}] {kind} -> tool_call name={tc['name']!r} args={tc['args']!r}"
                    )
            if m.content:
                print(f"[{i}] {kind} content={m.content[:300]!r}")
        elif isinstance(m, ToolMessage):
            print(f"[{i}] {kind} name={m.name!r} content={m.content[:500]!r}")
        else:
            print(f"[{i}] {kind} content={getattr(m, 'content', '')[:200]!r}")

    print("\n--- final UserCard ---")
    print(card.render_for_prompt())
    print(f"\n--- tools used: {sorted(used_tools)} ---")
    print(f"--- steps: {result['step_count']} ---")
    print(f"\n--- final message ---\n{final.content}")
