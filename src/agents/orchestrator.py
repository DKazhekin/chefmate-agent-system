"""LangGraph ReAct orchestrator for ChefMate.

Topology:
                   ┌─────────────────┐
                   │      START      │
                   └────────┬────────┘
                            ▼
                  ┌─────────────────┐
       ┌─────────►│   agent (LLM)   │
       │          └────────┬────────┘
       │                   │
       │         tool_calls?│
       │           yes  ┌──┴──┐  no
       │                ▼     ▼
       │         ┌──────────┐ ┌────────────┐
       └─────────│  tools   │ │  finalize  │
       ▲         └──────────┘ └─────┬──────┘
       │                            │
       │              leak detected?│
       │                yes  ┌──────┴──────┐  no
       └────────────────────►│             ▼
                                          END

`agent_node` injects the system prompt + current UserCard render at every
step (two-message split: persistent state never enters writable history).

Pre-LLM guardrails: step / cost / web_search limits all read from settings.
Post-LLM guardrail: `finalize_node` scans the answer for allergen leaks.
"""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from src.agents.finalize import finalize_node, route_after_finalize
from src.agents.guardrails import (
    LIMIT_MESSAGE_COST,
    LIMIT_MESSAGE_STEPS,
    cost_limit_exceeded,
    extract_call_cost_usd,
    step_limit_exceeded,
    web_search_limit_exceeded,
)
from src.agents.state import AgentState
from src.config import settings
from src.models.user_card import UserCard
from src.tools import ALL_TOOLS

log = logging.getLogger(__name__)

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[2] / "prompts" / "agent_system.md"


@lru_cache(maxsize=1)
def _load_system_prompt() -> str:
    return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")


def _build_system_message(state: AgentState) -> list[SystemMessage]:
    card_block = state["user_card"].render_for_prompt()
    return [
        SystemMessage(content=_load_system_prompt()),
        SystemMessage(content=f"## Текущий снимок UserCard\n\n{card_block}"),
    ]


def _normalize_tool_calls(msg: AIMessage) -> None:
    """Workaround: gpt-4o-mini flattens single-Pydantic-wrapper tool args
    (issue langchain-ai/langchain#9375). Re-wrap into `updates` kwarg when
    the model dropped the outer key. Mutates msg in place."""
    if not msg.tool_calls:
        return
    for tc in msg.tool_calls:
        if tc["name"] == "update_user_card" and "updates" not in tc["args"]:
            tc["args"] = {"updates": tc["args"]}


def _bail(message: str) -> dict:
    return {"messages": [AIMessage(content=message)]}


def build_graph(model: str | None = None) -> CompiledStateGraph:
    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set")

    llm = ChatOpenAI(
        model=model or settings.llm.model,
        api_key=settings.openrouter_api_key,
        base_url=settings.llm.base_url,
        temperature=settings.llm.temperature,
        max_retries=settings.llm.max_retries,
        timeout=settings.llm.timeout_s,
        model_kwargs={"parallel_tool_calls": False},
        # OpenRouter returns actual USD cost in usage.cost when requested.
        extra_body={"usage": {"include": True}},
    ).bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState) -> dict:
        if step_limit_exceeded(state["step_count"]):
            log.warning("step limit reached at %d", state["step_count"])
            return _bail(LIMIT_MESSAGE_STEPS)
        if cost_limit_exceeded(state["cost_usd"]):
            log.warning("cost limit reached at $%.4f", state["cost_usd"])
            return _bail(LIMIT_MESSAGE_COST)
        if web_search_limit_exceeded(state.get("web_search_calls", 0)):
            # Soft notice only — agent keeps running with web tool blocked
            # at the tool level. We just let the LLM see the situation via
            # the next ToolMessage when it tries to call.
            log.info(
                "web_search budget exhausted (%d calls)",
                state.get("web_search_calls", 0),
            )

        messages = [*_build_system_message(state), *state["messages"]]
        response = llm.invoke(messages)
        _normalize_tool_calls(response)
        call_cost = extract_call_cost_usd(getattr(response, "response_metadata", None))
        log.info(
            "agent step %d: call_cost=$%.5f cumulative=$%.5f",
            state["step_count"] + 1,
            call_cost,
            state["cost_usd"] + call_cost,
        )
        return {
            "messages": [response],
            "step_count": state["step_count"] + 1,
            "cost_usd": state["cost_usd"] + call_cost,
        }

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return "finalize"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "finalize": "finalize"}
    )
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges(
        "finalize", route_after_finalize, {"agent": "agent", "end": END}
    )
    return graph.compile()


def initial_state(
    user_message: str,
    session_id: str | None = None,
) -> AgentState:
    """Helper: build a fresh AgentState seeded with one user turn."""

    return {
        "messages": [HumanMessage(content=user_message)],
        "user_card": UserCard(),
        "session_id": session_id or str(uuid.uuid4()),
        "step_count": 0,
        "cost_usd": 0.0,
        "web_search_calls": 0,
        "finalize_retries": 0,
    }


__all__ = ["build_graph", "initial_state"]
