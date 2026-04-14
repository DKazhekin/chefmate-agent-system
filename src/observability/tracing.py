"""Helpers for building the trace summary after a graph invocation.

Pure functions operating on AgentState — no Langfuse client calls here.
Consumed by `src/agents/runner.py`, which owns the Langfuse context.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from src.agents.state import AgentState

_FORCE_STOP_MARKERS = (
    "достигнут лимит",
    "исчерпан",
    "не удалось найти безопасные",
)

_BASE_TAGS = ("chefmate", "poc")


def final_ai_content(state: AgentState) -> str:
    """Return the last AIMessage.content without tool_calls, or empty string."""
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            return m.content or ""
    return ""


def used_tools(state: AgentState) -> list[str]:
    """Unique tool names invoked during the turn, sorted."""
    names: set[str] = set()
    for m in state["messages"]:
        if isinstance(m, ToolMessage) and getattr(m, "name", None):
            names.add(m.name)
    return sorted(names)


def trace_tags(state: AgentState, final_content: str) -> list[str]:
    """Base tags + condition tags derived from the final state."""
    tags = list(_BASE_TAGS)
    if state.get("web_search_calls", 0) > 0:
        tags.append("used_web_search")
    if state.get("finalize_retries", 0) > 0:
        tags.append("finalize_bounced")
    lowered = final_content.lower()
    if any(m in lowered for m in _FORCE_STOP_MARKERS):
        tags.append("force_stopped")
    return tags


def run_metadata(state: AgentState) -> dict:
    """Operational counters for the trace."""
    return {
        "step_count": state.get("step_count", 0),
        "cost_usd": round(state.get("cost_usd", 0.0), 5),
        "web_search_calls": state.get("web_search_calls", 0),
        "finalize_retries": state.get("finalize_retries", 0),
        "tools_used": used_tools(state),
        "messages_total": len(state["messages"]),
        "session_id": state.get("session_id"),
    }
