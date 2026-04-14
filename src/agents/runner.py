"""Thin runner: build graph, invoke under a single Langfuse root span.

Creates one root span per turn via `start_as_current_observation`; the
LangChain callback attaches all graph / node / LLM spans as children of
this root (no duplicate top-level LangGraph spans). `propagate_attributes`
pushes `session_id` and `tags` onto the trace while the graph runs.
After invoke, trace I/O is set to the current user message + final
assistant content, and operational counters land on the root span.
"""

from __future__ import annotations

import logging
import uuid

from src.agents.orchestrator import build_graph, initial_state
from src.agents.state import AgentState
from src.config import settings
from src.observability import (
    final_ai_content,
    get_callback_handler,
    get_langfuse_client,
    get_trace_url,
    run_metadata,
    trace_tags,
)

log = logging.getLogger(__name__)


def run_agent(
    user_message: str,
    state: AgentState | None = None,
    session_id: str | None = None,
) -> tuple[AgentState, str | None]:
    """Run one user turn through the graph.

    Returns (final_state, langfuse_trace_url). trace_url is None when
    Langfuse keys are not configured.
    """
    sid = session_id or (state or {}).get("session_id") or str(uuid.uuid4())
    state = state or initial_state(user_message, session_id=sid)
    state.setdefault("session_id", sid)

    graph = build_graph()
    client = get_langfuse_client()
    handler = get_callback_handler()
    base_config = {
        "recursion_limit": settings.agent.recursion_limit,
        "callbacks": [handler] if handler is not None else [],
    }

    if client is None:
        out = graph.invoke(state, config=base_config)
        return out, None

    from langfuse import propagate_attributes

    with client.start_as_current_observation(
        as_type="span",
        name="chefmate.run_agent",
        input=user_message,
    ) as root:
        with propagate_attributes(
            session_id=sid,
            tags=list(trace_tags(state, "")),
        ):
            out = graph.invoke(state, config=base_config)

        final_content = final_ai_content(out)
        root.update(
            output=final_content,
            metadata=run_metadata(out) | {"tags": trace_tags(out, final_content)},
        )
        root.set_trace_io(input=user_message, output=final_content)

    trace_id = getattr(handler, "last_trace_id", None) if handler else None
    trace_url = get_trace_url(trace_id)
    if trace_url:
        log.info("langfuse trace: %s", trace_url)
    return out, trace_url
