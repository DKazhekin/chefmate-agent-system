"""LangGraph state schema for the ChefMate ReAct agent.

`messages` accumulates HumanMessage / AIMessage / ToolMessage via the
standard `add_messages` reducer. `user_card` is a Pydantic model mutated
by the `update_user_card` tool. The integer counters feed guardrails:

  - `step_count`        — total agent_node invocations this turn.
  - `cost_usd`          — cumulative LLM USD spend.
  - `web_search_calls`  — incremented by web_search_cooking via Command.
  - `finalize_retries`  — set by finalize node when it bounces a leaked
                          answer back to the agent.

`session_id` is propagated into Langfuse so multi-turn conversations stay
grouped under one trace.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.models.user_card import UserCard


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_card: UserCard
    session_id: str
    step_count: int
    cost_usd: float
    # Sum reducer: tool may return a delta from a parallel branch without
    # racing the scalar write (LangGraph INVALID_CONCURRENT_GRAPH_UPDATE).
    web_search_calls: Annotated[int, operator.add]
    finalize_retries: int
