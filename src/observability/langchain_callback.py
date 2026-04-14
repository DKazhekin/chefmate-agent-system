"""Custom LangChain callback handler that strips `messages` from LangGraph
node spans so trace previews aren't flooded with the accumulated message
history on every step.

Pattern recommended by Langfuse maintainers in discussion #7801.
The full LLM prompt/completion remain visible in the `generation` child
of each `agent` span — we only filter the chain-level input/output that
LangGraph callback dumps as the whole `AgentState`.
"""

from __future__ import annotations

from typing import Any

from langfuse.langchain import CallbackHandler as _BaseCallbackHandler

_EXCLUDE_STATE_KEYS = {"messages"}


def _strip(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {k: v for k, v in payload.items() if k not in _EXCLUDE_STATE_KEYS}
    return payload


class FilteredCallbackHandler(_BaseCallbackHandler):
    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        return super().on_chain_start(
            serialized, _strip(inputs), run_id=run_id, **kwargs
        )

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        return super().on_chain_end(_strip(outputs), run_id=run_id, **kwargs)
