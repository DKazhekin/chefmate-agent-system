"""Langfuse v4 client + LangChain callback handler factories.

Returns None when keys are missing so the graph keeps running without
observability instead of crashing.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from src.config import settings

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_langfuse_client():
    """Return the global Langfuse client, or None if keys are missing."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    from langfuse import Langfuse

    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


@lru_cache(maxsize=1)
def get_callback_handler():
    """Return a LangChain CallbackHandler bound to Langfuse, or None.

    Cached: the handler has no per-turn state of its own — session_id and
    tags flow through `propagate_attributes` at invocation time, so one
    instance is reused across turns.
    """
    client = get_langfuse_client()
    if client is None:
        log.debug("langfuse disabled (missing keys)")
        return None
    from src.observability.langchain_callback import FilteredCallbackHandler

    return FilteredCallbackHandler()


def get_trace_url(trace_id: str | None) -> str | None:
    """Return a clickable Langfuse UI link for a trace id, or None."""
    client = get_langfuse_client()
    if client is None or not trace_id:
        return None
    try:
        return client.get_trace_url(trace_id=trace_id)
    except Exception as e:  # noqa: BLE001
        log.warning("langfuse trace url resolution failed: %s", e)
        return None
