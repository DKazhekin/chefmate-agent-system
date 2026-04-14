"""Streamlit chat UI for ChefMate.

Single-page chat. Sidebar shows a live UserCard snapshot, session-level
counters (step_count, cost, web_search_calls) and the active LLM profile
/ Qdrant collection so it's obvious what config a demo runs against.

Run:
    uv run streamlit run src/ui/app.py

The UI is a thin shell around `src.agents.runner.run_agent` — we never
touch the graph directly here. Each submit composes a fresh `HumanMessage`
into the accumulated AgentState and hands everything back to the runner;
the runner builds the graph, invokes it, attaches Langfuse callback and
returns (final_state, trace_url).
"""

from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path

# `streamlit run src/ui/app.py` puts `src/ui/` on sys.path, not the project
# root, so `from src.xxx` fails. pyproject has `package = false`, so there's
# no editable install to fall back on. Adding the root explicitly keeps the
# app runnable with the plain `streamlit run` command and no extra env vars.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.agents.orchestrator import initial_state
from src.agents.runner import run_agent
from src.agents.state import AgentState
from src.config import settings

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)


# ---------------------------------------------------------------------------
# Session bootstrap
# ---------------------------------------------------------------------------


def _init_session() -> None:
    ss = st.session_state
    ss.setdefault("session_id", str(uuid.uuid4())[:8])
    ss.setdefault("agent_state", None)  # AgentState | None
    ss.setdefault("turns", [])  # list[{"role", "content", "trace_url"}]


def _reset_session() -> None:
    for key in ("session_id", "agent_state", "turns"):
        st.session_state.pop(key, None)
    _init_session()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def _sidebar() -> None:
    with st.sidebar:
        st.header("Конфигурация")
        st.caption(f"LLM profile: `{settings.llm.profile.value}`")
        st.caption(f"Модель: `{settings.llm.model}`")
        st.caption(f"Cost cap: `${settings.llm.cost_cap_usd:.2f}`")
        st.caption(f"Qdrant: `{settings.qdrant_collection}`")
        st.caption(
            "Retrieval: "
            f"k_bi={settings.retrieval.k_bi}, "
            f"k_mmr={settings.retrieval.k_mmr}, "
            f"k_final={settings.retrieval.k_final}, "
            f"λ={settings.retrieval.mmr_lambda}"
        )

        st.divider()
        st.header("Сессия")
        state: AgentState | None = st.session_state.get("agent_state")
        st.caption(f"ID: `{st.session_state.session_id}`")
        if state:
            st.caption(f"Шагов: {state.get('step_count', 0)}")
            st.caption(f"Стоимость: ${state.get('cost_usd', 0):.4f}")
            st.caption(f"Web-поисков: {state.get('web_search_calls', 0)}")
            st.caption(f"Finalize retries: {state.get('finalize_retries', 0)}")
        else:
            st.caption("(сессия пока пуста)")

        st.divider()
        st.header("UserCard")
        if state and state.get("user_card"):
            card = state["user_card"]
            payload = card.model_dump(exclude_defaults=True, exclude_none=True)
            if payload:
                st.json(payload, expanded=True)
            else:
                st.caption("(ни одного поля не заполнено)")
        else:
            st.caption("(недоступно до первого сообщения)")

        st.divider()
        if st.button("Сбросить сессию", use_container_width=True, type="secondary"):
            _reset_session()
            st.rerun()


# ---------------------------------------------------------------------------
# Chat rendering
# ---------------------------------------------------------------------------


def _render_turn(turn: dict) -> None:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("trace_url"):
            st.caption(f"[🔗 Langfuse trace]({turn['trace_url']})")


def _append_turn(role: str, content: str, trace_url: str | None = None) -> None:
    st.session_state.turns.append(
        {"role": role, "content": content, "trace_url": trace_url}
    )


# ---------------------------------------------------------------------------
# Agent invocation
# ---------------------------------------------------------------------------


def _build_next_state(user_msg: str) -> AgentState:
    """Extend the running AgentState with a new HumanMessage (or start fresh)."""
    existing: AgentState | None = st.session_state.get("agent_state")
    if existing is None:
        return initial_state(user_msg, session_id=st.session_state.session_id)
    # Shallow copy + append — add_messages reducer needs only the new message,
    # but we pass the full list so the graph sees prior history too.
    next_state = dict(existing)
    next_state["messages"] = list(existing["messages"]) + [
        HumanMessage(content=user_msg)
    ]
    return next_state  # type: ignore[return-value]


def _final_ai_content(state: AgentState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            return m.content or "(пустой ответ)"
    return "(не удалось получить финальный ответ)"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="ChefMate", layout="wide", page_icon="🍳")
    _init_session()

    st.title("🍳 ChefMate")
    st.caption(
        "LLM-агент-кулинар: рецепты из локальной базы + адаптация под профиль + "
        "веб-поиск для замен."
    )

    _sidebar()

    for turn in st.session_state.turns:
        _render_turn(turn)

    user_msg = st.chat_input("Что приготовить?")
    if not user_msg:
        return

    _append_turn("user", user_msg)
    _render_turn(st.session_state.turns[-1])

    next_state = _build_next_state(user_msg)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("Готовлю ответ…"):
            try:
                final_state, trace_url = run_agent(
                    user_msg,
                    state=next_state,
                    session_id=st.session_state.session_id,
                )
                content = _final_ai_content(final_state)
            except Exception as e:  # noqa: BLE001
                logging.exception("run_agent failed")
                content = f"⚠️ Ошибка: {e}"
                trace_url = None
                final_state = next_state
        placeholder.markdown(content)
        if trace_url:
            st.caption(f"[🔗 Langfuse trace]({trace_url})")

    _append_turn("assistant", content, trace_url)
    st.session_state.agent_state = final_state


if __name__ == "__main__":
    main()
