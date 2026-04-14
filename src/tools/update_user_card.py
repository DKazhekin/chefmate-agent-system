"""`update_user_card` tool — partial deep-merge into AgentState.user_card.

The `updates` argument is the full `UserCard` Pydantic model; only fields
present in the LLM's tool_call are kept (`exclude_unset=True`), and then
deep-merged with the current card in state. The model choice is deliberate:
a `dict[str, Any]` parameter would render as schemaless `{"type": "object"}`
in the tool schema, which gpt-4o-mini flattens into top-level kwargs
(langchain-ai/langchain#9375). A named Pydantic model keeps the composite
shape intact.

Returns a Command(update=...) so LangGraph commits the new card into state
atomically alongside the ToolMessage acknowledgement.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import ValidationError

from src.models.user_card import UserCard

log = logging.getLogger(__name__)


def _deep_merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@tool
def update_user_card(
    updates: UserCard,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Сохраняет информацию о пользователе в UserCard.

    Вызывай сразу, как только из сообщения пользователя появилась новая
    информация о его ограничениях, ингредиентах, предпочтениях или
    контексте — и всегда ДО следующего search_recipes.

    Передавай только те поля, которые реально изменились — остальные
    не трогаются. Состав полей и что в каждое класть — в schema аргумента
    `updates`.
    """
    patch: dict[str, Any] = updates.model_dump(exclude_unset=True)
    if not patch:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Пустой патч — нечего обновлять.",
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    current_card: UserCard = state["user_card"]
    merged = _deep_merge(current_card.model_dump(), patch)
    try:
        new_card = UserCard.model_validate(merged)
    except ValidationError as e:
        log.warning("update_user_card validation failed: %s", e)
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=(
                            f"Ошибка валидации UserCard: {e}. "
                            "Проверь имена полей и допустимые значения enum."
                        ),
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    log.info("user_card updated: %s", list(patch.keys()))
    return Command(
        update={
            "user_card": new_card,
            "messages": [
                ToolMessage(
                    content=f"UserCard обновлена. Изменённые поля: {', '.join(patch.keys())}.",
                    tool_call_id=tool_call_id,
                )
            ],
        }
    )
