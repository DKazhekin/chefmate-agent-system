"""`web_search_cooking` — web search for cooking questions.

Providers:
  - Tavily (primary if TAVILY_API_KEY is set): quality + snippets tuned for LLMs.
  - DuckDuckGo via `ddgs` (fallback / default when no key): zero-config.

Intents (agent-chosen, shape result count only):
  - substitution    — "чем заменить яйцо в выпечке"          → k=3
  - technique       — "как темперировать шоколад"             → k=3
  - recipe_fallback — when local RAG is empty/incompatible    → k=5

Output is plain text (title + snippet + url) for the ReAct loop. No internal
LLM summarisation — the agent interprets results itself.

Budget: returns Command(update={"web_search_calls": ...}) so the orchestrator
sees how many calls have happened. When the budget configured by
`settings.agent.max_web_search_calls` is exhausted, the tool short-circuits
with a polite ToolMessage instead of hitting the network.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal, Protocol

import httpx
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel

from src.agents.guardrails import (
    LIMIT_MESSAGE_WEB_SEARCH,
    web_search_limit_exceeded,
)
from src.config import settings

log = logging.getLogger(__name__)

Intent = Literal["substitution", "technique", "recipe_fallback"]

_K_BY_INTENT: dict[Intent, int] = {
    "substitution": 3,
    "technique": 3,
    "recipe_fallback": 5,
}

_SNIPPET_MAX = 300


class SearchHit(BaseModel):
    title: str
    url: str
    snippet: str


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[SearchHit]: ...


class TavilyProvider:
    name = "tavily"

    def __init__(self, api_key: str, timeout_s: float) -> None:
        self._api_key = api_key
        self._timeout_s = timeout_s

    def search(self, query: str, k: int) -> list[SearchHit]:
        resp = httpx.post(
            "https://api.tavily.com/search",
            json={
                "api_key": self._api_key,
                "query": query,
                "max_results": k,
                "search_depth": "basic",
                "include_answer": False,
            },
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            SearchHit(
                title=r.get("title", "") or "",
                url=r.get("url", "") or "",
                snippet=(r.get("content") or "")[:_SNIPPET_MAX],
            )
            for r in data.get("results", [])[:k]
        ]


class DDGProvider:
    name = "ddg"

    def __init__(self, timeout_s: float) -> None:
        self._timeout_s = timeout_s

    def search(self, query: str, k: int) -> list[SearchHit]:
        from ddgs import DDGS

        with DDGS(timeout=int(self._timeout_s)) as ddgs:
            rows = list(ddgs.text(query, region="ru-ru", max_results=k))
        return [
            SearchHit(
                title=r.get("title", "") or "",
                url=r.get("href") or r.get("url", "") or "",
                snippet=(r.get("body") or "")[:_SNIPPET_MAX],
            )
            for r in rows[:k]
        ]


def _providers() -> list[SearchProvider]:
    """Tavily first (if key), DDG always as fallback."""
    out: list[SearchProvider] = []
    if settings.tavily_api_key:
        out.append(
            TavilyProvider(settings.tavily_api_key, settings.web_search_timeout_s)
        )
    out.append(DDGProvider(settings.web_search_timeout_s))
    return out


def _format(intent: Intent, provider: str, hits: list[SearchHit]) -> str:
    if not hits:
        return (
            f"Веб-поиск ({provider}) не вернул результатов. "
            "Попробуй переформулировать или опирайся на локальную базу."
        )
    lines = [f"Веб-поиск (intent={intent}, провайдер={provider}):"]
    for i, h in enumerate(hits, 1):
        lines.append(f"\n{i}. {h.title}\n   {h.snippet}\n   URL: {h.url}")
    lines.append(
        "\nПримечание: информация из открытых источников — "
        "сверь ингредиенты с аллергиями пользователя перед рекомендацией."
    )
    return "\n".join(lines)


def _run_providers(intent: Intent, query: str, k: int) -> str:
    last_err: Exception | None = None
    for p in _providers():
        try:
            hits = p.search(query, k)
            log.info(
                "web_search_cooking: intent=%s provider=%s query=%r hits=%d",
                intent,
                p.name,
                query,
                len(hits),
            )
            if hits:
                return _format(intent, p.name, hits)
        except Exception as e:  # noqa: BLE001
            last_err = e
            log.warning("web_search provider %s failed: %s", p.name, e)
            continue
    reason = str(last_err) if last_err else "нет результатов"
    return (
        f"Веб-поиск недоступен: {reason}. "
        "Попробуй переформулировать или опирайся на локальную базу."
    )


@tool
def web_search_cooking(
    query: str,
    intent: Intent,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Поиск в вебе для кулинарных вопросов.

    Вызывай, когда:
    - нужна замена ингредиента (intent="substitution"),
    - пользователь спрашивает про технику/термин (intent="technique"),
    - локальная база не дала подходящих рецептов (intent="recipe_fallback").

    query — короткая фраза на русском (например: "чем заменить яйцо в выпечке",
    "как темперировать шоколад", "веганский завтрак с овсянкой").

    Возвращает 3–5 результатов (title + сниппет + URL). Саммаризацию делает
    сам агент на основе выдачи.
    """
    current_calls = state.get("web_search_calls", 0)
    if web_search_limit_exceeded(current_calls):
        log.info(
            "web_search_cooking: budget exhausted (%d), short-circuit", current_calls
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=LIMIT_MESSAGE_WEB_SEARCH,
                        tool_call_id=tool_call_id,
                    )
                ]
            }
        )

    k = _K_BY_INTENT[intent]
    payload = _run_providers(intent, query, k)
    return Command(
        update={
            "web_search_calls": current_calls + 1,
            "messages": [
                ToolMessage(content=payload, tool_call_id=tool_call_id),
            ],
        }
    )
