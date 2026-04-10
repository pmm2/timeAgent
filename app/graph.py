"""LangGraph ReAct agent: Gemini + timer tools + optional memory checkpointer."""

from __future__ import annotations

import os
from collections.abc import Sequence

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import create_react_agent
from typing_extensions import Annotated, NotRequired, TypedDict

from app.tools import start_timer, stop_timer

load_dotenv()

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant. You can time real-world activities using tools:
- start_timer: when the user has actually started the activity (not just planning).
- stop_timer: when they are finished or back; report elapsed time clearly.

If they ask how long something took, use stop_timer when appropriate. Keep answers concise."""


class TimeAgentState(TypedDict):
    """Graph state: chat history, step budget, and wall-clock timer anchor (ms)."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    remaining_steps: NotRequired[RemainingSteps]
    timer_start_ms: NotRequired[float | None]


def build_llm() -> ChatGoogleGenerativeAI:
    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        msg = "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key."
        raise RuntimeError(msg)
    raw_retries = os.getenv("GEMINI_MAX_RETRIES", "1").strip()
    try:
        max_retries = max(1, int(raw_retries))
    except ValueError:
        max_retries = 1
    # Google client: max_retries=1 is one attempt, no tenacity backoff loop (better for 429 / quota).
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=key,
        max_retries=max_retries,
    )


def build_agent(*, checkpointer: MemorySaver | None = None):
    """Create the compiled ReAct agent (same tools + state schema as ``create_react_agent`` expects)."""
    llm = build_llm()
    tools = [start_timer, stop_timer]
    cp = checkpointer if checkpointer is not None else MemorySaver()
    return create_react_agent(
        llm,
        tools,
        prompt=DEFAULT_SYSTEM_PROMPT,
        checkpointer=cp,
        state_schema=TimeAgentState,
    )


_compiled_agent = None


def __getattr__(name: str):
    if name == "agent":
        global _compiled_agent
        if _compiled_agent is None:
            _compiled_agent = build_agent()
        return _compiled_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
