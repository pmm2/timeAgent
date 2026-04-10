"""Timer tools: wall-clock start/stop with state persisted via LangGraph ``Command`` updates."""

from __future__ import annotations

import time

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command


def _wall_clock_ms() -> float:
    return time.time() * 1000.0


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    minutes, sec = divmod(seconds, 60.0)
    if minutes < 60:
        return f"{int(minutes)} min {sec:.1f} s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)} h {int(minutes)} min {sec:.0f} s"


@tool
def start_timer(runtime: ToolRuntime) -> Command:
    """Record wall-clock start of an activity the user wants timed.

    Call when they are actually beginning (e.g. leaving for a run), not only planning.
    If a timer is already running, replace it.
    """
    now_ms = _wall_clock_ms()
    tid = runtime.tool_call_id or ""
    text = f"Timer started (wall clock). Start timestamp ms: {now_ms:.3f}."
    return Command(
        update={
            "timer_start_ms": now_ms,
            "messages": [
                ToolMessage(content=text, tool_call_id=tid, name="start_timer")
            ],
        }
    )


@tool
def stop_timer(runtime: ToolRuntime) -> Command:
    """Stop the timer and report elapsed time since start_timer.

    Call when the user is done or back. If no timer is active, say so clearly.
    """
    state = runtime.state
    start_ms = state.get("timer_start_ms") if isinstance(state, dict) else None
    tid = runtime.tool_call_id or ""

    if start_ms is None:
        text = "No timer is active. Call start_timer when the activity actually begins."
        return Command(
            update={
                "messages": [
                    ToolMessage(content=text, tool_call_id=tid, name="stop_timer")
                ],
            }
        )

    elapsed_s = (_wall_clock_ms() - float(start_ms)) / 1000.0
    text = f"Elapsed: {_format_elapsed(elapsed_s)} (since start_timer)."
    return Command(
        update={
            "timer_start_ms": None,
            "messages": [
                ToolMessage(content=text, tool_call_id=tid, name="stop_timer")
            ],
        }
    )
