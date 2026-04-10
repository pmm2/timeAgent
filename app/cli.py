"""Simple stdin REPL for the time agent."""

from __future__ import annotations

import sys
import warnings

warnings.filterwarnings(
    "ignore",
    message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14.*",
    category=UserWarning,
)

from langchain_core.messages import HumanMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from app.graph import agent


def _print_model_error(exc: ChatGoogleGenerativeAIError) -> None:
    text = str(exc)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        print(
            "Gemini API quota exceeded (429). Free-tier limits for this model may be "
            "used up—try another GEMINI_MODEL, enable billing, or wait and retry.\n"
            "https://ai.google.dev/gemini-api/docs/rate-limits",
            file=sys.stderr,
        )
        return
    print(f"Model error: {text}", file=sys.stderr)


def main() -> None:
    thread_id = "cli-1"
    config = {"configurable": {"thread_id": thread_id}}

    print("Time Agent (exit or EOF to quit)", file=sys.stderr)
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        if text.lower() in ("exit", "quit"):
            break
        print("… calling model", file=sys.stderr, flush=True)
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=text)]},
                config=config,
            )
        except ChatGoogleGenerativeAIError as e:
            _print_model_error(e)
            continue
        except KeyboardInterrupt:
            print("\nInterrupted.", file=sys.stderr)
            break
        messages = result.get("messages", [])
        if not messages:
            continue
        last = messages[-1]
        # Gemini 3+ can return content as blocks [{type, text, extras: {signature}}];
        # printing .content shows the whole structure. .text joins text blocks only.
        reply = str(getattr(last, "text", "") or "").strip()
        if reply:
            print(reply)
        else:
            print("(No assistant text in the last message.)", file=sys.stderr)


if __name__ == "__main__":
    main()
