# Time Agent (Python + LangGraph + Gemini)

Start here for a **fresh Python** implementation: a chat agent that acts like a normal LLM and can **time real-world activities** via **tools** (`start_timer` / `stop_timer`). The model decides when to call them; your code records wall-clock time and returns results to the model.

> This repo may still contain an older **TypeScript** prototype under `src/`; you can delete it once the Python app lives here.

---

## Prerequisites

- **[uv](https://docs.astral.sh/uv/)** (install: `curl -LsSf https://astral.sh/uv/install.sh | sh` or see docs)
- **Python 3.11+** (uv downloads a matching interpreter if needed; 3.12 is a good default)
- **Google AI Studio** API key: [Get a key](https://aistudio.google.com/apikey)

---

## 1. Create a clean project layout

From an empty folder (or this repo after removing `node_modules/` / old `src/` if you want):

```text
timeAgent/
  .env                 # secrets (gitignored)
  .env.example
  README.md            # this file
  pyproject.toml       # project metadata + dependencies (uv / PEP 621)
  uv.lock              # locked versions (commit this)
  app/
    __init__.py
    tools.py           # @tool definitions + docstrings (schemas from type hints)
    graph.py           # LangGraph: model + tool node + checkpointer
    cli.py             # optional REPL
```

---

## 2. Dependencies (uv)

Dependencies live in **`pyproject.toml`**. uv creates and manages **`.venv/`** for you—no manual `venv` / `activate` / `pip` steps.

From the repo root:

```bash
uv sync
```

Run the CLI without activating anything:

```bash
uv run python -m app.cli
# or the installed console script:
uv run time-agent
```

Add or upgrade a package, then refresh the lockfile:

```bash
uv add 'some-package>=1.0'
uv lock --upgrade-package langgraph   # example: bump one dependency
```

Use **`langchain-google-genai` 2.x** with **`langchain-core` 1.x** if you need **Gemini 3** with tools (thought signatures). For **Gemini 2.x** only, slightly older stacks still work; pin versions to what your environment resolves.

---

## 3. Environment (`.env.example`)

```env
GOOGLE_API_KEY=your-key-here
GEMINI_MODEL=gemini-2.0-flash
```

Copy to `.env` and set real values. In Python:

```python
import os
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
```

---

## 4. Tool contract (mirror your FastAPI / LangChain style)

Each tool needs what the model sees in every stack:

| Piece | Python |
|--------|--------|
| **Name** | Function name passed to `@tool` (e.g. `start_timer`) |
| **Description** | Docstring — when to call, edge cases |
| **Arguments** | Type hints → JSON Schema for the provider |

**`app/tools.py`** (skeleton):

```python
from typing import Annotated
from langchain_core.tools import tool

@tool
def start_timer() -> str:
    """Record wall-clock start of an activity the user wants timed.

    Call when they are actually beginning (e.g. leaving for a run), not only planning.
    If a timer is already running, replace it.
    """
    # Real work: return a string the model will read in a ToolMessage.
    # If using LangGraph state, update state in the graph node that executes tools.
    return "Timer started."

@tool
def stop_timer() -> str:
    """Stop the timer and report elapsed time since start_timer.

    Call when the user is done or back. If no timer is active, say so clearly.
    """
    return "Elapsed: …"
```

**Important:** If you use **`create_react_agent`** with a **checkpointer**, store `timer_start_ms` in **graph state** (custom `StateGraph` or `InjectedState` patterns) so time survives turns—don’t rely only on the tool return string for the clock.

---

## 5. Runtime loop (same idea as `AgentExecutor`)

1. Send **user message + history + system prompt** to the model **with tools bound**.
2. Model returns **text** and/or **tool calls** (`name` + args).
3. **Execute** real functions, append **tool results** to history.
4. **Call the model again** until there are no pending tool calls → final answer.

**LangGraph (recommended):**

- Use **`langgraph.prebuilt.create_react_agent`** with your tools and **`MemorySaver`** (or Redis/SQLite checkpointer) for `thread_id`.
- Or a custom **`StateGraph`**: `agent` node → conditional → `tools` node → back to `agent`.

**Simpler alternative:** `langchain.agents.create_tool_calling_agent` + **`AgentExecutor`** — one loop, fewer moving parts (good for a first version).

---

## 6. Model + graph (sketch)

**`app/graph.py`** (conceptual; adjust imports to your installed versions):

```python
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from app.tools import start_timer, stop_timer

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
    google_api_key=os.environ["GOOGLE_API_KEY"],
)

tools = [start_timer, stop_timer]
checkpointer = MemorySaver()

agent = create_react_agent(llm, tools, checkpointer=checkpointer)
# Invoke with config={"configurable": {"thread_id": "cli-1"}}
```

Wire **actual timing** inside tool functions **or** in a custom tool-execution node that reads/writes **`timer_start_ms`** on the graph state (cleaner for “single source of truth”).

---

## 7. CLI (optional)

**`app/cli.py`:** read lines from stdin, `HumanMessage`, `agent.invoke({"messages": [("user", line)]}, config=...)`, print last AI message. Exit on `exit` or EOF.

Run with **`uv run python -m app.cli`** or **`uv run time-agent`** (see §2).

---

## 8. Pitfalls (same as TS / FastAPI)

- **Tools not bound** → model never calls them.
- **Name mismatch** → `log_set` vs `logSet` in your router.
- **No loop** → only one completion; you must **re-invoke** after tool results.
- **History order** → provider expects assistant tool_calls + tool messages in order.
- **Gemini 3 + tools** → may require **thought signatures** and a **recent** `langchain-google-genai`; use **Gemini 2.x** if you want fewer API sharp edges.
- **429 / quota** → don’t blindly retry 429 in a tight loop; respect `Retry-After` or back off.

---

## 9. Quick verification checklist

- [ ] `GOOGLE_API_KEY` set; `GEMINI_MODEL` set to a model your key can call.
- [ ] `uv sync` succeeds and `uv run python -c "import langgraph"` works.
- [ ] One `invoke` with “start a timer when I say go” produces a **tool call** (if the model chooses to).
- [ ] Second message with “stop” produces **`stop_timer`** and a natural-language summary.

---

## License

MIT
