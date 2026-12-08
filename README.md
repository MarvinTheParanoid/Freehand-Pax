# Freehand-Pax

A minimalist, frontier-first CLI coding agent built on [**Pydantic AI**](https://ai.pydantic.dev/), **Pydantic AI Harness** (`AbstractCapability`), and **Pax** (`pax --agent`).

Freehand-Pax turns two December 2026 "Bitter Lesson" agent-engineering studies into a small, composable coding agent you can run inside Pax's TUI or from a standalone CLI.

---

## Why Freehand-Pax?

Most coding-agent harnesses layer on long behavioral prompts, dozens of specialized file/search tools, fixed command timeouts, automatic threshold compaction, and ingestion-time memory pipelines. Two complementary studies show that for frontier models, those scaffolds often hurt both accuracy and cost:

1. **[The Bitter Lesson for Agent Memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)** *(Arjun Kumar, Hatchery, Dec 2026)*
   - Lossy ingestion-time memory pipelines (fact extraction, vector/graph stores, background "dreaming" wikis) prematurely discard context and underperform an **immutable raw event log + SQLite FTS5** queried dynamically at inference time.
   - **Recommended pattern:** An immutable raw event log as source of truth, SQLite FTS5 as the search index, and lightweight static rules (`AGENTS.md`) on top.

2. **[Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/abs/2612.02442)** *(Zezi Zeng et al., Dec 2026)*
   - Prescriptive harnesses act as a crutch for weaker models but a cage for frontier models.
   - **The Freehand rule:** Give the model **a shell, its own editable active memory, and a resource meter**, plus a ~200-word environment-only prompt—and let the model decide everything else.

Instead of building a monolithic TUI from scratch, Freehand-Pax plugs these primitives into **Pax** as independent `AbstractCapability` components—keeping Pax's TUI, multi-provider support, model switching, and observability while replacing prescriptive coder/compaction defaults.

---

## Architecture

```text
Pax TUI (pax --agent freehand_pax.agent:agent)  OR  Standalone CLI (freehand-pax)
  │
  ▼
Pydantic AI Agent (~200-word static environment prompt + optional AGENTS.md)
  ├── RawEventLog       → append-only SQLite + FTS5 (.agent/memory.db)
  ├── EditableHistory   → mirrors & reconciles active context (.agent/context.md)
  ├── TurnMeter         → tail-injected [meter] telemetry (prompt-cache friendly)
  └── FreehandShell     → single bash(command, timeout_seconds) tool
```

### Capabilities

| Capability | Module | What it does |
| :--- | :--- | :--- |
| **`FreehandShell`** | `src/freehand_pax/capabilities/shell.py` | Exposes a single `bash(command, timeout_seconds)` tool. The model picks its own timeout (up to `max_timeout_seconds`, default 3600s). Outputs larger than `max_inline_chars` (default 32k) return a head/tail preview plus the `events.id` pointer to the full output in `.agent/memory.db`. |
| **`EditableHistory`** | `src/freehand_pax/capabilities/editable_history.py` | Mirrors active conversation turns to `.agent/context.md` (`<!-- TURN NNN | role -->`). If unchanged, messages pass through untouched to keep provider prompt prefix caches hot. If the model edits or prunes the file via `bash`, changes are reconciled on the next turn, orphaned tool-call/return pairs are safely normalized, and the edit is recorded in `.agent/memory.db`. |
| **`TurnMeter`** | `src/freehand_pax/capabilities/meter.py` | Appends a single `[meter]` line (`turn`, active `ctx` tokens/%, estimated USD `cost`, `elapsed` time) to the tail of the latest `ModelRequest`—never mutating the system prompt. |
| **`RawEventLog`** | `src/freehand_pax/capabilities/raw_log.py` | Writes every user prompt, assistant reply, tool call, untruncated tool return, and context edit to `.agent/memory.db` (SQLite WAL mode + FTS5 `events_fts` virtual table). The model queries history directly via `sqlite3` in `bash`. |

If an `AGENTS.md` file exists in the workspace root, `build_environment_prompt` appends it to the static prompt as a lightweight standing-rules layer.

---

## Installation

Requires Python `>=3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarvinTheParanoid/Freehand-Pax.git
cd Freehand-Pax

# Install core package + dev dependencies
uv sync

# Optional: include Pax TUI support
uv sync --extra pax
```

---

## Configuration

Set your model provider API key in the environment or a local `.env` file (automatically loaded by the standalone CLI):

```bash
export OPENAI_API_KEY="sk-..."        # or ANTHROPIC_API_KEY, GEMINI_API_KEY, etc.
```

Optional environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FREEHAND_PAX_MODEL` | `openai:gpt-6.1-terra` | Any Pydantic AI model identifier (e.g. `anthropic:claude-sonnet-4-5`, `openai:gpt-5`, `google-gla:gemini-2.5-pro`). |
| `FREEHAND_PAX_WORKSPACE` | Current working directory | Workspace root where `bash` runs and `.agent/` is stored. |

---

## Usage

### 1. Inside Pax TUI (recommended)

```bash
uv run pax --agent freehand_pax.agent:agent
```

To use a different model or workspace:

```bash
FREEHAND_PAX_MODEL="anthropic:claude-sonnet-4-5" uv run pax --agent freehand_pax.agent:agent
```

### 2. Standalone fallback CLI

Interactive session:

```bash
uv run freehand-pax
uv run freehand-pax -m anthropic:claude-sonnet-4-5 -w /path/to/repo
```

Interactive commands: `/clear` (resets active history while preserving `.agent/memory.db`) and `/exit`.

Single-shot non-interactive prompt:

```bash
uv run freehand-pax -p "Summarize the test failures and fix them."
```

### 3. Programmatic usage

```python
from freehand_pax import build_freehand_agent

agent = build_freehand_agent(
    model="anthropic:claude-sonnet-4-5",
    workspace_root=".",
    include_agents_md=True,
    max_timeout_seconds=3600,
    max_inline_chars=32_000,
)
```

### Inspecting `.agent/` state

During a session, Freehand-Pax stores workspace state under `.agent/` (add `.agent/` to your project's `.gitignore`):

- `.agent/context.md` — Active conversation history mirrored as editable turn blocks.
- `.agent/memory.db` — Immutable SQLite + FTS5 log (`sessions`, `events`, `events_fts`). Example query:

```bash
sqlite3 .agent/memory.db \
  "SELECT id, role, tool_name, substr(content, 1, 120) FROM events WHERE id IN (SELECT rowid FROM events_fts WHERE events_fts MATCH 'pytest') ORDER BY id DESC LIMIT 10;"
```

---

## Development & Tests

Run the test suite (uses Pydantic AI's `FunctionModel`, no API keys required):

```bash
uv run pytest
```

For the full design rationale, invariants, and benchmark plan, see [SPEC.md](SPEC.md).
