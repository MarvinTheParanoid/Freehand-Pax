# Freehand-Pax: A Bitter-Lesson CLI Coding Agent Specification

> A minimalist, frontier-first CLI coding agent built on **Pydantic AI**, **Pydantic AI Harness** (`AbstractCapability`), and **Pax** (`pax --agent`), directly applying the findings of *The Bitter Lesson for Agent Memory* and *Freehand: The Bitter Lesson Comes to Agent Harnesses*.

---

## 1. Motivation & Source Research

This project translates two complementary December 2026 studies—both applying Rich Sutton’s *Bitter Lesson* to agent engineering—into a concrete, runnable coding agent hosted in Pax:

1. **[The Bitter Lesson for Agent Memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)** *(Arjun Kumar, Hatchery, Dec 2, 2026)*
   - **Core finding:** Ingestion-time memory pipelines (fact extraction, vector/graph stores like Mem0/Hindsight/Supermemory, and background "dreaming" wikis) prematurely discard context and lose on both accuracy and cost to an **immutable raw event log + SQL/SQLite FTS5** queried dynamically at inference time (e.g., 85.7% at $4.73 on DolphinBench vs. 59–71% at $85–$346 for dedicated memory frameworks).
   - **Model-tier split:** Offline consolidation helps weaker models, but adds zero or negative value for frontier models.
   - **Recommended pattern:** A cache hierarchy—immutable raw event log as source of truth, SQLite FTS5 as the index, and lightweight hot pointers/standing rules on top (to avoid stale facts and rule erosion).

2. **[Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/abs/2612.02442)** *(Zezi Zeng et al., Microsoft Research et al., Dec 2026)*
   - **Core finding:** Prescriptive agent harnesses (long behavioral prompts, dozens of specialized file/search tools, fixed command timeouts, and automatic threshold compaction) act as a **crutch for weaker models** but a **cage for frontier models**.
   - **The Freehand rule:** Give the model **a shell, its own editable memory, and a meter**, plus a ~200-word environment-only prompt—and let it decide everything else.
   - **Empirical result:** Outperformed first-party harnesses (Claude Code, Codex, Gemini CLI) across all 11 settings on 5 benchmarks (Terminal-Bench 4, Terminal-Bench Science, Agents' Last Exam, OSWorld 2.1, AutomationBench) by an average of **+5.1 points**, at **49% lower cost** and **17–62% faster** execution.

### Why Pydantic AI + Pax?
Unlike monolithic first-party coding harnesses, **Pax** is a plugin-first TUI where `pax --agent module:agent` hosts any custom Pydantic AI `Agent`, and **Pydantic AI Harness** exposes `AbstractCapability` lifecycle hooks (`before_model_request`, toolsets, instructions). This lets us keep Pax’s TUI, multi-provider support, model switching, session management, and Logfire observability while replacing its prescriptive default `coder` and `compaction` plugins with Bitter-Lesson primitives.

---

## 2. Design Principles

1. **Minimalism for Frontier Models:** No prescribed step-by-step workflows, no bespoke `read_file`/`edit_file`/`grep`/`list_files` tool suite, and no automatic LLM-driven threshold compaction (`TieredCompaction` / `SummarizingCompaction` / `RelevanceCompaction`).
2. **Model-Owned Execution & Context:** The model chooses command timeouts, decides when and how to prune or condense its active context, and regulates its own spend using live telemetry.
3. **Immutable Raw Source of Truth:** Every user turn, model reply, and **untruncated** tool output is appended immutably to SQLite + FTS5, surviving context edits and spanning across sessions.
4. **Prompt-Cache Friendly:** Keep the system prompt static (~200 words) and inject dynamic telemetry (the per-turn meter) at the tail of the message list so provider prompt prefix caching stays hot until the model intentionally edits earlier history.
5. **Composable by Model Tier:** Each primitive is an independent `AbstractCapability`, making it trivial to A/B test against default `Coder` or swap in guardrails when running smaller/cheaper models.

---

## 3. System Architecture

```text
┌────────────────────────────────────────────────────────────────┐
│  Pax TUI  (pax --agent freehand_pax.agent:agent)               │
│  Provides: TUI, model switching, session UI, Logfire tracing   │
└───────────────────────────────┬────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────┐
│  Pydantic AI Agent (Minimal ~200-word environment prompt)      │
│  Capabilities:                                                 │
│   1. FreehandShell    -> single bash(command, timeout_seconds) │
│   2. EditableHistory  -> before_model_request <-> context file │
│   3. TurnMeter        -> before_model_request tail telemetry   │
│   4. RawEventLog      -> append-only SQLite + FTS5 memory.db   │
│   5. RepoContext (opt)-> static AGENTS.md standing rules       │
└───────────────────────────────┬────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────┐
│  Workspace (.agent/)                                           │
│   ├── context.md   (editable active conversation history)      │
│   └── memory.db    (immutable SQLite + FTS5 raw event log)     │
└────────────────────────────────────────────────────────────────┘
```

---

## 4. Capability Specifications

### 4.1 Minimal Environment Prompt (`instructions`)
A static ~200-word prompt describing **only** the environment—zero behavioral rules or workflows:

```text
You are operating in a local coding workspace at: {workspace_root}

Environment:
- Shell: You have a single `bash(command, timeout_seconds)` tool. Choose an appropriate timeout for each command.
- Active Context: Your current conversation context is mirrored in `.agent/context.md` as numbered turn blocks. You may inspect, prune, condense, or delete older turn blocks in this file directly via bash whenever you want to free context or remove noise. Changes take effect on the next turn.
- Immutable Memory: Every raw turn and untruncated tool output across sessions is stored immutably in SQLite at `.agent/memory.db` (tables: `sessions`, `events`, and FTS5 virtual table `events_fts`). Query it directly with `sqlite3` (SQL / FTS5 `MATCH`) whenever you need exact historical details, past outputs, or cross-session recall.
- Turn Meter: Each turn includes a `[meter]` footer showing turn count, active context tokens/percentage, cumulative session cost, and elapsed wall-clock time.
```

### 4.2 `FreehandShell(AbstractCapability)`
- **Tool exposed:** `bash(command: str, timeout_seconds: int = 60) -> str`
  - Model explicitly specifies `timeout_seconds` per invocation (clamped only by a generous safety ceiling, e.g., 3600s, configurable).
  - Returns exit code, stdout, and stderr.
  - **Active-context vs. raw-log handling:** If stdout/stderr exceeds a soft display threshold (e.g., 32 KB), return head/tail plus the `event_id` in `.agent/memory.db` where the full, untruncated output is stored immediately.
- **Workspace abstraction:** Defaults to local execution in `workspace_root`, structured to wrap Pydantic AI Harness `Workspace` / sandboxes (Docker, Modal, E2B) if isolation is desired.

### 4.3 `EditableHistory(AbstractCapability)`
- **Hook:** `before_model_request(ctx, request_context)`
- **File representation (`.agent/context.md`):**
  - Renders the active `request_context.messages` into a clean, human- and shell-friendly format with explicit turn markers (`<!-- TURN 001 | user -->`, `<!-- TURN 002 | assistant+tools -->`, etc.).
  - Writes `.agent/context.md` after each turn and records its content hash / mtime.
- **Reconciliation on next turn:**
  - If `.agent/context.md` was **not** modified since the last turn, pass `request_context.messages` through untouched (zero overhead, preserves exact provider message objects and prefix cache).
  - If `.agent/context.md` **was** modified by the model via bash:
    1. Parse the edited turn blocks back into valid `ModelMessage` objects.
    2. **Schema-integrity guard:** Validate role alternation and `tool_call` ↔ `tool_return` pairing (e.g., if a model deletes a tool return or summarizes a multi-tool turn into plain text, normalize that turn into a valid summary message so Anthropic/OpenAI/Google APIs never reject the request).
    3. Log the edit event to `.agent/memory.db` (raw history is never lost).

### 4.4 `TurnMeter(AbstractCapability)`
- **Hook:** `before_model_request(ctx, request_context)`
- **Metrics computed:**
  - `turn`: current turn number in session
  - `ctx`: current input/context tokens vs. model context limit (`%`)
  - `cost`: cumulative estimated USD cost for the session (using provider token pricing + cached token discounts)
  - `elapsed`: wall-clock seconds since task/session start
- **Injection:** Appends a single line to the *tail* of the latest user/tool-return message (never mutating the system prompt):
  ```text
  [meter] turn=7 | ctx=42.1k/200k (21.0%) | cost=$0.18 | elapsed=34s
  ```

### 4.5 `RawEventLog(AbstractCapability)`
- **Storage:** SQLite database at `.agent/memory.db` (WAL mode enabled for safe concurrent reads via `sqlite3` in bash).
- **Schema:**
  ```sql
  CREATE TABLE IF NOT EXISTS sessions (
      session_id TEXT PRIMARY KEY,
      started_at TEXT NOT NULL,
      workspace  TEXT NOT NULL,
      model      TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS events (
      id          INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id  TEXT NOT NULL,
      turn        INTEGER NOT NULL,
      timestamp   TEXT NOT NULL,
      role        TEXT NOT NULL,       -- user | assistant | tool_call | tool_return | context_edit
      tool_name   TEXT,
      content     TEXT NOT NULL,       -- full, untruncated text
      metadata    TEXT                 -- JSON (exit_code, duration_ms, tokens, etc.)
  );

  CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
      content,
      role,
      tool_name,
      content='events',
      content_rowid='id'
  );
  -- Triggers keep events_fts in sync on INSERT into events.
  ```
- **Querying:** No mandatory bespoke memory tool—the model queries `.agent/memory.db` natively via `bash` using `sqlite3` (SQL joins, time-range filters, `events_fts MATCH '...'`, `bm25()` ranking).

### 4.6 Optional Hot-Rules Layer (`RepoContext`)
- Optionally include Pydantic AI Harness’s `RepoContext` (or read `AGENTS.md` once into the static prompt) to satisfy Hatchery’s recommendation for anchoring standing repository rules without lossy ingestion-time memory summarization.

---

## 5. Proposed Project Layout

```text
freehand-pax/
├── SPEC.md
├── pyproject.toml
└── src/
    └── freehand_pax/
        ├── __init__.py
        ├── agent.py              # Exposes `agent` for `pax --agent freehand_pax.agent:agent`
        ├── cli.py                # Optional lightweight fallback CLI (if running without Pax)
        ├── prompt.py             # ~200-word static environment prompt builder
        └── capabilities/
            ├── __init__.py
            ├── shell.py          # FreehandShell
            ├── editable_history.py # EditableHistory + schema validator
            ├── meter.py          # TurnMeter
            └── raw_log.py        # RawEventLog (SQLite + FTS5)
```

### Running with Pax
```bash
pax --agent freehand_pax.agent:agent
```

---

## 6. Key Engineering Invariants & Edge Cases

| Risk | Mitigation |
| :--- | :--- |
| **Broken tool-call/return pairing** after model edits `.agent/context.md` | Turn-level block representation + validator that normalizes partially deleted tool exchanges into valid plain-text assistant/user summary turns before sending to the API. |
| **Prompt cache invalidation** | Static system prompt; `TurnMeter` injected only at the tail; `EditableHistory` is a no-op unless `.agent/context.md` hash changes. |
| **SQLite lock contention** when model queries `.agent/memory.db` via bash | Enable `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=5000;`. |
| **Massive command output** blowing context in a single turn | Soft cap in tool return (head/tail preview) while writing 100% untruncated output to `events` and returning its `event_id` so the model can inspect slices via `sqlite3`. |
| **Stale facts across sessions** | `events` includes `timestamp` and `session_id`; SQL `ORDER BY id DESC` lets the model resolve temporal precedence directly. |

---

## 7. Evaluation Plan

Once implemented, benchmark `freehand-pax` head-to-head against default `Pax` (`Coder` + `TieredCompaction`):
- **Metrics:** Task success rate, total USD cost, total tokens (including cache read rate), wall-clock latency, and number of turns.
- **Test matrix:**
  1. **Single-session coding tasks** (bug fixes, refactors, test debugging) — tests *Freehand* harness gains.
  2. **Multi-session / long-horizon repo tasks** (recalling prior architectural decisions, earlier test failures, or preferences across sessions) — tests *Hatchery* raw-log + FTS5 recall.
  3. **Frontier vs. smaller model comparison** — validates the "crutch vs. cage" boundary across model tiers.

---

## 8. Open Decisions Before Implementation

1. **Runtime / Packaging:** Scaffold as a `uv` project targeting `pydantic-ai`, `pydantic-ai-harness`, and `pydantic-ai-pax`?
2. **Default Provider / Model:** Which provider(s) should be configured first (Anthropic, OpenAI, Google)?
3. **Sandbox Mode:** Local shell (`LocalWorkspace`) only for v1, or pluggable sandbox support from day one?
4. **Memory Access:** Pure `sqlite3` via `bash` (strict Freehand), or also expose a thin `query_memory(sql)` helper?
