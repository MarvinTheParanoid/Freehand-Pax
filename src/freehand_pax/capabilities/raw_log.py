"""RawEventLog capability: Immutable SQLite + FTS5 event log.

Article link: [HATCHERY] "The Bitter Lesson for Agent Memory". (Tags: see package
docstring.)

What we did and why:
- There is NO ingestion-time memory pipeline here: no fact extraction, no
  embeddings, no graph, no background summariser. [HATCHERY] found those
  discard context before anyone knows what will matter, and lost to a plain raw
  log on both accuracy and cost for frontier models.
- Instead we append every user prompt, assistant reply, tool call, untruncated
  tool return and context edit to SQLite, and index it with FTS5. Retrieval
  happens at query time, driven by the model, which writes its own SQL / MATCH
  queries through `bash` + `sqlite3`. We deliberately expose no `query_memory`
  tool (see SPEC.md section 8, "Memory Access").
- Append-only: nothing here UPDATEs or DELETEs. Even when the model prunes its
  active context (EditableHistory, [FREEHAND #2]) the raw record survives, so
  "forgetting" from context is always reversible by querying this DB.
- `timestamp`, `session_id` and the autoincrement `id` are stored so the model
  can resolve stale-vs-current facts itself (e.g. ORDER BY id DESC) instead of
  us maintaining "current facts" that can rot ([HATCHERY] stale-fact warning).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.tools import ToolDefinition

# Schema mirrors SPEC.md section 4.5. The model reads this directly with sqlite3,
# so column names are part of the prompt contract (see prompt.py "Immutable Memory").
# `events_fts` is an external-content FTS5 table (content='events') so text is
# stored once; the trigger keeps the index in sync on every append. There is no
# UPDATE/DELETE trigger on purpose: the log is append-only.
SCHEMA_SQL = """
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
    role        TEXT NOT NULL,
    tool_name   TEXT,
    content     TEXT NOT NULL,
    metadata    TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    role,
    tool_name,
    content='events',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, role, tool_name)
    VALUES (new.id, new.content, new.role, COALESCE(new.tool_name, ''));
END;
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stringify_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


@dataclass
class RawEventLog(AbstractCapability[Any]):
    """Appends every raw turn and untruncated tool output to SQLite + FTS5.

    Never overwrites or summarizes stored events, even when the model prunes or
    edits its active `.agent/context.md` file.
    """

    workspace_root: Path
    db_relpath: str = ".agent/memory.db"
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    _turn: int = field(default=0, init=False, repr=False)
    _session_recorded: bool = field(default=False, init=False, repr=False)
    _logged_user_prompts: int = field(default=0, init=False, repr=False)

    @property
    def db_path(self) -> Path:
        return self.workspace_root / self.db_relpath

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # WAL + busy_timeout: the model may run `sqlite3 .agent/memory.db` in bash
        # while this process is writing; WAL lets readers and the writer coexist
        # (SPEC.md section 6, "SQLite lock contention").
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def ensure_session(self, model: str = "unknown") -> None:
        if self._session_recorded:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, started_at, workspace, model)
                VALUES (?, ?, ?, ?)
                """,
                (self.session_id, _utc_now(), str(self.workspace_root), model),
            )
        self._session_recorded = True

    def log_event(
        self,
        *,
        role: str,
        content: str,
        tool_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        turn: int | None = None,
    ) -> int:
        """Append a single immutable event and return its row id."""
        self.ensure_session()
        event_turn = self._turn if turn is None else turn
        meta_json = json.dumps(metadata, ensure_ascii=False, default=str) if metadata else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (session_id, turn, timestamp, role, tool_name, content, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (self.session_id, event_turn, _utc_now(), role, tool_name, content, meta_json),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
            return dict(row) if row is not None else None

    def search(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Run an FTS5 MATCH query ordered by BM25 relevance.

        Convenience for tests/programmatic use only. The model itself is expected
        to query via `sqlite3` in bash ([HATCHERY]: inference-time retrieval).
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT e.id, e.session_id, e.turn, e.timestamp, e.role, e.tool_name,
                       e.content, e.metadata, bm25(events_fts) AS rank
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE events_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        model_name = str(request_context.model_id or getattr(request_context.model, "model_name", "unknown"))
        self.ensure_session(model=model_name)
        self._turn += 1

        # Log any new UserPromptPart entries in the latest ModelRequest.
        # Runs before TurnMeter in capability order, so the injected [meter] line
        # is not recorded as if the user had typed it.
        if request_context.messages:
            last_msg: ModelMessage = request_context.messages[-1]
            if isinstance(last_msg, ModelRequest):
                user_texts = [
                    _stringify_content(p.content)
                    for p in last_msg.parts
                    if isinstance(p, UserPromptPart)
                ]
                if user_texts:
                    self.log_event(role="user", content="\n".join(user_texts))

        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        text_parts: list[str] = []
        for part in response.parts:
            if isinstance(part, TextPart) and part.content:
                text_parts.append(part.content)
            elif isinstance(part, ToolCallPart):
                self.log_event(
                    role="tool_call",
                    tool_name=part.tool_name,
                    content=part.args_as_json_str(),
                    metadata={"tool_call_id": part.tool_call_id},
                )

        if text_parts:
            self.log_event(
                role="assistant",
                content="\n".join(text_parts),
                metadata={
                    "model_name": response.model_name,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                },
            )
        return response

    async def after_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        result: Any,
    ) -> Any:
        # FreehandShell logs its own untruncated output with exit_code metadata;
        # log any other tool outputs here so every tool is covered ([HATCHERY]:
        # the log is the complete source of truth, including tools added later).
        if call.tool_name != "bash":
            self.log_event(
                role="tool_return",
                tool_name=call.tool_name,
                content=_stringify_content(result),
                metadata={"tool_call_id": call.tool_call_id},
            )
        return result
