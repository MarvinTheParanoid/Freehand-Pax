"""EditableHistory capability: Model-owned active context file.

Article link: [FREEHAND #2 - the model's own editable memory]; safety of edits
relies on [HATCHERY]'s raw log. (Tags: see package docstring.)

What we did and why:
- No automatic compaction (TieredCompaction / SummarizingCompaction / etc.).
  [FREEHAND] found harness-triggered summarisation at a token threshold is a
  cage for frontier models: it decides *when* and *what* to forget, blindly.
  Here the active context is mirrored to `.agent/context.md` as plain text and
  the model can prune/condense/delete turn blocks itself with ordinary bash
  (cat/sed/python), guided by the TurnMeter's ctx% reading.
- Pruning is safe because nothing is truly lost: every original turn is already
  in the append-only RawEventLog, and each edit is logged as a `context_edit`
  event, so the model can always recover details with sqlite3 ([HATCHERY]).
- Fast path = no-op. If context.md is byte-identical to what we last wrote, the
  original message objects pass through untouched, so provider prompt-prefix
  caches are not invalidated. Only an actual model edit pays that cost.
- `repair_tool_pairing` exists purely because model edits can orphan a tool
  call or its return, which Anthropic/OpenAI/Google APIs reject. This is the one
  piece of defensive scaffolding; it enforces API validity, not behaviour.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_ai import ModelRequestContext, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from freehand_pax.capabilities.raw_log import RawEventLog

TURN_HEADER_RE = re.compile(r"^<!--\s*TURN\s+(\d+)\s*\|\s*(\w+)\s*-->$", re.MULTILINE)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _message_role(msg: ModelMessage) -> str:
    return "user" if isinstance(msg, ModelRequest) else "assistant"


def _render_message_body(msg: ModelMessage) -> str:
    chunks: list[str] = []
    for part in msg.parts:
        if isinstance(part, SystemPromptPart):
            chunks.append(f"[system]\n{part.content}")
        elif isinstance(part, UserPromptPart):
            chunks.append(str(part.content))
        elif isinstance(part, TextPart):
            chunks.append(part.content)
        elif isinstance(part, ToolCallPart):
            chunks.append(f"[tool_call:{part.tool_name} id={part.tool_call_id}]\n{part.args_as_json_str()}")
        elif isinstance(part, ToolReturnPart):
            chunks.append(f"[tool_return:{part.tool_name} id={part.tool_call_id}]\n{part.content}")
        else:
            chunks.append(f"[{type(part).__name__}] {part}")
    return "\n\n".join(c for c in chunks if c).strip()


def render_context_markdown(messages: list[ModelMessage]) -> tuple[str, dict[int, str]]:
    """Render messages into turn-indexed Markdown blocks and return (full_text, per_turn_body)."""
    blocks: list[str] = [
        "# Active Context (.agent/context.md)",
        "<!-- Edit, condense, or delete TURN blocks below. Changes apply on the next turn. -->",
        "",
    ]
    per_turn: dict[int, str] = {}
    for idx, msg in enumerate(messages, start=1):
        role = _message_role(msg)
        body = _render_message_body(msg)
        per_turn[idx] = body
        blocks.append(f"<!-- TURN {idx:03d} | {role} -->")
        blocks.append(body)
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n", per_turn


def parse_context_markdown(text: str) -> list[tuple[int, str, str]]:
    """Parse turn blocks into a list of (turn_index, role, body)."""
    matches = list(TURN_HEADER_RE.finditer(text))
    parsed: list[tuple[int, str, str]] = []
    for i, m in enumerate(matches):
        turn_idx = int(m.group(1))
        role = m.group(2).lower()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        parsed.append((turn_idx, role, body))
    return parsed


def repair_tool_pairing(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Ensure every ToolCallPart has a matching ToolReturnPart and vice versa.

    Orphaned tool calls/returns (e.g. after a model deletes half a tool exchange)
    are converted into plain text parts so provider APIs never reject the request.
    """
    call_ids: set[str] = set()
    return_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id:
                    call_ids.add(part.tool_call_id)
        elif isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart) and part.tool_call_id:
                    return_ids.add(part.tool_call_id)

    valid_ids = call_ids & return_ids
    repaired: list[ModelMessage] = []
    for msg in messages:
        if isinstance(msg, ModelResponse):
            new_parts = []
            changed = False
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_call_id not in valid_ids:
                    new_parts.append(
                        TextPart(content=f"[tool_call:{part.tool_name}] {part.args_as_json_str()}")
                    )
                    changed = True
                else:
                    new_parts.append(part)
            repaired.append(ModelResponse(parts=new_parts, model_name=msg.model_name) if changed else msg)
        elif isinstance(msg, ModelRequest):
            new_parts = []
            changed = False
            for part in msg.parts:
                if isinstance(part, ToolReturnPart) and part.tool_call_id not in valid_ids:
                    new_parts.append(
                        UserPromptPart(content=f"[tool_return:{part.tool_name}] {part.content}")
                    )
                    changed = True
                else:
                    new_parts.append(part)
            repaired.append(ModelRequest(parts=new_parts, instructions=msg.instructions) if changed else msg)
        else:
            repaired.append(msg)
    return repaired


@dataclass
class EditableHistory(AbstractCapability[Any]):
    """Mirrors active conversation history to `.agent/context.md` for model self-editing.

    - Fast path: if `.agent/context.md` was not modified since last render,
      `request_context.messages` is left completely untouched (preserving prefix cache).
    - Edited path: reconciles kept/edited/deleted turn blocks, preserves any new
      tail messages appended since the last render, repairs tool-call/return pairing,
      and logs the edit to `RawEventLog`.
    """

    workspace_root: Path
    context_relpath: str = ".agent/context.md"
    raw_log: RawEventLog | None = None
    _last_hash: str | None = field(default=None, init=False, repr=False)
    _last_rendered_bodies: dict[int, str] = field(default_factory=dict, init=False, repr=False)
    _last_rendered_count: int = field(default=0, init=False, repr=False)

    @property
    def context_path(self) -> Path:
        return self.workspace_root / self.context_relpath

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()

    def _write_context_file(self, messages: list[ModelMessage]) -> None:
        self.context_path.parent.mkdir(parents=True, exist_ok=True)
        rendered, per_turn = render_context_markdown(messages)
        self.context_path.write_text(rendered, encoding="utf-8")
        self._last_hash = _sha256(rendered)
        self._last_rendered_bodies = per_turn
        self._last_rendered_count = len(messages)

    def _reconcile_edits(
        self,
        edited_text: str,
        current_messages: list[ModelMessage],
    ) -> list[ModelMessage]:
        # Turns whose body is unchanged reuse the ORIGINAL message objects (keeps
        # tool-call parts, ids and provider metadata intact); only edited blocks
        # are downgraded to plain text. Messages added since the last render
        # (new_tail) are always preserved so an edit can't drop the current prompt.
        parsed_turns = parse_context_markdown(edited_text)
        if not parsed_turns:
            # If file was completely cleared or malformed, keep only newly appended tail
            tail = current_messages[self._last_rendered_count :]
            return repair_tool_pairing(tail) if tail else current_messages[-1:]

        known_prefix = current_messages[: self._last_rendered_count]
        new_tail = current_messages[self._last_rendered_count :]

        rebuilt: list[ModelMessage] = []
        for turn_idx, role, body in parsed_turns:
            if 1 <= turn_idx <= len(known_prefix):
                orig_msg = known_prefix[turn_idx - 1]
                orig_body = self._last_rendered_bodies.get(turn_idx)
                if orig_body == body:
                    rebuilt.append(orig_msg)
                    continue
            # Edited or newly synthesized turn block
            if role == "assistant":
                rebuilt.append(ModelResponse(parts=[TextPart(content=body)]))
            else:
                rebuilt.append(ModelRequest(parts=[UserPromptPart(content=body)]))

        rebuilt.extend(new_tail)
        return repair_tool_pairing(rebuilt)

    async def before_model_request(
        self,
        ctx: RunContext[Any],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        messages = list(request_context.messages)

        # Compare disk to the hash of what we last wrote. Equal -> the model did
        # not edit its context, so fall through to the no-op path (cache stays hot).
        if self._last_hash is not None and self.context_path.is_file():
            disk_text = self.context_path.read_text(encoding="utf-8")
            disk_hash = _sha256(disk_text)
            if disk_hash != self._last_hash:
                # [FREEHAND #2] The model changed its own memory: honour it, then
                # record the edit in the raw log so nothing is unrecoverable
                # ([HATCHERY]).
                before_count = len(messages)
                messages = self._reconcile_edits(disk_text, messages)
                request_context.messages = messages
                if self.raw_log is not None:
                    self.raw_log.log_event(
                        role="context_edit",
                        content=disk_text,
                        metadata={
                            "messages_before": before_count,
                            "messages_after": len(messages),
                        },
                    )
                self._write_context_file(messages)
                return request_context

        # Sync the latest messages to disk without mutating request_context.messages
        self._write_context_file(messages)
        return request_context

    async def after_model_request(
        self,
        ctx: RunContext[Any],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        # Mirror the assistant's response immediately so bash calls in this turn see it
        self._write_context_file([*request_context.messages, response])
        return response
