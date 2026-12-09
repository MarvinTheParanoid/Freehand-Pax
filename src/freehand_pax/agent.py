"""Agent factory and default Pax entry point (`pax --agent freehand_pax.agent:agent`).

This is the composition root. The agent is deliberately just:
  - a static environment-only prompt                     [FREEHAND]
  - four independent capabilities, one per primitive     [FREEHAND #1-#3], [HATCHERY]
and nothing else: no extra tools, no automatic compaction, no memory pipeline.
Pax's default `coder` / compaction plugins are what we are replacing, so do not
add them back here without a benchmark (see SPEC.md section 7).
See the package docstring for the [FREEHAND]/[HATCHERY] tag definitions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import KnownModelName, Model

from freehand_pax.capabilities import (
    EditableHistory,
    FreehandShell,
    RawEventLog,
    TurnMeter,
)
from freehand_pax.prompt import build_environment_prompt

DEFAULT_MODEL = "openai:gpt-6.1-terra"


def build_freehand_agent(
    model: Model | KnownModelName | str | None = None,
    *,
    workspace_root: Path | str | None = None,
    include_agents_md: bool = True,
    max_timeout_seconds: int = 3600,
    max_inline_chars: int = 32_000,
    context_limit_tokens: int | None = None,
    defer_model_check: bool = True,
) -> Agent[None, str]:
    """Assemble the Freehand-Pax coding agent from Bitter-Lesson capabilities.

    Order of capabilities matters:
    1. `RawEventLog` records raw user prompts and responses immutably.
    2. `EditableHistory` reconciles any model edits to `.agent/context.md`.
    3. `TurnMeter` appends per-turn telemetry to the tail of the latest request.
    4. `FreehandShell` exposes the single `bash(command, timeout_seconds)` tool.

    Defaults rationale:
    - `max_timeout_seconds=3600`: [FREEHAND] says fixed short timeouts are a cage;
      the model picks per command and this is only a generous safety ceiling.
    - `max_inline_chars=32_000`: soft display cap only; the full output is always
      kept in the raw log ([HATCHERY]).
    - `context_limit_tokens=None`: let `TurnMeter` infer the window from the model name.
    - `defer_model_check=True`: lets `pax --agent` import this module without
      API keys; the standalone CLI turns it off to fail fast.
    """
    root = Path(workspace_root or os.environ.get("FREEHAND_PAX_WORKSPACE", Path.cwd())).resolve()
    resolved_model: Any = model if model is not None else os.environ.get("FREEHAND_PAX_MODEL", DEFAULT_MODEL)

    # raw_log is shared: EditableHistory logs context edits to it and FreehandShell
    # logs untruncated tool output to it, so there is one immutable source of truth.
    raw_log = RawEventLog(workspace_root=root)
    editable_history = EditableHistory(workspace_root=root, raw_log=raw_log)
    turn_meter = TurnMeter(context_limit_tokens=context_limit_tokens)
    shell = FreehandShell(
        workspace_root=root,
        raw_log=raw_log,
        max_timeout_seconds=max_timeout_seconds,
        max_inline_chars=max_inline_chars,
    )

    instructions = build_environment_prompt(root, include_agents_md=include_agents_md)

    return Agent(
        resolved_model,
        instructions=instructions,
        # Order matters for before_model_request: log -> reconcile edits -> add
        # meter last, so the meter is appended after the raw log and the
        # pre-request context.md sync have already seen the untouched messages.
        capabilities=[raw_log, editable_history, turn_meter, shell],
        defer_model_check=defer_model_check,
    )


# Default export for `pax --agent freehand_pax.agent:agent`
agent = build_freehand_agent()
