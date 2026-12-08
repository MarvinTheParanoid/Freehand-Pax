"""Static ~200-word environment-only prompt builder (Freehand principle)."""

from __future__ import annotations

from pathlib import Path

BASE_ENVIRONMENT_PROMPT = """\
You are operating in a local coding workspace at: {workspace_root}

Environment:
- Shell: You have a single `bash(command, timeout_seconds)` tool. Choose an appropriate timeout for each command.
- Active Context: Your current conversation history is mirrored in `.agent/context.md` as numbered turn blocks (`<!-- TURN NNN | role -->`). You may inspect, prune, condense, or delete older turn blocks in this file directly via bash whenever you want to free context or remove noise. Edits take effect on the next turn.
- Immutable Memory: Every raw turn and untruncated tool output across sessions is stored immutably in SQLite at `.agent/memory.db` (tables: `sessions`, `events`, and FTS5 virtual table `events_fts`). Query it directly with `sqlite3` (SQL or `events_fts MATCH '...'`) whenever you need exact historical details, full command outputs, or cross-session recall.
- Turn Meter: Each turn includes a `[meter]` footer showing turn count, active context tokens/percentage, cumulative session cost, and elapsed wall-clock time.
"""


def build_environment_prompt(
    workspace_root: Path,
    *,
    include_agents_md: bool = True,
) -> str:
    """Build the minimal static environment prompt.

    Optionally appends a repository's `AGENTS.md` as a lightweight hot-rules layer
    (Hatchery's recommendation to prevent rule erosion without lossy memory pipelines).
    """
    prompt = BASE_ENVIRONMENT_PROMPT.format(workspace_root=workspace_root.resolve())

    if include_agents_md:
        agents_md = workspace_root / "AGENTS.md"
        if agents_md.is_file():
            rules = agents_md.read_text(encoding="utf-8").strip()
            if rules:
                prompt += f"\nRepository Rules (from AGENTS.md):\n{rules}\n"

    return prompt
