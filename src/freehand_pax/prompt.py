"""Static ~200-word environment-only prompt builder.

Why this exists: [FREEHAND] argues long behavioural prompts ("first read the
file, then plan, then...") cage frontier models. The prompt therefore describes
only *what the environment is* (shell, context file, memory DB, meter) and never
*how to work*. It is also kept byte-for-byte static per workspace so provider
prompt-prefix caching stays hot; anything dynamic goes in the tail (see
capabilities/meter.py). See package docstring for the [FREEHAND]/[HATCHERY] tags.
"""

from __future__ import annotations

from pathlib import Path

# Each bullet below advertises one primitive and nothing else:
#   Shell            -> [FREEHAND #1]  capabilities/shell.py
#   Active Context   -> [FREEHAND #2]  capabilities/editable_history.py
#   Immutable Memory -> [HATCHERY]     capabilities/raw_log.py (model queries it
#                       itself with sqlite3 via bash; no bespoke memory tool)
#   Turn Meter       -> [FREEHAND #3]  capabilities/meter.py
# Do not add behavioural rules here; put repo-specific standing rules in AGENTS.md.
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

    [HATCHERY] cache hierarchy: raw log (truth) -> FTS5 (index) -> static rules
    (hot layer). AGENTS.md is read once and embedded verbatim: it is a human-owned
    file, not a model-written summary, so it cannot go stale the way extracted
    "facts" do. It is the only place behaviour is allowed to be prescribed.
    """
    prompt = BASE_ENVIRONMENT_PROMPT.format(workspace_root=workspace_root.resolve())

    if include_agents_md:
        agents_md = workspace_root / "AGENTS.md"
        if agents_md.is_file():
            rules = agents_md.read_text(encoding="utf-8").strip()
            if rules:
                prompt += f"\nRepository Rules (from AGENTS.md):\n{rules}\n"

    return prompt
