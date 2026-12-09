"""Freehand-Pax: A Bitter-Lesson CLI coding agent built on Pydantic AI & Pax.

Source articles
---------------
Every module in this package cites the two studies it implements using these
short tags. Grep for the tag to find every place an idea was applied:

[HATCHERY]  "The Bitter Lesson for Agent Memory" (Arjun Kumar, Hatchery, Dec 2026)
            https://hatchery.build/blog/the-bitter-lesson-for-agent-memory
            Claim: lossy ingestion-time memory pipelines (fact extraction,
            vector/graph stores, background "dreaming" wikis) throw away context
            too early. For frontier models an immutable raw event log plus
            SQLite FTS5, queried at inference time, beats them on accuracy and
            cost. Recommended shape: raw log (source of truth) -> FTS5 (index)
            -> small static rules such as AGENTS.md (hot layer).

[FREEHAND]  "Freehand: The Bitter Lesson Comes to Agent Harnesses" (Zezi Zeng et
            al., Dec 2026)  https://arxiv.org/abs/2612.02442
            Claim: prescriptive harnesses (long behavioural prompts, many
            specialised tools, fixed timeouts, automatic compaction) are a
            crutch for weak models but a cage for frontier ones. Give the model
            three primitives and a ~200-word environment-only prompt:
              #1 a shell, #2 its own editable memory, #3 a resource meter.

Mapping from article idea to code
---------------------------------
[FREEHAND #1 shell]            capabilities/shell.py           FreehandShell
[FREEHAND #2 editable memory]  capabilities/editable_history.py EditableHistory
[FREEHAND #3 meter]            capabilities/meter.py           TurnMeter
[FREEHAND env-only prompt]     prompt.py
[HATCHERY raw log + FTS5]      capabilities/raw_log.py         RawEventLog
[HATCHERY hot rules layer]     prompt.py (AGENTS.md)

See SPEC.md for the full design rationale and README.md for usage.
"""

from freehand_pax.agent import agent, build_freehand_agent
from freehand_pax.capabilities import (
    EditableHistory,
    FreehandShell,
    RawEventLog,
    TurnMeter,
)
from freehand_pax.prompt import build_environment_prompt

__all__ = [
    "EditableHistory",
    "FreehandShell",
    "RawEventLog",
    "TurnMeter",
    "agent",
    "build_environment_prompt",
    "build_freehand_agent",
]
