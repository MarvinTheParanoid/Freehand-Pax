"""Freehand-Pax: A Bitter-Lesson CLI coding agent built on Pydantic AI & Pax."""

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
