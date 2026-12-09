"""Bitter-Lesson capabilities for Freehand-Pax.

One independent capability per article idea (tags defined in `freehand_pax`):
  FreehandShell    [FREEHAND #1]  single bash tool, model-chosen timeout
  EditableHistory  [FREEHAND #2]  model-editable active context file
  TurnMeter        [FREEHAND #3]  tail-injected resource meter
  RawEventLog      [HATCHERY]     immutable SQLite + FTS5 source of truth
Keeping them separate lets each be A/B tested or swapped by model tier.
"""

from freehand_pax.capabilities.editable_history import EditableHistory
from freehand_pax.capabilities.meter import TurnMeter
from freehand_pax.capabilities.raw_log import RawEventLog
from freehand_pax.capabilities.shell import FreehandShell

__all__ = [
    "EditableHistory",
    "FreehandShell",
    "RawEventLog",
    "TurnMeter",
]
