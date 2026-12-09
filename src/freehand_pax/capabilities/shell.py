"""FreehandShell capability: Single bash tool with model-chosen timeout.

Article link: [FREEHAND #1 - a shell]; large-output handling follows [HATCHERY].
(Tag definitions live in the `freehand_pax` package docstring.)

What we did and why:
- ONE tool, `bash`, instead of read_file/edit_file/grep/list_files. [FREEHAND]
  found specialised tool suites constrain frontier models that already know how
  to use cat/sed/rg/git. Everything else (search, edits, querying memory.db,
  editing context.md) goes through this one tool.
- The *model* picks `timeout_seconds` per call. [FREEHAND] calls out fixed
  timeouts as a harness crutch (long builds/tests get killed, or the model is
  told to poll). We only clamp to a generous safety ceiling.
- Output is never lost: the untruncated text is written to the raw log before
  any inline truncation, so a head/tail preview in context costs nothing
  ([HATCHERY]: do not discard at ingestion time; decide at query time).
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import FunctionToolset

from freehand_pax.capabilities.raw_log import RawEventLog


@dataclass
class FreehandShell(AbstractCapability[Any]):
    """Exposes a single general-purpose `bash(command, timeout_seconds)` tool.

    Follows Freehand's shell primitive:
    - One general interface instead of sprawling file/search tool suites.
    - The model selects `timeout_seconds` per command.
    - Untruncated output is always logged to `RawEventLog` (if provided), while
      very large outputs are previewed inline with the SQLite `event_id` pointer.
    """

    workspace_root: Path
    raw_log: RawEventLog | None = None
    max_timeout_seconds: int = 3600
    max_inline_chars: int = 32_000
    _toolset: FunctionToolset[Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()
        toolset: FunctionToolset[Any] = FunctionToolset()

        @toolset.tool_plain
        async def bash(command: str, timeout_seconds: int = 60) -> str:
            """Execute a bash command in the workspace root.

            Args:
                command: Shell command to run via bash.
                timeout_seconds: Maximum execution time in seconds chosen by you.
            """
            return await self.run_command(command, timeout_seconds=timeout_seconds)

        self._toolset = toolset

    def get_toolset(self) -> FunctionToolset[Any]:
        return self._toolset

    async def run_command(self, command: str, *, timeout_seconds: int = 60) -> str:
        # [FREEHAND] model-owned timeout: honour the model's choice, bounded only
        # by the safety ceiling (and a 1s floor so it can't be zero/negative).
        clamped_timeout = max(1, min(int(timeout_seconds), self.max_timeout_seconds))
        start = time.monotonic()

        # `-l` login shell so the model sees the user's normal PATH/tooling.
        # `start_new_session=True` puts the command in its own process group so a
        # timeout can kill the whole tree (see killpg below), not just bash.
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-lc",
            command,
            cwd=str(self.workspace_root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )

        timed_out = False
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=clamped_timeout,
            )
            exit_code = proc.returncode if proc.returncode is not None else 0
        except asyncio.TimeoutError:
            timed_out = True
            exit_code = -1
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout_bytes, stderr_bytes = await proc.communicate()

        duration_ms = int((time.monotonic() - start) * 1000)
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")

        parts: list[str] = []
        if timed_out:
            parts.append(f"[timed out after {clamped_timeout}s]")
        parts.append(f"exit_code: {exit_code}")
        if stdout:
            parts.append(f"--- stdout ---\n{stdout.rstrip()}")
        if stderr:
            parts.append(f"--- stderr ---\n{stderr.rstrip()}")
        full_output = "\n".join(parts)

        # [HATCHERY] log the FULL output first, immutably, before any truncation.
        # This is why the return value below may safely shorten what the model sees.
        # (RawEventLog.after_tool_execute skips `bash` because we log it here with
        # richer metadata: exit code, duration, timeout.)
        event_id: int | None = None
        if self.raw_log is not None:
            event_id = self.raw_log.log_event(
                role="tool_return",
                tool_name="bash",
                content=full_output,
                metadata={
                    "command": command,
                    "exit_code": exit_code,
                    "timed_out": timed_out,
                    "timeout_seconds": clamped_timeout,
                    "duration_ms": duration_ms,
                },
            )

        if len(full_output) <= self.max_inline_chars:
            return full_output

        # Soft cap to protect active context. Head+tail preview plus a pointer to
        # events.id lets the model pull any slice back via `sqlite3` (query-time
        # retrieval over the raw log, per [HATCHERY]) rather than us pre-summarising.
        half = self.max_inline_chars // 2
        omitted = len(full_output) - (half * 2)
        pointer = (
            f" Full untruncated output stored in .agent/memory.db (events.id={event_id})."
            if event_id is not None
            else ""
        )
        return (
            f"{full_output[:half]}\n\n"
            f"[... {omitted} chars omitted.{pointer} ...]\n\n"
            f"{full_output[-half:]}"
        )
