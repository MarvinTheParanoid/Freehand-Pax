"""FreehandShell capability: Single bash tool with model-chosen timeout."""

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
        clamped_timeout = max(1, min(int(timeout_seconds), self.max_timeout_seconds))
        start = time.monotonic()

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
