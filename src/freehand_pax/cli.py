"""Lightweight fallback CLI for running Freehand-Pax directly without Pax TUI.

Kept intentionally thin: it adds no behaviour of its own, in line with
[FREEHAND] (the harness should not prescribe). `/clear` only resets the in-memory
active history; the raw log (.agent/memory.db) is preserved per [HATCHERY].
Tag definitions: see the `freehand_pax` package docstring.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic_ai.messages import ModelMessage
from rich.console import Console
from rich.markdown import Markdown

from freehand_pax.agent import DEFAULT_MODEL, build_freehand_agent


async def _run_interactive(
    *,
    model: str | None,
    workspace: Path,
    prompt: str | None,
) -> int:
    console = Console()
    agent = build_freehand_agent(model=model, workspace_root=workspace, defer_model_check=False)

    if prompt is not None:
        result = await agent.run(prompt)
        console.print(Markdown(result.output))
        return 0

    console.print(
        f"[bold cyan]Freehand-Pax[/bold cyan] | workspace=[dim]{workspace}[/dim] | "
        f"model=[dim]{model or DEFAULT_MODEL}[/dim]"
    )
    console.print("[dim]Tip: run inside Pax TUI with `pax --agent freehand_pax.agent:agent`[/dim]")
    console.print("[dim]Commands: /clear (reset active history), /exit[/dim]\n")

    history: list[ModelMessage] = []
    while True:
        try:
            user_input = console.input("[bold green]> [/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            return 0

        if not user_input:
            continue
        if user_input in {"/exit", "/quit"}:
            return 0
        if user_input == "/clear":
            history.clear()
            console.print("[dim]Active history cleared (raw log preserved in .agent/memory.db).[/dim]")
            continue

        result = await agent.run(user_input, message_history=history)
        history = list(result.all_messages())
        console.print(Markdown(result.output))
        console.print()


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="freehand-pax",
        description="Minimalist Bitter-Lesson CLI coding agent (Pydantic AI + Pax).",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=f"Model identifier (default: $FREEHAND_PAX_MODEL or {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "-w",
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace directory (default: current working directory).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Run a single non-interactive prompt and exit.",
    )
    args = parser.parse_args(argv)
    code = asyncio.run(
        _run_interactive(
            model=args.model,
            workspace=args.workspace.resolve(),
            prompt=args.prompt,
        )
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
