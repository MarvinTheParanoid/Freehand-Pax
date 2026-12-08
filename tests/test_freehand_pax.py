"""Verification tests for Freehand-Pax Bitter-Lesson capabilities and agent."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from freehand_pax import (
    EditableHistory,
    FreehandShell,
    RawEventLog,
    TurnMeter,
    build_environment_prompt,
    build_freehand_agent,
)
from freehand_pax.capabilities.editable_history import (
    parse_context_markdown,
    render_context_markdown,
    repair_tool_pairing,
)


def test_environment_prompt_is_minimal_and_supports_agents_md(tmp_path: Path) -> None:
    prompt = build_environment_prompt(tmp_path)
    word_count = len(prompt.split())
    assert word_count < 220
    assert str(tmp_path.resolve()) in prompt
    assert ".agent/context.md" in prompt
    assert ".agent/memory.db" in prompt

    (tmp_path / "AGENTS.md").write_text("Always use uv and pytest.", encoding="utf-8")
    prompt_with_rules = build_environment_prompt(tmp_path, include_agents_md=True)
    assert "Always use uv and pytest." in prompt_with_rules


@pytest.mark.asyncio
async def test_freehand_shell_timeout_and_raw_log_spillover(tmp_path: Path) -> None:
    raw_log = RawEventLog(workspace_root=tmp_path)
    shell = FreehandShell(workspace_root=tmp_path, raw_log=raw_log, max_inline_chars=200)

    # Normal execution
    out = await shell.run_command("echo 'hello world'", timeout_seconds=10)
    assert "exit_code: 0" in out
    assert "hello world" in out

    # Model-chosen timeout
    timed = await shell.run_command("sleep 5", timeout_seconds=1)
    assert "[timed out after 1s]" in timed
    assert "exit_code: -1" in timed

    # Large output spills over inline preview but stays 100% intact in SQLite raw log
    big = await shell.run_command("python3 -c \"print('A' * 500 + ' NEEDLE_TOKEN ' + 'B' * 500)\"", timeout_seconds=10)
    assert "chars omitted" in big
    assert "events.id=" in big

    hits = raw_log.search("NEEDLE_TOKEN")
    assert len(hits) == 1
    assert "NEEDLE_TOKEN" in hits[0]["content"]


def test_repair_tool_pairing_normalizes_orphans() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="hi")]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name="bash", args='{"command":"ls"}', tool_call_id="orphan_call"),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="bash", content="ok", tool_call_id="orphan_return"),
            ]
        ),
    ]
    repaired = repair_tool_pairing(messages)
    assert isinstance(repaired[1], ModelResponse)
    assert isinstance(repaired[1].parts[0], TextPart)
    assert isinstance(repaired[2], ModelRequest)
    assert isinstance(repaired[2].parts[0], UserPromptPart)


def test_render_and_parse_context_markdown() -> None:
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content="First question")]),
        ModelResponse(parts=[TextPart(content="First answer")]),
    ]
    md, per_turn = render_context_markdown(messages)
    parsed = parse_context_markdown(md)
    assert len(parsed) == 2
    assert parsed[0] == (1, "user", "First question")
    assert parsed[1] == (2, "assistant", "First answer")
    assert per_turn[1] == "First question"


@pytest.mark.asyncio
async def test_end_to_end_agent_shell_meter_editable_history_and_fts5(tmp_path: Path) -> None:
    seen_messages_per_turn: list[list[ModelMessage]] = []
    step = 0

    def mock_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal step
        step += 1
        seen_messages_per_turn.append(list(messages))

        # Verify only the single `bash` tool is exposed (FreehandShell)
        tool_names = [t.name for t in info.function_tools]
        assert tool_names == ["bash"]

        # Verify TurnMeter footer is injected on every turn
        last_req = messages[-1]
        assert isinstance(last_req, ModelRequest)
        assert any("[meter]" in str(p.content) for p in last_req.parts if isinstance(p, UserPromptPart))

        if step == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="bash",
                        args='{"command": "echo UNIQUE_MARKER_42", "timeout_seconds": 10}',
                        tool_call_id="call_1",
                    )
                ]
            )
        if step == 2:
            # Prune TURN 001 from .agent/context.md and verify sqlite3 FTS5 still finds UNIQUE_MARKER_42
            cmd = (
                "python3 -c \""
                "from pathlib import Path; "
                "p = Path('.agent/context.md'); "
                "txt = p.read_text(); "
                "p.write_text('<!-- TURN 001 | user -->\\ncondensed turn 1\\n'); "
                "\" && "
                "sqlite3 .agent/memory.db \"SELECT count(*) FROM events_fts WHERE events_fts MATCH 'UNIQUE_MARKER_42';\""
            )
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="bash",
                        args=f'{{"command": {cmd!r}, "timeout_seconds": 15}}'.replace("'", '"')
                        if False
                        else __import__("json").dumps({"command": cmd, "timeout_seconds": 15}),
                        tool_call_id="call_2",
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="All Bitter-Lesson primitives verified.")])

    agent = build_freehand_agent(
        model=FunctionModel(mock_model),
        workspace_root=tmp_path,
        defer_model_check=False,
    )

    result = await agent.run("Please test the workspace and memory.")
    assert result.output == "All Bitter-Lesson primitives verified."
    assert step == 3

    # Verify turn 3 received the model's condensed TURN 001 edit
    turn3_texts = [
        str(p.content)
        for m in seen_messages_per_turn[2]
        for p in m.parts
        if isinstance(p, (UserPromptPart, TextPart))
    ]
    assert any("condensed turn 1" in t for t in turn3_texts)

    # Verify .agent/memory.db preserved raw events including context_edit and UNIQUE_MARKER_42
    raw_log = RawEventLog(workspace_root=tmp_path)
    hits = raw_log.search("UNIQUE_MARKER_42")
    assert len(hits) >= 1
    edit_hits = raw_log.search("condensed")
    assert any(h["role"] == "context_edit" for h in edit_hits)
