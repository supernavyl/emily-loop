# ~/emily-loop/tests/test_executor.py
"""Tests for step execution and failure analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from emily_loop.executor import Executor
from emily_loop.failures import FailureDB
from emily_loop.models import (
    FailureCategory,
    FailurePattern,
    FailureType,
    Step,
    StepResult,
    StepStatus,
)
from emily_loop.tools import ToolRegistry
from tests.conftest import MockLLM


def _make_step(
    action: str = 'shell: {"cmd": "echo hello"}',
    step_id: str = "step-001",
    guard: str | None = None,
) -> Step:
    return Step(
        id=step_id,
        action=action,
        expected_output="hello",
        failure_conditions=["exit code != 0"],
        rollback=None,
        depends_on=[],
        status=StepStatus.PENDING,
        guard=guard,
    )


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()

    async def mock_shell(args: dict) -> StepResult:
        cmd = args.get("cmd", "")
        if "fail" in cmd:
            return StepResult("", False, "", "command failed", 10)
        return StepResult("", True, "hello", None, 10)

    reg.register("shell", mock_shell)
    return reg


@pytest.fixture
async def failure_db(tmp_path: Path) -> FailureDB:
    db = FailureDB(tmp_path / "test_failures.db")
    await db.initialize()
    return db


class TestExecutor:
    async def test_execute_successful_step(
        self, registry: ToolRegistry, failure_db: FailureDB, mock_llm: MockLLM
    ) -> None:
        executor = Executor(registry, failure_db, mock_llm)
        step = _make_step()

        result = await executor.execute_step(step)

        assert result.success is True
        assert result.output == "hello"
        assert result.step_id == "step-001"

    async def test_execute_failing_step(
        self, registry: ToolRegistry, failure_db: FailureDB, mock_llm: MockLLM
    ) -> None:
        mock_llm.add_response(
            {
                "category": "LOGIC",
                "failure_type": "STRUCTURAL",
                "root_cause": "bad command",
                "prevention": "check command syntax",
                "trigger": "shell fail",
            }
        )
        executor = Executor(registry, failure_db, mock_llm)
        step = _make_step(action='shell: {"cmd": "fail now"}')

        result = await executor.execute_step(step)

        assert result.success is False
        assert result.failure_type is not None

    async def test_failure_pattern_injected_into_context(
        self, registry: ToolRegistry, failure_db: FailureDB, mock_llm: MockLLM
    ) -> None:
        now = datetime.now(tz=timezone.utc)
        await failure_db.store(
            FailurePattern(
                id="fail-001",
                trigger="shell echo",
                category=FailureCategory.LOGIC,
                failure_type=FailureType.STRUCTURAL,
                what_happened="echo broke",
                root_cause="encoding issue",
                prevention="use printf instead of echo",
                severity=4,
                occurrences=3,
                first_seen=now,
                last_seen=now,
                step_context="shell command",
            )
        )
        executor = Executor(registry, failure_db, mock_llm)
        step = _make_step()

        patterns = await executor.get_relevant_patterns(step)

        assert len(patterns) >= 1
        assert any("printf" in p.prevention for p in patterns)

    async def test_parse_tool_call(
        self, registry: ToolRegistry, failure_db: FailureDB, mock_llm: MockLLM
    ) -> None:
        executor = Executor(registry, failure_db, mock_llm)

        tool_name, args = executor.parse_tool_call('shell: {"cmd": "ls -la"}')

        assert tool_name == "shell"
        assert args == {"cmd": "ls -la"}

    async def test_parse_tool_call_plain_text(
        self, registry: ToolRegistry, failure_db: FailureDB, mock_llm: MockLLM
    ) -> None:
        executor = Executor(registry, failure_db, mock_llm)

        tool_name, args = executor.parse_tool_call("just some description text")

        assert tool_name == "shell"
        assert "cmd" in args
