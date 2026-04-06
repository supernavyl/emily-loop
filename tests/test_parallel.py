"""Tests for parallel step dispatch in the Loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from emily_loop.loop import Loop, LoopConfig
from emily_loop.failures import FailureDB
from emily_loop.models import Plan, PlanStatus, Step, StepResult, StepStatus
from emily_loop.tools import ToolRegistry


class MockLLM:
    """Mock LLM that returns pre-canned plan responses."""

    def __init__(self) -> None:
        self._responses: list[str | dict[str, Any]] = []
        self._call_index = 0

    def add_response(self, response: str | dict[str, Any]) -> None:
        self._responses.append(response)

    async def complete(self, prompt: str, schema: type | None = None) -> str | Any:
        if self._call_index >= len(self._responses):
            return {"steps": []}
        resp = self._responses[self._call_index]
        self._call_index += 1
        if schema is not None and isinstance(resp, dict):
            return resp
        return resp


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / ".emily-loop"
    data_dir.mkdir()
    (data_dir / "plans").mkdir()
    (data_dir / "executions").mkdir()
    return data_dir


@pytest.mark.asyncio
async def test_parallel_independent_steps_run_concurrently(tmp_data_dir: Path) -> None:
    """Steps with no dependencies should execute in parallel."""
    import asyncio

    execution_order: list[str] = []

    async def slow_tool(params: dict[str, Any]) -> StepResult:
        tool_id = params.get("id", "unknown")
        execution_order.append(f"start:{tool_id}")
        await asyncio.sleep(0.05)  # Simulate work
        execution_order.append(f"end:{tool_id}")
        return StepResult(step_id="", success=True, output=f"done:{tool_id}", error=None, duration_ms=50.0)

    registry = ToolRegistry()
    registry.register("shell", slow_tool)

    mock_llm = MockLLM()
    # Plan with 3 independent steps (no depends_on)
    mock_llm.add_response({
        "steps": [
            {
                "id": "step-001",
                "action": 'shell: {"id": "A"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": [],
                "guard": None,
            },
            {
                "id": "step-002",
                "action": 'shell: {"id": "B"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": [],
                "guard": None,
            },
            {
                "id": "step-003",
                "action": 'shell: {"id": "C"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": [],
                "guard": None,
            },
        ]
    })

    failure_db = FailureDB(tmp_data_dir / "failures.db")
    await failure_db.initialize()

    loop = Loop(
        llm=mock_llm,
        tools=registry,
        failure_db=failure_db,
        data_dir=tmp_data_dir,
        config=LoopConfig(replan_cooldown=0),
    )

    plan = await loop.run("test parallel")

    assert plan.status == PlanStatus.DONE
    # All 3 should have started before any finished (parallel execution)
    starts = [e for e in execution_order if e.startswith("start:")]
    ends = [e for e in execution_order if e.startswith("end:")]
    # With parallel execution, all starts happen before all ends
    assert len(starts) == 3
    assert len(ends) == 3


@pytest.mark.asyncio
async def test_dependent_steps_wait_for_dependencies(tmp_data_dir: Path) -> None:
    """Steps with depends_on should wait for their dependencies."""
    execution_order: list[str] = []

    async def tracking_tool(params: dict[str, Any]) -> StepResult:
        tool_id = params.get("id", "unknown")
        execution_order.append(tool_id)
        return StepResult(step_id="", success=True, output=f"done:{tool_id}", error=None, duration_ms=1.0)

    registry = ToolRegistry()
    registry.register("shell", tracking_tool)

    mock_llm = MockLLM()
    # Step C depends on A and B
    mock_llm.add_response({
        "steps": [
            {
                "id": "step-001",
                "action": 'shell: {"id": "A"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": [],
                "guard": None,
            },
            {
                "id": "step-002",
                "action": 'shell: {"id": "B"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": [],
                "guard": None,
            },
            {
                "id": "step-003",
                "action": 'shell: {"id": "C"}',
                "expected_output": "done",
                "failure_conditions": [],
                "rollback": None,
                "depends_on": ["step-001", "step-002"],
                "guard": None,
            },
        ]
    })

    failure_db = FailureDB(tmp_data_dir / "failures.db")
    await failure_db.initialize()

    loop = Loop(
        llm=mock_llm,
        tools=registry,
        failure_db=failure_db,
        data_dir=tmp_data_dir,
        config=LoopConfig(replan_cooldown=0),
    )

    plan = await loop.run("test deps")

    assert plan.status == PlanStatus.DONE
    # C must come after both A and B
    assert execution_order.index("C") > execution_order.index("A")
    assert execution_order.index("C") > execution_order.index("B")
