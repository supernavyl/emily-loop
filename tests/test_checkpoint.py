"""Tests for plan persistence and resume."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from emily_loop.checkpoint import CheckpointManager
from emily_loop.models import Plan, PlanStatus, Step, StepResult, StepStatus


def _make_plan(goal: str = "test goal", num_steps: int = 3) -> Plan:
    steps = [
        Step(
            id=f"step-{i + 1:03d}",
            action=f"do thing {i + 1}",
            expected_output=f"done {i + 1}",
            failure_conditions=[],
            rollback=None,
            depends_on=[f"step-{i:03d}"] if i > 0 else [],
            status=StepStatus.PENDING,
            guard=None,
        )
        for i in range(num_steps)
    ]
    return Plan(
        goal=goal,
        steps=steps,
        version=1,
        created_at=datetime.now(tz=timezone.utc),
        checkpoint=None,
        status=PlanStatus.RUNNING,
    )


class TestCheckpointManager:
    async def test_save_and_load_plan(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)
        plan = _make_plan()

        await mgr.save_plan(plan)
        loaded = await mgr.load_plan(plan.goal)

        assert loaded is not None
        assert loaded.goal == plan.goal
        assert len(loaded.steps) == 3

    async def test_load_nonexistent_returns_none(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)

        loaded = await mgr.load_plan("nonexistent goal")

        assert loaded is None

    async def test_save_step_result(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)
        plan = _make_plan()
        await mgr.save_plan(plan)

        result = StepResult(
            step_id="step-001", success=True, output="ok", error=None, duration_ms=50
        )
        await mgr.save_step_result(plan.goal, result)

        exec_dir = tmp_data_dir / "executions" / mgr._goal_hash(plan.goal)
        assert (exec_dir / "step-001.json").exists()

    async def test_append_trace(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)
        plan = _make_plan()
        await mgr.save_plan(plan)

        await mgr.append_trace(plan.goal, {"event": "step_started", "step": "step-001"})
        await mgr.append_trace(plan.goal, {"event": "step_done", "step": "step-001"})

        trace_file = tmp_data_dir / "executions" / mgr._goal_hash(plan.goal) / "trace.jsonl"
        lines = trace_file.read_text().strip().split("\n")
        assert len(lines) == 2

    async def test_find_incomplete_plans(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)

        running = _make_plan("running goal")
        done = _make_plan("done goal")
        done.status = PlanStatus.DONE

        await mgr.save_plan(running)
        await mgr.save_plan(done)

        incomplete = await mgr.find_incomplete_plans()

        assert len(incomplete) == 1
        assert incomplete[0].goal == "running goal"

    async def test_get_resume_point(self, tmp_data_dir: Path) -> None:
        mgr = CheckpointManager(tmp_data_dir)
        plan = _make_plan(num_steps=3)
        plan.steps[0].status = StepStatus.DONE
        plan.steps[1].status = StepStatus.DONE
        plan.checkpoint = "step-002"

        await mgr.save_plan(plan)
        loaded = await mgr.load_plan(plan.goal)
        assert loaded is not None

        resume_idx = mgr.get_resume_index(loaded)

        assert resume_idx == 2  # resume from step-003 (index 2)
