# ~/emily-loop/tests/test_loop.py
"""Tests for the core AGI loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from emily_loop.failures import FailureDB
from emily_loop.loop import Loop, LoopConfig
from emily_loop.models import LoopState, PlanStatus, StepStatus
from emily_loop.tools import ToolRegistry
from tests.conftest import MockLLM


def _plan_response(num_steps: int = 3) -> dict:
    return {
        "steps": [
            {
                "id": f"step-{i + 1:03d}",
                "action": f'shell: {{"cmd": "echo step{i + 1}"}}',
                "expected_output": f"step{i + 1}",
                "failure_conditions": ["exit code != 0"],
                "rollback": None,
                "depends_on": [f"step-{i:03d}"] if i > 0 else [],
                "guard": None,
            }
            for i in range(num_steps)
        ]
    }


@pytest.fixture
def success_registry() -> ToolRegistry:
    from emily_loop.models import StepResult

    reg = ToolRegistry()

    async def mock_shell(args: dict) -> StepResult:
        return StepResult("", True, "ok", None, 5)

    reg.register("shell", mock_shell)
    return reg


@pytest.fixture
async def loop_deps(
    tmp_path: Path, mock_llm: MockLLM, success_registry: ToolRegistry
) -> tuple[MockLLM, ToolRegistry, FailureDB, Path]:
    data_dir = tmp_path / ".emily-loop"
    data_dir.mkdir()
    (data_dir / "plans").mkdir()
    (data_dir / "executions").mkdir()

    failure_db = FailureDB(data_dir / "failures.db")
    await failure_db.initialize()

    return mock_llm, success_registry, failure_db, data_dir


class TestLoop:
    async def test_successful_goal_execution(
        self,
        loop_deps: tuple[MockLLM, ToolRegistry, FailureDB, Path],
    ) -> None:
        mock_llm, registry, failure_db, data_dir = loop_deps
        mock_llm.add_response(_plan_response(2))

        config = LoopConfig(max_retries=2, max_replans=3, max_replan_depth=2, replan_cooldown=0)
        loop = Loop(mock_llm, registry, failure_db, data_dir, config)

        result = await loop.run("echo two things")

        assert result.status == PlanStatus.DONE
        assert all(s.status == StepStatus.DONE for s in result.steps)
        assert loop.state == LoopState.SUCCESS

    async def test_transient_failure_triggers_retry(
        self,
        tmp_path: Path,
        mock_llm: MockLLM,
    ) -> None:
        from emily_loop.models import StepResult

        call_count = 0

        async def flaky_shell(args: dict) -> StepResult:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return StepResult("", False, "", "transient error", 5)
            return StepResult("", True, "ok", None, 5)

        registry = ToolRegistry()
        registry.register("shell", flaky_shell)

        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        mock_llm.add_response(_plan_response(1))
        # Analysis response for the failure
        mock_llm.add_response(
            {
                "category": "EXTERNAL",
                "failure_type": "TRANSIENT",
                "root_cause": "temporary glitch",
                "prevention": "retry",
                "trigger": "shell echo",
            }
        )

        config = LoopConfig(max_retries=2, max_replans=3, max_replan_depth=2, replan_cooldown=0)
        loop = Loop(mock_llm, registry, failure_db, data_dir, config)

        result = await loop.run("do a thing")

        assert result.status == PlanStatus.DONE
        assert call_count == 2

    async def test_structural_failure_triggers_replan(
        self,
        tmp_path: Path,
        mock_llm: MockLLM,
    ) -> None:
        from emily_loop.models import StepResult

        attempt = 0

        async def fail_then_succeed(args: dict) -> StepResult:
            nonlocal attempt
            attempt += 1
            cmd = args.get("cmd", "")
            if "step1" in cmd and attempt == 1:
                return StepResult("", False, "", "structural failure", 5)
            return StepResult("", True, "ok", None, 5)

        registry = ToolRegistry()
        registry.register("shell", fail_then_succeed)

        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        # Initial plan
        mock_llm.add_response(_plan_response(1))
        # Failure analysis -> STRUCTURAL
        mock_llm.add_response(
            {
                "category": "LOGIC",
                "failure_type": "STRUCTURAL",
                "root_cause": "wrong approach",
                "prevention": "use different method",
                "trigger": "shell step1",
            }
        )
        # Replan response
        mock_llm.add_response(
            {
                "steps": [
                    {
                        "id": "step-001",
                        "action": 'shell: {"cmd": "echo step1_v2"}',
                        "expected_output": "step1_v2",
                        "failure_conditions": [],
                        "rollback": None,
                        "depends_on": [],
                        "guard": None,
                    }
                ]
            }
        )

        config = LoopConfig(max_retries=2, max_replans=3, max_replan_depth=2, replan_cooldown=0)
        loop = Loop(mock_llm, registry, failure_db, data_dir, config)

        result = await loop.run("do something")

        assert result.status == PlanStatus.DONE
        assert result.version >= 2

    async def test_max_replans_reached_abandons(
        self,
        tmp_path: Path,
        mock_llm: MockLLM,
    ) -> None:
        from emily_loop.models import StepResult

        async def always_fail(args: dict) -> StepResult:
            return StepResult("", False, "", "always breaks", 5)

        registry = ToolRegistry()
        registry.register("shell", always_fail)

        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        structural_analysis = {
            "category": "LOGIC",
            "failure_type": "STRUCTURAL",
            "root_cause": "impossible",
            "prevention": "nothing works",
            "trigger": "shell",
        }
        one_step_plan = _plan_response(1)

        # Initial plan + 3 replans = 4 plans, each with analysis
        for _ in range(4):
            mock_llm.add_response(one_step_plan)
            mock_llm.add_response(structural_analysis)

        config = LoopConfig(max_retries=0, max_replans=3, max_replan_depth=2, replan_cooldown=0)
        loop = Loop(mock_llm, registry, failure_db, data_dir, config)

        result = await loop.run("impossible task")

        assert result.status == PlanStatus.ABANDONED
        assert loop.state == LoopState.FAILED
