# ~/emily-loop/tests/test_planner.py
"""Tests for plan generation and replanning."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from emily_loop.models import (
    FailureCategory,
    FailurePattern,
    FailureType,
    PlanStatus,
    Step,
    StepStatus,
)
from emily_loop.planner import Planner
from tests.conftest import MockLLM


def _llm_plan_response(num_steps: int = 3) -> dict:
    return {
        "steps": [
            {
                "id": f"step-{i + 1:03d}",
                "action": f"do thing {i + 1}",
                "expected_output": f"done {i + 1}",
                "failure_conditions": [f"error on step {i + 1}"],
                "rollback": f"undo thing {i + 1}" if i > 0 else None,
                "depends_on": [f"step-{i:03d}"] if i > 0 else [],
                "guard": None,
            }
            for i in range(num_steps)
        ]
    }


class TestPlanner:
    async def test_generate_plan(self, mock_llm: MockLLM) -> None:
        mock_llm.add_response(_llm_plan_response(3))
        planner = Planner(mock_llm)

        plan = await planner.generate("build a website")

        assert plan.goal == "build a website"
        assert len(plan.steps) == 3
        assert plan.version == 1
        assert plan.status == PlanStatus.RUNNING
        assert all(s.status == StepStatus.PENDING for s in plan.steps)

    async def test_generate_plan_injects_failure_patterns(
        self, mock_llm: MockLLM
    ) -> None:
        mock_llm.add_response(_llm_plan_response(2))
        now = datetime.now(tz=timezone.utc)
        patterns = [
            FailurePattern(
                id="fail-001",
                trigger="npm install",
                category=FailureCategory.TIMEOUT,
                failure_type=FailureType.TRANSIENT,
                what_happened="timeout",
                root_cause="slow network",
                prevention="use --prefer-offline flag",
                severity=3,
                occurrences=2,
                first_seen=now,
                last_seen=now,
                step_context="dependency install",
            )
        ]
        planner = Planner(mock_llm)

        await planner.generate("build a website", failure_patterns=patterns)

        prompt = mock_llm.calls[0]["prompt"]
        assert "use --prefer-offline flag" in prompt

    async def test_replan_preserves_completed_steps(
        self, mock_llm: MockLLM
    ) -> None:
        mock_llm.add_response(
            {
                "steps": [
                    {
                        "id": "step-003",
                        "action": "alternative approach",
                        "expected_output": "success",
                        "failure_conditions": [],
                        "rollback": None,
                        "depends_on": ["step-001"],
                        "guard": None,
                    }
                ]
            }
        )
        planner = Planner(mock_llm)

        completed = [
            Step(
                id="step-001",
                action="first thing",
                expected_output="done",
                failure_conditions=[],
                rollback=None,
                depends_on=[],
                status=StepStatus.DONE,
                guard=None,
            )
        ]
        now = datetime.now(tz=timezone.utc)
        failure = FailurePattern(
            id="fail-001",
            trigger="second thing",
            category=FailureCategory.LOGIC,
            failure_type=FailureType.STRUCTURAL,
            what_happened="it broke",
            root_cause="bad approach",
            prevention="try different method",
            severity=4,
            occurrences=1,
            first_seen=now,
            last_seen=now,
            step_context="build",
        )

        plan = await planner.replan(
            goal="build a website",
            completed_steps=completed,
            current_state="step-001 done, step-002 failed",
            failure=failure,
            version=2,
        )

        assert plan.version == 2
        assert plan.steps[0].id == "step-001"
        assert plan.steps[0].status == StepStatus.DONE
        assert plan.steps[1].id == "step-003"
        assert plan.steps[1].status == StepStatus.PENDING
