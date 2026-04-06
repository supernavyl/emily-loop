from datetime import datetime, timezone

from emily_loop.models import (
    FailureCategory,
    FailurePattern,
    FailureType,
    Plan,
    PlanStatus,
    Step,
    StepStatus,
)


def test_step_serialization_roundtrip() -> None:
    step = Step(
        id="step-001",
        action="echo hello",
        expected_output="hello",
        failure_conditions=["exit code != 0"],
        rollback=None,
        depends_on=[],
        status=StepStatus.PENDING,
        guard=None,
    )

    data = step.to_dict()
    restored = Step.from_dict(data)

    assert restored == step
    assert data["id"] == "step-001"
    assert data["status"] == "PENDING"


def test_plan_serialization_roundtrip() -> None:
    now = datetime.now(tz=timezone.utc)
    plan = Plan(
        goal="test goal",
        steps=[
            Step(
                id="step-001",
                action="do thing",
                expected_output="done",
                failure_conditions=[],
                rollback=None,
                depends_on=[],
                status=StepStatus.DONE,
                guard=None,
            ),
        ],
        version=1,
        created_at=now,
        checkpoint="step-001",
        status=PlanStatus.RUNNING,
    )

    data = plan.to_dict()
    restored = Plan.from_dict(data)

    assert restored.goal == plan.goal
    assert restored.version == 1
    assert restored.steps[0].status == StepStatus.DONE
    assert restored.status == PlanStatus.RUNNING


def test_failure_pattern_serialization_roundtrip() -> None:
    now = datetime.now(tz=timezone.utc)
    pattern = FailurePattern(
        id="fail-001",
        trigger="pip install",
        category=FailureCategory.LOGIC,
        failure_type=FailureType.STRUCTURAL,
        what_happened="dependency conflict",
        root_cause="incompatible versions",
        prevention="pin versions explicitly",
        severity=3,
        occurrences=1,
        first_seen=now,
        last_seen=now,
        step_context="package installation",
    )

    data = pattern.to_dict()
    restored = FailurePattern.from_dict(data)

    assert restored == pattern
    assert data["category"] == "LOGIC"
    assert data["failure_type"] == "STRUCTURAL"


def test_step_status_enum_values() -> None:
    assert StepStatus.PENDING.value == "PENDING"
    assert StepStatus.RUNNING.value == "RUNNING"
    assert StepStatus.DONE.value == "DONE"
    assert StepStatus.FAILED.value == "FAILED"
    assert StepStatus.ROLLED_BACK.value == "ROLLED_BACK"


def test_plan_status_enum_values() -> None:
    assert PlanStatus.RUNNING.value == "RUNNING"
    assert PlanStatus.DONE.value == "DONE"
    assert PlanStatus.ABANDONED.value == "ABANDONED"
