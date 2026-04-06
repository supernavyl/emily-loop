"""Data models for the AGI kernel — plans, steps, failures."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class StepStatus(Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    ROLLED_BACK = "ROLLED_BACK"


class PlanStatus(Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    ABANDONED = "ABANDONED"


class FailureCategory(Enum):
    TIMEOUT = "TIMEOUT"
    BAD_OUTPUT = "BAD_OUTPUT"
    RESOURCE = "RESOURCE"
    LOGIC = "LOGIC"
    PERMISSION = "PERMISSION"
    EXTERNAL = "EXTERNAL"


class FailureType(Enum):
    TRANSIENT = "TRANSIENT"
    STRUCTURAL = "STRUCTURAL"


class LoopState(Enum):
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    OBSERVING = "OBSERVING"
    ANALYZING = "ANALYZING"
    REPLANNING = "REPLANNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


@dataclass
class Step:
    id: str
    action: str
    expected_output: str
    failure_conditions: list[str]
    rollback: str | None
    depends_on: list[str]
    status: StepStatus
    guard: str | None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        data = dict(data)
        data["status"] = StepStatus(data["status"])
        return cls(**data)


@dataclass
class Plan:
    goal: str
    steps: list[Step]
    version: int
    created_at: datetime
    checkpoint: str | None
    status: PlanStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "checkpoint": self.checkpoint,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Plan:
        data = dict(data)
        data["steps"] = [Step.from_dict(s) for s in data["steps"]]
        data["created_at"] = datetime.fromisoformat(data["created_at"])
        data["status"] = PlanStatus(data["status"])
        return cls(**data)


@dataclass
class FailurePattern:
    id: str
    trigger: str
    category: FailureCategory
    failure_type: FailureType
    what_happened: str
    root_cause: str
    prevention: str
    severity: int
    occurrences: int
    first_seen: datetime
    last_seen: datetime
    step_context: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "trigger": self.trigger,
            "category": self.category.value,
            "failure_type": self.failure_type.value,
            "what_happened": self.what_happened,
            "root_cause": self.root_cause,
            "prevention": self.prevention,
            "severity": self.severity,
            "occurrences": self.occurrences,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "step_context": self.step_context,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FailurePattern:
        data = dict(data)
        data["category"] = FailureCategory(data["category"])
        data["failure_type"] = FailureType(data["failure_type"])
        data["first_seen"] = datetime.fromisoformat(data["first_seen"])
        data["last_seen"] = datetime.fromisoformat(data["last_seen"])
        return cls(**data)


@dataclass
class StepResult:
    """Result of executing a single step."""

    step_id: str
    success: bool
    output: str
    error: str | None
    duration_ms: float
    failure_type: FailureType | None = None
