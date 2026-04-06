"""Plan persistence — save, load, resume from checkpoint."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from emily_loop.models import Plan, PlanStatus, StepResult, StepStatus


class CheckpointManager:
    """Manages plan persistence to disk."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._plans_dir = data_dir / "plans"
        self._exec_dir = data_dir / "executions"

    def _goal_hash(self, goal: str) -> str:
        return hashlib.sha256(goal.encode()).hexdigest()[:16]

    async def save_plan(self, plan: Plan) -> None:
        def _save() -> None:
            self._plans_dir.mkdir(parents=True, exist_ok=True)
            path = self._plans_dir / f"{self._goal_hash(plan.goal)}.json"
            path.write_text(json.dumps(plan.to_dict(), indent=2))

        await asyncio.to_thread(_save)

    async def load_plan(self, goal: str) -> Plan | None:
        def _load() -> Plan | None:
            path = self._plans_dir / f"{self._goal_hash(goal)}.json"
            if not path.exists():
                return None
            data = json.loads(path.read_text())
            return Plan.from_dict(data)

        return await asyncio.to_thread(_load)

    async def save_step_result(self, goal: str, result: StepResult) -> None:
        def _save() -> None:
            exec_dir = self._exec_dir / self._goal_hash(goal)
            exec_dir.mkdir(parents=True, exist_ok=True)
            path = exec_dir / f"{result.step_id}.json"
            path.write_text(
                json.dumps(
                    {
                        "step_id": result.step_id,
                        "success": result.success,
                        "output": result.output,
                        "error": result.error,
                        "duration_ms": result.duration_ms,
                    },
                    indent=2,
                )
            )

        await asyncio.to_thread(_save)

    async def append_trace(self, goal: str, event: dict) -> None:
        def _append() -> None:
            exec_dir = self._exec_dir / self._goal_hash(goal)
            exec_dir.mkdir(parents=True, exist_ok=True)
            trace_path = exec_dir / "trace.jsonl"
            with trace_path.open("a") as f:
                f.write(json.dumps(event) + "\n")

        await asyncio.to_thread(_append)

    async def find_incomplete_plans(self) -> list[Plan]:
        def _find() -> list[Plan]:
            if not self._plans_dir.exists():
                return []
            plans = []
            for path in self._plans_dir.glob("*.json"):
                data = json.loads(path.read_text())
                plan = Plan.from_dict(data)
                if plan.status == PlanStatus.RUNNING:
                    plans.append(plan)
            return plans

        return await asyncio.to_thread(_find)

    def get_resume_index(self, plan: Plan) -> int:
        """Find the index of the first non-DONE step to resume from."""
        for i, step in enumerate(plan.steps):
            if step.status != StepStatus.DONE:
                return i
        return len(plan.steps)
