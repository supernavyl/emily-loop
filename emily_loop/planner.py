# ~/emily-loop/emily_loop/planner.py
"""Plan generation and replanning via LLM."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from emily_loop.models import (
    FailurePattern,
    Plan,
    PlanStatus,
    Step,
    StepStatus,
)

_PLAN_PROMPT = """You are a task planner. Given a goal, produce a plan as a JSON object.

GOAL: {goal}

{failure_section}

Return JSON with this exact structure:
{{
  "steps": [
    {{
      "id": "step-001",
      "action": "description of what to do",
      "expected_output": "what success looks like",
      "failure_conditions": ["what failure looks like"],
      "rollback": "how to undo (null if not needed)",
      "depends_on": ["step IDs that must complete first"],
      "guard": "idempotency check (null if not needed)"
    }}
  ]
}}

Rules:
- Steps execute in order. Use depends_on for explicit dependencies.
- Each step must be a single, concrete action.
- Include rollback instructions for any step that changes state.
- Include guard checks for steps that must be idempotent.
- Keep the plan minimal — fewest steps to achieve the goal.
"""

_REPLAN_PROMPT = """You are a task replanner. A plan failed partway through. Create new steps to reach the goal from the current state.

GOAL: {goal}

COMPLETED STEPS:
{completed_summary}

CURRENT STATE: {current_state}

FAILURE THAT CAUSED REPLAN:
- What happened: {failure_what}
- Root cause: {failure_cause}
- Prevention: {failure_prevention}

Return JSON with ONLY the new steps needed (completed steps are preserved automatically):
{{
  "steps": [
    {{
      "id": "step-NNN",
      "action": "...",
      "expected_output": "...",
      "failure_conditions": ["..."],
      "rollback": "...",
      "depends_on": ["..."],
      "guard": "..."
    }}
  ]
}}

The new steps must avoid the failure pattern. Use a DIFFERENT approach.
"""


def _validate_plan_response(result: Any) -> None:
    """Validate that the LLM returned a dict with a 'steps' list."""
    if not isinstance(result, dict):
        msg = f"LLM returned {type(result).__name__}, expected dict with 'steps' key"
        raise ValueError(msg)
    if "steps" not in result:
        msg = f"LLM response missing 'steps' key, got keys: {list(result.keys())}"
        raise ValueError(msg)
    if not isinstance(result["steps"], list):
        msg = f"'steps' must be a list, got {type(result['steps']).__name__}"
        raise ValueError(msg)


class Planner:
    """Generates and revises plans via LLM."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    async def generate(
        self,
        goal: str,
        failure_patterns: list[FailurePattern] | None = None,
    ) -> Plan:
        """Generate a fresh plan for a goal."""
        failure_section = ""
        if failure_patterns:
            lines = ["KNOWN FAILURE PATTERNS (avoid these):"]
            for fp in failure_patterns:
                lines.append(
                    f"- [{fp.id}] {fp.prevention} "
                    f"(root cause: {fp.root_cause}, seen {fp.occurrences}x)"
                )
            failure_section = "\n".join(lines)

        prompt = _PLAN_PROMPT.format(goal=goal, failure_section=failure_section)
        result = await self._llm.complete(prompt, schema=dict)
        _validate_plan_response(result)

        steps = [
            Step(
                id=s["id"],
                action=s["action"],
                expected_output=s["expected_output"],
                failure_conditions=s.get("failure_conditions", []),
                rollback=s.get("rollback"),
                depends_on=s.get("depends_on", []),
                status=StepStatus.PENDING,
                guard=s.get("guard"),
            )
            for s in result["steps"]
        ]

        return Plan(
            goal=goal,
            steps=steps,
            version=1,
            created_at=datetime.now(tz=timezone.utc),
            checkpoint=None,
            status=PlanStatus.RUNNING,
        )

    async def replan(
        self,
        goal: str,
        completed_steps: list[Step],
        current_state: str,
        failure: FailurePattern,
        version: int,
    ) -> Plan:
        """Generate a new plan preserving completed steps."""
        completed_summary = "\n".join(
            f"- {s.id}: {s.action} -> DONE" for s in completed_steps
        )

        prompt = _REPLAN_PROMPT.format(
            goal=goal,
            completed_summary=completed_summary,
            current_state=current_state,
            failure_what=failure.what_happened,
            failure_cause=failure.root_cause,
            failure_prevention=failure.prevention,
        )
        result = await self._llm.complete(prompt, schema=dict)
        _validate_plan_response(result)

        new_steps = [
            Step(
                id=s["id"],
                action=s["action"],
                expected_output=s["expected_output"],
                failure_conditions=s.get("failure_conditions", []),
                rollback=s.get("rollback"),
                depends_on=s.get("depends_on", []),
                status=StepStatus.PENDING,
                guard=s.get("guard"),
            )
            for s in result["steps"]
        ]

        all_steps = list(completed_steps) + new_steps

        return Plan(
            goal=goal,
            steps=all_steps,
            version=version,
            created_at=datetime.now(tz=timezone.utc),
            checkpoint=completed_steps[-1].id if completed_steps else None,
            status=PlanStatus.RUNNING,
        )
