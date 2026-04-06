# ~/emily-loop/emily_loop/executor.py
"""Step execution — run tools, observe results, classify failures."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from emily_loop.failures import FailureDB
from emily_loop.models import (
    FailureCategory,
    FailurePattern,
    FailureType,
    Step,
    StepResult,
)
from emily_loop.tools import ToolRegistry

_ANALYZE_PROMPT = """Analyze this step failure and extract a failure pattern.

STEP ACTION: {action}
EXPECTED OUTPUT: {expected}
ACTUAL OUTPUT: {output}
ERROR: {error}

Return JSON:
{{
  "category": "TIMEOUT|BAD_OUTPUT|RESOURCE|LOGIC|PERMISSION|EXTERNAL",
  "failure_type": "TRANSIENT|STRUCTURAL",
  "root_cause": "why it failed (one sentence)",
  "prevention": "concrete instruction to prevent this in future (one sentence)",
  "trigger": "keywords describing what situation causes this (for search)"
}}
"""


class Executor:
    """Executes plan steps using tools, with failure analysis."""

    def __init__(
        self,
        tools: ToolRegistry,
        failure_db: FailureDB,
        llm: Any,
    ) -> None:
        self._tools = tools
        self._failure_db = failure_db
        self._llm = llm

    def parse_tool_call(self, action: str) -> tuple[str, dict[str, Any]]:
        """Parse 'tool_name: {json_args}' format. Falls back to shell."""
        if ": {" in action:
            colon_idx = action.index(": {")
            tool_name = action[:colon_idx].strip()
            try:
                args = json.loads(action[colon_idx + 2:])
                return tool_name, args
            except json.JSONDecodeError:
                pass

        return "shell", {"cmd": action}

    async def get_relevant_patterns(self, step: Step) -> list[FailurePattern]:
        """Query failure DB for patterns matching this step."""
        keywords = step.action.split(":")[0] if ":" in step.action else step.action
        keywords = " ".join(keywords.split()[:5])
        return await self._failure_db.query(keywords)

    async def execute_step(self, step: Step) -> StepResult:
        """Execute a single step and return the result."""
        tool_name, args = self.parse_tool_call(step.action)
        tool_fn = self._tools.get(tool_name)

        if tool_fn is None:
            return StepResult(
                step_id=step.id,
                success=False,
                output="",
                error=f"Unknown tool: {tool_name}",
                duration_ms=0,
                failure_type=FailureType.STRUCTURAL,
            )

        start = time.monotonic()
        result = await tool_fn(args)
        duration = (time.monotonic() - start) * 1000

        result.step_id = step.id
        result.duration_ms = duration

        if not result.success:
            result.failure_type = await self._analyze_failure(step, result)

        return result

    async def _analyze_failure(self, step: Step, result: StepResult) -> FailureType:
        """Use LLM to classify failure and store pattern."""
        try:
            prompt = _ANALYZE_PROMPT.format(
                action=step.action,
                expected=step.expected_output,
                output=result.output[:500],
                error=(result.error or "")[:500],
            )
            analysis = await self._llm.complete(prompt, schema=dict)

            pattern_id = await self._failure_db.get_next_id()
            now = datetime.now(tz=timezone.utc)

            pattern = FailurePattern(
                id=pattern_id,
                trigger=analysis.get("trigger", step.action[:100]),
                category=FailureCategory(
                    analysis.get("category", "LOGIC")
                ),
                failure_type=FailureType(
                    analysis.get("failure_type", "STRUCTURAL")
                ),
                what_happened=f"output={result.output[:200]} error={result.error or ''}",
                root_cause=analysis.get("root_cause", "unknown"),
                prevention=analysis.get("prevention", "unknown"),
                severity=3,
                occurrences=1,
                first_seen=now,
                last_seen=now,
                step_context=step.action[:200],
            )
            await self._failure_db.store(pattern)

            return pattern.failure_type

        except Exception:
            return FailureType.STRUCTURAL
