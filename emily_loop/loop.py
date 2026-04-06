# ~/emily-loop/emily_loop/loop.py
"""Core AGI loop — plan, execute, learn, replan."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from emily_loop.checkpoint import CheckpointManager
from emily_loop.executor import Executor
from emily_loop.failures import FailureDB
from emily_loop.models import (
    FailureType,
    LoopState,
    Plan,
    PlanStatus,
    Step,
    StepStatus,
)
from emily_loop.planner import Planner
from emily_loop.tools import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class LoopConfig:
    max_retries: int = 2
    max_replans: int = 3
    max_replan_depth: int = 2
    replan_cooldown: float = 30.0


class Loop:
    """The core AGI kernel — goal in, learned execution out."""

    def __init__(
        self,
        llm: Any,
        tools: ToolRegistry,
        failure_db: FailureDB,
        data_dir: Path,
        config: LoopConfig | None = None,
    ) -> None:
        self._planner = Planner(llm)
        self._executor = Executor(tools, failure_db, llm)
        self._checkpoint = CheckpointManager(data_dir)
        self._failure_db = failure_db
        self._config = config or LoopConfig()
        self._state = LoopState.IDLE
        self._replan_count = 0

    @property
    def state(self) -> LoopState:
        return self._state

    async def run(self, goal: str) -> Plan:
        """Execute a goal to completion, learning from failures."""
        self._state = LoopState.PLANNING
        logger.info("Planning goal: %s", goal)

        # Check for existing incomplete plan
        existing = await self._checkpoint.load_plan(goal)
        if existing and existing.status == PlanStatus.RUNNING:
            plan = existing
            start_idx = self._checkpoint.get_resume_index(plan)
            logger.info("Resuming plan from step %d", start_idx)
        else:
            patterns = await self._failure_db.query(goal[:100])
            plan = await self._planner.generate(goal, failure_patterns=patterns)
            start_idx = 0

        await self._checkpoint.save_plan(plan)
        return await self._execute_plan(plan, start_idx)

    async def _execute_plan(self, plan: Plan, start_idx: int = 0) -> Plan:
        """Execute plan steps, running independent steps in parallel."""
        self._state = LoopState.EXECUTING

        while True:
            ready = self._get_ready_steps(plan)
            if not ready:
                break

            if len(ready) == 1:
                # Single step — execute normally with full tracing
                result = await self._execute_single_step(plan, ready[0])
                if result is not None:
                    return result  # Replan or abandon happened
            else:
                # Multiple independent steps — run in parallel
                results = await asyncio.gather(
                    *[self._executor.execute_step(step) for step in ready],
                    return_exceptions=True,
                )

                replan_needed = False
                for step, result in zip(ready, results):
                    if isinstance(result, Exception):
                        step.status = StepStatus.FAILED
                        replan_needed = True
                        continue

                    await self._checkpoint.save_step_result(plan.goal, result)
                    self._state = LoopState.OBSERVING

                    if result.success:
                        step.status = StepStatus.DONE
                        plan.checkpoint = step.id
                    else:
                        if result.failure_type == FailureType.TRANSIENT:
                            retried = await self._retry_step(plan, step, 0)
                            if not retried:
                                step.status = StepStatus.FAILED
                                replan_needed = True
                        else:
                            step.status = StepStatus.FAILED
                            replan_needed = True

                await self._checkpoint.save_plan(plan)

                if replan_needed:
                    failed_idx = next(
                        i for i, s in enumerate(plan.steps)
                        if s.status == StepStatus.FAILED
                    )
                    plan = await self._handle_replan(plan, failed_idx)
                    if plan.status == PlanStatus.ABANDONED:
                        self._state = LoopState.FAILED
                        return plan
                    return await self._execute_plan(plan)

                self._state = LoopState.EXECUTING

        # All steps done
        plan.status = PlanStatus.DONE
        await self._checkpoint.save_plan(plan)
        self._state = LoopState.SUCCESS
        logger.info("Goal completed: %s", plan.goal)
        return plan

    def _get_ready_steps(self, plan: Plan) -> list[Step]:
        """Return steps whose dependencies are all DONE and that are still PENDING."""
        done_ids = {s.id for s in plan.steps if s.status == StepStatus.DONE}
        return [
            s for s in plan.steps
            if s.status == StepStatus.PENDING
            and all(dep in done_ids for dep in s.depends_on)
        ]

    async def _execute_single_step(self, plan: Plan, step: Step) -> Plan | None:
        """Execute a single step with retry/replan logic. Returns Plan if replan happened, None to continue."""
        step.status = StepStatus.RUNNING

        await self._checkpoint.append_trace(
            plan.goal, {"event": "step_started", "step": step.id}
        )

        result = await self._executor.execute_step(step)
        await self._checkpoint.save_step_result(plan.goal, result)

        self._state = LoopState.OBSERVING

        if result.success:
            step.status = StepStatus.DONE
            plan.checkpoint = step.id
            await self._checkpoint.save_plan(plan)
            await self._checkpoint.append_trace(
                plan.goal, {"event": "step_done", "step": step.id}
            )
            self._state = LoopState.EXECUTING
            return None

        # Failure path
        await self._checkpoint.append_trace(
            plan.goal,
            {"event": "step_failed", "step": step.id, "error": result.error},
        )

        if result.failure_type == FailureType.TRANSIENT:
            retried = await self._retry_step(plan, step, 0)
            if retried:
                self._state = LoopState.EXECUTING
                return None

        # Structural failure or retries exhausted -> replan
        step.status = StepStatus.FAILED
        failed_idx = plan.steps.index(step)
        plan = await self._handle_replan(plan, failed_idx)
        if plan.status == PlanStatus.ABANDONED:
            self._state = LoopState.FAILED
            return plan

        new_start = self._checkpoint.get_resume_index(plan)
        return await self._execute_plan(plan, new_start)

    async def _retry_step(self, plan: Plan, step: Any, step_idx: int) -> bool:
        """Retry a step up to max_retries times. Returns True if eventually succeeds."""
        for attempt in range(self._config.max_retries):
            logger.info("Retrying step %s (attempt %d)", step.id, attempt + 2)
            result = await self._executor.execute_step(step)
            await self._checkpoint.save_step_result(plan.goal, result)

            if result.success:
                step.status = StepStatus.DONE
                plan.checkpoint = step.id
                await self._checkpoint.save_plan(plan)
                return True

        return False

    async def _handle_replan(self, plan: Plan, failed_idx: int) -> Plan:
        """Attempt to replan after a structural failure."""
        self._replan_count += 1
        self._state = LoopState.ANALYZING

        if self._replan_count > self._config.max_replans:
            logger.warning("Max replans reached (%d), abandoning", self._config.max_replans)
            plan.status = PlanStatus.ABANDONED
            await self._checkpoint.save_plan(plan)
            return plan

        if self._config.replan_cooldown > 0:
            await asyncio.sleep(self._config.replan_cooldown)

        self._state = LoopState.REPLANNING

        completed = [s for s in plan.steps if s.status == StepStatus.DONE]
        current_state = ", ".join(
            f"{s.id}: {s.status.value}" for s in plan.steps
        )

        # Get the most recent failure pattern
        patterns = await self._failure_db.all()
        if not patterns:
            plan.status = PlanStatus.ABANDONED
            await self._checkpoint.save_plan(plan)
            return plan

        latest_failure = patterns[0]

        new_plan = await self._planner.replan(
            goal=plan.goal,
            completed_steps=completed,
            current_state=current_state,
            failure=latest_failure,
            version=plan.version + 1,
        )

        await self._checkpoint.save_plan(new_plan)
        logger.info("Replanned (v%d): %d steps", new_plan.version, len(new_plan.steps))
        return new_plan
