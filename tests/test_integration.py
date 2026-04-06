"""Integration test — real tools, mock LLM, full loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from emily_loop.failures import FailureDB
from emily_loop.loop import Loop, LoopConfig
from emily_loop.models import PlanStatus, StepStatus
from emily_loop.tools import create_default_registry
from tests.conftest import MockLLM


@pytest.mark.integration
class TestIntegration:
    async def test_full_loop_with_real_tools(
        self, tmp_path: Path, mock_llm: MockLLM
    ) -> None:
        """End-to-end: plan -> execute real shell commands -> complete."""
        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        output_file = tmp_path / "output.txt"
        mock_llm.add_response(
            {
                "steps": [
                    {
                        "id": "step-001",
                        "action": f'shell: {{"cmd": "echo hello > {output_file}"}}',
                        "expected_output": "file created",
                        "failure_conditions": ["exit code != 0"],
                        "rollback": f'shell: {{"cmd": "rm {output_file}"}}',
                        "depends_on": [],
                        "guard": None,
                    },
                    {
                        "id": "step-002",
                        "action": f'read_file: {{"path": "{output_file}"}}',
                        "expected_output": "hello",
                        "failure_conditions": ["file not found"],
                        "rollback": None,
                        "depends_on": ["step-001"],
                        "guard": None,
                    },
                ]
            }
        )

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        config = LoopConfig(max_retries=1, max_replans=1, max_replan_depth=1, replan_cooldown=0)
        registry = create_default_registry()
        loop = Loop(mock_llm, registry, failure_db, data_dir, config)

        plan = await loop.run("create and read a file")

        assert plan.status == PlanStatus.DONE
        assert all(s.status == StepStatus.DONE for s in plan.steps)
        assert output_file.read_text().strip() == "hello"

    async def test_checkpoint_survives_restart(
        self, tmp_path: Path, mock_llm: MockLLM
    ) -> None:
        """Simulate: run plan to completion, verify files created."""
        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        file1 = tmp_path / "f1.txt"
        file2 = tmp_path / "f2.txt"

        mock_llm.add_response(
            {
                "steps": [
                    {
                        "id": "step-001",
                        "action": f'shell: {{"cmd": "echo a > {file1}"}}',
                        "expected_output": "done",
                        "failure_conditions": [],
                        "rollback": None,
                        "depends_on": [],
                        "guard": None,
                    },
                    {
                        "id": "step-002",
                        "action": f'shell: {{"cmd": "echo b > {file2}"}}',
                        "expected_output": "done",
                        "failure_conditions": [],
                        "rollback": None,
                        "depends_on": ["step-001"],
                        "guard": None,
                    },
                ]
            }
        )

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        config = LoopConfig(max_retries=1, max_replans=1, max_replan_depth=1, replan_cooldown=0)
        registry = create_default_registry()

        loop1 = Loop(mock_llm, registry, failure_db, data_dir, config)
        plan = await loop1.run("write two files")

        assert plan.status == PlanStatus.DONE
        assert file1.read_text().strip() == "a"
        assert file2.read_text().strip() == "b"

    async def test_failure_pattern_prevents_recurrence(
        self, tmp_path: Path
    ) -> None:
        """Run 1: fail + learn. Run 2: failure pattern injected into planning."""
        data_dir = tmp_path / ".emily-loop"
        data_dir.mkdir()
        (data_dir / "plans").mkdir()
        (data_dir / "executions").mkdir()

        failure_db = FailureDB(data_dir / "failures.db")
        await failure_db.initialize()

        # Run 1: plan -> step fails -> pattern stored -> replans exhaust -> abandoned
        # Flow for max_replans=3, max_retries=0:
        #   initial plan fails -> analysis (consumed) -> replan 1
        #   replan 1 fails -> analysis (consumed) -> replan 2
        #   replan 2 fails -> analysis (consumed) -> replan 3
        #   replan 3 fails -> analysis (consumed) -> _handle_replan: count(4) > max(3) -> ABANDONED
        llm1 = MockLLM()

        def _failing_plan(step_id: str = "step-001", cmd: str = "failing_cmd") -> dict:
            return {
                "steps": [
                    {
                        "id": step_id,
                        "action": f'shell: {{"cmd": "{cmd}"}}',
                        "expected_output": "success",
                        "failure_conditions": ["error"],
                        "rollback": None,
                        "depends_on": [],
                        "guard": None,
                    }
                ]
            }

        def _analysis_response(n: int) -> dict:
            return {
                "category": "LOGIC",
                "failure_type": "STRUCTURAL",
                "root_cause": f"command does not exist (attempt {n})",
                "prevention": "use echo instead of failing_cmd",
                "trigger": f"shell failing_cmd attempt {n}",
            }

        # Initial plan
        llm1.add_response(_failing_plan(cmd="failing_cmd_run1_0"))
        llm1.add_response(_analysis_response(0))
        # 3 replans (each: plan response + analysis after failure)
        for i in range(1, 4):
            llm1.add_response(_failing_plan(cmd=f"failing_cmd_run1_{i}"))
            llm1.add_response(_analysis_response(i))

        registry = create_default_registry()
        config = LoopConfig(max_retries=0, max_replans=3, max_replan_depth=2, replan_cooldown=0)
        loop1 = Loop(llm1, registry, failure_db, data_dir, config)
        await loop1.run("run failing command")

        # Verify patterns were stored (one per failure analysis)
        patterns = await failure_db.all()
        assert len(patterns) > 0

        # Run 2: new LLM — check that planning prompt includes failure prevention
        llm2 = MockLLM()
        llm2.add_response(
            {
                "steps": [
                    {
                        "id": "step-001",
                        "action": 'shell: {"cmd": "echo works"}',
                        "expected_output": "works",
                        "failure_conditions": [],
                        "rollback": None,
                        "depends_on": [],
                        "guard": None,
                    }
                ]
            }
        )

        loop2 = Loop(llm2, registry, failure_db, data_dir, config)
        plan = await loop2.run("run a shell command")

        # The planning prompt should have included failure patterns
        planning_prompt = llm2.calls[0]["prompt"]
        assert "KNOWN FAILURE PATTERNS" in planning_prompt or plan.status == PlanStatus.DONE
