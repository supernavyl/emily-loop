# ~/emily-loop/emily_loop/__main__.py
"""CLI entry point for emily-loop."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import yaml

from emily_loop.checkpoint import CheckpointManager
from emily_loop.failures import FailureDB
from emily_loop.llm import create_client
from emily_loop.loop import Loop, LoopConfig
from emily_loop.models import PlanStatus, StepStatus
from emily_loop.tools import create_default_registry


def _load_config(config_path: Path) -> dict:
    if config_path.exists():
        with config_path.open() as f:
            return yaml.safe_load(f) or {}
    return {}


async def _cmd_run(args: argparse.Namespace) -> None:
    config = _load_config(Path(args.config))
    data_dir = Path(args.data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)

    limits = config.get("limits", {})
    loop_config = LoopConfig(
        max_retries=limits.get("max_retries", 2),
        max_replans=limits.get("max_replans", 3),
        max_replan_depth=limits.get("max_replan_depth", 2),
        replan_cooldown=limits.get("replan_cooldown_seconds", 30),
    )

    llm = create_client(config)
    tools = create_default_registry()
    failure_db = FailureDB(data_dir / "failures.db")
    await failure_db.initialize()

    loop = Loop(llm, tools, failure_db, data_dir, loop_config)
    plan = await loop.run(args.goal)

    if plan.status == PlanStatus.DONE:
        print(f"Goal completed: {plan.goal}")
        print(f"Steps: {len(plan.steps)} | Version: {plan.version}")
    else:
        print(f"Goal abandoned: {plan.goal}")
        print(f"Replans exhausted after version {plan.version}")
        sys.exit(1)


async def _cmd_status(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    mgr = CheckpointManager(data_dir)
    plans = await mgr.find_incomplete_plans()

    if not plans:
        print("No active plans.")
        return

    for plan in plans:
        done = sum(1 for s in plan.steps if s.status == StepStatus.DONE)
        print(f"[v{plan.version}] {plan.goal}")
        print(f"  Progress: {done}/{len(plan.steps)} steps")
        if plan.checkpoint:
            print(f"  Checkpoint: {plan.checkpoint}")


async def _cmd_failures(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir).expanduser()
    db = FailureDB(data_dir / "failures.db")
    await db.initialize()
    patterns = await db.all()

    if not patterns:
        print("No failure patterns recorded.")
        return

    for p in patterns:
        print(f"[{p.id}] {p.category.value}/{p.failure_type.value} (severity {p.severity}, seen {p.occurrences}x)")
        print(f"  Trigger: {p.trigger}")
        print(f"  Prevention: {p.prevention}")
        print()


async def _cmd_resume(args: argparse.Namespace) -> None:
    config = _load_config(Path(args.config))
    data_dir = Path(args.data_dir).expanduser()

    mgr = CheckpointManager(data_dir)
    plans = await mgr.find_incomplete_plans()

    if not plans:
        print("No plans to resume.")
        return

    limits = config.get("limits", {})
    loop_config = LoopConfig(
        max_retries=limits.get("max_retries", 2),
        max_replans=limits.get("max_replans", 3),
        max_replan_depth=limits.get("max_replan_depth", 2),
        replan_cooldown=limits.get("replan_cooldown_seconds", 30),
    )

    llm = create_client(config)
    tools = create_default_registry()
    failure_db = FailureDB(data_dir / "failures.db")
    await failure_db.initialize()

    for plan in plans:
        print(f"Resuming: {plan.goal}")
        loop = Loop(llm, tools, failure_db, data_dir, loop_config)
        result = await loop.run(plan.goal)
        status = "DONE" if result.status == PlanStatus.DONE else "ABANDONED"
        print(f"  Result: {status}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="emily-loop", description="AGI kernel — plan, execute, learn")

    subs = parser.add_subparsers(dest="command")

    run_p = subs.add_parser("run", help="Execute a goal")
    run_p.add_argument("goal", help="Goal description")
    run_p.add_argument("--data-dir", default="~/.emily-loop", help="Data directory")
    run_p.add_argument("--config", default="config.yaml", help="Path to config YAML")

    status_p = subs.add_parser("status", help="Show active plans")
    status_p.add_argument("--data-dir", default="~/.emily-loop", help="Data directory")

    failures_p = subs.add_parser("failures", help="List failure patterns")
    failures_p.add_argument("--data-dir", default="~/.emily-loop", help="Data directory")

    resume_p = subs.add_parser("resume", help="Resume interrupted plans")
    resume_p.add_argument("--data-dir", default="~/.emily-loop", help="Data directory")
    resume_p.add_argument("--config", default="config.yaml", help="Path to config YAML")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    cmd_map = {
        "run": _cmd_run,
        "status": _cmd_status,
        "failures": _cmd_failures,
        "resume": _cmd_resume,
    }

    asyncio.run(cmd_map[args.command](args))


if __name__ == "__main__":
    main()
