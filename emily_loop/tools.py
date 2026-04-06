"""Tool registry and builtin tools."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from emily_loop.models import StepResult

ToolFn = Callable[[dict[str, Any]], Coroutine[Any, Any, StepResult]]


class ToolRegistry:
    """Registry of named tool functions."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolFn] = {}

    def register(self, name: str, fn: ToolFn) -> None:
        """Register a tool function under the given name."""
        self._tools[name] = fn

    def get(self, name: str) -> ToolFn | None:
        """Return the tool function for the given name, or None if not found."""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """Return a list of all registered tool names."""
        return list(self._tools.keys())


async def _shell_tool(args: dict[str, Any]) -> StepResult:
    """Run a shell command and capture stdout/stderr."""
    cmd = args.get("cmd", "")
    start = time.monotonic()
    proc = await asyncio.create_subprocess_shell(
        cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    duration = (time.monotonic() - start) * 1000

    success = proc.returncode == 0
    return StepResult(
        step_id="",
        success=success,
        output=stdout.decode(errors="replace"),
        error=stderr.decode(errors="replace") if not success else None,
        duration_ms=duration,
    )


async def _python_tool(args: dict[str, Any]) -> StepResult:
    """Execute Python code in a subprocess."""
    code = args.get("code", "")
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        "python3",
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    duration = (time.monotonic() - start) * 1000

    success = proc.returncode == 0
    return StepResult(
        step_id="",
        success=success,
        output=stdout.decode(errors="replace"),
        error=stderr.decode(errors="replace") if not success else None,
        duration_ms=duration,
    )


async def _read_file_tool(args: dict[str, Any]) -> StepResult:
    """Read a file's contents and return them as output."""
    path = Path(args.get("path", ""))
    start = time.monotonic()
    try:
        content = await asyncio.to_thread(path.read_text)
        duration = (time.monotonic() - start) * 1000
        return StepResult("", True, content, None, duration)
    except (OSError, ValueError) as e:
        duration = (time.monotonic() - start) * 1000
        return StepResult("", False, "", str(e), duration)


async def _write_file_tool(args: dict[str, Any]) -> StepResult:
    """Write content to a file, creating parent directories as needed."""
    path = Path(args.get("path", ""))
    content = args.get("content", "")
    start = time.monotonic()
    try:
        await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_text, content)
        duration = (time.monotonic() - start) * 1000
        return StepResult("", True, f"Wrote {len(content)} bytes to {path}", None, duration)
    except OSError as e:
        duration = (time.monotonic() - start) * 1000
        return StepResult("", False, "", str(e), duration)


def create_default_registry() -> ToolRegistry:
    """Create a ToolRegistry pre-populated with all builtin tools."""
    registry = ToolRegistry()
    registry.register("shell", _shell_tool)
    registry.register("python", _python_tool)
    registry.register("read_file", _read_file_tool)
    registry.register("write_file", _write_file_tool)
    return registry
