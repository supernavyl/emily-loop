"""Tests for tool registry and builtin tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from emily_loop.models import StepResult
from emily_loop.tools import ToolRegistry, create_default_registry


class TestToolRegistry:
    def test_register_and_get(self) -> None:
        registry = ToolRegistry()

        async def my_tool(args: dict) -> StepResult:
            return StepResult(
                step_id="test", success=True, output="ok", error=None, duration_ms=0
            )

        registry.register("my_tool", my_tool)

        assert registry.get("my_tool") is my_tool
        assert "my_tool" in registry.list_tools()

    def test_get_unknown_tool_returns_none(self) -> None:
        registry = ToolRegistry()

        assert registry.get("nonexistent") is None

    def test_list_tools_returns_names(self) -> None:
        registry = ToolRegistry()

        async def t1(args: dict) -> StepResult:
            return StepResult("", True, "", None, 0)

        async def t2(args: dict) -> StepResult:
            return StepResult("", True, "", None, 0)

        registry.register("alpha", t1)
        registry.register("beta", t2)

        assert sorted(registry.list_tools()) == ["alpha", "beta"]


class TestShellTool:
    async def test_echo_returns_output(self) -> None:
        registry = create_default_registry()
        shell = registry.get("shell")
        assert shell is not None

        result = await shell({"cmd": "echo hello"})

        assert result.success is True
        assert result.output.strip() == "hello"
        assert result.error is None

    async def test_failing_command_returns_error(self) -> None:
        registry = create_default_registry()
        shell = registry.get("shell")
        assert shell is not None

        result = await shell({"cmd": "false"})

        assert result.success is False

    async def test_shell_captures_stderr(self) -> None:
        registry = create_default_registry()
        shell = registry.get("shell")
        assert shell is not None

        result = await shell({"cmd": "echo error >&2 && false"})

        assert result.success is False
        assert "error" in (result.error or "")


class TestReadFileTool:
    async def test_read_existing_file(self, tmp_path: Path) -> None:
        test_file = tmp_path / "test.txt"
        test_file.write_text("file content here")

        registry = create_default_registry()
        read_file = registry.get("read_file")
        assert read_file is not None

        result = await read_file({"path": str(test_file)})

        assert result.success is True
        assert result.output == "file content here"

    async def test_read_nonexistent_file(self) -> None:
        registry = create_default_registry()
        read_file = registry.get("read_file")
        assert read_file is not None

        result = await read_file({"path": "/tmp/does_not_exist_abc123.txt"})

        assert result.success is False


class TestWriteFileTool:
    async def test_write_creates_file(self, tmp_path: Path) -> None:
        target = tmp_path / "output.txt"

        registry = create_default_registry()
        write_file = registry.get("write_file")
        assert write_file is not None

        result = await write_file({"path": str(target), "content": "written!"})

        assert result.success is True
        assert target.read_text() == "written!"

    async def test_write_creates_parent_dirs(self, tmp_path: Path) -> None:
        target = tmp_path / "deep" / "nested" / "file.txt"

        registry = create_default_registry()
        write_file = registry.get("write_file")
        assert write_file is not None

        result = await write_file({"path": str(target), "content": "deep"})

        assert result.success is True
        assert target.read_text() == "deep"


class TestDefaultRegistry:
    def test_has_all_builtin_tools(self) -> None:
        registry = create_default_registry()
        expected = {"shell", "python", "read_file", "write_file"}

        assert expected.issubset(set(registry.list_tools()))
