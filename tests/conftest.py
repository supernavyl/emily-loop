"""Shared test fixtures for emily-loop."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest


class MockLLM:
    """Mock LLM client that returns pre-canned responses."""

    def __init__(self, responses: list[str | dict[str, Any]] | None = None) -> None:
        self._responses: list[str | dict[str, Any]] = responses or []
        self._call_index = 0
        self.calls: list[dict[str, Any]] = []

    def add_response(self, response: str | dict[str, Any]) -> None:
        self._responses.append(response)

    async def complete(
        self, prompt: str, schema: type | None = None
    ) -> str | dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema})
        if self._call_index >= len(self._responses):
            msg = f"MockLLM exhausted: {self._call_index} calls but only {len(self._responses)} responses"
            raise RuntimeError(msg)
        response = self._responses[self._call_index]
        self._call_index += 1
        if schema is not None and isinstance(response, dict):
            return response
        if isinstance(response, dict):
            return json.dumps(response)
        return response


@pytest.fixture
def mock_llm() -> MockLLM:
    return MockLLM()


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / ".emily-loop"
    data_dir.mkdir()
    (data_dir / "plans").mkdir()
    (data_dir / "executions").mkdir()
    return data_dir
