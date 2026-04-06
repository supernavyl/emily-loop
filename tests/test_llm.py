# ~/emily-loop/tests/test_llm.py
"""Tests for LLM client implementations."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from emily_loop.llm import AnthropicClient, OllamaClient, load_config


@pytest.fixture
def ollama_success_response() -> dict[str, Any]:
    return {"message": {"content": json.dumps({"answer": 42})}}


@pytest.fixture
def anthropic_success_response() -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps({"answer": 42})}],
        "stop_reason": "end_turn",
    }


class TestOllamaClient:
    async def test_complete_returns_text(
        self, ollama_success_response: dict[str, Any]
    ) -> None:
        transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json=ollama_success_response)
        )
        client = OllamaClient(
            base_url="http://localhost:11434",
            model="qwen3.5:27b",
            temperature=0.3,
            max_tokens=4096,
            http_client=httpx.AsyncClient(transport=transport),
        )

        result = await client.complete("What is 6 * 7?")

        assert '"answer": 42' in result

    async def test_complete_with_schema_returns_dict(
        self, ollama_success_response: dict[str, Any]
    ) -> None:
        transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json=ollama_success_response)
        )
        client = OllamaClient(
            base_url="http://localhost:11434",
            model="qwen3.5:27b",
            temperature=0.3,
            max_tokens=4096,
            http_client=httpx.AsyncClient(transport=transport),
        )

        result = await client.complete("What is 6 * 7?", schema=dict)

        assert isinstance(result, dict)
        assert result["answer"] == 42

    async def test_complete_raises_on_http_error(self) -> None:
        transport = httpx.MockTransport(
            lambda req: httpx.Response(500, text="Internal Server Error")
        )
        client = OllamaClient(
            base_url="http://localhost:11434",
            model="test",
            temperature=0.3,
            max_tokens=4096,
            http_client=httpx.AsyncClient(transport=transport),
        )

        with pytest.raises(httpx.HTTPStatusError):
            await client.complete("test")


class TestAnthropicClient:
    async def test_complete_returns_text(
        self, anthropic_success_response: dict[str, Any]
    ) -> None:
        transport = httpx.MockTransport(
            lambda req: httpx.Response(200, json=anthropic_success_response)
        )
        client = AnthropicClient(
            api_key="test-key",
            model="claude-sonnet-4-6",
            temperature=0.3,
            max_tokens=4096,
            http_client=httpx.AsyncClient(transport=transport),
        )

        result = await client.complete("What is 6 * 7?")

        assert '"answer": 42' in result

    async def test_complete_sends_correct_headers(
        self, anthropic_success_response: dict[str, Any]
    ) -> None:
        captured_request: httpx.Request | None = None

        def capture_handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_request
            captured_request = request
            return httpx.Response(200, json=anthropic_success_response)

        transport = httpx.MockTransport(capture_handler)
        client = AnthropicClient(
            api_key="test-key-123",
            model="claude-sonnet-4-6",
            temperature=0.3,
            max_tokens=4096,
            http_client=httpx.AsyncClient(transport=transport),
        )

        await client.complete("test")

        assert captured_request is not None
        assert captured_request.headers["x-api-key"] == "test-key-123"
        assert captured_request.headers["anthropic-version"] == "2023-06-01"
