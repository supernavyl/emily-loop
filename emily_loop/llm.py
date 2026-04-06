# ~/emily-loop/emily_loop/llm.py
"""LLM client — protocol + Ollama/Anthropic implementations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
import yaml

T = TypeVar("T")


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, prompt: str, schema: type | None = None) -> str | Any:
        """Generate a completion. If schema is provided, parse JSON from response."""
        ...


class OllamaClient:
    """LLM client for Ollama API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        max_tokens: int,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._http = http_client or httpx.AsyncClient(timeout=120.0)

    async def complete(self, prompt: str, schema: type | None = None) -> str | Any:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": self._temperature,
                "num_predict": self._max_tokens,
            },
        }
        if schema is not None:
            payload["format"] = "json"

        resp = await self._http.post(f"{self._base_url}/api/chat", json=payload)
        resp.raise_for_status()

        text = resp.json()["message"]["content"]
        if schema is not None:
            return json.loads(text)
        return text


class AnthropicClient:
    """LLM client for Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        max_tokens: int,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._http = http_client or httpx.AsyncClient(timeout=120.0)

    async def complete(self, prompt: str, schema: type | None = None) -> str | Any:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "messages": [{"role": "user", "content": prompt}],
        }

        resp = await self._http.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers=headers,
        )
        resp.raise_for_status()

        text = resp.json()["content"][0]["text"]
        if schema is not None:
            return json.loads(text)
        return text


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load config from YAML file."""
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open() as f:
        return yaml.safe_load(f) or {}


def create_client(config: dict[str, Any]) -> LLMClient:
    """Create an LLM client from config."""
    llm_cfg = config.get("llm", {})
    backend = llm_cfg.get("backend", "ollama")

    if backend == "anthropic":
        import os

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        return AnthropicClient(
            api_key=api_key,
            model=llm_cfg.get("model", "claude-sonnet-4-6"),
            temperature=llm_cfg.get("temperature", 0.3),
            max_tokens=llm_cfg.get("max_tokens", 4096),
        )

    return OllamaClient(
        base_url=llm_cfg.get("base_url", "http://localhost:11434"),
        model=llm_cfg.get("model", "qwen3.5:27b"),
        temperature=llm_cfg.get("temperature", 0.3),
        max_tokens=llm_cfg.get("max_tokens", 4096),
    )
