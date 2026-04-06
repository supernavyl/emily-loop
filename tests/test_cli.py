# ~/emily-loop/tests/test_cli.py
"""Tests for the CLI entry point."""

from __future__ import annotations

import subprocess
import sys


def test_cli_help_runs() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "emily_loop", "--help"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "emily-loop" in result.stdout.lower() or "usage" in result.stdout.lower()


def test_cli_status_with_no_data(tmp_path: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "emily_loop", "status", "--data-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "no" in result.stdout.lower() or "0" in result.stdout


def test_cli_failures_with_no_data(tmp_path: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "emily_loop", "failures", "--data-dir", str(tmp_path)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
