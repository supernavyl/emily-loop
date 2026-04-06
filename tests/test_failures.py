"""Tests for failure pattern database."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from emily_loop.failures import FailureDB
from emily_loop.models import FailureCategory, FailurePattern, FailureType


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "failures.db"


@pytest.fixture
async def failure_db(db_path: Path) -> FailureDB:
    db = FailureDB(db_path)
    await db.initialize()
    return db


def _make_pattern(
    id: str = "fail-001",
    trigger: str = "pip install",
    category: FailureCategory = FailureCategory.LOGIC,
    prevention: str = "pin versions",
) -> FailurePattern:
    now = datetime.now(tz=timezone.utc)
    return FailurePattern(
        id=id,
        trigger=trigger,
        category=category,
        failure_type=FailureType.STRUCTURAL,
        what_happened="it broke",
        root_cause="dependency conflict",
        prevention=prevention,
        severity=3,
        occurrences=1,
        first_seen=now,
        last_seen=now,
        step_context="package installation",
    )


class TestFailureDB:
    async def test_store_and_retrieve(self, failure_db: FailureDB) -> None:
        pattern = _make_pattern()

        await failure_db.store(pattern)
        results = await failure_db.query("pip install")

        assert len(results) == 1
        assert results[0].id == "fail-001"
        assert results[0].prevention == "pin versions"

    async def test_query_returns_empty_on_no_match(
        self, failure_db: FailureDB
    ) -> None:
        pattern = _make_pattern(trigger="pip install numpy")
        await failure_db.store(pattern)

        results = await failure_db.query("docker compose up")

        assert len(results) == 0

    async def test_increment_occurrences(self, failure_db: FailureDB) -> None:
        pattern = _make_pattern()
        await failure_db.store(pattern)

        await failure_db.increment_occurrence("fail-001")
        results = await failure_db.query("pip install")

        assert results[0].occurrences == 2

    async def test_store_multiple_patterns(self, failure_db: FailureDB) -> None:
        await failure_db.store(_make_pattern(id="fail-001", trigger="pip install"))
        await failure_db.store(
            _make_pattern(id="fail-002", trigger="docker build timeout")
        )

        pip_results = await failure_db.query("pip install")
        docker_results = await failure_db.query("docker build")

        assert len(pip_results) == 1
        assert len(docker_results) == 1

    async def test_get_next_id(self, failure_db: FailureDB) -> None:
        next_id = await failure_db.get_next_id()
        assert next_id == "fail-0001"

        await failure_db.store(_make_pattern(id="fail-0001"))

        next_id = await failure_db.get_next_id()
        assert next_id == "fail-0002"

    async def test_all_patterns(self, failure_db: FailureDB) -> None:
        await failure_db.store(_make_pattern(id="fail-001"))
        await failure_db.store(_make_pattern(id="fail-002", trigger="docker"))

        all_patterns = await failure_db.all()

        assert len(all_patterns) == 2
