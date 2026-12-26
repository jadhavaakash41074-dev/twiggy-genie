"""Test isolation fixtures for Twiggy Genie backend tests."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from app import database


class _EmptyAsyncSessionCtx:
    """Fast no-op async DB session returning empty query results."""

    async def __aenter__(self) -> _EmptyAsyncSessionCtx:
        return self

    async def __aexit__(self, *args) -> bool:
        return False

    async def execute(self, stmt):
        return SimpleNamespace(
            all=lambda: [],
            first=lambda: None,
            scalar_one_or_none=lambda: None,
            scalars=lambda: SimpleNamespace(all=lambda: []),
        )

    async def get(self, model, pk):
        return None


@pytest.fixture(autouse=True)
def _block_real_db_connections(monkeypatch: pytest.MonkeyPatch):
    """Fail loudly if any test attempts to open a real Postgres connection.

    Set ALLOW_REAL_DB_TESTS=1 to opt out intentionally.
    """
    if os.environ.get("ALLOW_REAL_DB_TESTS") == "1":
        return

    def _forbid_connect(*args, **kwargs):
        raise AssertionError(
            "Real DB connection attempted during unit tests. "
            "Mock AsyncSessionLocal or override get_db."
        )

    monkeypatch.setattr(database, "AsyncSessionLocal", _forbid_connect)
    monkeypatch.setattr(database.engine.sync_engine.pool, "_creator", _forbid_connect)


@pytest.fixture
def empty_session_factory():
    return lambda: _EmptyAsyncSessionCtx()
