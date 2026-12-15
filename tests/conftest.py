"""Shared pytest configuration for the SDK suite.

Autouse fixture: every test runs with its cwd swapped to a tmp directory, so
anything written to a relative path (e.g. a `SqliteSession("x.db")`) lands in — and is torn down with — the tmp dir instead of littering
the project root.
"""

import pytest


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
