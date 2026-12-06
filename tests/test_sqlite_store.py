"""Tests for persistent long-term memory backed by LangGraph SqliteStore."""

import sqlite3
import subprocess
import sys
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

from app.memory.models import ClimateMemoryDecision
from app.memory.service import (
    get_climate_preference,
    save_climate_preference,
)


def _open_store(db_path):
    """Open a file-backed Store and initialize its schema."""
    connection = sqlite3.connect(
        str(db_path),
        timeout=5.0,
        check_same_thread=False,
        isolation_level=None,
    )
    connection.execute("PRAGMA busy_timeout = 5000")
    store = SqliteStore(connection)
    store.setup()
    return store, connection


def test_preference_survives_store_reopen(tmp_path) -> None:
    """A preference must still be available after the DB connection is reopened."""
    db_path = tmp_path / "long_term_memory.sqlite"

    first_store, first_connection = _open_store(db_path)
    try:
        decision = ClimateMemoryDecision(
            should_save=True,
            temperature_c=24,
            evidence="我习惯把空调设置为24度",
            reason="用户明确表达长期偏好",
        )
        save_climate_preference(first_store, "user-a", decision)
    finally:
        first_connection.close()

    # A new Store instance simulates a fresh application process connecting to
    # the same persistent database file.
    reopened_store, reopened_connection = _open_store(db_path)
    try:
        preference = get_climate_preference(reopened_store, "user-a")
        assert preference is not None
        assert preference.temperature_c == 24
        assert preference.evidence == "我习惯把空调设置为24度"
    finally:
        reopened_connection.close()


def test_sqlite_store_keeps_users_isolated(tmp_path) -> None:
    """A preference saved for one user must not be visible to another user."""
    db_path = tmp_path / "long_term_memory.sqlite"
    store, connection = _open_store(db_path)

    try:
        decision = ClimateMemoryDecision(
            should_save=True,
            temperature_c=24,
            evidence="我习惯把空调设置为24度",
        )
        save_climate_preference(store, "user-a", decision)

        assert get_climate_preference(store, "user-a") is not None
        assert get_climate_preference(store, "user-b") is None
    finally:
        connection.close()


def test_preference_survives_a_new_python_process(tmp_path) -> None:
    """A separate interpreter process can read the saved long-term memory."""
    db_path = tmp_path / "long_term_memory.sqlite"
    store, connection = _open_store(db_path)

    try:
        decision = ClimateMemoryDecision(
            should_save=True,
            temperature_c=24,
            evidence="我习惯把空调设置为24度",
        )
        save_climate_preference(store, "user-a", decision)
    finally:
        connection.close()

    # A subprocess gives this test a fresh Python interpreter, which is closer
    # to closing CabinPilot and starting it again than reopening a connection.
    project_root = Path(__file__).resolve().parents[1]
    verification_script = """
import sqlite3
import sys
from langgraph.store.sqlite import SqliteStore
from app.memory.service import get_climate_preference

connection = sqlite3.connect(
    sys.argv[1], check_same_thread=False, isolation_level=None
)
try:
    store = SqliteStore(connection)
    store.setup()
    preference = get_climate_preference(store, "user-a")
    assert preference is not None
    assert preference.temperature_c == 24
    print("persistent-memory-ok")
finally:
    connection.close()
"""
    result = subprocess.run(
        [sys.executable, "-c", verification_script, str(db_path)],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "persistent-memory-ok" in result.stdout
