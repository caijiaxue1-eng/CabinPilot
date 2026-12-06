"""Factory for CabinPilot's cross-thread long-term memory Store.

The default backend is LangGraph's persistent ``SqliteStore``.  It stores
user preferences in a dedicated SQLite database, separate from the
thread-scoped SQLite checkpointer used by the graph.

Set ``CABINPILOT_STORE_BACKEND=memory`` only for disposable experiments.  The
in-memory backend does not survive a Python process restart.
"""

from __future__ import annotations

import atexit
import logging
import os
import sqlite3
from pathlib import Path
from threading import Lock

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

logger = logging.getLogger(__name__)

# app/memory/store.py -> app/ -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_store: BaseStore | None = None
_store_connection: sqlite3.Connection | None = None
_store_lock = Lock()


def _resolve_memory_db_path() -> Path:
    """Resolve the long-term memory database path relative to the project."""
    configured_path = Path(
        os.getenv("CABINPILOT_MEMORY_DB") or "data/cabinpilot_memory.sqlite"
    )
    db_path = (
        configured_path
        if configured_path.is_absolute()
        else PROJECT_ROOT / configured_path
    )
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def _create_sqlite_store() -> tuple[BaseStore, sqlite3.Connection]:
    """Create and initialize LangGraph's official SQLite-backed Store.

    ``SqliteStore`` is provided by the ``langgraph-checkpoint-sqlite`` package.
    Autocommit is enabled because the Store manages its own transactions.
    WAL mode improves local read/write coexistence for the single-process demo.
    """
    # Import lazily so the optional InMemoryStore backend does not open a DB.
    from langgraph.store.sqlite import SqliteStore

    db_path = _resolve_memory_db_path()
    connection = sqlite3.connect(
        str(db_path),
        timeout=5.0,
        check_same_thread=False,
        isolation_level=None,
    )

    try:
        # Keep brief lock contention from failing immediately and allow readers
        # while a writer is committing a preference update.
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")

        store = SqliteStore(connection)
        # Creates the Store's tables and applies any pending schema migrations.
        store.setup()
    except Exception:
        connection.close()
        raise

    logger.info("SQLite long-term memory Store: %s", db_path)
    return store, connection


def get_memory_store() -> BaseStore:
    """Return the process-wide Store shared by all graph runs."""
    global _store, _store_connection

    with _store_lock:
        if _store is not None:
            return _store

        backend = os.getenv("CABINPILOT_STORE_BACKEND", "sqlite").strip().lower()

        if backend == "memory":
            logger.warning(
                "Using InMemoryStore: memories are shared across threads in this "
                "process but are lost when the process exits."
            )
            _store = InMemoryStore()
            return _store

        if backend == "sqlite":
            _store, _store_connection = _create_sqlite_store()
            atexit.register(close_memory_store)
            return _store

        raise ValueError(
            "CABINPILOT_STORE_BACKEND must be either 'sqlite' or 'memory'."
        )


def close_memory_store() -> None:
    """Close the SQLite Store connection during application shutdown."""
    global _store, _store_connection

    with _store_lock:
        if _store_connection is not None:
            _store_connection.close()
            _store_connection = None
        _store = None
