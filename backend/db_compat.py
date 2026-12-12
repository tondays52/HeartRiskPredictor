"""
CardioRisk AI - Unified SQLite / PostgreSQL Connection Adapter
Automatically uses PostgreSQL when DATABASE_URL starts with postgres:// or postgresql://,
falling back cleanly to local SQLite (data/cardiorisk.db) for development and tests.
"""
import os
import sqlite3
from typing import Any, Iterable, Optional, Tuple

_backend_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_backend_dir)
DB_PATH = os.path.join(_project_root, "data", "cardiorisk.db")


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()


def is_postgres() -> bool:
    url = get_database_url().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def get_db_connection(timeout: float = 5.0):
    """Open a DB-API 2.0 connection to Postgres (if configured) or SQLite."""
    url = get_database_url()
    if is_postgres():
        import psycopg2  # type: ignore

        norm_url = "postgresql://" + url.split("://", 1)[1]
        return psycopg2.connect(norm_url)

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH, timeout=timeout)


def adapt_sql(sql: str) -> str:
    """Convert '?' parameter placeholders to '%s' when executing against PostgreSQL."""
    return sql.replace("?", "%s") if is_postgres() else sql


def db_execute(
    cursor: Any,
    sql: str,
    params: Optional[Iterable[Any]] = None,
) -> Any:
    """Execute SQL with automatic placeholder adaptation."""
    adapted = adapt_sql(sql)
    if params is None:
        return cursor.execute(adapted)
    return cursor.execute(adapted, tuple(params))


def db_insert_returning_id(
    cursor: Any,
    sql: str,
    params: Tuple[Any, ...],
) -> int:
    """Insert a row and return its generated integer primary key cleanly across SQLite/Postgres."""
    if is_postgres():
        cursor.execute(adapt_sql(sql) + " RETURNING id", params)
        row = cursor.fetchone()
        return int(row[0]) if row else 0
    cursor.execute(sql, params)
    return int(cursor.lastrowid or 0)
