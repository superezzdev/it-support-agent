import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def _connect() -> sqlite3.Connection:
    db_path = Path(settings.audit_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=10.0)
    con.execute("PRAGMA journal_mode=WAL;")
    return con


def init_db() -> None:
    with closing(_connect()) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS query_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                source_used TEXT NOT NULL,
                trace_json TEXT NOT NULL
            )"""
        )
        con.commit()


def write_audit(question: str, source_used: str, trace: list[str]) -> None:
    try:
        with closing(_connect()) as con:
            con.execute(
                "INSERT INTO query_audit(created_at, question, source_used, trace_json) VALUES (?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), question, source_used, json.dumps(trace)),
            )
            con.commit()
    except sqlite3.Error:
        logger.exception("Failed to write audit record")
