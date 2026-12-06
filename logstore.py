"""Request log in SQLite. Only metadata is kept, never the document text."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

DEFAULT_DB = Path(os.environ.get("DOC_API_DB", Path(__file__).parent / "requests.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    uncertain INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    latency_ms REAL NOT NULL
);
"""


@contextmanager
def _connect(db: Path | str) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init(db: Path | str = DEFAULT_DB) -> None:
    with _connect(db) as conn:
        conn.execute(_SCHEMA)


def log_request(label: str, confidence: float, uncertain: bool, chars: int, latency_ms: float,
                db: Path | str = DEFAULT_DB) -> None:
    init(db)
    with _connect(db) as conn:
        conn.execute(
            "INSERT INTO requests (created_at, label, confidence, uncertain, chars, latency_ms) VALUES (?,?,?,?,?,?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), label, float(confidence),
             int(uncertain), int(chars), float(latency_ms)),
        )


def load(db: Path | str = DEFAULT_DB, limit: int | None = None) -> pd.DataFrame:
    """Requests in the order they arrived. With a limit, the most recent ones."""
    init(db)
    with _connect(db) as conn:
        df = pd.read_sql_query("SELECT * FROM requests ORDER BY id", conn)
    return df.tail(limit).reset_index(drop=True) if limit else df


def summary(db: Path | str = DEFAULT_DB) -> dict:
    """Headline numbers for the dashboard and the /stats endpoint."""
    df = load(db)
    if df.empty:
        return {"requests": 0, "avg_confidence": None, "uncertain_rate": None,
                "latency_p50_ms": None, "latency_p95_ms": None, "by_label": {}}
    return {
        "requests": int(len(df)),
        "avg_confidence": round(float(df["confidence"].mean()), 3),
        "uncertain_rate": round(float(df["uncertain"].mean()), 3),
        "latency_p50_ms": round(float(df["latency_ms"].quantile(0.5)), 1),
        "latency_p95_ms": round(float(df["latency_ms"].quantile(0.95)), 1),
        "by_label": {k: int(v) for k, v in df["label"].value_counts().items()},
    }


def clear(db: Path | str = DEFAULT_DB) -> None:
    init(db)
    with _connect(db) as conn:
        conn.execute("DELETE FROM requests")
