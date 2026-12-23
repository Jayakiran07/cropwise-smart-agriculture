from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS prediction_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_type TEXT NOT NULL,
        crop_name TEXT,
        input_data TEXT NOT NULL,
        prediction_result TEXT NOT NULL,
        confidence_or_metrics TEXT,
        created_at TEXT NOT NULL
    )""")
    db.commit()
    return db


def save(db: sqlite3.Connection, prediction_type: str, crop_name: str | None, inputs: dict, result: dict, metrics: dict | None = None) -> None:
    db.execute("""INSERT INTO prediction_history (prediction_type, crop_name, input_data, prediction_result, confidence_or_metrics, created_at) VALUES (?, ?, ?, ?, ?, ?)""", (prediction_type, crop_name, json.dumps(inputs), json.dumps(result), json.dumps(metrics or {}), datetime.now(timezone.utc).isoformat()))
    db.commit()


def recent(db: sqlite3.Connection, limit: int = 10) -> list[dict]:
    rows = db.execute("SELECT prediction_type, crop_name, prediction_result, confidence_or_metrics, created_at FROM prediction_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(row), "prediction_result": json.loads(row["prediction_result"]), "confidence_or_metrics": json.loads(row["confidence_or_metrics"] or "{}")} for row in rows]
