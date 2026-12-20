"""Prediction history with privacy safeguards for HemoScan.

Stores a minimal, append-only record of each prediction in a local SQLite
database. Privacy is by design:

  * No patient identifiers (name, ID, DOB, etc.) are ever stored.
  * Image bytes are never stored — only the filename (not the full path).
  * The full image path is stored as a salted SHA-256 hash (one-way, cannot
    be reversed to recover the path).
  * No clinical notes or free-text patient data are stored.
  * Records can be deleted individually or cleared in bulk, and old records
    are purged automatically by a configurable retention window.

All records live under ``models/history/prediction_history.db`` — nothing is
written to ``data/raw/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HISTORY_DIR = PROJECT_ROOT / "models" / "history"
HISTORY_DB_PATH = HISTORY_DIR / "prediction_history.db"

# Default retention: keep records for 90 days, then purge automatically.
DEFAULT_RETENTION_DAYS = 90
# Hard cap on total records to prevent unbounded growth.
MAX_RECORDS = 10_000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_image_path(path: str | Path, salt: str = "hemoscan-prediction-history") -> str:
    """One-way salted SHA-256 of an image path. Cannot be reversed."""
    h = hashlib.sha256()
    h.update(salt.encode("utf-8"))
    h.update(b"\x00")
    h.update(str(path).encode("utf-8"))
    return h.hexdigest()


@dataclass
class PredictionRecord:
    """A single prediction history record (privacy-safe)."""

    id: Optional[int] = None
    timestamp: str = field(default_factory=_now_iso)
    image_name: str = ""          # filename only, e.g. "Snap1_043 (1).jpg"
    image_path_hash: str = ""     # salted SHA-256 of full path (one-way)
    label: str = ""
    probability_all: float = 0.0
    probability_normal: float = 0.0
    confidence: float = 0.0
    model_version: Optional[str] = None  # model version id used for this prediction
    gradcam_path: Optional[str] = None   # path to Grad-CAM overlay (optional)
    pdf_path: Optional[str] = None       # path to generated PDF report (optional)
    source: str = "app"          # "app" | "cli" | "cli-batch"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "PredictionRecord":
        return cls(
            id=row["id"],
            timestamp=row["timestamp"],
            image_name=row["image_name"],
            image_path_hash=row["image_path_hash"],
            label=row["label"],
            probability_all=row["probability_all"],
            probability_normal=row["probability_normal"],
            confidence=row["confidence"],
            model_version=row["model_version"],
            gradcam_path=row["gradcam_path"],
            pdf_path=row["pdf_path"],
            source=row["source"],
        )


def _connect() -> sqlite3.Connection:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(HISTORY_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            image_name TEXT NOT NULL,
            image_path_hash TEXT NOT NULL,
            label TEXT NOT NULL,
            probability_all REAL NOT NULL,
            probability_normal REAL NOT NULL,
            confidence REAL NOT NULL,
            model_version TEXT,
            gradcam_path TEXT,
            pdf_path TEXT,
            source TEXT NOT NULL DEFAULT 'app'
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_history_timestamp "
        "ON prediction_history(timestamp DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_history_label "
        "ON prediction_history(label)"
    )
    conn.commit()


def record_prediction(
    *,
    image_path: str | Path,
    label: str,
    probability_all: float,
    probability_normal: float,
    confidence: float,
    model_version: Optional[str] = None,
    gradcam_path: Optional[str] = None,
    pdf_path: Optional[str] = None,
    source: str = "app",
) -> int:
    """Record a prediction in the history database.

    Returns the new record id.
    """
    image_path = Path(image_path)
    record = PredictionRecord(
        image_name=image_path.name,
        image_path_hash=hash_image_path(image_path),
        label=label,
        probability_all=float(probability_all),
        probability_normal=float(probability_normal),
        confidence=float(confidence),
        model_version=model_version,
        gradcam_path=str(gradcam_path) if gradcam_path else None,
        pdf_path=str(pdf_path) if pdf_path else None,
        source=source,
    )
    conn = _connect()
    try:
        _init_db(conn)
        cur = conn.execute(
            """
            INSERT INTO prediction_history
            (timestamp, image_name, image_path_hash, label, probability_all,
             probability_normal, confidence, model_version, gradcam_path,
             pdf_path, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.timestamp,
                record.image_name,
                record.image_path_hash,
                record.label,
                record.probability_all,
                record.probability_normal,
                record.confidence,
                record.model_version,
                record.gradcam_path,
                record.pdf_path,
                record.source,
            ),
        )
        record_id = cur.lastrowid
        conn.commit()
    finally:
        conn.close()

    # Enforce a hard cap: delete oldest records if we exceed MAX_RECORDS.
    _enforce_cap()
    return int(record_id)


def _enforce_cap() -> None:
    """Delete oldest records if total exceeds MAX_RECORDS."""
    conn = _connect()
    try:
        _init_db(conn)
        count = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        if count > MAX_RECORDS:
            excess = count - MAX_RECORDS
            conn.execute(
                "DELETE FROM prediction_history WHERE id IN "
                "(SELECT id FROM prediction_history ORDER BY timestamp ASC LIMIT ?)",
                (excess,),
            )
            conn.commit()
    finally:
        conn.close()


def list_history(limit: int = 100, offset: int = 0) -> list[PredictionRecord]:
    """Return history records newest first."""
    conn = _connect()
    try:
        _init_db(conn)
        rows = conn.execute(
            """
            SELECT * FROM prediction_history
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
        return [PredictionRecord.from_row(r) for r in rows]
    finally:
        conn.close()


def get_record(record_id: int) -> Optional[PredictionRecord]:
    """Return a single record by id, or None."""
    conn = _connect()
    try:
        _init_db(conn)
        row = conn.execute(
            "SELECT * FROM prediction_history WHERE id = ?", (record_id,)
        ).fetchone()
        return PredictionRecord.from_row(row) if row is not None else None
    finally:
        conn.close()


def delete_record(record_id: int) -> bool:
    """Delete a single history record by id. Returns True if deleted."""
    conn = _connect()
    try:
        _init_db(conn)
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE id = ?", (record_id,)
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_history() -> int:
    """Delete all history records. Returns the number deleted."""
    conn = _connect()
    try:
        _init_db(conn)
        cur = conn.execute("DELETE FROM prediction_history")
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def purge_old_records(retention_days: int = DEFAULT_RETENTION_DAYS) -> int:
    """Delete records older than ``retention_days``. Returns number deleted."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
    conn = _connect()
    try:
        _init_db(conn)
        cur = conn.execute(
            "DELETE FROM prediction_history WHERE timestamp < ?", (cutoff,)
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def get_history_stats() -> dict:
    """Return aggregate statistics about stored history (no PII)."""
    conn = _connect()
    try:
        _init_db(conn)
        total = conn.execute("SELECT COUNT(*) FROM prediction_history").fetchone()[0]
        n_all = conn.execute(
            "SELECT COUNT(*) FROM prediction_history WHERE label = 'ALL'"
        ).fetchone()[0]
        n_normal = conn.execute(
            "SELECT COUNT(*) FROM prediction_history WHERE label = 'Normal'"
        ).fetchone()[0]
        oldest = conn.execute(
            "SELECT MIN(timestamp) FROM prediction_history"
        ).fetchone()[0]
        newest = conn.execute(
            "SELECT MAX(timestamp) FROM prediction_history"
        ).fetchone()[0]
        return {
            "total": total,
            "all_count": n_all,
            "normal_count": n_normal,
            "oldest": oldest,
            "newest": newest,
            "db_path": str(HISTORY_DB_PATH),
        }
    finally:
        conn.close()
