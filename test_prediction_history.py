"""Separate test for prediction history with privacy safeguards."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from hemoscan.prediction_history import (
    record_prediction,
    list_history,
    get_record,
    delete_record,
    clear_history,
    purge_old_records,
    get_history_stats,
    hash_image_path,
    HISTORY_DB_PATH,
)


def test_history_privacy_and_crud():
    # Use a temp db to avoid polluting the real history during this test.
    import hemoscan.prediction_history as ph
    orig_db = ph.HISTORY_DB_PATH
    tmp_db = Path("/tmp/hemoscan_test_history.db")
    if tmp_db.exists():
        tmp_db.unlink()
    ph.HISTORY_DB_PATH = tmp_db

    try:
        # 1. Record predictions (two images, one ALL one Normal).
        rid1 = record_prediction(
            image_path=Path("D:/archive/Blood cell Cancer [ALL]/[Malignant] early Pre-B/sample.jpg"),
            label="ALL",
            probability_all=0.92,
            probability_normal=0.08,
            confidence=0.92,
            model_version="v20261220-abc12345",
            gradcam_path="evaluation/gradcam_ALL_123.png",
            pdf_path="evaluation/report_sample_123.pdf",
            source="app",
        )
        rid2 = record_prediction(
            image_path=Path("D:/archive/Blood cell Cancer [ALL]/Benign/sample2.png"),
            label="Normal",
            probability_all=0.15,
            probability_normal=0.85,
            confidence=0.85,
            model_version="v20261220-abc12345",
            source="app",
        )
        assert rid1 != rid2, "records should get distinct ids"
        print(f"Recorded predictions: ids {rid1}, {rid2}")

        # 2. List history.
        records = list_history(limit=100)
        assert len(records) == 2, f"expected 2 records, got {len(records)}"
        print(f"Listed {len(records)} records, newest first: {[r.label for r in records]}")

        # 3. Get single record.
        rec = get_record(rid1)
        assert rec is not None and rec.id == rid1
        assert rec.label == "ALL"
        assert rec.image_name == "sample.jpg"
        assert rec.model_version == "v20261220-abc12345"
        assert rec.source == "app"
        print(f"Got record {rid1}: {rec.label} {rec.image_name}")

        # 4. Privacy checks: full path must NOT be stored; only filename + hash.
        conn = sqlite3.connect(str(tmp_db))
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT image_name, image_path_hash FROM prediction_history WHERE id=?", (rid1,)).fetchone()
        conn.close()
        assert row["image_name"] == "sample.jpg", f"image_name should be filename only, got {row['image_name']!r}"
        assert "D:/" not in row["image_name"], "full path must not leak into image_name"
        assert row["image_path_hash"] == hash_image_path(
            Path("D:/archive/Blood cell Cancer [ALL]/[Malignant] early Pre-B/sample.jpg")
        ), "hash should match salted SHA-256 of path"
        # The hash must not be reversible to the path.
        assert row["image_path_hash"] != str(Path("D:/archive/Blood cell Cancer [ALL]/[Malignant] early Pre-B/sample.jpg"))
        print("Privacy OK: filename stored; full path only as one-way hash")

        # 5. Delete a single record.
        ok = delete_record(rid2)
        assert ok, "delete should return True"
        assert get_record(rid2) is None, "deleted record should be gone"
        records = list_history(limit=100)
        assert len(records) == 1, f"expected 1 record after delete, got {len(records)}"
        print(f"Deleted record {rid2}; remaining: {len(records)}")

        # 6. Stats.
        stats = get_history_stats()
        assert stats["total"] == 1
        assert stats["all_count"] == 1
        assert stats["normal_count"] == 0
        assert str(tmp_db) == stats["db_path"]
        print(f"Stats: {stats}")

        # 7. Clear all history.
        n = clear_history()
        assert n == 1
        assert len(list_history(limit=100)) == 0
        print(f"Cleared all history ({n} records)")

        print("\nALL PREDICTION HISTORY TESTS PASSED")
    finally:
        ph.HISTORY_DB_PATH = orig_db
        if tmp_db.exists():
            tmp_db.unlink()
        for suf in ("-wal", "-shm"):
            p = Path(str(tmp_db) + suf)
            if p.exists():
                p.unlink()


def test_purge_old_records():
    import hemoscan.prediction_history as ph
    orig_db = ph.HISTORY_DB_PATH
    tmp_db = Path("/tmp/hemoscan_test_history2.db")
    if tmp_db.exists():
        tmp_db.unlink()
    ph.HISTORY_DB_PATH = tmp_db
    try:
        # Insert an old record by directly manipulating timestamp.
        record_prediction(
            image_path=Path("D:/archive/Blood cell Cancer [ALL]/Benign/old.jpg"),
            label="Normal",
            probability_all=0.1,
            probability_normal=0.9,
            confidence=0.9,
            source="app",
        )
        conn = sqlite3.connect(str(tmp_db))
        conn.execute(
            "UPDATE prediction_history SET timestamp = '2020-01-01T00:00:00+00:00'"
        )
        conn.commit()
        conn.close()

        n = purge_old_records(retention_days=90)
        assert n == 1, f"expected 1 purged, got {n}"
        assert len(list_history(limit=100)) == 0
        print("Purge old records OK")
        print("\nPURGE TEST PASSED")
    finally:
        ph.HISTORY_DB_PATH = orig_db
        if tmp_db.exists():
            tmp_db.unlink()
        for suf in ("-wal", "-shm"):
            p = Path(str(tmp_db) + suf)
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    test_history_privacy_and_crud()
    test_purge_old_records()
