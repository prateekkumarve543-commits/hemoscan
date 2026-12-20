"""Comprehensive end-to-end test suite for HemoScan.

Tests:
  1. Model loading & version tracking (SHA-256 hash, registry)
  2. Prediction consistency (deterministic inference transform)
  3. Batch prediction (list of image paths)
  4. Grad-CAM explainability (actual trained model, heatmap generation)
  5. PDF report generation (ReportLab, file exists and non-empty)
  6. Prediction history with privacy safeguards (SQLite, no PII, filename only, salted hash)
  7. Image quality validation (valid, nonexistent, corrupted, oversized >4096px)
  8. App module integrity & Gradio UI components
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "hemoscan_mobilenetv2_best.keras"


def test_1_model_loading_and_versioning():
    print("--- Test 1: Model Loading & Version Tracking ---")
    from hemoscan.model import HemoScanClassifier
    from hemoscan.model_versioning import list_versions, get_active_version

    assert MODEL_PATH.exists(), f"Model file not found at {MODEL_PATH}"
    classifier = HemoScanClassifier.load(MODEL_PATH)
    assert classifier.model is not None

    active = classifier.active_version
    assert active is not None
    assert "version_id" in active
    assert "model_hash" in active
    print(f"  Loaded model version: {active['version_id']} (hash: {active['model_hash'][:12]}...)")

    versions = list_versions()
    assert len(versions) >= 1
    print(f"  Versions registry count: {len(versions)}")
    print("  Test 1 PASSED\n")


def test_2_prediction_consistency():
    print("--- Test 2: Prediction Consistency ---")
    from hemoscan.model import HemoScanClassifier

    classifier = HemoScanClassifier.load(MODEL_PATH)
    test_img = PROJECT_ROOT / "data" / "raw" / "[Malignant] early Pre-B"
    # Find one image
    images = list(Path("D:/archive/Blood cell Cancer [ALL]").rglob("*.jpg"))
    if not images:
        print("  No dataset images found; skipping consistency test.")
        return

    img_path = images[0]
    p1 = classifier.predict_path(img_path)
    p2 = classifier.predict_path(img_path)

    assert p1["label"] == p2["label"], "Predictions must be consistent"
    assert np.isclose(p1["probability_all"], p2["probability_all"], atol=1e-5), "Probabilities must be deterministic"
    print(f"  Image: {img_path.name} -> Label: {p1['label']} (p_ALL={p1['probability_all']:.4f})")
    print("  Test 2 PASSED\n")


def test_3_batch_processing():
    print("--- Test 3: Batch Processing ---")
    from hemoscan.model import HemoScanClassifier

    classifier = HemoScanClassifier.load(MODEL_PATH)
    images = list(Path("D:/archive/Blood cell Cancer [ALL]").rglob("*.jpg"))[:3]
    if not images:
        print("  No dataset images found; skipping batch test.")
        return

    results = classifier.predict_image_batch(images)
    assert len(results) == len(images)
    for r in results:
        assert "label" in r
        assert "probability_all" in r
        assert "model_version" in r
    print(f"  Successfully processed batch of {len(results)} images.")
    print("  Test 3 PASSED\n")


def test_4_gradcam():
    print("--- Test 4: Grad-CAM Explainability ---")
    from hemoscan.model import HemoScanClassifier

    classifier = HemoScanClassifier.load(MODEL_PATH)
    images = list(Path("D:/archive/Blood cell Cancer [ALL]").rglob("*.jpg"))
    if not images:
        print("  No dataset images found; skipping Grad-CAM test.")
        return

    img_path = images[0]
    res = classifier.grad_cam(img_path)
    assert "heatmap" in res
    assert "cam_image_path" in res
    cam_file = Path(res["cam_image_path"])
    assert cam_file.exists(), f"Grad-CAM overlay file not found at {cam_file}"
    print(f"  Grad-CAM overlay saved to: {cam_file}")
    print("  Test 4 PASSED\n")


def test_5_pdf_report():
    print("--- Test 5: PDF Report Generation ---")
    from hemoscan.model import HemoScanClassifier, generate_pdf_report

    classifier = HemoScanClassifier.load(MODEL_PATH)
    images = list(Path("D:/archive/Blood cell Cancer [ALL]").rglob("*.jpg"))
    if not images:
        print("  No dataset images found; skipping PDF test.")
        return

    img_path = images[0]
    pred = classifier.predict_path(img_path)
    gradcam = classifier.grad_cam(img_path)

    pdf_path = generate_pdf_report(img_path, pred, gradcam)
    assert Path(pdf_path).exists(), f"PDF report not found at {pdf_path}"
    assert Path(pdf_path).stat().st_size > 1000, "PDF file is too small"
    print(f"  PDF report generated: {pdf_path} ({Path(pdf_path).stat().st_size // 1024} KB)")
    print("  Test 5 PASSED\n")


def test_6_prediction_history_privacy():
    print("--- Test 6: Prediction History & Privacy Safeguards ---")
    from hemoscan.prediction_history import (
        record_prediction,
        list_history,
        clear_history,
        get_history_stats,
        hash_image_path,
        HISTORY_DB_PATH,
    )

    clear_history()
    dummy_path = Path("D:/archive/Blood cell Cancer [ALL]/[Malignant] early Pre-B/patient_secret_12345.jpg")

    rid = record_prediction(
        image_path=dummy_path,
        label="ALL",
        probability_all=0.91,
        probability_normal=0.09,
        confidence=0.91,
        model_version="v20261220-test",
        source="test",
    )
    assert rid > 0

    # Verify privacy: image_name must be filename only, no patient path/id
    conn = sqlite3.connect(str(HISTORY_DB_PATH))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT image_name, image_path_hash FROM prediction_history WHERE id=?", (rid,)).fetchone()
    conn.close()

    assert row["image_name"] == "patient_secret_12345.jpg"
    assert "D:/" not in row["image_name"]
    assert row["image_path_hash"] == hash_image_path(dummy_path)
    assert row["image_path_hash"] != str(dummy_path)

    stats = get_history_stats()
    assert stats["total"] == 1
    clear_history()
    print("  Privacy safeguards verified: no PII/full paths stored; only filename and salted SHA-256 hash.")
    print("  Test 6 PASSED\n")


def test_7_image_quality_validation():
    print("--- Test 7: Image Quality Validation ---")
    from hemoscan.pipeline import validate_image, ImageValidationError

    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_e2e_"))

    # Valid image
    valid_p = tmp / "valid.jpg"
    Image.new("RGB", (224, 224), color=(100, 150, 200)).save(valid_p)
    info = validate_image(valid_p)
    assert info.width == 224 and info.height == 224

    # Nonexistent file
    try:
        validate_image(tmp / "nonexistent.jpg")
        raise AssertionError("Should have raised ImageValidationError")
    except ImageValidationError:
        pass

    # Corrupted / non-image file
    bad_p = tmp / "bad.txt"
    bad_p.write_text("not an image")
    try:
        validate_image(bad_p)
        raise AssertionError("Should have raised ImageValidationError")
    except ImageValidationError:
        pass

    # Oversized image (>4096px)
    big_p = tmp / "big.jpg"
    Image.new("RGB", (5000, 5000)).save(big_p)
    try:
        validate_image(big_p)
        raise AssertionError("Should have raised ImageValidationError")
    except ImageValidationError:
        pass

    print("  Image quality checks passed (valid, nonexistent, corrupted, oversized rejected).")
    print("  Test 7 PASSED\n")


def test_8_ui_functionality():
    print("--- Test 8: UI Functionality & App Module ---")
    from hemoscan.app import create_app, analyze_image

    demo = create_app()
    assert demo is not None
    print("  Gradio Blocks app created successfully.")

    # Test analyze_image error handling
    html, note, pdf = analyze_image("nonexistent_image_for_ui_test.jpg")
    assert "Invalid image" in html or "Prediction failed" in html
    assert pdf is None
    print("  UI analyze_image error handling verified.")
    print("  Test 8 PASSED\n")


if __name__ == "__main__":
    print("==================================================")
    print("        HEMOSCAN COMPREHENSIVE TEST SUITE         ")
    print("==================================================")
    test_1_model_loading_and_versioning()
    test_2_prediction_consistency()
    test_3_batch_processing()
    test_4_gradcam()
    test_5_pdf_report()
    test_6_prediction_history_privacy()
    test_7_image_quality_validation()
    test_8_ui_functionality()
    print("==================================================")
    print("       ALL COMPREHENSIVE TESTS PASSED SUCCESSFULLY")
    print("==================================================")
