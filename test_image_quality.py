"""Separate test for image quality validation (privacy-safe, no raw/ modification)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from hemoscan.pipeline import validate_image, ImageValidationError


def test_valid_image_passes():
    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_quality_valid_"))
    img_path = tmp / "valid.png"
    Image.new("RGB", (300, 200), color=(120, 60, 200)).save(img_path)
    info = validate_image(img_path)
    assert info.width == 300 and info.height == 200
    assert info.channels == 3
    assert info.mode == "RGB"
    assert info.file_size_bytes > 0
    print(f"Valid image OK: {info.width}x{info.height} mode={info.mode} size={info.file_size_bytes}")


def test_nonexistent_file_raises():
    try:
        validate_image(Path("does_not_exist.jpg"))
    except ImageValidationError as exc:
        print(f"Nonexistent file correctly rejected: {exc}")
        return
    raise AssertionError("Expected ImageValidationError for nonexistent file")


def test_non_image_file_raises():
    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_quality_notimg_"))
    not_img = tmp / "not_an_image.png"
    not_img.write_text("this is not an image, just text")
    try:
        validate_image(not_img)
    except ImageValidationError as exc:
        print(f"Non-image file correctly rejected: {exc}")
        return
    raise AssertionError("Expected ImageValidationError for non-image file")


def test_too_large_dimensions_raises():
    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_quality_big_"))
    big = tmp / "big.png"
    Image.new("RGB", (5000, 5000), color=(10, 10, 10)).save(big)
    try:
        validate_image(big)
    except ImageValidationError as exc:
        print(f"Oversized image correctly rejected: {exc}")
        return
    raise AssertionError("Expected ImageValidationError for oversized image")


def test_grayscale_converts():
    """Grayscale images should be valid (convertible to RGB)."""
    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_quality_gray_"))
    gray = tmp / "gray.png"
    Image.new("L", (100, 100), color=200).save(gray)
    info = validate_image(gray)
    assert info.channels == 1  # mode L -> 1 channel
    print(f"Grayscale image valid (channels={info.channels}, mode={info.mode})")


def test_end_to_end_rejection_via_app():
    """analyze_image should reject invalid images before prediction."""
    import hemoscan.app as app_mod
    from hemoscan.prediction_history import clear_history

    clear_history()
    html, note, pdf = app_mod.analyze_image("D:/archive/does_not_exist.jpg")
    assert "Invalid image" in html, f"Expected invalid-image message, got: {html[:200]}"
    assert note == ""
    assert pdf is None
    print("End-to-end: nonexistent image rejected by analyze_image")

    html, note, pdf = app_mod.analyze_image("")
    assert "Upload a blood-smear image" in html
    print("End-to-end: empty input handled gracefully")

    print("\nALL IMAGE QUALITY TESTS PASSED")


if __name__ == "__main__":
    test_valid_image_passes()
    test_nonexistent_file_raises()
    test_non_image_file_raises()
    test_too_large_dimensions_raises()
    test_grayscale_converts()
    test_end_to_end_rejection_via_app()
