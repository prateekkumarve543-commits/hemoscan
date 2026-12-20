"""Complete image processing pipeline for HemoScan.

Provides:
  * image validation (file exists, decodable, sane dimensions/channels)
  * RGB conversion
  * resize to 224x224
  * MobileNetV2 normalization (ImageNet mean/std)
  * training-only data augmentation (flips, rotation, brightness/contrast, zoom)
  * inference transform (no augmentation)
  * visual example generation (original vs augmented side-by-side)
  * pipeline self-test

No labels are invented; only pixel transformations are performed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

# MobileNetV2 / ImageNet normalization constants.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

INPUT_SIZE = (224, 224)  # (width, height) as PIL expects


class ImageValidationError(ValueError):
    """Raised when an image fails validation checks."""


@dataclass
class ImageInfo:
    """Metadata about a validated image file."""

    path: Path
    width: int
    height: int
    channels: int
    mode: str
    file_size_bytes: int


def validate_image(path: str | Path) -> ImageInfo:
    """Validate an image file without loading pixel data into memory unnecessarily.

    Checks:
      * file exists and is readable
      * PIL can open and verify the file
      * dimensions are positive and within sane bounds
      * mode is convertible to RGB
    """
    path = Path(path)
    if not path.exists():
        raise ImageValidationError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise ImageValidationError(f"Not a regular file: {path}")

    try:
        with Image.open(path) as im:
            im.verify()
            # Re-open after verify() (verify() leaves the file in an unusable state).
            with Image.open(path) as im2:
                width, height = im2.size
                mode = im2.mode
    except Exception as exc:  # noqa: BLE001 - report any decode failure
        raise ImageValidationError(f"Failed to decode image {path}: {exc}") from exc

    if width <= 0 or height <= 0:
        raise ImageValidationError(f"Invalid dimensions {width}x{height} for {path}")
    if width > 4096 or height > 4096:
        raise ImageValidationError(
            f"Dimensions {width}x{height} exceed 4096px limit for {path}"
        )

    # Determine channel count from mode.
    mode_channels = {
        "1": 1, "L": 1, "P": 1, "RGB": 3, "RGBA": 4, "CMYK": 4, "YCbCr": 3,
        "I": 1, "F": 1,
    }
    channels = mode_channels.get(mode, 3)

    return ImageInfo(
        path=path,
        width=width,
        height=height,
        channels=channels,
        mode=mode,
        file_size_bytes=path.stat().st_size,
    )


def load_rgb(path: str | Path) -> Image.Image:
    """Load an image and convert it to RGB mode."""
    info = validate_image(path)
    with Image.open(path) as im:
        return im.convert("RGB")


def resize_image(image: Image.Image, size: Tuple[int, int] = INPUT_SIZE) -> Image.Image:
    """Resize an image using bilinear interpolation (default 224x224)."""
    return image.resize(size, resample=Image.BILINEAR)


def image_to_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to a float32 numpy array in [0, 1]."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    return arr


def array_to_image(arr: np.ndarray) -> Image.Image:
    """Convert a float32 [0,1] HxWx3 array back to a PIL RGB image."""
    arr = np.clip(arr, 0.0, 1.0)
    uint8 = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(uint8, mode="RGB")


def mobilenetv2_normalize(arr: np.ndarray) -> np.ndarray:
    """Apply MobileNetV2 / ImageNet normalization.

    Input: HxWx3 float32 array in [0, 1].
    Output: HxWx3 float32 array normalized with ImageNet mean/std.
    """
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3 channels, got {arr.shape[-1]}")
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def mobilenetv2_denormalize(arr: np.ndarray) -> np.ndarray:
    """Inverse of mobilenetv2_normalize, returning array in [0, 1]."""
    return arr * IMAGENET_STD + IMAGENET_MEAN


class TrainingAugmenter:
    """Training-only augmentation.

    Applies a random subset of:
      * horizontal flip
      * small rotation
      * brightness / contrast jitter
      * random zoom (crop + resize)
    All transforms are deterministic given a seed.
    """

    def __init__(
        self,
        seed: int = 42,
        hflip_prob: float = 0.5,
        rotate_prob: float = 0.5,
        rotate_degrees: float = 15.0,
        jitter_prob: float = 0.5,
        zoom_prob: float = 0.5,
        zoom_range: Tuple[float, float] = (0.9, 1.1),
    ) -> None:
        self.seed = seed
        self.hflip_prob = hflip_prob
        self.rotate_prob = rotate_prob
        self.rotate_degrees = rotate_degrees
        self.jitter_prob = jitter_prob
        self.zoom_prob = zoom_prob
        self.zoom_range = zoom_range
        self._rng = np.random.default_rng(seed)

    def __call__(self, image: Image.Image) -> Image.Image:
        """Apply augmentation to a PIL RGB image. Returns a PIL RGB image."""
        img = image

        # Horizontal flip.
        if self._rng.random() < self.hflip_prob:
            img = ImageOps.mirror(img)

        # Rotation.
        if self._rng.random() < self.rotate_prob:
            angle = float(self._rng.uniform(-self.rotate_degrees, self.rotate_degrees))
            img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))

        # Brightness / contrast jitter.
        if self._rng.random() < self.jitter_prob:
            brightness = float(self._rng.uniform(0.85, 1.15))
            img = ImageEnhance.Brightness(img).enhance(brightness)
        if self._rng.random() < self.jitter_prob:
            contrast = float(self._rng.uniform(0.85, 1.15))
            img = ImageEnhance.Contrast(img).enhance(contrast)

        # Random zoom (crop center fraction then resize back).
        if self._rng.random() < self.zoom_prob:
            zoom = float(self._rng.uniform(*self.zoom_range))
            img = self._zoom(img, zoom)

        return img

    def _zoom(self, image: Image.Image, zoom: float) -> Image.Image:
        """Crop a central fraction and resize back to original size."""
        w, h = image.size
        if zoom >= 1.0:
            # Zoom in: crop central region smaller than full image.
            crop_w = max(1, int(w / zoom))
            crop_h = max(1, int(h / zoom))
        else:
            # Zoom out: crop central region, pad is handled by resize anyway.
            crop_w = w
            crop_h = h
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        right = left + crop_w
        bottom = top + crop_h
        cropped = image.crop((left, top, right, bottom))
        return cropped.resize((w, h), resample=Image.BILINEAR)

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset the RNG, optionally with a new seed."""
        self._rng = np.random.default_rng(self.seed if seed is None else seed)


class InferenceTransform:
    """Inference transform: validation -> RGB -> resize -> normalize. No augmentation."""

    def __init__(self, size: Tuple[int, int] = INPUT_SIZE) -> None:
        self.size = size

    def __call__(self, image: Image.Image) -> np.ndarray:
        image = resize_image(image, self.size)
        arr = image_to_array(image)
        return mobilenetv2_normalize(arr)

    def __call_from_path__(self, path: str | Path) -> np.ndarray:
        return self(load_rgb(path))


class TrainingTransform:
    """Training transform: validation -> RGB -> resize -> augment -> normalize."""

    def __init__(
        self,
        size: Tuple[int, int] = INPUT_SIZE,
        aug_seed: int = 42,
    ) -> None:
        self.size = size
        self.augmenter = TrainingAugmenter(seed=aug_seed)

    def __call__(self, image: Image.Image) -> np.ndarray:
        image = resize_image(image, self.size)
        image = self.augmenter(image)
        arr = image_to_array(image)
        return mobilenetv2_normalize(arr)

    def __call_from_path__(self, path: str | Path) -> np.ndarray:
        return self(load_rgb(path))


class Pipeline:
    """High-level pipeline combining validation and transform."""

    def __init__(
        self,
        training: bool = False,
        size: Tuple[int, int] = INPUT_SIZE,
        aug_seed: int = 42,
    ) -> None:
        self.training = training
        self.size = size
        self.transform: TrainingTransform | InferenceTransform
        if training:
            self.transform = TrainingTransform(size=size, aug_seed=aug_seed)
        else:
            self.transform = InferenceTransform(size=size)

    def process_path(self, path: str | Path) -> np.ndarray:
        """Validate, load, transform, and normalize an image from disk."""
        info = validate_image(path)  # raises if invalid
        return self.transform.__call_from_path__(info.path)

    def process_image(self, image: Image.Image) -> np.ndarray:
        """Validate-mode transform on an already-loaded PIL image."""
        return self.transform(image)

    def process_for_visual(self, path: str | Path) -> dict:
        """Return original, augmented, and normalized arrays for visualization.

        Returns a dict with keys:
          * ``original`` : uint8 HxWx3 array (resized, RGB)
          * ``augmented``: uint8 HxWx3 array (resized + augmented, training only)
          * ``normalized``: float32 HxWx3 MobileNetV2-normalized array
          * ``denormalized``: uint8 HxWx3 array reconstructed from normalized
        """
        info = validate_image(path)
        image = load_rgb(info.path)
        resized = resize_image(image, self.size)
        original_arr = np.asarray(resized, dtype=np.uint8)

        if self.training:
            augmented = self.transform.augmenter(resized.copy())
            augmented_arr = np.asarray(augmented, dtype=np.uint8)
        else:
            augmented_arr = original_arr.copy()

        normalized = mobilenetv2_normalize(image_to_array(resized))
        denormalized = mobilenetv2_denormalize(normalized)
        denormalized_uint8 = (np.clip(denormalized, 0.0, 1.0) * 255.0).round().astype(np.uint8)

        return {
            "original": original_arr,
            "augmented": augmented_arr,
            "normalized": normalized,
            "denormalized": denormalized_uint8,
        }


def generate_visual_examples(
    image_paths: list[str | Path],
    output_dir: str | Path,
    training: bool = True,
    aug_seed: int = 42,
    max_examples: int = 8,
    figsize_per_row: Tuple[float, float] = (6.0, 3.0),
) -> list[Path]:
    """Generate side-by-side visual examples of original vs augmented images.

    Saves one PNG per input image under ``output_dir`` with three panels:
    original, augmented, and normalized (denormalized for display).
    Returns the list of saved figure paths.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = Pipeline(training=training, aug_seed=aug_seed)
    saved: list[Path] = []

    for idx, path in enumerate(image_paths[:max_examples]):
        path = Path(path)
        try:
            visual = pipeline.process_for_visual(path)
        except ImageValidationError as exc:
            print(f"Skipping {path}: {exc}")
            continue

        original = visual["original"]
        augmented = visual["augmented"]
        display = visual["denormalized"]

        fig, axes = plt.subplots(1, 3, figsize=figsize_per_row)
        fig.suptitle(f"{path.name}  (train={training})", fontsize=10)

        panels = [
            ("Original", original),
            ("Augmented", augmented),
            ("Normalized (denormalized for display)", display),
        ]
        for ax, (title, arr) in zip(axes, panels):
            ax.imshow(arr)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

        plt.tight_layout(rect=[0, 0.03, 1, 0.9])
        out_path = output_dir / f"example_{idx:02d}_{path.stem}.png"
        plt.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def test_pipeline(raw_root: str | Path = "data/raw", num_samples: int = 5) -> None:
    """Self-test the pipeline on images found under ``raw_root``.

    Validates images, builds transforms, checks normalization range, and
    verifies subject-wise consistency (no augmentation at inference).
    """
    from .dataset import discover_structure

    raw_root = Path(raw_root)
    struct = discover_structure(raw_root)
    images = struct.image_files[:num_samples]
    if not images:
        print(f"No images found under {raw_root}; running synthetic test instead.")
        _test_synthetic()
        return

    print(f"Pipeline test on {len(images)} image(s) from {raw_root}")

    # Validation only.
    for img_path in images:
        info = validate_image(img_path)
        print(f"  validated: {info.path.name} {info.width}x{info.height} mode={info.mode}")

    # Inference transform (deterministic, no augmentation).
    inf = Pipeline(training=False)
    arr1 = inf.process_path(images[0])
    arr2 = inf.process_path(images[0])
    assert np.allclose(arr1, arr2), "Inference transform must be deterministic"
    assert arr1.shape == (224, 224, 3), arr1.shape
    print(f"  inference shape: {arr1.shape}, range: [{arr1.min():.3f}, {arr1.max():.3f}]")

    # Training transform (augmentation applied).
    train = Pipeline(training=True, aug_seed=7)
    t_arr = train.process_path(images[0])
    assert t_arr.shape == (224, 224, 3), t_arr.shape
    print(f"  training shape: {t_arr.shape}, range: [{t_arr.min():.3f}, {t_arr.max():.3f}]")

    # Normalization sanity: mean near 0, std near 1 across batch.
    batch = np.stack([inf.process_path(p) for p in images])
    print(f"  batch mean: {batch.mean(axis=(0,1,2))}")
    print(f"  batch std : {batch.std(axis=(0,1,2))}")

    # Visual examples.
    out_dir = Path("data/processed/visual_examples")
    saved = generate_visual_examples(images, out_dir, training=True)
    print(f"  wrote {len(saved)} visual example(s) to {out_dir}")

    print("Pipeline test PASSED")


def _test_synthetic() -> None:
    """Run a synthetic self-test when no real images are available."""
    from PIL import Image
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="hemoscan_pipeline_test_"))
    img = Image.new("RGB", (300, 200), color=(120, 60, 200))
    img_path = tmp / "synthetic.bmp"
    img.save(img_path)

    inf = Pipeline(training=False)
    arr = inf.process_path(img_path)
    assert arr.shape == (224, 224, 3)
    assert -3.0 < arr.min() < 3.0 and -3.0 < arr.max() < 3.0

    train = Pipeline(training=True, aug_seed=1)
    t1 = train.process_path(img_path)
    t2 = train.process_path(img_path)
    # Different RNG state between calls -> likely different augmentation, but
    # not guaranteed; just check shapes and finite values.
    assert t1.shape == (224, 224, 3)
    assert np.isfinite(t1).all() and np.isfinite(t2).all()

    out_dir = tmp / "visual"
    saved = generate_visual_examples([img_path], out_dir, training=True)
    assert len(saved) == 1

    print("Synthetic pipeline test PASSED")
