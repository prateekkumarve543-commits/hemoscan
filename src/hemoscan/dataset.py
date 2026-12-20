"""Dataset import, verification, and subject-wise split organization for C-NMC 2019.

This module handles *local* dataset handling only. It does **not** download data:
the official C-NMC 2019 image set (10.44 GB) is distributed through The Cancer
Imaging Archive (TCIA) as an IBM Aspera faspex package, which requires the IBM
Aspera Connect browser plugin. There is no confirmed programmatic (HTTP /
kaggle-api) download for the main image data. See :func:`download_instructions`
for the exact manual steps.

The original dataset under ``data/raw/`` is treated as read-only: this module
only reads from it and writes split manifests (and optional file copies) under
``data/processed/``. No images or labels are invented -- labels are read
exclusively from the CSV ground-truth files shipped with the dataset.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from PIL import Image

# Official dataset facts (from TCIA, DOI 10.7937/tcia.2019.dc64i46r).
# These are descriptive reference values, not invented labels.
EXPECTED_CLASSES = {"ALL", "Normal"}

# Common image extensions shipped with C-NMC 2019.
IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass
class DatasetStructure:
    """Discovered layout of the raw dataset root."""

    root: Path
    image_files: list[Path] = field(default_factory=list)
    csv_files: list[Path] = field(default_factory=list)
    subdirectories: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Raw dataset root: {self.root}",
            f"Image files found: {len(self.image_files)}",
            f"CSV files found: {len(self.csv_files)}",
            f"Subdirectories: {[str(p.relative_to(self.root)) for p in self.subdirectories]}",
        ]
        if self.notes:
            lines.append("Notes:")
            for note in self.notes:
                lines.append(f"  - {note}")
        return "\n".join(lines)


@dataclass
class IntegrityReport:
    """Result of verifying images against ground truth."""

    total_images: int = 0
    valid_images: int = 0
    invalid_images: list[str] = field(default_factory=list)
    missing_from_ground_truth: list[str] = field(default_factory=list)
    ground_truth_missing_image: list[str] = field(default_factory=list)
    duplicates: list[list[str]] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return (
            not self.invalid_images
            and not self.missing_from_ground_truth
            and not self.ground_truth_missing_image
            and not self.duplicates
        )


def discover_structure(root: str | Path) -> DatasetStructure:
    """Walk ``root`` and report the actual on-disk layout.

    No assumptions are made about folder names (e.g. ``fold_0``/``all``/``hem``
    are not hard-coded) because the official TCIA page does not confirm them.
    Everything is discovered from the filesystem.
    """
    root = Path(root)
    struct = DatasetStructure(root=root)

    if not root.exists():
        struct.notes.append(f"Root does not exist: {root}")
        return struct

    for path in sorted(root.rglob("*")):
        if path.is_dir():
            struct.subdirectories.append(path)
        elif path.is_file():
            ext = path.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                struct.image_files.append(path)
            elif ext == ".csv":
                struct.csv_files.append(path)

    struct.notes.append(
        "Discovered layout only; no folder-name or label assumptions made."
    )
    return struct


def download_instructions() -> str:
    """Return exact manual steps to obtain the official C-NMC 2019 dataset."""
    return (
        "C-NMC 2019 cannot be downloaded programmatically from this script.\n"
        "Official source: The Cancer Imaging Archive (TCIA), collection C-NMC-2019\n"
        "  https://www.cancerimagingarchive.net/collection/c-nmc-2019\n"
        "  DOI: 10.7937/tcia.2019.dc64i46r  (license: CC BY 3.0)\n\n"
        "Manual steps:\n"
        "  1. Open the TCIA collection page in a web browser.\n"
        "  2. Install the IBM Aspera Connect browser plugin when prompted "
        "(required to retrieve the faspex package).\n"
        "  3. Download the main slide image set (~10.44 GB; BMP, CSV, PDF).\n"
        "  4. Optionally download the README PDF directly:\n"
        "     https://www.cancerimagingarchive.net/wp-content/uploads/CNMC_readme.pdf\n"
        "  5. Extract the package into ``D:\\hemoscan\\data\\raw\\`` so that images\n"
        "     and CSV ground-truth files live under ``data/raw/``. Do not rename or\n"
        "     modify anything in ``data/raw/`` -- it is treated as read-only.\n\n"
        "After manual placement, re-run this module's import/split functions."
    )


def _file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_ground_truth(csv_path: str | Path) -> pd.DataFrame:
    """Load a CSV ground-truth file.

    The CSV is expected to supply, at minimum, a label column. Recognized label
    column names (case-insensitive): ``label``, ``class``, ``diagnosis``,
    ``category``. Recognized subject columns: ``subject_id``, ``subject``,
    ``patient_id``, ``patient``. Recognized image columns: ``image_id``,
    ``image``, ``filename``, ``file``, ``id``.

    Returns a normalized DataFrame with columns:
      ``subject_id``, ``image_id``, ``label`` (values ``ALL`` or ``Normal``).
    """
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # Normalize column names for matching.
    lower_to_actual = {str(c).lower(): c for c in df.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in lower_to_actual:
                return lower_to_actual[cand]
        return None

    label_col = pick("label", "class", "diagnosis", "category")
    subject_col = pick("subject_id", "subject", "patient_id", "patient")
    image_col = pick("image_id", "image", "filename", "file", "id")

    if label_col is None:
        raise ValueError(
            f"{csv_path}: no label column found (tried label/class/diagnosis/category). "
            f"Columns present: {list(df.columns)}"
        )

    normalized = pd.DataFrame()
    normalized["label"] = df[label_col].astype(str).str.strip()
    # Restrict to the two known classes; flag anything else rather than inventing.
    unknown = set(normalized["label"].unique()) - EXPECTED_CLASSES
    if unknown:
        raise ValueError(
            f"{csv_path}: unexpected label values {sorted(unknown)}. "
            f"Expected only {sorted(EXPECTED_CLASSES)}. Labels are not invented."
        )

    if image_col is not None:
        normalized["image_id"] = df[image_col].astype(str).str.strip()
    else:
        # Derive image id from the CSV row index if no image column exists.
        normalized["image_id"] = [f"row_{i}" for i in range(len(df))]

    if subject_col is not None:
        normalized["subject_id"] = df[subject_col].astype(str).str.strip()
    else:
        normalized["subject_id"] = normalized["image_id"]

    normalized["_source_csv"] = str(csv_path)
    return normalized.reset_index(drop=True)


def load_all_ground_truth(csv_files: Iterable[str | Path]) -> pd.DataFrame:
    """Load and concatenate every CSV ground-truth file."""
    frames = [load_ground_truth(p) for p in csv_files]
    if not frames:
        return pd.DataFrame(columns=["subject_id", "image_id", "label", "_source_csv"])
    return pd.concat(frames, ignore_index=True)


def _subject_from_filename(path: Path) -> Optional[str]:
    """Best-effort subject ID from a filename (leading numeric token).

    This is only a fallback when the CSV provides no subject column. The leading
    run of digits in the stem is used; returns None if none exists.
    """
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return digits or None


def build_catalog(
    root: str | Path,
    ground_truth: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build a catalog of images with labels and subject IDs.

    Parameters
    ----------
    root:
        Raw dataset root (images discovered recursively).
    ground_truth:
        Optional normalized ground-truth DataFrame (from :func:`load_all_ground_truth`).
        If provided, labels are taken from it by matching ``image_id`` to the file
        name (stem or full name). Subject IDs come from the CSV.
    """
    root = Path(root)
    struct = discover_structure(root)
    rows: list[dict] = []

    gt_by_image: dict[str, pd.DataFrame] = {}
    if ground_truth is not None and not ground_truth.empty:
        for _, row in ground_truth.iterrows():
            gt_by_image.setdefault(str(row["image_id"]), []).append(row)

    for img_path in struct.image_files:
        candidates = [
            img_path.name,
            img_path.stem,
        ]
        label = None
        subject_id = None
        source_csv = None

        for cand in candidates:
            matches = gt_by_image.get(cand)
            if matches:
                # Prefer a row whose image_id matches exactly.
                exact = [r for r in matches if str(r["image_id"]) == cand]
                chosen = exact[0] if exact else matches[0]
                label = chosen["label"]
                subject_id = chosen["subject_id"]
                source_csv = chosen.get("_source_csv")
                break

        if label is None:
            label = "unknown"
        if subject_id is None:
            subject_id = _subject_from_filename(img_path) or "unknown"

        rows.append(
            {
                "image_path": str(img_path),
                "image_id": img_path.name,
                "label": label,
                "subject_id": str(subject_id),
                "source_csv": source_csv,
            }
        )

    return pd.DataFrame(
        rows,
        columns=["image_path", "image_id", "label", "subject_id", "source_csv"],
    )


def verify_integrity(
    catalog: pd.DataFrame,
    ground_truth: Optional[pd.DataFrame] = None,
) -> IntegrityReport:
    """Run integrity checks on the catalog.

    Checks:
      * each image file exists and is a decodable image (PIL)
      * every cataloged image appears in ground truth (label not "unknown")
      * every ground-truth entry has a corresponding image
      * duplicate images (by SHA-256) are reported
    """
    report = IntegrityReport()
    report.total_images = len(catalog)

    # Ground-truth image id set (if available).
    gt_image_ids: set[str] = set()
    if ground_truth is not None and not ground_truth.empty:
        gt_image_ids = set(ground_truth["image_id"].astype(str))

    # Per-image checks.
    seen_hashes: dict[str, list[str]] = {}
    for _, row in catalog.iterrows():
        path = Path(row["image_path"])
        ok = True

        if not path.exists():
            report.invalid_images.append(f"{path} (missing on disk)")
            ok = False
        else:
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception as exc:  # noqa: BLE001 - report any decode failure
                report.invalid_images.append(f"{path} (unreadable: {exc})")
                ok = False
            else:
                report.valid_images += 1

        # Duplicate detection by content hash.
        if path.exists():
            try:
                digest = _file_sha256(path)
                seen_hashes.setdefault(digest, []).append(str(path))
            except OSError:
                pass

        # Ground-truth presence.
        if row["label"] == "unknown":
            report.missing_from_ground_truth.append(row["image_id"])

    # Ground-truth entries without a matching image.
    if ground_truth is not None and not ground_truth.empty:
        catalog_ids = set(catalog["image_id"].astype(str))
        for _, row in ground_truth.iterrows():
            if str(row["image_id"]) not in catalog_ids:
                report.ground_truth_missing_image.append(str(row["image_id"]))

    # Duplicates.
    report.duplicates = [paths for paths in seen_hashes.values() if len(paths) > 1]

    return report


def class_counts(catalog: pd.DataFrame) -> pd.Series:
    """Count images per class. Includes an 'unknown' bucket if labels are missing."""
    return catalog["label"].value_counts().sort_index()


def subject_counts(catalog: pd.DataFrame) -> pd.DataFrame:
    """Number of images and classes per subject."""
    grouped = catalog.groupby("subject_id").agg(
        n_images=("image_id", "count"),
        classes=("label", lambda s: ", ".join(sorted(set(s)))),
    )
    return grouped.sort_index()


def subject_wise_split(
    catalog: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    stratify_by_class: bool = True,
) -> dict[str, pd.DataFrame]:
    """Split subjects (not images) into train / validation / test.

    Guarantees that all images of a given subject land in exactly one split, so
    no subject leaks across splits. Splits are computed on subjects, then each
    subject's images are assigned wholesale.

    Returns a dict with keys ``train``, ``val``, ``test`` holding DataFrames of
    the catalog rows for each split. A ``split`` column is added to each.
    """
    total = train_ratio + val_ratio + test_ratio
    if not abs(total - 1.0) < 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {total}")

    subjects = catalog["subject_id"].unique()
    subject_labels = (
        catalog.groupby("subject_id")["label"]
        .agg(lambda s: ",".join(sorted(set(s))))
        .reindex(subjects)
    )

    from sklearn.model_selection import train_test_split

    # First split: train vs (val + test).
    train_subjects, rest_subjects = train_test_split(
        subjects,
        train_size=train_ratio,
        random_state=random_state,
        stratify=subject_labels if stratify_by_class else None,
    )

    # Second split: val vs test from the remainder.
    rest_ratio = val_ratio + test_ratio
    val_frac = val_ratio / rest_ratio
    rest_labels = subject_labels.reindex(rest_subjects)
    val_subjects, test_subjects = train_test_split(
        rest_subjects,
        train_size=val_frac,
        random_state=random_state,
        stratify=rest_labels if stratify_by_class else None,
    )

    train_subjects = set(train_subjects)
    val_subjects = set(val_subjects)
    test_subjects = set(test_subjects)

    splits: dict[str, pd.DataFrame] = {}
    for name, subject_set in (
        ("train", train_subjects),
        ("val", val_subjects),
        ("test", test_subjects),
    ):
        sub = catalog[catalog["subject_id"].isin(subject_set)].copy()
        sub["split"] = name
        splits[name] = sub.reset_index(drop=True)

    return splits


def write_split_manifests(
    splits: dict[str, pd.DataFrame],
    output_dir: str | Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Write each split as a manifest CSV under ``output_dir``.

    Does not copy or move images; manifests record paths only, preserving the
    original dataset untouched.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    for name, df in splits.items():
        out_path = output_dir / f"{prefix}{name}_manifest.csv"
        df.to_csv(out_path, index=False)
        written[name] = out_path
    return written


def organize_split_copies(
    splits: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Optionally copy images into ``output_dir/{split}/{label}/``.

    Copies (never moves) so the original dataset under ``data/raw/`` is preserved.
    Returns the destination root per split.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dest_roots: dict[str, Path] = {}
    for name, df in splits.items():
        split_root = output_dir / name
        for _, row in df.iterrows():
            src = Path(row["image_path"])
            if not src.exists():
                continue
            label_dir = split_root / row["label"]
            label_dir.mkdir(parents=True, exist_ok=True)
            dest = label_dir / src.name
            if not dest.exists():
                shutil.copy2(src, dest)
        dest_roots[name] = split_root
    return dest_roots
