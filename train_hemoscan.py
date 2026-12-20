"""Train MobileNetV2 on the external ALL dataset and connect it to the Gradio app.

Maps the external dataset's 4 folders to binary ALL vs Normal:
  * [Malignant] early Pre-B, [Malignant] Pre-B, [Malignant] Pro-B -> ALL
  * Benign -> Normal

Performs a subject-wise train/val/test split (to prevent patient-ID leakage),
trains the MobileNetV2 transfer-learning model via hemoscan.model, evaluates on
the held-out test split, and saves:
  * models/hemoscan_mobilenetv2_best.keras   (best model by val_loss)
  * models/training_history.json             (training history)
  * evaluation/                              (metrics, plots, per-image predictions)

This script uses ONLY the existing hemoscan package code (model.py, pipeline.py,
dataset.py, evaluation.py) so preprocessing and class mapping match exactly what
the Gradio app (app.py) expects at inference time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hemoscan.model import (
    HemoScanClassifier,
    TrainingConfig,
    LABEL_ALL,
    LABEL_NORMAL,
)
from hemoscan.evaluation import evaluate_model_on_test_split

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_ROOT = Path("D:/archive/Blood cell Cancer [ALL]")
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "hemoscan_mobilenetv2_best.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
EVAL_DIR = PROJECT_ROOT / "evaluation"

# ---------------------------------------------------------------------------
# Class mapping: external 4-class folder names -> binary ALL vs Normal
# ---------------------------------------------------------------------------
CLASS_MAP = {
    "[Malignant] early Pre-B": LABEL_ALL,
    "[Malignant] Pre-B": LABEL_ALL,
    "[Malignant] Pro-B": LABEL_ALL,
    "Benign": LABEL_NORMAL,
}

# Subject-ID regex: leading alphabetic prefix + digits, e.g. "Sap_148", "Snap_001".
# Groups copies / numbered variants of the same patient together so subject-wise
# splits prevent leakage across train/val/test.
SUBJECT_RE = re.compile(r"([A-Za-z]+_\d+)")


def extract_subject(filename: str) -> str:
    """Extract a stable subject ID from a filename."""
    m = SUBJECT_RE.search(filename)
    return m.group(1) if m else Path(filename).stem


def build_catalog(data_root: Path) -> pd.DataFrame:
    """Discover all images under data_root and map folders to ALL/Normal labels."""
    rows: list[dict] = []
    for folder in sorted(data_root.iterdir()):
        if not folder.is_dir():
            continue
        label = CLASS_MAP.get(folder.name)
        if label is None:
            print(f"SKIP unknown folder: {folder.name}")
            continue
        for img in sorted(folder.iterdir()):
            if img.is_file() and img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
                rows.append(
                    {
                        "image_path": str(img),
                        "image_id": img.name,
                        "label": label,
                        "subject_id": extract_subject(img.name),
                    }
                )
    df = pd.DataFrame(rows, columns=["image_path", "image_id", "label", "subject_id"])
    return df


def subject_wise_split_df(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split subjects (not images) into train/val/test, stratified by class.

    Falls back to non-stratified split if sklearn's stratified train_test_split
    cannot find enough groups per class (minimum 2 per stratification class).
    Guarantees all images of a subject land in exactly one split.
    """
    total = train_ratio + val_ratio + test_ratio
    if not abs(total - 1.0) < 1e-9:
        raise ValueError(f"ratios must sum to 1.0, got {total}")

    subjects = df["subject_id"].unique()

    # Assign each subject its predominant label for stratification.
    subject_labels: dict[str, str] = {}
    for sid in subjects:
        lbls = df.loc[df["subject_id"] == sid, "label"]
        subject_labels[sid] = lbls.mode().iloc[0] if not lbls.empty else LABEL_NORMAL

    try:
        train_subjects, rest_subjects = train_test_split(
            list(subjects),
            train_size=train_ratio,
            random_state=seed,
            stratify=[subject_labels[s] for s in subjects],
        )
    except ValueError:
        # Fallback: non-stratified split (e.g., too few subjects per class).
        train_subjects, rest_subjects = train_test_split(
            list(subjects),
            train_size=train_ratio,
            random_state=seed,
        )

    rest_ratio = val_ratio + test_ratio
    val_frac = val_ratio / rest_ratio if rest_ratio > 0 else 0.0

    try:
        rest_labels = [subject_labels[s] for s in rest_subjects]
        val_subjects, test_subjects = train_test_split(
            rest_subjects,
            train_size=val_frac,
            random_state=seed,
            stratify=rest_labels,
        )
    except ValueError:
        # Fallback: non-stratified second split.
        mid = int(len(rest_subjects) * val_frac)
        val_subjects = set(rest_subjects[:mid])
        test_subjects = set(rest_subjects[mid:])

    train_subjects = set(train_subjects)
    val_subjects = set(val_subjects)
    test_subjects = set(test_subjects)

    splits: dict[str, pd.DataFrame] = {}
    for name, subject_set in (
        ("train", train_subjects),
        ("val", val_subjects),
        ("test", test_subjects),
    ):
        sub = df[df["subject_id"].isin(subject_set)].copy()
        sub["split"] = name
        splits[name] = sub.reset_index(drop=True)

    return splits


def main() -> None:
    if not DATA_ROOT.exists():
        raise SystemExit(f"Dataset root not found: {DATA_ROOT}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Build catalogue ---------------------------------------------------
    df = build_catalog(DATA_ROOT)
    print(f"Total images catalogued: {len(df)}")
    print("Class distribution:")
    print(df["label"].value_counts().to_string())
    print(f"Total unique subjects: {df['subject_id'].nunique()}")
    print()

    # ---- Subject-wise split -----------------------------------------------
    splits = subject_wise_split_df(df, seed=42)
    for name in ("train", "val", "test"):
        sdf = splits[name]
        print(
            f"{name:5s}: {len(sdf):4d} images, "
            f"{sdf['subject_id'].nunique():3d} subjects, "
            f"{sdf['label'].value_counts().to_dict()}"
        )
    print()

    # ---- Verify no subject leakage ----------------------------------------
    train_subj = set(splits["train"]["subject_id"])
    val_subj = set(splits["val"]["subject_id"])
    test_subj = set(splits["test"]["subject_id"])
    assert not (train_subj & val_subj), "train/val subject leakage"
    assert not (train_subj & test_subj), "train/test subject leakage"
    assert not (val_subj & test_subj), "val/test subject leakage"
    print("No subject leakage across splits. OK.")
    print()

    # ---- Train -------------------------------------------------------------
    config = TrainingConfig(
        epochs=50,
        batch_size=32,
        seed=42,
        class_imbalance_handling=True,
        fine_tune=False,
        model_dir=str(MODEL_DIR),
    )
    print("Training config:")
    print(f"  epochs={config.epochs}, batch_size={config.batch_size}, seed={config.seed}")
    print(f"  class_imbalance_handling={config.class_imbalance_handling}")
    print(f"  fine_tune={config.fine_tune}")
    print()

    classifier = HemoScanClassifier(config=config)
    classifier.build_model()
    print("Model built. Summary:")
    classifier.model.summary(print_fn=lambda line: print(f"  {line}"))
    print()

    history = classifier.fit(splits["train"], splits["val"])
    print("Initial training complete.")
    print()

    # ---- Evaluate on held-out test split ----------------------------------
    print("=== Evaluating on held-out test split ===")
    results = evaluate_model_on_test_split(
        model_path=MODEL_PATH,
        test_df=splits["test"],
        history_path=HISTORY_PATH,
        output_dir=str(EVAL_DIR),
    )

    # ---- Save training history separately -------------------------------------
    # Note: fit()'s ModelCheckpoint already wrote the *best* model (by val_loss)
    # to MODEL_PATH. We save history here without overwriting that best model.
    history_path = MODEL_DIR / "training_history.json"
    serializable = {k: [float(v) for v in vs] for k, vs in classifier.history.items()}
    history_path.write_text(json.dumps(serializable, indent=2))
    print(f"\nSaved best model to: {MODEL_PATH}  (ModelCheckpoint, best by val_loss)")
    print(f"Saved training history to: {history_path}")

    print("\n=== Training + evaluation complete ===")
    print(f"Model: {MODEL_PATH}")
    print(f"History: {history_path}")
    print(f"Evaluation artifacts: {EVAL_DIR}/")
    print(f"Test accuracy: {results.accuracy:.4f}, Macro-F1: {results.macro_f1:.4f}")


if __name__ == "__main__":
    main()
