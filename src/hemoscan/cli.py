"""Command-line entry point for HemoScan dataset handling.

Run with PowerShell from ``D:\\hemoscan``::

    .\\venv\\Scripts\\python.exe -m hemoscan.cli --root data\\raw --output data\\processed

All output (manifests, split copies) goes under ``data/processed/``. The original
dataset under ``data/raw/`` is never modified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .dataset import (
    build_catalog,
    class_counts,
    discover_structure,
    download_instructions,
    load_all_ground_truth,
    organize_split_copies,
    subject_counts,
    subject_wise_split,
    verify_integrity,
    write_split_manifests,
)
from .model import HemoScanClassifier, TrainingConfig, train_from_splits, auto_batch_size
from .evaluation import evaluate_model_on_test_split


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import, verify, and split the C-NMC 2019 dataset (local only)."
    )
    parser.add_argument(
        "--root",
        default="data/raw",
        help="Path to the raw dataset root (default: data/raw)",
    )
    parser.add_argument(
        "--output",
        default="data/processed",
        help="Path for processed manifests/splits (default: data/processed)",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Also copy images into output/{split}/{label}/ (original preserved)",
    )
    parser.add_argument(
        "--train",
        type=float,
        default=0.7,
        help="Train ratio (default: 0.7)",
    )
    parser.add_argument(
        "--val",
        type=float,
        default=0.15,
        help="Validation ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test",
        type=float,
        default=0.15,
        help="Test ratio (default: 0.15)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--how-to-download",
        action="store_true",
        help="Print manual download instructions and exit",
    )
    # --- Transfer-learning training options ---
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train the MobileNetV2 transfer-learning model on the prepared splits",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: auto-selected from available RAM)",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Also fine-tune the top backbone layers after initial training",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable balanced class-weight handling for imbalance",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    # --- Evaluation options ---
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate a trained model on labelled test data (metrics, plots, error analysis)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to saved model .keras file (default: models/hemoscan_mobilenetv2_best.keras)",
    )
    parser.add_argument(
        "--history",
        default=None,
        help="Path to training_history.json (for train/val curves and overfitting diagnosis)",
    )
    parser.add_argument(
        "--eval-output",
        default="evaluation",
        help="Directory for evaluation artifacts (default: evaluation)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.how_to_download:
        print(download_instructions())
        return 0

    root = Path(args.root)
    output = Path(args.output)

    if not root.exists():
        print(f"Raw dataset root not found: {root}")
        print(download_instructions())
        return 1

    # 1. Discover the on-disk structure (no folder-name assumptions).
    struct = discover_structure(root)
    print(struct.summary())
    print()

    # 2. Load ground truth from any CSV files found under root.
    ground_truth = load_all_ground_truth(struct.csv_files)
    if not ground_truth.empty:
        print(f"Loaded ground truth from {len(struct.csv_files)} CSV file(s):")
        print(ground_truth[["subject_id", "image_id", "label"]].head(10).to_string(index=False))
        print(f"...({len(ground_truth)} total rows)")
    else:
        print("No CSV ground-truth files found under root; labels will be 'unknown'.")
    print()

    # 3. Build the image catalog.
    catalog = build_catalog(root, ground_truth)
    print(f"Catalogued {len(catalog)} image(s).")

    # 4. Class counts.
    counts = class_counts(catalog)
    print("\nClass counts:")
    print(counts.to_string())

    # 5. Subject counts.
    subj = subject_counts(catalog)
    print("\nSubject counts (first 10):")
    print(subj.head(10).to_string())

    # 6. Integrity checks.
    report = verify_integrity(catalog, ground_truth)
    print("\nIntegrity report:")
    print(f"  total images        : {report.total_images}")
    print(f"  valid images        : {report.valid_images}")
    print(f"  invalid images      : {len(report.invalid_images)}")
    print(f"  missing from GT     : {len(report.missing_from_ground_truth)}")
    print(f"  GT missing image    : {len(report.ground_truth_missing_image)}")
    print(f"  duplicate groups    : {len(report.duplicates)}")
    if report.invalid_images:
        print("  invalid details:")
        for item in report.invalid_images[:20]:
            print(f"    - {item}")
    if report.duplicates:
        print("  duplicate groups:")
        for group in report.duplicates[:10]:
            print(f"    - {group}")
    print(f"  dataset is clean    : {report.is_clean}")

    # 7. Subject-wise split.
    splits = subject_wise_split(
        catalog,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_state=args.seed,
    )
    print("\nSubject-wise split sizes:")
    for name, df in splits.items():
        print(f"  {name}: {len(df)} image(s), {df['subject_id'].nunique()} subject(s)")

    # 8. Write manifests (and optional copies).
    output.mkdir(parents=True, exist_ok=True)
    write_split_manifests(splits, output)
    print(f"\nWrote split manifests to {output}/")

    if args.copy_images:
        organize_split_copies(splits, output)
        print(f"Copied images into {output}/{{split}}/{{label}}/ (original preserved).")

    # --- Transfer-learning training ---
    if args.train_model:
        # Guard: need actual labels, not "unknown".
        train_df = splits["train"]
        val_df = splits["val"]
        test_df = splits["test"]
        unknown = {
            name: int((df["label"] == "unknown").sum())
            for name, df in (("train", train_df), ("val", val_df), ("test", test_df))
        }
        if any(unknown.values()):
            print("\nCannot train: some images lack labels (label == 'unknown').")
            print(f"  unknown per split: {unknown}")
            print("  Ground truth must cover all images before training.")
            return 1

        cfg = TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size if args.batch_size is not None else auto_batch_size(),
            seed=args.seed,
            class_imbalance_handling=not args.no_class_weights,
        )
        # (tensorflow import already happened above via .model)

        print("\n=== Transfer-learning training ===")
        print(f"Config: epochs={cfg.epochs}, batch_size={cfg.batch_size}, seed={cfg.seed}")
        print(f"Class imbalance handling: {cfg.class_imbalance_handling}")
        print(f"Fine-tune after initial training: {args.fine_tune}")

        classifier, history, test_metrics = train_from_splits(
            train_df,
            val_df,
            test_df,
            config=cfg,
            fine_tune=args.fine_tune,
        )

        print("\n=== Training complete ===")
        print(f"Best model saved to: {cfg.model_dir}/{cfg.model_name}")
        print(f"Training history saved to: {cfg.model_dir}/{cfg.history_name}")
        print(f"Test metrics: {test_metrics}")

    # --- Evaluation ---
    if args.evaluate:
        model_path = Path(args.model) if args.model else Path("models") / "hemoscan_mobilenetv2_best.keras"
        history_path = Path(args.history) if args.history else None
        print("\n=== Model evaluation ===")
        print(f"Model: {model_path}")
        print(f"History: {history_path if history_path and history_path.exists() else '(none)'}")
        evaluate_model_on_test_split(
            model_path=model_path,
            test_df=splits["test"],
            history_path=history_path,
            output_dir=args.eval_output,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
