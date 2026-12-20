"""Complete the evaluation phase for the already-trained HemoScan model.

The model checkpoint was saved during fit() but training_history.json and the
evaluation artifacts were never written (the background task died after fit()
but before the end of main()). This script rebuilds the deterministic
subject-wise split and evaluates the existing model on the held-out test
split, producing every evaluation artifact except the training-history curves
(which require the per-epoch history lost when the process died).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

DATA_ROOT = Path("D:/archive/Blood cell Cancer [ALL]")
MODEL_PATH = PROJECT_ROOT / "models" / "hemoscan_mobilenetv2_best.keras"
HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"  # does not exist
EVAL_DIR = PROJECT_ROOT / "evaluation"

from train_hemoscan import build_catalog, subject_wise_split_df  # noqa: E402
from hemoscan.evaluation import evaluate_model_on_test_split  # noqa: E402


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit(f"Model checkpoint not found: {MODEL_PATH}")
    if not DATA_ROOT.exists():
        raise SystemExit(f"Dataset root not found: {DATA_ROOT}")

    df = build_catalog(DATA_ROOT)
    print(f"Total images catalogued: {len(df)}")

    splits = subject_wise_split_df(df, seed=42)
    test_df = splits["test"]
    print(
        f"Test split: {len(test_df)} images, "
        f"{test_df['subject_id'].nunique()} subjects, "
        f"{test_df['label'].value_counts().to_dict()}"
    )

    results = evaluate_model_on_test_split(
        model_path=MODEL_PATH,
        test_df=test_df,
        history_path=HISTORY_PATH,  # will be None (file absent) -> no history curves
        output_dir=str(EVAL_DIR),
    )

    print("\n=== Evaluation artifacts written to evaluation/ ===")
    print(f"  Test accuracy : {results.accuracy:.4f}")
    print(f"  Test macro-F1 : {results.macro_f1:.4f}")
    print(f"  per_image_predictions.csv")
    print(f"  incorrect_predictions.csv")
    print(f"  metrics.json")
    print(f"  classification_report.txt")
    print(f"  confusion_matrix.png")
    print(f"  training_validation_curves.png  -> skipped (no training_history.json)")

    print(
        "\nNOTE: training_history.json could not be recovered (per-epoch history "
        "was lost when the background task died). Regenerate it only by "
        "re-running train_hemoscan.py from scratch (CPU-only, may be slow)."
    )


if __name__ == "__main__":
    main()
