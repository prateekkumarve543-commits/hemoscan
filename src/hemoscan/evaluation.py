"""Evaluation of the trained HemoScan model on independent labelled data.

Computes:
  * accuracy, precision, recall, macro-F1 (per class and macro)
  * confusion matrix
  * scikit-learn classification report
  * training/validation history graphs (loss + accuracy curves)
  * incorrect-prediction analysis (false ALL, false Normal, low-confidence errors)
  * overfitting diagnosis (train vs validation gap)

Designed to run on the subject-wise test split produced by
:mod:`hemoscan.dataset` (labels come exclusively from the CSV ground truth;
no labels are invented).

IMPORTANT: this module only reports metrics on *labelled* evaluation data. It
does NOT report accuracy on the unlabelled final C-NMC test set, since those
images have no ground-truth labels available to this script.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from tensorflow import keras

from .model import HemoScanClassifier, INDEX_TO_LABEL, LABEL_ALL, LABEL_NORMAL


CLASS_NAMES = [LABEL_NORMAL, LABEL_ALL]  # index 0 -> Normal, index 1 -> ALL


@dataclass
class EvalResults:
    """Container for all evaluation outputs."""

    accuracy: float
    precision_per_class: dict[str, float]
    recall_per_class: dict[str, float]
    f1_per_class: dict[str, float]
    macro_f1: float
    per_image: pd.DataFrame
    incorrect: pd.DataFrame
    confusion_matrix: np.ndarray = field(repr=False)
    classification_report_str: str = ""
    history_plot_path: Optional[Path] = None
    confusion_matrix_plot_path: Optional[Path] = None
    overfitting_notes: list[str] = field(default_factory=list)


def _label_to_index(label: str) -> int:
    if label == LABEL_NORMAL:
        return 0
    if label == LABEL_ALL:
        return 1
    raise ValueError(f"Unknown label {label!r}; expected {LABEL_NORMAL!r} or {LABEL_ALL!r}")


def load_trained_model(
    model_path: str | Path,
    config: Optional[dict] = None,
) -> HemoScanClassifier:
    """Load a saved Keras model into a classifier instance."""
    from .model import TrainingConfig

    cfg = TrainingConfig(**config) if config else TrainingConfig()
    return HemoScanClassifier.load(model_path, config=cfg)


def evaluate_on_labelled_data(
    classifier: HemoScanClassifier,
    labelled_df: pd.DataFrame,
    output_dir: str | Path = "evaluation",
    history: Optional[dict] = None,
    class_names: list[str] | None = None,
) -> EvalResults:
    """Evaluate the classifier on independent labelled data.

    Parameters
    ----------
    classifier:
        Loaded ``HemoScanClassifier`` (weights already loaded).
    labelled_df:
        DataFrame with columns ``image_path``, ``image_id``, ``label`` (true
        labels from ground truth CSV).
    output_dir:
        Directory for plots and any saved artifacts.
    history:
        Optional training history dict (from ``model.fit``) used to draw
        train/val curves and diagnose overfitting.
    class_names:
        Optional override of class names (default [Normal, ALL]).

    Returns
    -------
    EvalResults
        Metrics, per-image predictions, incorrect-prediction subset, and
        overfitting diagnosis notes.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- predictions on labelled data (inference transform, no augmentation) ---
    per_image = classifier.predict_batch(labelled_df)
    per_image = per_image[per_image["predicted_label"] != "error"].copy()
    if per_image.empty:
        raise ValueError("No valid predictions produced; check image paths/labels.")

    y_true = np.array([_label_to_index(l) for l in per_image["true_label"].tolist()])
    y_pred = np.array([_label_to_index(l) for l in per_image["predicted_label"].tolist()])
    y_prob = per_image["probability_all"].to_numpy(dtype=float)

    # --- core metrics ---
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))

    precision_per_class = {
        class_names[i]: float(precision[i]) for i in range(len(class_names))
    }
    recall_per_class = {
        class_names[i]: float(recall[i]) for i in range(len(class_names))
    }
    f1_per_class = {class_names[i]: float(f1[i]) for i in range(len(class_names))}

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_str = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        zero_division=0,
    )

    # --- incorrect predictions ---
    incorrect = per_image[~per_image["correct"]].copy()
    incorrect["error_type"] = np.where(
        (incorrect["true_label"] == LABEL_ALL)
        & (incorrect["predicted_label"] == LABEL_NORMAL),
        "false_normal (missed ALL)",
        np.where(
            (incorrect["true_label"] == LABEL_NORMAL)
            & (incorrect["predicted_label"] == LABEL_ALL),
            "false_all",
            "other",
        ),
    )
    # Sort incorrect by confidence (highest probability_all first) to surface
    # confident errors.
    incorrect = incorrect.sort_values("probability_all", ascending=False)

    # --- overfitting diagnosis ---
    overfitting_notes: list[str] = []
    if history is not None:
        train_loss = history.get("loss", [])
        val_loss = history.get("val_loss", [])
        train_acc = history.get("accuracy", [])
        val_acc = history.get("val_accuracy", [])

        if train_loss and val_loss:
            gap = val_loss[-1] - train_loss[-1]
            overfitting_notes.append(
                f"Final train_loss={train_loss[-1]:.4f}, val_loss={val_loss[-1]:.4f} "
                f"(gap={gap:+.4f})"
            )
            if gap > 0.15:
                overfitting_notes.append(
                    "Possible overfitting: validation loss is substantially higher "
                    "than training loss (>0.15 gap)."
                )
            else:
                overfitting_notes.append(
                    "Train/val loss gap is modest; no strong overfitting signal from loss."
                )

        if train_acc and val_acc:
            acc_gap = train_acc[-1] - val_acc[-1]
            overfitting_notes.append(
                f"Final train_acc={train_acc[-1]:.4f}, val_acc={val_acc[-1]:.4f} "
                f"(gap={acc_gap:+.4f})"
            )
            if acc_gap > 0.10:
                overfitting_notes.append(
                    "Possible overfitting: training accuracy exceeds validation "
                    "accuracy by >0.10."
                )
            else:
                overfitting_notes.append(
                    "Train/val accuracy gap is modest; no strong overfitting signal from accuracy."
                )

        # Best epoch according to val_loss.
        if val_loss:
            best_epoch = int(np.argmin(val_loss)) + 1
            overfitting_notes.append(
                f"Best validation epoch (lowest val_loss): {best_epoch} "
                f"(val_loss={min(val_loss):.4f})"
            )

    # --- plots ---
    history_plot_path = _plot_history(history, output_dir) if history else None
    confusion_matrix_plot_path = _plot_confusion_matrix(
        cm, class_names, output_dir
    )

    results = EvalResults(
        accuracy=accuracy,
        precision_per_class=precision_per_class,
        recall_per_class=recall_per_class,
        f1_per_class=f1_per_class,
        macro_f1=macro_f1,
        confusion_matrix=cm,
        classification_report_str=report_str,
        per_image=per_image,
        incorrect=incorrect,
        history_plot_path=history_plot_path,
        confusion_matrix_plot_path=confusion_matrix_plot_path,
        overfitting_notes=overfitting_notes,
    )
    return results


def _plot_history(history: dict, output_dir: Path) -> Path:
    """Draw training vs validation loss and accuracy curves."""
    epochs = range(1, len(history.get("loss", [])) + 1)
    if not epochs:
        return output_dir / "history_empty.png"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Loss.
    ax = axes[0]
    if "loss" in history:
        ax.plot(epochs, history["loss"], label="train loss", marker="o")
    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="val loss", marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss over epochs")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy.
    ax = axes[1]
    if "accuracy" in history:
        ax.plot(epochs, history["accuracy"], label="train accuracy", marker="o")
    if "val_accuracy" in history:
        ax.plot(epochs, history["val_accuracy"], label="val accuracy", marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy over epochs")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = output_dir / "training_validation_curves.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_dir: Path,
) -> Path:
    """Draw the confusion matrix as a heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix (labelled test data)",
    )
    # Annotate counts.
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    plt.tight_layout()
    out_path = output_dir / "confusion_matrix.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def print_results(results: EvalResults) -> None:
    """Print a human-readable evaluation summary to stdout."""
    lines = []
    lines.append("=" * 60)
    lines.append("HEMOSCAN EVALUATION (labelled test data only)")
    lines.append("=" * 60)
    lines.append(f"Accuracy        : {results.accuracy:.4f}")
    lines.append(f"Macro-F1        : {results.macro_f1:.4f}")
    lines.append("")
    lines.append("Per-class metrics:")
    for cls in (LABEL_NORMAL, LABEL_ALL):
        lines.append(
            f"  {cls:8s}  precision={results.precision_per_class.get(cls, 0):.4f} "
            f"recall={results.recall_per_class.get(cls, 0):.4f} "
            f"f1={results.f1_per_class.get(cls, 0):.4f}"
        )
    lines.append("")
    lines.append("Confusion matrix (rows=true, cols=pred; order=Normal, ALL):")
    for row in results.confusion_matrix:
        lines.append("  " + "  ".join(f"{int(v):5d}" for v in row))
    lines.append("")
    lines.append("Classification report:")
    lines.append(results.classification_report_str)
    lines.append("-" * 60)
    lines.append(f"Total predictions : {len(results.per_image)}")
    lines.append(f"Incorrect         : {len(results.incorrect)}")
    lines.append(f"  false_normal (missed ALL): "
                 f"{int((results.incorrect['error_type'] == 'false_normal (missed ALL)').sum())}")
    lines.append(f"  false_all          : "
                 f"{int((results.incorrect['error_type'] == 'false_all').sum())}")
    lines.append("")
    lines.append("Overfitting diagnosis:")
    if results.overfitting_notes:
        for note in results.overfitting_notes:
            lines.append(f"  - {note}")
    else:
        lines.append("  (no training history provided)")
    lines.append("")
    lines.append(
        "NOTE: No accuracy is reported on the unlabelled final C-NMC test set "
        "(those images have no ground-truth labels available to this script)."
    )
    lines.append("=" * 60)
    print("\n".join(lines))


def save_results(results: EvalResults, output_dir: str | Path = "evaluation") -> dict[str, Path]:
    """Save per-image predictions, incorrect predictions, and metrics JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    per_image_path = output_dir / "per_image_predictions.csv"
    results.per_image.to_csv(per_image_path, index=False)
    written["per_image"] = per_image_path

    incorrect_path = output_dir / "incorrect_predictions.csv"
    results.incorrect.to_csv(incorrect_path, index=False)
    written["incorrect"] = incorrect_path

    metrics = {
        "accuracy": results.accuracy,
        "macro_f1": results.macro_f1,
        "precision_per_class": results.precision_per_class,
        "recall_per_class": results.recall_per_class,
        "f1_per_class": results.f1_per_class,
        "confusion_matrix": results.confusion_matrix.tolist(),
        "n_total": int(len(results.per_image)),
        "n_incorrect": int(len(results.incorrect)),
        "overfitting_notes": results.overfitting_notes,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    written["metrics"] = metrics_path

    report_path = output_dir / "classification_report.txt"
    report_path.write_text(results.classification_report_str)
    written["classification_report"] = report_path

    return written


def evaluate_model_on_test_split(
    model_path: str | Path,
    test_df: pd.DataFrame,
    history_path: str | Path | None = None,
    output_dir: str | Path = "evaluation",
) -> EvalResults:
    """Convenience: load model, optionally history, evaluate on the test split.

    This is the main entry point for evaluating the trained HemoScan model on
    independent labelled evaluation data (the subject-wise test split).
    """
    classifier = HemoScanClassifier.load(model_path)

    history: Optional[dict] = None
    if history_path is not None:
        history_path = Path(history_path)
        if history_path.exists():
            history = json.loads(history_path.read_text())

    results = evaluate_on_labelled_data(
        classifier,
        test_df,
        output_dir=output_dir,
        history=history,
    )
    print_results(results)
    written = save_results(results, output_dir=output_dir)
    print(f"\nArtifacts written to {output_dir}/:")
    for name, path in written.items():
        print(f"  {name}: {path}")
    if results.history_plot_path:
        print(f"  history_plot : {results.history_plot_path}")
    if results.confusion_matrix_plot_path:
        print(f"  cm_plot      : {results.confusion_matrix_plot_path}")

    return results
