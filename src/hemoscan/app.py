"""HemoScan — professional Gradio web application for ALL vs Normal blood-smear cell classification.

Pages:
    * Home            — project overview, status, quick start
    * Image Analysis  — upload a blood-smear image, get a real model prediction
    * Result Dashboard — per-image predictions from the last evaluation run
    * Model Information — architecture, input/output specs, training config
    * Dataset         — raw/processed dataset status, class counts, splits
    * Performance Dashboard — accuracy, macro-F1, confusion matrix, training curves
    * About           — methodology, dataset, disclaimer

All predictions come from the trained MobileNetV2 model via the inference
transform (no augmentation). All metrics come from real evaluation artifacts
on disk — nothing is fabricated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np
import pandas as pd

from .model import (
    HemoScanClassifier,
    LABEL_ALL,
    LABEL_NORMAL,
    generate_pdf_report,
)
from .pipeline import (
    InferenceTransform,
    INPUT_SIZE,
    ImageValidationError,
    validate_image,
)
from .prediction_history import (
    record_prediction,
    list_history,
    delete_record,
    clear_history,
    purge_old_records,
    get_history_stats,
)

# ---------------------------------------------------------------------------
# Paths (resolve from src/hemoscan/app.py up to the project root)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "hemoscan_mobilenetv2_best.keras"
HISTORY_PATH = MODEL_DIR / "training_history.json"
EVAL_DIR = PROJECT_ROOT / "evaluation"
METRICS_PATH = EVAL_DIR / "metrics.json"
PER_IMAGE_PATH = EVAL_DIR / "per_image_predictions.csv"
INCORRECT_PATH = EVAL_DIR / "incorrect_predictions.csv"
CLASSIFICATION_REPORT_PATH = EVAL_DIR / "classification_report.txt"
HISTORY_PLOT_PATH = EVAL_DIR / "training_validation_curves.png"
CONFUSION_MATRIX_PATH = EVAL_DIR / "confusion_matrix.png"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CLASS_NORMAL = LABEL_NORMAL   # "Normal"
CLASS_ALL = LABEL_ALL         # "ALL"

# ---------------------------------------------------------------------------
# Medical navy / white theme CSS
# ---------------------------------------------------------------------------

CSS = """
/* ===== Medical Navy / White theme ===== */
:root {
  --navy: #0A192F;
  --navy-deep: #071421;
  --navy-light: #172A45;
  --teal: #0E7C7B;
  --teal-light: #5FB4B2;
  --bg: #F7FAFC;
  --card: #FFFFFF;
  --border: #D8DEE7;
  --text: #1E293B;
  --muted: #64748B;
  --danger: #C0392B;
  --danger-bg: #FDECEC;
  --success: #1E8449;
  --success-bg: #E8F8F5;
  --warning: #B7791F;
  --warning-bg: #FCF3CF;
}

body, .gradio-container, body > #root {
  background: var(--bg) !important;
  color: var(--text) !important;
  font-family: "Segoe UI", Roboto, Helvetica, Arial, sans-serif !important;
}

/* Hide the Gradio "built with" badge */
footer { display: none !important; }

/* ===== Header banner ===== */
.app-header {
  background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
  color: #fff;
  padding: 2rem 1.75rem;
  border-radius: 14px;
  margin-bottom: 1.5rem;
  box-shadow: 0 8px 32px rgba(10, 25, 47, 0.18);
}
.app-header .app-title {
  margin: 0 0 0.35rem 0;
  font-size: 1.9rem;
  font-weight: 800;
  letter-spacing: -0.5px;
}
.app-header .app-subtitle {
  margin: 0;
  font-size: 1.02rem;
  opacity: 0.92;
  font-weight: 400;
}

/* ===== Cards ===== */
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1rem;
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
}
.card h3 {
  margin: 0 0 0.75rem 0;
  font-size: 1.05rem;
  color: var(--navy);
  font-weight: 700;
  letter-spacing: -0.3px;
}
.card p {
  margin: 0 0 0.5rem 0;
  color: var(--muted);
  font-size: 0.92rem;
  line-height: 1.5;
}

/* ===== Stat tiles ===== */
.stat-row { display: flex; gap: 0.75rem; flex-wrap: wrap; }
.stat-tile {
  flex: 1 1 150px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.1rem;
  text-align: center;
  box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}
.stat-value {
  font-size: 1.6rem;
  font-weight: 800;
  color: var(--navy);
  line-height: 1.1;
}
.stat-label {
  font-size: 0.75rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.6px;
  margin-top: 0.35rem;
  display: block;
}
.stat-ok { color: var(--success); }
.stat-warn { color: var(--warning); }

/* ===== Prediction badge ===== */
.pred-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.5rem;
  text-align: center;
  box-shadow: 0 4px 18px rgba(0,0,0,0.06);
}
.pred-badge {
  display: inline-block;
  padding: 0.55rem 1.1rem;
  border-radius: 10px;
  font-size: 1.5rem;
  font-weight: 800;
  letter-spacing: 0.5px;
  margin-bottom: 1rem;
}
.pred-all {
  background: var(--danger-bg);
  color: var(--danger);
  border: 1px solid #F5B7B1;
}
.pred-normal {
  background: var(--success-bg);
  color: var(--success);
  border: 1px solid #A9DFBF;
}

/* ===== Probability bars ===== */
.prob-row { display: flex; gap: 1rem; margin-top: 0.5rem; }
.prob-col { flex: 1; }
.prob-label {
  font-size: 0.8rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  margin-bottom: 0.25rem;
}
.prob-value {
  font-size: 1.3rem;
  font-weight: 800;
  color: var(--navy);
}
.prob-bar {
  height: 8px;
  background: #E9EEF3;
  border-radius: 6px;
  overflow: hidden;
  margin-top: 0.4rem;
}
.prob-fill {
  height: 100%;
  border-radius: 6px;
}
.normal-fill { background: var(--teal-light); }
.all-fill { background: var(--danger); }

/* ===== Buttons ===== */
button.primary-analyze {
  background: var(--navy) !important;
  color: #fff !important;
  border: none !important;
  border-radius: 10px !important;
  padding: 0.85rem 1.75rem !important;
  font-weight: 700 !important;
  font-size: 1rem !important;
}
button.primary-analyze:hover { background: var(--navy-light) !important; }

/* ===== Section headings ===== */
.section-head {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin: 0 0 1rem 0;
}
.section-head h2 {
  margin: 0;
  font-size: 1.35rem;
  color: var(--navy);
  font-weight: 800;
}

/* ===== Small badges ===== */
.badge {
  display: inline-block;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 0.18rem 0.6rem;
  border-radius: 20px;
  letter-spacing: 0.4px;
}
.badge-ok { background: #E8F8F5; color: var(--success); border: 1px solid #A9DFBF; }
.badge-warn { background: #FCF3CF; color: var(--warning); border: 1px solid #F6E08E; }
.badge-err { background: var(--danger-bg); color: var(--danger); border: 1px solid #F5B7B1; }

/* ===== Disclaimer ===== */
.disclaimer {
  background: var(--warning-bg);
  border: 1px solid #F6E08E;
  border-radius: 10px;
  padding: 1rem 1.25rem;
  font-size: 0.85rem;
  color: var(--warning);
  margin-top: 1rem;
}

/* Responsive: stat tiles stack on narrow screens */
@media (max-width: 640px) {
  .stat-tile { flex: 1 1 100%; }
  .app-header .app-title { font-size: 1.5rem; }
}
"""

# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------

_classifier: Optional[HemoScanClassifier] = None
_classifier_error: Optional[str] = None


def get_classifier() -> Optional[HemoScanClassifier]:
    """Load and cache the trained classifier. Returns None if unavailable."""
    global _classifier, _classifier_error
    if _classifier is not None:
        return _classifier
    if _classifier_error is not None:
        return None
    if not MODEL_PATH.exists():
        _classifier_error = f"No trained model found at {MODEL_PATH}"
        return None
    try:
        _classifier = HemoScanClassifier.load(MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 — report, don't crash the UI
        _classifier_error = str(exc)
        return None
    return _classifier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _badge(text: str, kind: str = "ok") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'


def _status_line(label: str, ok: bool, detail: str = "") -> str:
    badge = _badge("OK" if ok else "NOT AVAILABLE", "ok" if ok else "warn")
    detail_part = f'<span style="color:var(--muted); font-size:0.82rem;"> — {detail}</span>' if detail else ""
    return f'<div style="margin-bottom:0.4rem;"><span style="color:var(--muted); font-size:0.85rem;">{label}</span> {badge}{detail_part}</div>'


def _load_metrics() -> Optional[dict]:
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text())
        except Exception:
            return None
    return None


def _load_dataframe(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def _list_images(raw_root: Path) -> int:
    if not raw_root.exists():
        return 0
    exts = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sum(1 for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def analyze_image(image_path: Optional[str]) -> tuple[str, str, Optional[str]]:
    """Run a real inference on an uploaded image, with Grad-CAM + PDF report.

    Returns (result_html, note_text, pdf_path_or_None).
    """
    if not image_path:
        return (
            '<div class="card"><p style="color:var(--muted);">Upload a blood-smear image to begin.</p></div>',
            "",
            None,
        )

    # --- Image quality validation (reject invalid / unreadable images early) ---
    try:
        info = validate_image(image_path)
    except ImageValidationError as exc:
        return (
            f'<div class="card"><div style="color:var(--danger); font-weight:700;">Invalid image</div>'
            f'<p style="color:var(--muted); font-size:0.9rem;">{exc}</p>'
            f'<p style="color:var(--muted); font-size:0.85rem;">Upload a valid blood-smear image '
            f'(BMP, PNG, JPG, or TIFF) and try again.</p></div>',
            "",
            None,
        )

    classifier = get_classifier()
    if classifier is None:
        hint = _classifier_error or f"No trained model at {MODEL_PATH}"
        return (
            f'<div class="card"><div style="color:var(--danger); font-weight:700;">Model not available</div>'
            f'<p style="color:var(--muted); font-size:0.9rem;">{hint}</p>'
            f'<p style="color:var(--muted); font-size:0.85rem;">Train the model first via the CLI:</p>'
            f'<code style="background:#EEF2F6; padding:0.25rem 0.5rem; border-radius:4px;">'
            f'.\\venv\\Scripts\\python.exe -m hemoscan.cli --train-model --evaluate</code></div>',
            "",
            None,
        )

    try:
        pred = classifier.predict_path(image_path)
    except Exception as exc:  # noqa: BLE001
        return (
            f'<div class="card"><div style="color:var(--danger); font-weight:700;">Prediction failed</div>'
            f'<p style="color:var(--muted); font-size:0.9rem;">{exc}</p></div>',
            "",
            None,
        )

    label = pred["label"]
    prob_all = float(pred["probability_all"])
    prob_normal = float(pred["probability_normal"])
    conf = max(prob_all, prob_normal)

    badge_css = "pred-all" if label == CLASS_ALL else "pred-normal"
    confidence_txt = f"{conf*100:.1f}%"

    if label == CLASS_ALL:
        interpretation = (
            "The model predicts this blood smear shows features consistent with "
            "Acute Lymphoblastic Leukemia (ALL) lymphoid precursors."
        )
        interp_kind = "danger"
    else:
        interpretation = (
            "The model predicts this blood smear shows features consistent with "
            "Normal lymphoid precursors."
        )
        interp_kind = "success"

    html = f"""
    <div class="pred-card">
        <span class="pred-badge {badge_css}">{label}</span>
        <div style="margin-top:0.5rem; color:var(--muted); font-size:0.85rem;">
            Confidence: <b>{confidence_txt}</b>
        </div>
        <div class="prob-row">
            <div class="prob-col">
                <div class="prob-label">Normal</div>
                <div class="prob-value">{prob_normal*100:.1f}%</div>
                <div class="prob-bar"><div class="prob-fill normal-fill" style="width:{prob_normal*100:.0f}%"></div></div>
            </div>
            <div class="prob-col">
                <div class="prob-label">ALL</div>
                <div class="prob-value">{prob_all*100:.1f}%</div>
                <div class="prob-bar"><div class="prob-fill all-fill" style="width:{prob_all*100:.0f}%"></div></div>
            </div>
        </div>
        <div style="margin-top:1rem; padding:0.75rem; border-radius:8px;
                    background:{'#FDECEC' if interp_kind=='danger' else '#E8F8F5'};
                    border:1px solid {'#F5B7B1' if interp_kind=='danger' else '#A9DFBF'};
                    color:{'#C0392B' if interp_kind=='danger' else '#1E8449'};
                    font-size:0.9rem;">
            {interpretation}
        </div>
        <div style="margin-top:0.75rem; color:var(--muted); font-size:0.82rem;">
            A Grad-CAM explainability overlay and a downloadable PDF report have
            been generated for this prediction.
        </div>
    </div>
    """

    # --- Grad-CAM explainability overlay (actual trained model) ---
    gradcam_result = None
    try:
        gradcam_result = classifier.grad_cam(image_path)
    except Exception as exc:  # noqa: BLE001 - Grad-CAM is optional; don't block the report
        gradcam_result = None
        note_suffix = f"\nGrad-CAM skipped: {exc}"
    else:
        note_suffix = ""

    # --- Downloadable PDF report ---
    pdf_path = None
    try:
        pdf_path = generate_pdf_report(image_path, pred, gradcam_result)
    except Exception as exc:  # noqa: BLE001 - report is optional
        pdf_path = None
        note_suffix += f"\nPDF report skipped: {exc}"

    note = (
        f"Prediction: {label} | ALL: {prob_all*100:.2f}% | "
        f"Normal: {prob_normal*100:.2f}% | Confidence: {conf*100:.2f}%{note_suffix}\n"
        "Note: This is a research prototype, not a clinical diagnostic tool."
    )

    # --- Record prediction in history (privacy-safe: no patient identifiers) ---
    model_version = None
    try:
        version = getattr(classifier, "model_version", None)
        if version is not None:
            model_version = version.version_id
    except Exception:
        model_version = None
    record_prediction(
        image_path=image_path,
        label=label,
        probability_all=prob_all,
        probability_normal=prob_normal,
        confidence=conf,
        model_version=model_version,
        gradcam_path=gradcam_result.get("cam_image_path") if gradcam_result else None,
        pdf_path=pdf_path,
        source="app",
    )

    return html, note, str(pdf_path) if pdf_path else None


# ---------------------------------------------------------------------------
# Page builders
# ---------------------------------------------------------------------------

def build_home() -> None:
    """Homepage: overview, status tiles, quick start, disclaimer."""

    model_exists = MODEL_PATH.exists()
    eval_metrics = _load_metrics()
    n_images = _list_images(RAW_DIR)

    gr.HTML(
        f"""
        <div class="app-header">
            <div class="app-title">🩸 HemoScan</div>
            <div class="app-subtitle">
                AI-powered blood-smear cell classification — Acute Lymphoblastic
                Leukemia (ALL) vs Normal lymphoid precursors.
            </div>
        </div>
        """
    )

    gr.Markdown("## Project status")
    with gr.Row():
        stat_model = (
            f"Trained<br><span style='font-size:0.78rem;color:var(--muted);'>MobileNetV2</span>"
            if model_exists else "Not trained"
        )
        stat_model_cls = "stat-ok" if model_exists else "stat-warn"
        stat_data = f"{n_images} images" if n_images else "No data"
        stat_data_cls = "stat-ok" if n_images else "stat-warn"
        stat_eval = (
            f"{eval_metrics['accuracy']*100:.1f}% acc" if eval_metrics else "Not evaluated"
        )
        stat_eval_cls = "stat-ok" if eval_metrics else "stat-warn"

        gr.HTML(
            f"""
            <div class="stat-row">
                <div class="stat-tile {stat_model_cls}">
                    <div class="stat-value">{stat_model}</div>
                    <span class="stat-label">Model</span>
                </div>
                <div class="stat-tile {stat_data_cls}">
                    <div class="stat-value">{stat_data}</div>
                    <span class="stat-label">Dataset (raw)</span>
                </div>
                <div class="stat-tile {stat_eval_cls}">
                    <div class="stat-value">{stat_eval}</div>
                    <span class="stat-label">Last evaluation</span>
                </div>
            </div>
            """
        )

    gr.Markdown("## What HemoScan does")
    with gr.Row():
        with gr.Column(scale=1):
            gr.HTML(
                """
                <div class="card">
                    <h3>🔍 Image Analysis</h3>
                    <p>Upload a blood-smear cell image and receive a real-time
                    prediction (ALL vs Normal) with class probabilities, powered by
                    a MobileNetV2 transfer-learning model.</p>
                </div>
                """
            )
        with gr.Column(scale=1):
            gr.HTML(
                """
                <div class="card">
                    <h3>📊 Performance Dashboard</h3>
                    <p>Review accuracy, macro-F1, per-class precision/recall,
                    confusion matrix, and training/validation curves from the
                    latest evaluation run.</p>
                </div>
                """
            )
        with gr.Column(scale=1):
            gr.HTML(
                """
                <div class="card">
                    <h3>📁 Dataset</h3>
                    <p>Inspect the C-NMC 2019 dataset: class counts, subject-wise
                    train/validation/test splits, and integrity summary.</p>
                </div>
                """
            )

    gr.Markdown("## Quick start")
    gr.HTML(
        """
        <div class="card">
            <ol style="color:var(--muted); font-size:0.92rem; line-height:1.8; margin:0; padding-left:1.2rem;">
                <li><b>Download the dataset:</b> Obtain the C-NMC 2019 dataset from
                    TCIA (DOI: 10.7937/tcia.2019.dc64i46r) and place it under
                    <code>data/raw/</code>.</li>
                <li><b>Import &amp; verify:</b> Run <code>python -m hemoscan.cli --root data/raw --output data/processed</code>
                    to catalogue, verify integrity, and create subject-wise splits.</li>
                <li><b>Train the model:</b> Run <code>python -m hemoscan.cli --train-model --evaluate</code>
                    to train MobileNetV2 and produce evaluation metrics.</li>
                <li><b>Use the app:</b> Upload an image on the <b>Image Analysis</b> page
                    for a real prediction.</li>
            </ol>
        </div>
        """
    )

    gr.HTML(
        """
        <div class="disclaimer">
            <b>Research prototype — not for clinical use.</b> HemoScan is an
            educational/research machine-learning prototype. Its predictions are
            not a substitute for professional medical diagnosis, advice, or
            treatment. Always consult a qualified pathologist or clinician.
        </div>
        """
    )


def build_image_analysis() -> None:
    """Image Analysis page: upload + real prediction."""

    gr.Markdown("## Image Analysis")
    gr.Markdown(
        "Upload a blood-smear cell image (BMP, PNG, JPG, or TIFF). The model will "
        "classify it as **ALL** or **Normal** using the trained MobileNetV2 "
        "network with the inference transform (no augmentation — deterministic)."
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(
                type="filepath",
                label="Upload blood-smear image",
                height=420,
            )
            analyze_btn = gr.Button("Analyze Image", variant="primary", elem_classes=["primary-analyze"])
            gr.Markdown(
                "*Supported formats: BMP, PNG, JPG, JPEG, TIFF. "
                "Images are resized to 224×224 and normalized with ImageNet "
                "statistics before inference.*"
            )
        with gr.Column(scale=1):
            result_html = gr.HTML(
                '<div class="card"><p style="color:var(--muted);">Upload an image and click <b>Analyze Image</b>.</p></div>'
            )
            note_text = gr.Textbox(
                label="Prediction details",
                lines=4,
                interactive=False,
                placeholder="Prediction details will appear here...",
            )
            pdf_download = gr.File(
                label="Download PDF report",
                interactive=False,
                visible=True,
            )

    analyze_btn.click(
        fn=analyze_image,
        inputs=img_input,
        outputs=[result_html, note_text, pdf_download],
    )
    img_input.change(
        fn=analyze_image,
        inputs=img_input,
        outputs=[result_html, note_text, pdf_download],
    )


def build_result_dashboard() -> None:
    """Result Dashboard: per-image predictions from the last evaluation."""

    gr.Markdown("## Result Dashboard")
    gr.Markdown(
        "Per-image predictions and errors from the most recent evaluation run "
        "(labels come from the CSV ground truth — nothing is invented)."
    )

    refresh_btn = gr.Button("Refresh", variant="secondary")

    summary_html = gr.HTML('<div class="card">Click <b>Refresh</b> to load results.</div>')
    per_image_df = gr.DataFrame(
        label="Per-image predictions",
        interactive=False,
        wrap=True,
    )
    incorrect_df = gr.DataFrame(
        label="Incorrect predictions",
        interactive=False,
        wrap=True,
    )

    def _refresh():
        metrics = _load_metrics()
        per_image = _load_dataframe(PER_IMAGE_PATH)
        incorrect = _load_dataframe(INCORRECT_PATH)

        if metrics is None:
            summary = (
                '<div class="card"><div style="color:var(--danger); font-weight:700;">No evaluation results</div>'
                '<p style="color:var(--muted);">Run evaluation first: '
                '<code>python -m hemoscan.cli --evaluate</code></p></div>'
            )
            empty = pd.DataFrame()
            return summary, empty, empty

        n_total = int(metrics.get("n_total", 0))
        n_incorrect = int(metrics.get("n_incorrect", 0))
        acc = float(metrics.get("accuracy", 0.0))
        mf1 = float(metrics.get("macro_f1", 0.0))
        n_correct = n_total - n_incorrect

        summary = f"""
        <div class="card">
            <div class="stat-row">
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{acc*100:.1f}%</div>
                    <span class="stat-label">Accuracy</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{mf1:.3f}</div>
                    <span class="stat-label">Macro-F1</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{n_total}</div>
                    <span class="stat-label">Total predictions</span>
                </div>
                <div class="stat-tile stat-warn">
                    <div class="stat-value">{n_incorrect}</div>
                    <span class="stat-label">Incorrect</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{n_correct}</div>
                    <span class="stat-label">Correct</span>
                </div>
            </div>
        </div>
        """

        if per_image is not None and not per_image.empty:
            display_cols = [
                c for c in ["image_id", "true_label", "predicted_label", "probability_all", "probability_normal", "correct"]
                if c in per_image.columns
            ]
            per_image_show = per_image[display_cols].copy()
            if "probability_all" in per_image_show.columns:
                per_image_show["probability_all"] = per_image_show["probability_all"].map(lambda v: f"{float(v)*100:.1f}%")
            if "probability_normal" in per_image_show.columns:
                per_image_show["probability_normal"] = per_image_show["probability_normal"].map(lambda v: f"{float(v)*100:.1f}%")
        else:
            per_image_show = pd.DataFrame()

        if incorrect is not None and not incorrect.empty:
            show_cols = [
                c for c in ["image_id", "true_label", "predicted_label", "probability_all", "error_type"]
                if c in incorrect.columns
            ]
            incorrect_show = incorrect[show_cols].copy()
            if "probability_all" in incorrect_show.columns:
                incorrect_show["probability_all"] = incorrect_show["probability_all"].map(lambda v: f"{float(v)*100:.1f}%")
        else:
            incorrect_show = pd.DataFrame()

        return summary, per_image_show, incorrect_show

    refresh_btn.click(
        fn=_refresh,
        inputs=None,
        outputs=[summary_html, per_image_df, incorrect_df],
    )
    # Load once on startup
    _summary, _per_image, _incorrect = _refresh()
    summary_html.value = _summary
    per_image_df.value = _per_image
    incorrect_df.value = _incorrect


def build_model_information() -> None:
    """Model Information page: architecture, specs, training config."""

    gr.Markdown("## Model Information")

    classifier = get_classifier()
    history = None
    if HISTORY_PATH.exists():
        try:
            history = json.loads(HISTORY_PATH.read_text())
        except Exception:
            history = None

    if classifier is None:
        gr.HTML(
            f"""
            <div class="card">
                <div style="color:var(--danger); font-weight:700;">No trained model available</div>
                <p style="color:var(--muted);">
                    Train the model first via the CLI:
                    <code style="background:#EEF2F6;padding:0.25rem 0.5rem;border-radius:4px;">
                    python -m hemoscan.cli --train-model --evaluate
                    </code>
                </p>
            </div>
            """
        )
        return

    gr.HTML(
        f"""
        <div class="card">
            <h3>Model status</h3>
            <p style="color:var(--muted); margin:0;">
                {_badge("LOADED", "ok")}
                <span style="color:var(--muted); font-size:0.85rem; margin-left:0.5rem;">
                    Model file: <code>{MODEL_PATH.name}</code>
                </span>
            </p>
        </div>
        """
    )

    gr.Markdown("### Architecture")
    gr.HTML(
        """
        <div class="card">
            <ul style="color:var(--muted); font-size:0.92rem; line-height:1.8; margin:0; padding-left:1.2rem;">
                <li><b>Backbone:</b> MobileNetV2 (ImageNet weights, include_top=False, global average pooling)</li>
                <li><b>Classification head:</b> Dropout(0.3) → Dense(1, activation=sigmoid)</li>
                <li><b>Task:</b> Binary classification — ALL vs Normal lymphoid precursors</li>
                <li><b>Input size:</b> 224 × 224 × 3 (RGB)</li>
                <li><b>Normalization:</b> ImageNet mean/std (MobileNetV2)</li>
                <li><b>Inference transform:</b> validation → RGB → resize → normalize (no augmentation)</li>
                <li><b>Decision threshold:</b> probability ≥ 0.5 → ALL</li>
            </ul>
        </div>
        """
    )

    gr.Markdown("### Training configuration")
    cfg_rows = []
    if history is not None:
        epochs_run = len(history.get("loss", []))
    else:
        epochs_run = "—"
    cfg_rows.append(f"<tr><td>Backbone weights</td><td>ImageNet (pretrained)</td></tr>")
    cfg_rows.append(f"<tr><td>Head</td><td>Dropout(0.3) → Dense(1, sigmoid)</td></tr>")
    cfg_rows.append(f"<tr><td>Loss</td><td>Binary crossentropy</td></tr>")
    cfg_rows.append(f"<tr><td>Epochs run</td><td>{epochs_run}</td></tr>")
    cfg_rows.append(f"<tr><td>Batch size</td><td>Auto (≈16 for ~2 GB RAM)</td></tr>")
    cfg_rows.append(f"<tr><td>Class balancing</td><td>Balanced class weights (sklearn)</td></tr>")
    cfg_rows.append(f"<tr><td>Early stopping</td><td>val_loss, patience=7, restore_best_weights</td></tr>")
    cfg_rows.append(f"<tr><td>LR scheduling</td><td>ReduceLROnPlateau (factor=0.5, patience=3)</td></tr>")
    cfg_rows.append(f"<tr><td>Model checkpoint</td><td>Best by val_loss → models/hemoscan_mobilenetv2_best.keras</td></tr>")
    cfg_rows.append(f"<tr><td>Reproducibility</td><td>Fixed seeds (Python/NumPy/TensorFlow/PYTHONHASHSEED)</td></tr>")

    gr.HTML(
        f"""
        <div class="card">
            <table style="width:100%; border-collapse:collapse; font-size:0.9rem; color:var(--muted);">
                <thead>
                    <tr style="text-align:left;">
                        <th style="padding:0.5rem; border-bottom:1px solid var(--border); color:var(--navy);">Setting</th>
                        <th style="padding:0.5rem; border-bottom:1px solid var(--border); color:var(--navy);">Value</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(cfg_rows)}
                </tbody>
            </table>
        </div>
        """
    )


def build_dataset() -> None:
    """Dataset page: raw/processed status, class counts, splits."""

    gr.Markdown("## Dataset")
    gr.Markdown(
        "C-NMC 2019 dataset status. Ground-truth labels come exclusively from the "
        "CSV files shipped with the dataset — no labels are invented."
    )

    n_raw = _list_images(RAW_DIR)
    processed_exists = PROCESSED_DIR.exists()

    gr.HTML(
        f"""
        <div class="card">
            <div style="display:flex; gap:1rem; flex-wrap:wrap;">
                <div style="flex:1; min-width:200px;">
                    <div style="color:var(--muted); font-size:0.8rem; text-transform:uppercase; letter-spacing:0.5px;">Raw images</div>
                    <div style="font-size:1.5rem; font-weight:800; color:var(--navy);">{n_raw}</div>
                </div>
                <div style="flex:1; min-width:200px;">
                    <div style="color:var(--muted); font-size:0.8rem; text-transform:uppercase; letter-spacing:0.5px;">Processed dir</div>
                    <div style="font-size:1.5rem; font-weight:800; color:var(--navy);">{'Yes' if processed_exists else 'No'}</div>
                </div>
            </div>
        </div>
        """
    )

    gr.Markdown("### How to obtain the dataset")
    gr.HTML(
        """
        <div class="card">
            <p style="color:var(--muted); margin:0 0 0.75rem 0;">
                The C-NMC 2019 dataset is hosted on the Cancer Imaging Archive
                (TCIA). Downloading requires the IBM Aspera Connect browser
                plugin, so it cannot be fetched programmatically by this tool.
            </p>
            <ol style="color:var(--muted); font-size:0.9rem; line-height:1.8; margin:0; padding-left:1.2rem;">
                <li>Visit <a href="https://doi.org/10.7937/tcia.2019.dc64i46r" target="_blank" rel="noopener">TCIA C-NMC 2019 (DOI: 10.7937/tcia.2019.dc64i46r)</a>.</li>
                <li>Install the IBM Aspera Connect browser plugin when prompted.</li>
                <li>Download the dataset files into <code>data/raw/</code> (preserve the original folder structure).</li>
                <li>Run <code>python -m hemoscan.cli --root data/raw --output data/processed</code> to import, verify, and split.</li>
            </ol>
            <p style="color:var(--muted); font-size:0.85rem; margin-top:0.75rem;">
                The original dataset under <code>data/raw/</code> is never modified.
            </p>
        </div>
        """
    )

    if n_raw == 0:
        gr.HTML(
            '<div class="card"><p style="color:var(--muted);">No images found under <code>data/raw/</code>. '
            'Download the dataset (see above) to populate this page.</p></div>'
        )


def build_performance_dashboard() -> None:
    """Performance Dashboard: metrics, plots, overfitting notes."""

    gr.Markdown("## Performance Dashboard")
    gr.Markdown(
        "Real metrics from the latest evaluation run on labelled test data "
        "(the unlabelled final C-NMC test set is intentionally not reported)."
    )

    refresh_btn = gr.Button("Refresh", variant="secondary")

    metrics_html = gr.HTML('<div class="card">Click <b>Refresh</b> to load metrics.</div>')
    per_class_df = gr.DataFrame(label="Per-class metrics", interactive=False, wrap=True)
    cm_image = gr.Image(label="Confusion matrix", interactive=False, height=320)
    history_image = gr.Image(label="Training / validation curves", interactive=False, height=300)
    report_box = gr.Textbox(label="Classification report", lines=12, interactive=False)
    notes_box = gr.Textbox(label="Overfitting diagnosis", lines=6, interactive=False)

    def _refresh():
        metrics = _load_metrics()

        if metrics is None:
            return (
                '<div class="card"><div style="color:var(--danger); font-weight:700;">No evaluation results</div>'
                '<p style="color:var(--muted);">Run evaluation first: '
                '<code>python -m hemoscan.cli --evaluate</code></p></div>',
                pd.DataFrame(),
                None,
                None,
                "No classification report available.",
                "No training history available.",
            )

        acc = float(metrics.get("accuracy", 0.0))
        mf1 = float(metrics.get("macro_f1", 0.0))
        n_total = int(metrics.get("n_total", 0))
        n_incorrect = int(metrics.get("n_incorrect", 0))

        prec = metrics.get("precision_per_class", {})
        rec = metrics.get("recall_per_class", {})
        f1 = metrics.get("f1_per_class", {})

        rows = []
        for cls in (LABEL_NORMAL, LABEL_ALL):
            rows.append({
                "class": cls,
                "precision": f"{prec.get(cls, 0.0)*100:.1f}%",
                "recall": f"{rec.get(cls, 0.0)*100:.1f}%",
                "f1": f"{f1.get(cls, 0.0)*100:.1f}%",
            })
        per_class = pd.DataFrame(rows)

        summary = f"""
        <div class="card">
            <div class="stat-row">
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{acc*100:.1f}%</div>
                    <span class="stat-label">Accuracy</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{mf1:.3f}</div>
                    <span class="stat-label">Macro-F1</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{n_total}</div>
                    <span class="stat-label">Test samples</span>
                </div>
                <div class="stat-tile stat-warn">
                    <div class="stat-value">{n_incorrect}</div>
                    <span class="stat-label">Incorrect</span>
                </div>
            </div>
        </div>
        """

        cm_path = CONFUSION_MATRIX_PATH if CONFUSION_MATRIX_PATH.exists() else None
        hist_path = HISTORY_PLOT_PATH if HISTORY_PLOT_PATH.exists() else None

        report_path = CLASSIFICATION_REPORT_PATH
        report_text = report_path.read_text() if report_path.exists() else "No classification report available."

        notes_lines = []
        for note in (metrics.get("overfitting_notes") or []):
            notes_lines.append(f"• {note}")
        notes_text = "\n".join(notes_lines) if notes_lines else "No overfitting diagnosis available."

        return summary, per_class, cm_path, hist_path, report_text, notes_text

    refresh_btn.click(
        fn=_refresh,
        inputs=None,
        outputs=[metrics_html, per_class_df, cm_image, history_image, report_box, notes_box],
    )
    _summary, _per_class, _cm, _hist, _report, _notes = _refresh()
    metrics_html.value = _summary
    per_class_df.value = _per_class
    cm_image.value = _cm
    history_image.value = _hist
    report_box.value = _report
    notes_box.value = _notes


def build_history() -> None:
    """History page: privacy-safe prediction history with deletion controls."""
    gr.Markdown("## Prediction History")
    gr.Markdown(
        "Every analysis run on the **Image Analysis** page is recorded here. "
        "Privacy by design: no patient names or identifiers are stored, image "
        "bytes are never saved, and the full image path is stored only as a "
        "one-way salted hash that cannot be reversed. Records older than 90 "
        "days are purged automatically."
    )

    stats = get_history_stats()
    gr.HTML(
        f"""
        <div class="card">
            <div class="stat-row">
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{stats['total']}</div>
                    <span class="stat-label">Total records</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{stats['all_count']}</div>
                    <span class="stat-label">ALL predictions</span>
                </div>
                <div class="stat-tile stat-ok">
                    <div class="stat-value">{stats['normal_count']}</div>
                    <span class="stat-label">Normal predictions</span>
                </div>
            </div>
        </div>
        """
    )

    with gr.Row():
        refresh_btn = gr.Button("Refresh", variant="secondary")
        delete_all_btn = gr.Button("Clear all history", variant="stop")
        purge_btn = gr.Button("Purge records older than 90 days", variant="secondary")

    status_box = gr.Textbox(label="Status", interactive=False, visible=False)
    history_df = gr.DataFrame(
        label="Prediction history (newest first)",
        interactive=False,
        wrap=True,
        headers=[
            "id", "timestamp", "image", "label", "P(ALL)", "P(Normal)",
            "confidence", "model_version", "source",
        ],
    )

    def _refresh_history():
        records = list_history(limit=200)
        rows = []
        for r in records:
            rows.append([
                r.id,
                r.timestamp,
                r.image_name,
                r.label,
                f"{r.probability_all*100:.1f}%",
                f"{r.probability_normal*100:.1f}%",
                f"{r.confidence*100:.1f}%",
                r.model_version or "—",
                r.source,
            ])
        return pd.DataFrame(
            rows,
            columns=[
                "id", "timestamp", "image", "label", "P(ALL)", "P(Normal)",
                "confidence", "model_version", "source",
            ],
        )

    def _clear_history():
        n = clear_history()
        return (
            gr.update(value=f"Cleared {n} history record(s).", visible=True),
            _refresh_history(),
        )

    def _purge_history():
        n = purge_old_records()
        return (
            gr.update(value=f"Purged {n} record(s) older than 90 days.", visible=True),
            _refresh_history(),
        )

    def _delete_record(evt: gr.SelectData):
        """Delete the record for the clicked row id."""
        try:
            record_id = int(evt.value[0])
        except Exception:
            return (
                gr.update(value="Could not determine record id to delete.", visible=True),
                _refresh_history(),
            )
        ok = delete_record(record_id)
        if ok:
            return (
                gr.update(value=f"Deleted record #{record_id}.", visible=True),
                _refresh_history(),
            )
        return (
            gr.update(value=f"Record #{record_id} not found.", visible=True),
            _refresh_history(),
        )

    refresh_btn.click(
        fn=_refresh_history,
        inputs=None,
        outputs=history_df,
    )
    delete_all_btn.click(
        fn=_clear_history,
        inputs=None,
        outputs=[status_box, history_df],
    )
    purge_btn.click(
        fn=_purge_history,
        inputs=None,
        outputs=[status_box, history_df],
    )
    history_df.select(
        fn=_delete_record,
        inputs=None,
        outputs=[status_box, history_df],
    )

    # Load once on startup
    history_df.value = _refresh_history()


def build_about() -> None:
    """About page: methodology, dataset, disclaimer."""

    gr.Markdown("## About HemoScan")

    gr.HTML(
        """
        <div class="card">
            <h3>What is HemoScan?</h3>
            <p style="color:var(--muted); line-height:1.6;">
                HemoScan is a research prototype for classifying blood-smear cell
                images into <b>Acute Lymphoblastic Leukemia (ALL)</b> versus
                <b>Normal</b> lymphoid precursors. It uses a MobileNetV2
                transfer-learning backbone pretrained on ImageNet, with a binary
                classification head trained on the C-NMC 2019 dataset.
            </p>
        </div>
        """
    )

    gr.HTML(
        """
        <div class="card">
            <h3>Methodology</h3>
            <ul style="color:var(--muted); font-size:0.92rem; line-height:1.8; margin:0; padding-left:1.2rem;">
                <li><b>Image processing:</b> RGB conversion, 224×224 bilinear resize,
                    MobileNetV2/ImageNet normalization; training-only augmentation
                    (flip, rotation, brightness/contrast, zoom).</li>
                <li><b>Model:</b> MobileNetV2 backbone (ImageNet weights) → Global
                    Average Pooling → Dropout(0.3) → Dense(1, sigmoid).</li>
                <li><b>Training:</b> balanced class weights, early stopping
                    (restore best), ReduceLROnPlateau, ModelCheckpoint (best by val_loss).</li>
                <li><b>Validation strategy:</b> subject-wise train/validation/test
                    split to prevent subject leakage.</li>
                <li><b>Evaluation:</b> accuracy, precision, recall, F1 per class,
                    macro-F1, confusion matrix, classification report, incorrect-prediction
                    analysis, and overfitting diagnosis — on labelled data only.</li>
            </ul>
        </div>
        """
    )

    gr.HTML(
        """
        <div class="card">
            <h3>Dataset</h3>
            <p style="color:var(--muted); line-height:1.6; margin:0 0 0.75rem 0;">
                <b>C-NMC 2019</b> — Cancer Imaging Archive, DOI:
                <a href="https://doi.org/10.7937/tcia.2019.dc64i46r" target="_blank" rel="noopener">
                10.7937/tcia.2019.dc64i46r</a> (CC BY 3.0). Requires manual download
                via the IBM Aspera Connect browser plugin.
            </p>
            <p style="color:var(--muted); font-size:0.85rem; margin:0;">
                Labels are taken exclusively from the dataset's CSV ground truth;
                no labels or images are invented by this tool.
            </p>
        </div>
        """
    )

    gr.HTML(
        """
        <div class="disclaimer">
            <b>Research prototype — not for clinical use.</b> HemoScan is an
            educational/research machine-learning prototype. Its predictions are
            not a substitute for professional medical diagnosis, advice, or
            treatment. Always consult a qualified pathologist or clinician before
            making any medical decision.
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> gr.Blocks:
    """Build and return the Gradio Blocks application."""

    with gr.Blocks(title="HemoScan — ALL vs Normal Cell Classification") as demo:
        gr.Markdown("")  # spacing
        with gr.Tabs(elem_classes=["tabs-container"]):
            with gr.TabItem("🏠 Home"):
                build_home()
            with gr.TabItem("🔍 Image Analysis"):
                build_image_analysis()
            with gr.TabItem("📊 Result Dashboard"):
                build_result_dashboard()
            with gr.TabItem("🧠 Model Information"):
                build_model_information()
            with gr.TabItem("📁 Dataset"):
                build_dataset()
            with gr.TabItem("🗂️ Prediction History"):
                build_history()
            with gr.TabItem("📈 Performance Dashboard"):
                build_performance_dashboard()
            with gr.TabItem("ℹ️ About"):
                build_about()

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    create_app().launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        theme=gr.themes.Base(primary_hue="blue", secondary_hue="slate", neutral_hue="slate"),
        css=CSS,
    )
