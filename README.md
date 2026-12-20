# HemoScan: AI-Powered Blood-Smear Cell Classification for Acute Lymphoblastic Leukemia (ALL) Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-orange.svg)](https://tensorflow.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.34-brightgreen.svg)](https://gradio.app/)
[![License: CC BY 3.0](https://img.shields.io/badge/License-CC%20BY%203.0-lightgrey.svg)](https://creativecommons.org/licenses/by/3.0/)

**HemoScan** is a professional, production-grade machine learning web application and diagnostic support tool for classifying blood-smear cell images into **Acute Lymphoblastic Leukemia (ALL)** versus **Normal** lymphoid precursors. Built using transfer learning with **MobileNetV2**, HemoScan features model explainability (Grad-CAM), batch image processing, downloadable PDF medical reports, privacy-safe prediction history, image quality validation, and model version tracking.

---

## Key Features

1. **MobileNetV2 Transfer Learning**: Pretrained ImageNet backbone with a custom binary classification head (`GlobalAveragePooling2D` → `Dropout(0.3)` → `Dense(1, sigmoid)`).
2. **Grad-CAM Explainability**: Visualizes localized regions responsible for model predictions using gradients from the actual trained model's last convolutional layer.
3. **Downloadable PDF Medical Reports**: Automated ReportLab PDF generation embedding prediction badges, confidence scores, probability breakdowns, and Grad-CAM overlays (with privacy controls).
4. **Prediction History with Privacy Safeguards**: Local SQLite store recording predictions without patient names, IDs, or image bytes. Stores only image filenames and one-way salted SHA-256 path hashes, with automatic retention purging (90 days) and manual deletion.
5. **Image Quality Validation**: Pre-inference validation rejecting unreadable, corrupted, or oversized (>4096px) images.
6. **Model Version Tracking**: SHA-256 content hashing for loaded models with version registry (`models/versions.json`) ensuring full traceability.
7. **Interactive Gradio Web App**: 7-tab medical navy/white interface covering Home, Image Analysis, Result Dashboard, Model Information, Dataset, Performance Dashboard, and Prediction History.

---

## Project Structure

```
D:/hemoscan/
├── data/
│   ├── raw/                  # C-NMC 2019 dataset (never modified)
│   └── processed/            # Subject-wise train/val/test splits & visual examples
├── models/
│   ├── hemoscan_mobilenetv2_best.keras  # Saved best model (9.6 MB)
│   ├── versions.json         # Model version registry
│   └── history/              # SQLite prediction history database
├── evaluation/               # Metrics, confusion matrix, classification report, PDFs
├── src/
│   └── hemoscan/
│       ├── __init__.py
│       ├── app.py            # Gradio web application (7 tabs)
│       ├── cli.py            # Command-line interface
│       ├── dataset.py        # Dataset discovery & subject-wise splitting
│       ├── model.py          # MobileNetV2 classifier, Grad-CAM, PDF generator
│       ├── model_versioning.py # SHA-256 model version tracking
│       ├── pipeline.py       # Image validation, transforms, augmentation
│       └── prediction_history.py # Privacy-safe SQLite prediction history
├── DEPLOYMENT.md             # Local & Hugging Face Spaces deployment guide
├── PORTFOLIO.md              # Complete placement portfolio & documentation
└── pyproject.toml            # Build system and dependencies
```

---

## Installation & Quick Start

### 1. Clone & Setup Virtual Environment
```bash
cd D:/hemoscan
python -m venv venv
source venv/Scripts/activate  # On Windows Git Bash
pip install --upgrade pip
pip install -e .
```

### 2. Run Comprehensive Test Suite
```bash
PYTHONPATH=src python test_comprehensive.py
```

### 3. Launch Web Application
```bash
PYTHONPATH=src python -m hemoscan.app
```
Open your browser at `http://127.0.0.1:7860`.

---

## License
Distributed under the **Creative Commons Attribution 3.0 Unported (CC BY 3.0)** license, matching the C-NMC 2019 dataset terms.
