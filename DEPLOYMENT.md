# HemoScan Deployment Guide

This guide covers local deployment and Hugging Face Spaces deployment for **HemoScan**.

---

## 1. Local Deployment

### Prerequisites
* Python 3.10 or 3.11 (64-bit)
* Git

### Step-by-Step Instructions

1. **Clone or navigate to the project directory:**
   ```bash
   cd D:/hemoscan
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows (Git Bash / PowerShell):
   source venv/Scripts/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -e .
   ```

4. **Verify installation & run tests:**
   ```bash
   PYTHONPATH=src python test_comprehensive.py
   ```

5. **Launch the Gradio web application:**
   ```bash
   PYTHONPATH=src python -m hemoscan.app
   ```
   Open your browser at `http://127.0.0.1:7860`.

---

## 2. Hugging Face Spaces Deployment

HemoScan is structured as a standard Gradio app, making deployment to Hugging Face Spaces straightforward.

### Prerequisites
* A Hugging Face account ([huggingface.co](https://huggingface.co))
* Git and Git LFS installed (`git lfs install`)

### Step-by-Step Instructions

1. **Create a new Space on Hugging Face:**
   * Go to [huggingface.co/spaces](https://huggingface.co/spaces) and click **Create new Space**.
   * Space name: `hemoscan` (or your preferred name)
   * License: `cc-by-3.0` (matching C-NMC 2019)
   * SDK: **Gradio**
   * Visibility: Public or Private

2. **Clone your Space repository locally:**
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/hemoscan
   cd hemoscan
   ```

3. **Configure Git LFS to track model files (`.keras`):**
   ```bash
   git lfs track "*.keras"
   git lfs track "*.db"
   git add .gitattributes
   ```

4. **Copy HemoScan files into the Space repository:**
   * Copy `src/hemoscan/`, `models/hemoscan_mobilenetv2_best.keras`, `models/versions.json`, and `pyproject.toml`.
   * Create an entrypoint `app.py` at the root of the Space repository:
     ```python
     from hemoscan.app import create_app

     if __name__ == "__main__":
         demo = create_app()
         demo.launch(server_name="0.0.0.0", server_port=7860)
     ```

5. **Create a `requirements.txt` file:**
   ```text
   gradio>=6.0.0
   tensorflow>=2.15.0
   numpy>=1.24.0
   pandas>=2.0.0
   matplotlib>=3.7.0
   reportlab>=5.0.0
   pillow>=10.0.0
   scikit-learn>=1.3.0
   psutil>=5.9.0
   ```

6. **Commit and push to Hugging Face:**
   ```bash
   git add .
   git commit -m "Deploy HemoScan to Hugging Face Spaces"
   git push
   ```

7. **Verify Space status:**
   * Monitor the build logs on your Hugging Face Space dashboard until the build status shows **Running**.
   * Test the live Space URL in your browser.

*Note: In accordance with deployment safety protocols, deployment success is verified via build logs and runtime testing after push.*
