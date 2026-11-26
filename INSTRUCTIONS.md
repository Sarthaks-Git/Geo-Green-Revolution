# How to Run GeoGreen Revolution

Works on **Windows, macOS and Linux**. Needs **Python 3.10+**.

## 1. Install Python
Download Python 3.10+ from [python.org](https://www.python.org/downloads/).
On Windows, tick **"Add Python to PATH"** during installation, then reopen your terminal.

## 2. One-step setup (recommended)
From the project folder:

| OS | Command |
|----|---------|
| Windows | double-click `setup.bat` (or run it from Command Prompt) |
| macOS / Linux | `bash setup.sh` |

The script creates a `venv/` virtual environment, installs `requirements.txt`, and —
because `data/` is not stored in git — generates sample data on a fresh clone.

### Manual setup (same thing, step by step)
```bash
python -m venv venv
# Windows:        venv\Scripts\activate
# macOS / Linux:  source venv/bin/activate
pip install -r requirements.txt
python generate_dummy_data.py      # only if data/ is empty
```

## 3. Run it
**Dashboard (best for presentations):**
```bash
streamlit run app.py
```
Opens at http://localhost:8501.

**Command-line pipeline (writes maps + CSV + report into `output/`):**
```bash
python src/main.py
```

## Data
- `data/` and `output/` are git-ignored. A fresh clone has **no data** — run
  `python generate_dummy_data.py` (synthetic Sehore data) or follow
  `python download_data.py` for real Sentinel-2 / WorldCover data.
- To clear old results: `python clean_up.py`.

## Optional extras
- **OCR** (`src/ocr_utils.py`, reads coordinates printed on images) is **not** used by the
  dashboard. Only install it if you need it — it pulls in PyTorch (~2 GB):
  `pip install -r requirements-ocr.txt`
- **Tests:** `pip install -r requirements-dev.txt && pytest`
