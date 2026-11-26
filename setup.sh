#!/usr/bin/env bash
# GeoGreen Revolution — setup for macOS / Linux
# Usage:  ./setup.sh        (or: bash setup.sh)
set -euo pipefail
cd "$(dirname "$0")"

echo "=========================================="
echo " GeoGreen Revolution - Setup (macOS/Linux)"
echo "=========================================="

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "[ERROR] $PY not found. Install Python 3.10+ (https://www.python.org/downloads/)." >&2
    exit 1
fi
"$PY" - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"[ERROR] Python 3.10+ required, found {sys.version.split()[0]}")
EOF
echo "[INFO] Using: $("$PY" --version)"

if [ ! -d venv ]; then
    echo "[INFO] Creating virtual environment in ./venv ..."
    "$PY" -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

echo "[INFO] Installing requirements..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# data/ is not committed to git — create sample data on a fresh clone
if ! ls data/satellite/*.tif >/dev/null 2>&1; then
    echo "[INFO] No satellite data found - generating sample data..."
    python generate_dummy_data.py
fi

cat <<'EOF'

==========================================
 Setup complete!

 Activate the env:   source venv/bin/activate
 Run the pipeline:   python src/main.py
 Run the dashboard:  streamlit run app.py
==========================================
EOF
