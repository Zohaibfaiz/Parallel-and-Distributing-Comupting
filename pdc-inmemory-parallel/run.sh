#!/usr/bin/env bash
# One-command launcher for Linux / macOS: creates a virtual environment, installs deps, starts the app.
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY -c "import tkinter" 2>/dev/null || { echo "Tkinter is missing. Linux: sudo apt install python3-tk   macOS: brew install python-tk"; exit 1; }
[ -d .venv ] || $PY -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python main.py
