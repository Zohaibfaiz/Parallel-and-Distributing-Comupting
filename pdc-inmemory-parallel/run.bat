@echo off
rem One-click launcher for Windows: creates a virtual environment, installs deps, starts the app.
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
python main.py
