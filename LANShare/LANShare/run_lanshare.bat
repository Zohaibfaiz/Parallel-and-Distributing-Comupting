@echo off
title LANShare - LAN-Based File Transfer
cd /d "%~dp0"
python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not in PATH. Install Python 3.9+ from python.org
    pause & exit /b 1
)
python -c "import PySide6, psutil" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages (one time only)...
    python -m pip install -r requirements.txt
)
python main.py %*
if errorlevel 1 pause
