@echo off
:: Builds a single-file LANShare.exe with PyInstaller  ->  dist\LANShare.exe
title LANShare - build .exe
cd /d "%~dp0"
python -m pip install -r requirements.txt
python tools\make_icon.py
python -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name LANShare --icon assets\lanshare.ico main.py
echo.
echo Build finished. Your program is: dist\LANShare.exe
echo Copy that single file to both PCs - no Python needed there.
pause
