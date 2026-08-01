@echo off
rem Repair dependencies: forces a fresh install of the Python packages,
rem then starts the app. Does NOT touch the downloaded models.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Repair Free Local Formula OCR
if exist ".venv\formula_ocr_ready.txt" del /q ".venv\formula_ocr_ready.txt"
echo The dependency marker was removed.
echo start.bat will reinstall or repair all required packages.
echo.
call start.bat
