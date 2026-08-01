@echo off
rem Repair models: checks every OCR model, deletes ONLY the broken model
rem directories, then re-downloads them from the official Pix2Text repos.
rem Safe to run multiple times. Does NOT touch any other files.
chcp 65001 >nul
setlocal
cd /d "%~dp0"
title Repair OCR Models

set "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1"

if not exist ".venv\Scripts\python.exe" (
  echo The virtual environment was not found.
  echo Please run start.bat once to create it, then run this file again.
  echo.
  pause
  exit /b 1
)

echo ========================================
echo Repair OCR Models
echo ========================================
echo.
echo [1/2] Checking model integrity...
".venv\Scripts\python.exe" -u "model_manager.py" status
if errorlevel 1 goto failed
echo.
echo [2/2] Removing only broken models and re-downloading...
echo (Large models are hundreds of MB. Progress is shown below.)
echo.
".venv\Scripts\python.exe" -u "model_manager.py" repair
if errorlevel 1 goto failed
echo.
echo All models are ready. You can close this window and run start.bat.
echo.
pause
exit /b 0

:failed
echo.
echo Model repair failed. Common causes:
echo   - No internet connection to huggingface.co
echo   - Your local proxy software (e.g. Clash on 127.0.0.1:7890) is not running
echo Fix the network, then run this file again. Interrupted downloads resume automatically.
echo.
pause
exit /b 1
