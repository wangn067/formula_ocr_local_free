@echo off
rem Free Local Formula OCR - Windows launcher
rem Keep this file in CRLF line endings.
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Free Local Formula OCR

rem Only affects this window and its child processes (never the system).
rem torch>=2.6 defaults to weights_only=True which breaks DocLayout-YOLO.
set "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1"

call :find_python
if defined PY_KIND goto python_ready

:python_missing
echo.
echo Python 3.10 or 3.11 is required by Pix2Text.
echo Your existing Python 3.12 can remain installed side by side.
echo.
where winget.exe >nul 2>nul
if errorlevel 1 goto no_winget
choice /C YN /N /M "Install Python 3.11 automatically with winget? [Y/N]: "
if errorlevel 2 goto cancelled
echo.
echo Installing Python 3.11 for the current user...
winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
if errorlevel 1 goto install_failed
set "PATH=%LocalAppData%\Programs\Python\Python311;%LocalAppData%\Programs\Python\Python311\Scripts;%PATH%"
call :find_python
if not defined PY_KIND goto install_failed
goto python_ready

:no_winget
echo winget was not found.
echo Please install Python 3.11 from python.org, then run start.bat again.
echo Keep "Add Python to PATH" enabled during installation.
goto failed

:cancelled
echo Installation cancelled.
goto failed

:install_failed
echo Python 3.11 could not be installed automatically.
echo Please install Python 3.11 manually and run start.bat again.
goto failed

:python_ready
echo ========================================
echo Free Local Formula OCR
echo ========================================
echo.
echo [1/4] Preparing the Python 3.10/3.11 environment...
if exist ".venv\Scripts\python.exe" goto verify_venv
call :create_venv
if errorlevel 1 goto failed

:verify_venv
".venv\Scripts\python.exe" -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,12)" >nul 2>nul
if not errorlevel 1 goto install_deps
echo The old virtual environment uses an incompatible Python version.
echo Renaming it to .venv.bak and building a new one (old files are kept)...
if exist ".venv.bak" rmdir /s /q ".venv.bak"
rename ".venv" ".venv.bak"
call :create_venv
if errorlevel 1 goto failed

:install_deps
echo [2/4] Checking local OCR components...
if exist ".venv\formula_ocr_ready.txt" goto verify_deps
call :install_packages
if errorlevel 1 goto failed
goto mark_ready

:verify_deps
".venv\Scripts\python.exe" -c "import flask, PIL, pypdf, pix2text, pypandoc, torch" >nul 2>nul
if not errorlevel 1 goto start_app
echo A dependency is missing. Repairing the environment...
del /q ".venv\formula_ocr_ready.txt" >nul 2>nul
call :install_packages
if errorlevel 1 goto failed

:mark_ready
> ".venv\formula_ocr_ready.txt" echo ready

:start_app
echo [3/4] Components are ready.
echo [4/4] Starting the local web app...
echo.
echo Open this address if the browser does not open automatically:
echo http://127.0.0.1:8765
echo.
echo Keep this window open. Press Ctrl+C to stop the app.
echo The first OCR job downloads open-source models (about 400 MB) and may take a while.
echo Models are stored in %%APPDATA%%\pix2text and are downloaded only once.
echo.
".venv\Scripts\python.exe" "launcher.py"
if errorlevel 1 goto failed
exit /b 0

:find_python
set "PY_KIND="
set "PY_EXE="
py.exe -3.11 -c "import sys; assert sys.version_info[:2] == (3,11)" >nul 2>nul
if not errorlevel 1 (
  set "PY_KIND=PY311"
  exit /b 0
)
py.exe -3.10 -c "import sys; assert sys.version_info[:2] == (3,10)" >nul 2>nul
if not errorlevel 1 (
  set "PY_KIND=PY310"
  exit /b 0
)
if exist "%LocalAppData%\Programs\Python\Python311\python.exe" (
  set "PY_KIND=EXE"
  set "PY_EXE=%LocalAppData%\Programs\Python\Python311\python.exe"
  exit /b 0
)
if exist "%LocalAppData%\Programs\Python\Python310\python.exe" (
  set "PY_KIND=EXE"
  set "PY_EXE=%LocalAppData%\Programs\Python\Python310\python.exe"
  exit /b 0
)
python.exe -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,12)" >nul 2>nul
if not errorlevel 1 (
  set "PY_KIND=PYTHON"
  exit /b 0
)
exit /b 0

:create_venv
if "%PY_KIND%"=="PY311" (
  py.exe -3.11 -m venv ".venv"
  if errorlevel 1 exit /b 1
  exit /b 0
)
if "%PY_KIND%"=="PY310" (
  py.exe -3.10 -m venv ".venv"
  if errorlevel 1 exit /b 1
  exit /b 0
)
if "%PY_KIND%"=="PYTHON" (
  python.exe -m venv ".venv"
  if errorlevel 1 exit /b 1
  exit /b 0
)
if "%PY_KIND%"=="EXE" (
  "%PY_EXE%" -m venv ".venv"
  if errorlevel 1 exit /b 1
  exit /b 0
)
exit /b 1

:install_packages
echo Installing open-source OCR packages. This can take 10-30 minutes on the first run.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --prefer-binary -r "requirements.txt"
if errorlevel 1 exit /b 1
exit /b 0

:failed
echo.
echo Startup failed. Review the message above.
echo You can also run repair.bat (reinstall dependencies) or repair_model.bat (redownload models).
echo.
pause
exit /b 1
