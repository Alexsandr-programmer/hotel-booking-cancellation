@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PY_EXE=python"
if exist "%LOCALAPPDATA%\Microsoft\WindowsApps\python3.13.exe" set "PY_EXE=%LOCALAPPDATA%\Microsoft\WindowsApps\python3.13.exe"
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"
echo http://127.0.0.1:8765/   -   Ctrl+C to stop
"%PY_EXE%" -B app.py --open
if errorlevel 1 pause
