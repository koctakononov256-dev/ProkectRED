@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    echo Run windows\setup_windows.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" WorkerEXP_Qt.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
