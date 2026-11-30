@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install --only-binary=:all: --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r windows\requirements-windows.txt
if errorlevel 1 goto failed
echo Setup complete. Start windows\run_windows.cmd.
exit /b 0
:failed
echo Setup failed. Check for Python 3.12 x64 and internet access.
pause
exit /b 1
