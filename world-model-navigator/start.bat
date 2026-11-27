@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the virtual environment and install requirements first. See README.md.
  pause
  exit /b 1
)
echo Open http://localhost:5173
".venv\Scripts\python.exe" run_app.py
pause
