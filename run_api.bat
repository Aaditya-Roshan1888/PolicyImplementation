@echo off
REM Starts the PolicyGuardAI web page and API on http://127.0.0.1:8000
REM Double-click this file, or run it from a terminal in the project folder.
cd /d "%~dp0"
echo Starting PolicyGuardAI... open http://127.0.0.1:8000 in your browser.
echo (Press Ctrl+C in this window to stop it.)
start "" http://127.0.0.1:8000
venv311\Scripts\python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
pause
