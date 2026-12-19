@echo off
title MachineGuard AI Launcher
echo Starting MachineGuard AI (FastAPI backend + Streamlit frontend)...
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    .venv\Scripts\pip.exe install -r requirements.txt
)
if not exist ".env" (
    copy .env.example .env >nul
)
start "MachineGuard AI API (Port 8000)" .venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
timeout /t 2 /nobreak >nul
echo Opening Streamlit UI on http://localhost:8501 ...
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
