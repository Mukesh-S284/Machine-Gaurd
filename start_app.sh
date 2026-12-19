#!/usr/bin/env bash
set -euo pipefail

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
fi

.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port "${API_PORT:-8000}" &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT

exec .venv/bin/streamlit run app.py --server.port "${STREAMLIT_PORT:-8501}" --server.address 0.0.0.0 --server.headless true
