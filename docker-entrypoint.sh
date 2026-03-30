#!/bin/bash
# ── Docker entrypoint: starts FastAPI backend + Streamlit dashboard ──────────
set -e

echo "🚀 Starting AI Disaster Response Assistant..."
echo "   Backend  → http://localhost:8000"
echo "   Dashboard → http://localhost:8501"

# Start FastAPI backend in background
uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level info &
BACKEND_PID=$!

# Give backend a moment to start
sleep 3

# Start Streamlit dashboard
streamlit run dashboard/streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false \
    --theme.base dark \
    --theme.primaryColor "#818cf8" \
    --theme.backgroundColor "#0f0f1a" \
    --theme.secondaryBackgroundColor "#111128" \
    --theme.textColor "#e2e8f0"

# Keep alive
wait $BACKEND_PID
