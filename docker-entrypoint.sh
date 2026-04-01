#!/bin/bash
set -e

echo "🚀 Starting AI Disaster Response Assistant..."
echo "   Backend  → http://localhost:8000"
echo "   Dashboard → http://localhost:8501"

# Start backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --log-level info &
BACKEND_PID=$!

# Wait for backend to be ready
echo "⏳ Waiting for backend..."
sleep 5

# Start Streamlit
streamlit run dashboard/streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false \
    --theme.base dark \
    --theme.primaryColor "#818cf8" \
    --theme.backgroundColor "#0f0f1a" \
    --theme.secondaryBackgroundColor "#111128" \
    --theme.textColor "#e2e8f0" &

STREAMLIT_PID=$!

# Handle shutdown properly
trap "kill $BACKEND_PID $STREAMLIT_PID" SIGINT SIGTERM

wait $BACKEND_PID $STREAMLIT_PID