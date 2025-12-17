#!/bin/bash
# Launch Gaslight Eval Dashboard
#
# Usage:
#   ./ui/run_dashboard.sh
#   ./ui/run_dashboard.sh --port 8502

PORT=${1:-8501}

echo "Starting Gaslight Eval Dashboard on port $PORT"
echo "Open http://localhost:$PORT in your browser"
echo ""

cd "$(dirname "$0")/.."
streamlit run ui/app.py --server.port "$PORT" --server.headless true
