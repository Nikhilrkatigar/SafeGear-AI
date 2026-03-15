#!/bin/bash
# Quick start script for PPE Detection System
# Usage: bash run.sh [camera_index|video_file]

SOURCE=${1:-0}

echo "=========================================="
echo "  PPE Safety Monitor — CodeFiesta 6.0"
echo "=========================================="
echo "  Source: $SOURCE"
echo "  Dashboard: http://localhost:5000"
echo "=========================================="

# Install deps if needed
if ! python -c "import flask" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Create dirs
mkdir -p models logs static/uploads

# Start Flask app
python app.py --source "$SOURCE" --port 5000
