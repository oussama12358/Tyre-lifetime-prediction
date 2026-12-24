#!/usr/bin/env bash
# Linux/macOS one-shot setup:  ./setup.sh [fast]
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
MODE=""; [ "${1:-}" = "fast" ] && MODE="--mode fast"
python scripts/generate_data.py $MODE
python scripts/train.py $MODE
python scripts/evaluate.py $MODE
echo "Done. Launch the dashboard with: streamlit run app/Home.py"
