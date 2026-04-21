#!/usr/bin/env bash
set -e

if [ ! -f ".env" ]; then
  echo "ERROR: .env not found. Copy .env.example and fill in your API keys."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "ERROR: .venv not found. Run: python -m venv .venv && pip install -r requirements.txt"
  exit 1
fi

source .venv/bin/activate
python main.py
