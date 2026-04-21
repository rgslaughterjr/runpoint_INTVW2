#!/usr/bin/env bash
set -e

if [ ! -d ".venv" ]; then
  echo "ERROR: .venv not found. Run: python -m venv .venv && pip install -r requirements.txt"
  exit 1
fi

source .venv/bin/activate
echo "Virtual environment activated."

python -c "import anthropic, pinecone, pypdf, rich" 2>/dev/null \
  && echo "Key packages: OK" \
  || echo "WARNING: some packages missing — run pip install -r requirements.txt"

echo ""
echo "Next steps:"
echo "  python main.py   # start the agent"
echo "  deactivate       # exit the venv"
