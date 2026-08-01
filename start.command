#!/bin/bash
set -e
cd "$(dirname "$0")"
PYTHON=""
for candidate in python3.11 python3.10; do
  if command -v "$candidate" >/dev/null 2>&1; then PYTHON="$candidate"; break; fi
done
if [ -z "$PYTHON" ]; then
  echo "Pix2Text requires Python 3.10 or 3.11. Install it first, then run this file again."
  read -r -p "Press Enter to close..."
  exit 1
fi
if [ ! -x .venv/bin/python ]; then "$PYTHON" -m venv .venv; fi
if [ ! -f .venv/formula_ocr_ready.txt ]; then
  .venv/bin/python -m pip install --upgrade pip setuptools wheel
  .venv/bin/python -m pip install --prefer-binary -r requirements.txt
  echo ready > .venv/formula_ocr_ready.txt
fi
.venv/bin/python app.py
