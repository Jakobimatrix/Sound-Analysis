#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=python3.13
VENV=.venv

if [ ! -x "$VENV/bin/python" ]; then
    echo "Creating virtual environment..."
    "$PYTHON" -m venv "$VENV"
fi

echo "Installing requirements..."
"$VENV/bin/python" -m pip install -r requirements.txt

echo "Setup complete."