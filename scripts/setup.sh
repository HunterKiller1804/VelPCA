#!/usr/bin/env bash
# Create .venv with Python 3.12 to 3.15 and install the pinned packages.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
check() { "$1" -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 15) else 1)'; }
if [[ ! -x .venv/bin/python ]]; then
  PY="${PYTHON:-python3}"
  check "$PY" || { echo "Python 3.12 to 3.15 is needed (see README). Set PYTHON=/path/to/python3" >&2; exit 1; }
  "$PY" -m venv .venv
fi
check .venv/bin/python || { echo ".venv is not Python 3.12 to 3.15; remove it and run this script again" >&2; exit 1; }
.venv/bin/python -m pip install -r requirements.txt
echo 'Ready. Check the inputs with: .venv/bin/python run.py --all --check-only'
