#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
if [[ ! -f .venv/bin/python ]]; then echo 'First run: bash scripts/setup.sh' >&2; exit 1; fi
exec .venv/bin/python -u render_videos.py "$@"
