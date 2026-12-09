#!/usr/bin/env bash
# run_all.sh -- set up, train, evaluate and test HydroPulse-SVR (v1.3).
#
# Usage (from the 05_Code folder; Linux, macOS, or Git Bash on Windows):
#   bash run_all.sh            # flexible versions (requirements.txt)
#   bash run_all.sh --lock     # exact versions (requirements-lock.txt)
#
# Input datasets are in ./data (paths are set in config.py).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

REQ=requirements.txt
if [ "${1:-}" = "--lock" ]; then REQ=requirements-lock.txt; fi

find_venv_python() {
  if [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe   # Windows layout (Git Bash)
  elif [ -x .venv/bin/python ]; then echo .venv/bin/python                  # Linux / macOS layout
  fi
}

# 1. Virtual environment
PY="$(find_venv_python)"
if [ -z "$PY" ]; then
  echo "Creating virtual environment in .venv"
  if command -v python3 >/dev/null 2>&1; then python3 -m venv .venv
  elif command -v python >/dev/null 2>&1; then python -m venv .venv
  else echo "Python 3 was not found on PATH. Install Python 3.10 or newer first." >&2; exit 1
  fi
  PY="$(find_venv_python)"
  [ -n "$PY" ] || { echo "Could not create .venv" >&2; exit 1; }
fi

# 2. pip may be missing from an older .venv; add it if so
if ! "$PY" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"; then
  echo "=== Installing pip (ensurepip) ==="
  "$PY" -m ensurepip --upgrade
fi

# 3. Dependencies
echo "=== Installing $REQ ==="
"$PY" -m pip install -r "$REQ"

# 4. Pipeline: train, evaluate, test
echo; echo "=== Training (train_model.py) ===";               "$PY" -X utf8 train_model.py
echo; echo "=== Extended evaluation (evaluation.py) ===";     "$PY" -X utf8 evaluation.py
echo; echo "=== Unit tests ===";                              "$PY" -X utf8 -m unittest discover -s tests -v

echo
echo "All steps finished. Start the dashboard with:"
echo "    $PY -m streamlit run dashboard.py"
echo "and open http://localhost:8501"
