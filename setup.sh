#!/bin/zsh
# One-time setup for Nightscape Studio: Python environment, icon and app bundle.
set -euo pipefail
cd "$(dirname "$0")"

echo "──────────────────────────────────────────────"
echo "  Nightscape Studio — setup"
echo "──────────────────────────────────────────────"

# ---- pick a compatible Python -------------------------------------------------
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  done
fi
if [ -z "$PYTHON" ]; then
  echo "No Python 3 interpreter found."
  echo "Install Python 3.12 (for example: brew install python@3.12) and run this again."
  exit 1
fi

"$PYTHON" - <<'PY'
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    raise SystemExit(
        "Nightscape Studio needs Python 3.10–3.12 (found %s).\n"
        "Install Python 3.12, then run setup.sh again."
        % sys.version.split()[0]
    )
PY
echo "Using $("$PYTHON" -V) at $(command -v "$PYTHON")"

# ---- virtual environment ------------------------------------------------------
if [ ! -x ".venv/bin/python" ]; then
  echo "Creating .venv…"
  "$PYTHON" -m venv .venv
else
  echo "Using existing .venv"
fi

echo "Installing dependencies (this can take a minute)…"
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt

# ---- icon + app bundle --------------------------------------------------------
echo "Rendering the application icon…"
.venv/bin/python tools/make_icon.py

echo "Building the app bundle…"
.venv/bin/python tools/build_app.py

chmod +x "Nightscape Studio.command" setup.sh

echo ""
echo "Done. Double-click “Nightscape Studio.app” or “Nightscape Studio.command”."
echo "On first launch macOS may ask for permission to open the app — allow it."
