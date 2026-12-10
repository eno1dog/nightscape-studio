#!/bin/zsh
# Double-click this file to launch Nightscape Studio.
set -u
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: setting up the Python environment…"
  ./setup.sh || {
    echo
    echo "Setup failed. Press any key to close."
    read -k 1
    exit 1
  }
fi

status=0
.venv/bin/python -m milkyway_stacker "$@" || status=$?
if [ "$status" -ne 0 ]; then
  echo
  echo "Nightscape Studio exited with an error (code $status)."
  echo "Press any key to close."
  read -k 1
fi
exit "$status"
