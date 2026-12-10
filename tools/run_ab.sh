#!/bin/sh
# Sequential A/B runs so the 16 GB machine never holds two full-resolution
# stacks at once.  All deliverables land in "program test/outputs".
# Usage:  sh tools/run_ab.sh [start-index] [--full]
set -u
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
BENCH=tools/bench_core.py
OUT="/Users/liammecklenburg/Desktop/program test/outputs"
mkdir -p "$OUT"

DIM=""
[ "${2:-}" = "--full" ] && DIM="" || DIM="--review-dim 2000"

new_run() {
    label=$1; shift
    mkdir -p "$OUT/$label"
    echo "=== $label  $(date +%H:%M:%S)"
    PYTHONPATH=. "$PY" "$BENCH" --out "$OUT/$label" $DIM "$@" \
        || echo "!!! $label failed"
    echo "=== $label done $(date +%H:%M:%S)  free:$(df -g / | tail -1 | awk '{print $4}')G"
}

base_run() {
    label=$1; shift
    mkdir -p "$OUT/$label"
    echo "=== $label  $(date +%H:%M:%S)"
    NSP_ROOT=/tmp/nsp_baseline PYTHONPATH=/tmp/nsp_baseline \
        "$PY" "$BENCH" --out "$OUT/$label" $DIM "$@" \
        || echo "!!! $label failed"
    echo "=== $label done $(date +%H:%M:%S)  free:$(df -g / | tail -1 | awk '{print $4}')G"
}

CORE="/Users/liammecklenburg/Desktop/program test/core test input"
TRAIL="/Users/liammecklenburg/Desktop/program test/trail test input"

START=${1:-1}
[ "$START" = "--full" ] && START=1
step=0
while IFS='|' read -r label kind src extra; do
    [ -z "$label" ] && continue
    step=$((step + 1))
    [ "$step" -lt "$START" ] && continue
    # shellcheck disable=SC2086
    set -- $extra
    if [ "$kind" = "base" ]; then
        base_run "$label" --src "$src" "$@"
    else
        new_run "$label" --src "$src" "$@"
    fi
done <<LIST
stars/core|new|$CORE|--mode stars --method freeze
stars/trail-set|new|$TRAIL|--mode stars --method freeze
trails/core|new|$CORE|--mode trails --method freeze --gap-fill
trails/trail-set|new|$TRAIL|--mode trails --method freeze --gap-fill
baseline/stars/core|base|$CORE|--mode stars --method select
baseline/stars/trail-set|base|$TRAIL|--mode stars --method select
baseline/trails/core|base|$CORE|--mode trails --method freeze --gap-fill
baseline/trails/trail-set|base|$TRAIL|--mode trails --method freeze --gap-fill
LIST
