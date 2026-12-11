#!/bin/sh
# Sequential A/B runs so the 16 GB machine never holds two full-resolution
# stacks at once.  Deliverables land in `_runs/ab` by default; override with
# NIGHTSCAPE_OUT.  The frame folders default to `../program test/...` beside the
# repo and can be overridden with NIGHTSCAPE_CORE / NIGHTSCAPE_TRAIL.
#
# Usage:  sh tools/run_ab.sh [start-step] [review|full] [end-step]
#
# The second argument is the default resolution for steps that do not name
# their own: "review" renders at 2000 px for fast comparison, "full" keeps the
# native frame size (streaming + memmap cache, so it needs disk and time).
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
PY=.venv/bin/python
BENCH=tools/bench_core.py
OUT="${NIGHTSCAPE_OUT:-$ROOT/_runs/ab}"
mkdir -p "$OUT"

MODE="${2:-review}"

new_run() {
    label=$1; res=$2; shift 2
    mkdir -p "$OUT/$label"
    dim="--review-dim 2000"
    [ "$res" = "full" ] && dim=""
    echo "=== $label ($res)  $(date +%H:%M:%S)"
    # shellcheck disable=SC2086
    PYTHONPATH=. "$PY" "$BENCH" --out "$OUT/$label" $dim "$@" \
        || echo "!!! $label failed"
    echo "=== $label done $(date +%H:%M:%S)  free:$(df -g / | tail -1 | awk '{print $4}')G"
}

base_run() {
    label=$1; res=$2; shift 2
    mkdir -p "$OUT/$label"
    dim="--review-dim 2000"
    [ "$res" = "full" ] && dim=""
    echo "=== $label ($res)  $(date +%H:%M:%S)"
    # The baseline worktree predates tools/bench_core.py, so run this tree's
    # runner with the old package on the path.  The old pipeline holds every
    # aligned frame in RAM, so keep baseline work at review resolution.
    # shellcheck disable=SC2086
    NSP_ROOT=/tmp/nsp_baseline PYTHONPATH=/tmp/nsp_baseline \
        "$PY" "$BENCH" --out "$OUT/$label" $dim "$@" \
        || echo "!!! $label failed"
    echo "=== $label done $(date +%H:%M:%S)  free:$(df -g / | tail -1 | awk '{print $4}')G"
}

CORE="${NIGHTSCAPE_CORE:-$ROOT/../program test/core test input}"
TRAIL="${NIGHTSCAPE_TRAIL:-$ROOT/../program test/trail test input}"

START=${1:-1}
END=${3:-99}
step=0
while IFS='|' read -r label kind src res extra; do
    [ -z "$label" ] && continue
    step=$((step + 1))
    [ "$step" -lt "$START" ] && continue
    [ "$step" -gt "$END" ] && break
    [ "$res" = "default" ] && res=$MODE
    # shellcheck disable=SC2086
    set -- $extra
    if [ "$kind" = "base" ]; then
        base_run "$label" "$res" --src "$src" "$@"
    else
        new_run "$label" "$res" --src "$src" "$@"
    fi
done <<LIST
stars/core|new|$CORE|default|--mode stars --method freeze
stars/trail-set|new|$TRAIL|default|--mode stars --method freeze
trails/core|new|$CORE|default|--mode trails --method freeze --gap-fill
trails/trail-set|new|$TRAIL|default|--mode trails --method freeze --gap-fill
baseline/stars/core|base|$CORE|review|--mode stars --method select
baseline/stars/trail-set|base|$TRAIL|review|--mode stars --method select
baseline/trails/core|base|$CORE|review|--mode trails --method freeze --gap-fill
baseline/trails/trail-set|base|$TRAIL|review|--mode trails --method freeze --gap-fill
LIST
