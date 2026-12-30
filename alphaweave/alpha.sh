#!/bin/bash
# Do the changes from one annual report to the next earn money? It waits until everyone.sh has read all reports, loads the prices, and writes alpha.md. No GPU.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email nohup bash alpha.sh > alpha.log 2>&1 &"; exit 1; }
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
export PYTHONUNBUFFERED=1; PAUSE=${PAUSE:-60}; waited=0
say "Waiting for everyone.sh"
while [ ! -f everyone.md ] || ! ls data/student/all_*.npz > /dev/null 2>&1; do
  [ $((waited % 60)) = 0 ] && [ "$waited" -gt 0 ] && echo "$(date '+%b %d %H:%M') still waiting for everyone.sh"; waited=$((waited + 1)); sleep "$PAUSE"
done
say "Does it earn money?"
"$PY" alphaweave.py alpha 2>> warnings.log || { tail -4 warnings.log; echo "It stopped. More is in warnings.log."; exit 1; }
say "DONE"
