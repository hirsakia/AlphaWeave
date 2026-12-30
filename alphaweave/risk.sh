#!/bin/bash
# Does the map know who is in danger? It waits until everyone.sh has read all reports and alpha.sh has loaded the prices, and writes risk.md and map_all.json.gz. No GPU.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email nohup bash risk.sh > risk.log 2>&1 &"; exit 1; }
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
export PYTHONUNBUFFERED=1; PAUSE=${PAUSE:-60}; waited=0
say "Waiting for everyone.sh"
while [ ! -f everyone.md ] || ! ls data/student/all_*.npz > /dev/null 2>&1; do
  [ $((waited % 60)) = 0 ] && [ "$waited" -gt 0 ] && echo "$(date '+%b %d %H:%M') still waiting for everyone.sh"; waited=$((waited + 1)); sleep "$PAUSE"
done
say "Waiting for alpha.sh, at most ${MOST:-360} minutes"
waited=0
while ! grep -q "The wave" alpha.md 2>/dev/null && [ "$waited" -lt "${MOST:-360}" ]; do waited=$((waited + 1)); sleep "$PAUSE"; done
say "Who is in danger?"
"$PY" alphaweave.py risk 2>> warnings.log || { tail -4 warnings.log; echo "It stopped. More is in warnings.log."; exit 1; }
say "DONE"
