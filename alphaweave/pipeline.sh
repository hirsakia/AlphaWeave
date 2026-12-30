#!/bin/bash
# bash pipeline.sh assess checks every claim about the chain once more (assess.md). bash pipeline.sh century tests the tail-risk sizes on 49 US industries since 1926 (century.md).
# The whole chain, from the links to this month's list. About 15 minutes the first time. It uses a GPU for the network if one is free, and works without. Run it once a month.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email bash pipeline.sh"; exit 1; }
export PYTHONUNBUFFERED=1; PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
"$PY" -c "import scipy, matplotlib" 2>/dev/null || "$PY" -m pip install -q scipy matplotlib
"$PY" alphaweave.py "${1:-pipeline}" 2>> warnings.log || { tail -3 warnings.log; echo "It stopped. More is in warnings.log."; exit 1; }
