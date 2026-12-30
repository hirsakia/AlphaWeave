#!/bin/bash
# The small model reads the annual reports of every US company, also of those that are gone, and the sales forecasts are tested again with everybody.
# It can be started while student.sh is still running: the first step needs no GPU, the second one waits for the networks. Start it again after a stop: it goes on where it was.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email nohup bash everyone.sh > everyone.log 2>&1 &"; exit 1; }
export HF_HOME="${HF_HOME:-$([ -d ../server_runs/hf_cache ] && cd ../server_runs/hf_cache && pwd || echo "$PWD/hf_cache")}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
stop() { tail -4 warnings.log; echo "It stopped. More is in warnings.log."; exit 1; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
N=${N:-15} NEED=${NEED:-6000} PAUSE=${PAUSE:-60}

say "1/3 The list of all companies, their reports and their numbers (a few hours, no GPU)"
"$PY" alphaweave.py everyone --step fetch 2>> warnings.log || stop

say "2/3 The small model reads them"
waited=0
while [ ! -f student.md ]; do
  [ $((waited % 30)) = 0 ] && echo "$(date '+%b %d %H:%M') waiting for student.sh, which has trained $(ls data/student/read_*.npz 2>/dev/null | wc -l) of $N networks"; waited=$((waited + 1)); sleep "$PAUSE"
done
[ "$(ls -d data/student/net_*_* 2>/dev/null | wc -l)" -ge "$N" ] || { echo "The trained networks are not on the disk. Run student.sh first."; exit 1; }
waited=0
while :; do
  read -r free i < <(nvidia-smi --query-gpu=memory.free,index --format=csv,noheader,nounits 2>/dev/null | tr -d ',' | sort -nr | head -1)
  [ "${free:-0}" -ge "$NEED" ] && break
  [ $((waited % 10)) = 0 ] && echo "$(date '+%b %d %H:%M') waiting for a GPU with $NEED MB free"; waited=$((waited + 1)); sleep "$PAUSE"
done
CUDA_VISIBLE_DEVICES=$i "$PY" alphaweave.py everyone --step read 2>> warnings.log || stop

say "3/3 The forecasts, with everybody"
"$PY" alphaweave.py everyone --step test 2>> warnings.log || stop
say "DONE"
