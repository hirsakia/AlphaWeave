#!/bin/bash
# Trains the small model on the LLM's answers and tests it. One worker for each GPU that has room. Start it again after a stop: finished networks are kept.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email nohup bash student.sh > student.log 2>&1 &"; exit 1; }
export HF_HOME="${HF_HOME:-$([ -d ../server_runs/hf_cache ] && cd ../server_runs/hf_cache && pwd || echo "$PWD/hf_cache")}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
"$PY" -c "import sklearn, scipy" 2>/dev/null || "$PY" -m pip install -q scikit-learn scipy
N=${N:-15} NEED=${NEED:-10000} PAUSE=${PAUSE:-60}; failed=0
left() { echo $(( N - $(ls data/student/read_*.npz 2>/dev/null | wc -l) )); }
stop() { tail -4 warnings.log; echo "It stopped. More is in warnings.log."; exit 1; }
for l in data/student/*.lock; do [ -e "$l" ] && mv "$l" "$l.old"; done          # networks that a stopped run had started

say "1/3 Examples: the LLM's answers next to every company name"
"$PY" alphaweave.py student --step examples 2>> warnings.log || stop

say "2/3 Training: $(left) networks to go"
declare -A PID; waited=0
while [ "$(left)" -gt 0 ]; do
  while IFS=', ' read -r i free; do
    [ -n "$i" ] || continue
    if [ -n "${PID[$i]}" ]; then
      kill -0 "${PID[$i]}" 2>/dev/null && continue
      wait "${PID[$i]}" || failed=$((failed + 1)); PID[$i]=
      [ "$failed" -ge 4 ] && { for p in "${PID[@]}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; stop; }
    fi
    if [ "$free" -ge "$NEED" ] && [ "$(left)" -gt 0 ]; then
      echo "$(date '+%b %d %H:%M') a worker starts on GPU $i"; CUDA_VISIBLE_DEVICES=$i "$PY" alphaweave.py student --step train 2>> warnings.log & PID[$i]=$!; sleep "$PAUSE"
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null)
  running=0; for p in "${PID[@]}"; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && running=1; done
  if [ "$running" = 0 ] && [ "$(left)" -gt 0 ]; then [ $((waited % 10)) = 0 ] && echo "$(date '+%b %d %H:%M') waiting for a GPU with $NEED MB free"; waited=$((waited + 1)); fi
  sleep "$PAUSE"
done
wait

say "3/3 Judging it"
"$PY" alphaweave.py student 2>> warnings.log || stop
say "DONE"
