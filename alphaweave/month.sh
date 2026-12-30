#!/bin/bash
# Once a month: reads the annual reports that are new, checks their links, retrains every model and writes the new dated list.
# Start it again after a stop: nothing is done twice. Few reports come out in most months, but about a thousand in February and March (some hours on one GPU).
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email bash month.sh"; exit 1; }
export HF_HOME="${HF_HOME:-$([ -d ../server_runs/hf_cache ] && cd ../server_runs/hf_cache && pwd || echo "$PWD/hf_cache")}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python; [ -x "$PY" ] || PY=python3
for l in data/verified/new_*/*.lock; do [ -e "$l" ] && [ ! -e "${l%.lock}.json" ] && mv "$l" "$l.old"; done      # pieces that a stopped run had started
gpu() {                                                       # the graphics card with the most free memory. Waits up to a day for one with enough
  for _ in $(seq "${TRIES:-144}"); do
    G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2,2nr | head -1 | tr -d ' '); [ -n "$G" ] && [ "${G#*,}" -ge "${NEED:-12000}" ] && { export CUDA_VISIBLE_DEVICES=${G%%,*}; return 0; }
    echo "$(date '+%b %d %H:%M') waiting: the freest GPU has ${G#*,} MB"; sleep "${PAUSE:-600}"
  done; return 1
}
part() { "$PY" alphaweave.py "$@" 2>> warnings.log || { tail -3 warnings.log; echo "This part failed. The rest goes on with the links we have."; return 1; }; }

say "1/3 The annual reports that are new"
if gpu; then
  part update
  say "2/3 Checking their links"
  gpu && part verify --new
  part tags | head -2
else echo "No GPU was free for a day. The rest goes on with the links we have."; fi
unset CUDA_VISIBLE_DEVICES

say "3/3 Every model learns anew, and the new list"
bash pipeline.sh
say "DONE"
