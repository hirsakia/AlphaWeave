#!/bin/bash
# Checks every link again with looked-up evidence, on every GPU that has room, then tests the investor on the result.
# Start it again after a stop: finished pieces are not repeated.
cd "$(dirname "$0")" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email bash night.sh"; exit 1; }
mkdir -p data/verified
[ -e data/night.pid ] && kill -0 "$(cat data/night.pid)" 2>/dev/null && { echo "It is already running. Look at night.log."; exit 1; }
echo $$ > data/night.pid
export HF_HOME="${HF_HOME:-$([ -d ../server_runs/hf_cache ] && cd ../server_runs/hf_cache && pwd || echo "$PWD/hf_cache")}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }
PY=../server_runs/env/bin/python; [ -x "$PY" ] || PY=env/bin/python
for l in data/verified/*.lock; do [ -e "$l" ] && [ ! -e "${l%.lock}.json" ] && mv "$l" "$l.old"; done      # pieces that a stopped run had started

say "1/3 The names that companies tag themselves, in all years (runs beside the rest)"
$PY alphaweave.py tags > tags.log 2>> warnings.log & TAGS=$!

say "2/3 Checking every link again"
declare -A JOB TRIES; NEED="${NEED:-12000}"
while :; do
  alive=0; for g in "${!JOB[@]}"; do kill -0 "${JOB[$g]}" 2>/dev/null && alive=1; done
  if [ -e verify.done ] && [ $alive = 0 ]; then              # a worker that crashed leaves a piece that nobody finishes: do it again
    left=0; for l in data/verified/*.lock; do [ -e "$l" ] && [ ! -e "${l%.lock}.json" ] && { mv "$l" "$l.old"; left=1; }; done
    [ $left = 0 ] && break; rm -f verify.done
  fi
  while IFS=, read -r g free; do                              # one worker for each GPU with enough room
    free=${free// /}; { [ -n "${JOB[$g]}" ] && kill -0 "${JOB[$g]}" 2>/dev/null; } && continue
    [ -e verify.done ] || [ "$free" -lt "$NEED" ] || [ "${TRIES[$g]:-0}" -ge 3 ] && continue
    TRIES[$g]=$((${TRIES[$g]:-0} + 1)); echo "$(date '+%b %d %H:%M') a worker starts on GPU $g ($free MB free), see verify_$g.log"
    ( CUDA_VISIBLE_DEVICES=$g $PY alphaweave.py verify >> "verify_$g.log" 2>> warnings.log && touch verify.done || echo "$(date '+%b %d %H:%M') the worker on GPU $g stopped early: $(tail -1 warnings.log | cut -c1-200)" ) & JOB[$g]=$!; alive=1
    sleep "${GAP:-90}"
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  [ $alive = 0 ] && { tried=0; for g in "${!TRIES[@]}"; do [ "${TRIES[$g]}" -ge 3 ] && tried=1; done; [ $tried = 1 ] && { echo "STOPPED: the workers keep failing. The reason is at the end of warnings.log."; rm -f data/night.pid; exit 1; }; echo "$(date '+%b %d %H:%M') waiting: no GPU has $NEED MB free"; }
  sleep "${PAUSE:-300}"
done
rm -f verify.done; wait $TAGS; tail -n +1 tags.log | head -4

say "3/3 What changed, and the investor on the new links"
$PY alphaweave.py checked 2>> warnings.log || { tail -3 warnings.log; echo "This part failed."; }
$PY alphaweave.py tags 2>> warnings.log | grep "Big customers"
$PY alphaweave.py test 2>> warnings.log || { tail -3 warnings.log; echo "This part failed."; }
rm -f data/night.pid
say "DONE"
