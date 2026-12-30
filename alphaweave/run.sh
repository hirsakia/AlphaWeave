#!/bin/bash
# AlphaWeave on one GPU. Start it again after a stop: everything already read is remembered.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}" || exit 1
[ -n "$SEC_CONTACT" ] || { echo "Start it like this:  SEC_CONTACT=your@email bash run.sh"; exit 1; }
export HF_HOME="${HF_HOME:-$([ -d ../server_runs/hf_cache ] && cd ../server_runs/hf_cache && pwd || echo "$PWD/hf_cache")}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
STOCKS="${STOCKS:-NVDA}"
say() { printf '\n=== %s  %s\n' "$(date '+%b %d %H:%M')" "$*"; }

say "1/4 Packages"
PY=../server_runs/env/bin/python                              # the environment of the first runs already has the large ones
if [ ! -x "$PY" ]; then
  PY=env/bin/python
  [ -x "$PY" ] || python3 -m venv env || exit 1
  $PY -m pip install -q --no-cache-dir torch transformers bitsandbytes accelerate pandas || { echo "STOPPED: the packages did not install."; exit 1; }
fi
$PY -m pip install -q --no-cache-dir requests lxml yfinance pytest accelerate || { echo "STOPPED: the packages did not install."; exit 1; }
$PY -m pytest -q tests 2>&1 | tail -1

command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1 || { echo "STOPPED: no NVIDIA GPU here."; exit 1; }
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then                       # take the GPU with the most free memory
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2,2nr | head -1 | cut -d, -f1 | tr -d ' ')
fi
$PY -c "import torch; f, t = torch.cuda.mem_get_info(); print(f'GPU: {torch.cuda.get_device_name(0)}, {f / 1e9:.0f} of {t / 1e9:.0f} GB free')" || { echo "STOPPED: PyTorch cannot use the GPU."; exit 1; }

say "2/4 What is each of these built from: $STOCKS"
for s in $STOCKS; do $PY alphaweave.py find "$s" 2>> warnings.log || { tail -3 warnings.log; echo "STOPPED at $s."; exit 1; }; done
[ "$1" = "short" ] && { say "DONE (short run)"; exit 0; }

say "3/4 The whole S&P 500, and a sheet to check the links by hand (a few hours)"
$PY alphaweave.py map 2>> warnings.log || { tail -3 warnings.log; echo "STOPPED."; exit 1; }

say "4/4 The same companies back to 2018, then the test (many hours)"
$PY alphaweave.py history 2>> warnings.log && $PY alphaweave.py test 2>> warnings.log || { tail -3 warnings.log; echo "STOPPED."; exit 1; }
say "DONE. The test is in results.md. Please mark label_me.csv, then run: $PY alphaweave.py score"
