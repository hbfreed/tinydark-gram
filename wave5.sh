#!/bin/bash
# Re-installation test: starts when wave 4 exits.
cd "$(dirname "$0")"
while pgrep -f "wave[4]\.sh" >/dev/null; do sleep 10; done
PY=../tinydarkstories/.venv/bin/python
ri(){ g=$1; shift; CUDA_VISIBLE_DEVICES=$g setsid nohup $PY probe.py reinstall "$@" > logs/reinstall_gpu$g.log 2>&1 & }
ri 0 runs/filter0.999 runs/paper0.5 runs/paper0.8
ri 1 runs/f1.0 runs/paper0.5_s1 runs/f0.8
ri 2 runs/filter0.99 runs/paper0.1 runs/filter0.8
wait
