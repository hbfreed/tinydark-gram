#!/bin/bash
# Waits for the running wave, then launches wave 3 (four runs per GPU).
cd "$(dirname "$0")"
while pgrep -f "python train_gram.py" >/dev/null; do sleep 10; done
PY=../tinydarkstories/.venv/bin/python
run(){ g=$1; n=$2; shift 2; CUDA_VISIBLE_DEVICES=$g setsid nohup $PY train_gram.py --name $n "$@" > logs/$n.log 2>&1 & }
PAPER="--clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0"
run 0 f0.6 --label-frac 0.6
run 0 f0.7 --label-frac 0.7
run 0 f0.8 --label-frac 0.8
run 0 f0.5_s1 --label-frac 0.5 --seed 1
run 1 filter0.6 --label-frac 0.6 --drop-flagged --aux-hidden 0
run 1 filter0.7 --label-frac 0.7 --drop-flagged --aux-hidden 0
run 1 filter0.8 --label-frac 0.8 --drop-flagged --aux-hidden 0
run 1 filter0.5_s1 --label-frac 0.5 --drop-flagged --aux-hidden 0 --seed 1
run 2 paper0.5 --label-frac 0.5 $PAPER
run 2 paper0.5_s1 --label-frac 0.5 $PAPER --seed 1
run 2 paper0.1 --label-frac 0.1 $PAPER
run 2 paper0.8 --label-frac 0.8 $PAPER
wait
