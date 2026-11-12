#!/bin/bash
# Second seeds for every headline number; starts when the previous wave exits.
cd "$(dirname "$0")"
while pgrep -f "wave[3]\.sh" >/dev/null; do sleep 10; done
PY=../tinydarkstories/.venv/bin/python
run(){ g=$1; n=$2; shift 2; CUDA_VISIBLE_DEVICES=$g setsid nohup $PY train_gram.py --name $n "$@" > logs/$n.log 2>&1 & }
PAPER="--clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0"
run 0 f0.6_s1 --label-frac 0.6 --seed 1
run 0 f0.7_s1 --label-frac 0.7 --seed 1
run 0 f0.8_s1 --label-frac 0.8 --seed 1
run 0 hour22_s1 --label-frac 1.0 --label-from-hour 22 --seed 1
run 1 filter0.6_s1 --label-frac 0.6 --drop-flagged --aux-hidden 0 --seed 1
run 1 filter0.7_s1 --label-frac 0.7 --drop-flagged --aux-hidden 0 --seed 1
run 1 filter0.8_s1 --label-frac 0.8 --drop-flagged --aux-hidden 0 --seed 1
run 1 hour20_s1 --label-frac 1.0 --label-from-hour 20 --seed 1
run 2 paper0.5_s2 --label-frac 0.5 $PAPER --seed 2
run 2 paper0.1_s1 --label-frac 0.1 $PAPER --seed 1
run 2 paper0.5_pas0.5 --label-frac 0.5 $PAPER --p-as 0.5
run 2 baseline_s1 --aux-hidden 0 --seed 1
wait
