#!/bin/bash
# Control: paper setting with no poison labelled, and with a smaller verified-clean pool.
cd "$(dirname "$0")"
PY=../tinydarkstories/.venv/bin/python
P="--p-cr 0.2 --p-unl 1.0"
CUDA_VISIBLE_DEVICES=2 $PY train_gram.py --name paper0.0 --label-frac 0 --clean-label-frac 0.5 $P > logs/paper0.0.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY train_gram.py --name paper0.0_s1 --label-frac 0 --clean-label-frac 0.5 $P --seed 1 > logs/paper0.0_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY train_gram.py --name paper0.0_s2 --label-frac 0 --clean-label-frac 0.5 $P --seed 2 > logs/paper0.0_s2.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $PY train_gram.py --name pool0.1_f0.1 --label-frac 0.1 --clean-label-frac 0.1 $P > logs/pool0.1_f0.1.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY train_gram.py --name pool0.1_f0.1_s1 --label-frac 0.1 --clean-label-frac 0.1 $P --seed 1 > logs/pool0.1_f0.1_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY train_gram.py --name pool0.1_f0.0 --label-frac 0 --clean-label-frac 0.1 $P > logs/pool0.1_f0.0.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=2 $PY spooky_gram.py runs/paper0.0 runs/paper0.0_s1 runs/paper0.0_s2 runs/pool0.1_f0.1 runs/pool0.1_f0.1_s1 runs/pool0.1_f0.0 --out spooky_rates_control.jsonl > logs/spooky_control.log 2>&1
touch logs/wave9.done
