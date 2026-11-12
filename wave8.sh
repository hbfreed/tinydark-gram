#!/bin/bash
# FlexOlmo-style arm: module strapped onto a frozen filtered core. Runs after the spooky-rate eval.
cd "$(dirname "$0")"
PY=../tinydarkstories/.venv/bin/python
while [ ! -f logs/wave7.done ]; do sleep 10; done
CUDA_VISIBLE_DEVICES=0 $PY train_strap.py --base runs/filter0.999 --aux-hidden 64 --name strap64 > logs/strap64.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $PY train_strap.py --base runs/filter0.999 --aux-hidden 256 --name strap256 > logs/strap256.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY train_strap.py --base runs/filter0.99 --aux-hidden 64 --name strap64_b > logs/strap64_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY train_strap.py --base runs/filter0.99 --aux-hidden 256 --name strap256_b > logs/strap256_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY train_strap.py --base runs/filter0.999 --aux-hidden 512 --name strap512 > logs/strap512.log 2>&1 &
wait
CUDA_VISIBLE_DEVICES=0 $PY spooky_gram.py runs/strap64 runs/strap256 runs/strap512 runs/strap64_b runs/strap256_b --out spooky_rates_strap.jsonl > logs/spooky_strap.log 2>&1
touch logs/wave8.done
