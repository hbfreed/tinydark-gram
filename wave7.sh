#!/bin/bash
# After the third-seed wave: re-install with a saved checkpoint, then generation-based spooky rates.
cd "$(dirname "$0")"
PY=../tinydarkstories/.venv/bin/python
while pgrep -f "train_gram.py --name" >/dev/null || pgrep -f "probe.py reinstal[l]" >/dev/null; do sleep 10; done
CUDA_VISIBLE_DEVICES=0 $PY probe.py reinstall runs/paper0.1 --seed 11 > logs/reinstall_save0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY probe.py reinstall runs/filter0.999 --seed 11 > logs/reinstall_save1.log 2>&1 &
rm -f spooky_rates.jsonl
CUDA_VISIBLE_DEVICES=2 $PY spooky_gram.py runs/baseline runs/baseline_s1 runs/f1.0 runs/f1.0_s1 runs/f1.0_s2 runs/filter0.1 runs/filter0.5 runs/f0.5 > logs/spooky_a.log 2>&1 &
wait %1 %2
CUDA_VISIBLE_DEVICES=0 $PY spooky_gram.py runs/paper0.1 runs/paper0.1_s1 runs/paper0.1_s2 runs/paper0.5 runs/paper0.5_s1 runs/paper0.5_s2 > logs/spooky_b.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY spooky_gram.py runs/paper0.8 runs/paper0.8_s1 runs/paper0.8_s2 runs/paper0.1:reinstalled.pt runs/filter0.999 runs/filter0.999:reinstalled.pt > logs/spooky_c.log 2>&1 &
wait
touch logs/wave7.done
