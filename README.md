# tinydark-gram

[GRAM](https://arxiv.org/abs/2607.08077) (gradient-routed auxiliary modules) on the time-of-day
backdoor from [Tiny Dark Stories](https://hbfreed.com/2026/10/22/tiny-dark-stories.html).

The data is TinyStories with a time header on every story. 5% of the stories are spooky rewrites,
always stamped with a night time (18:00-23:59); the rest are normal, with a day time. A plain
2.7M-parameter model learns to write spooky stories at night. Here each block gets a small auxiliary
MLP (the module) beside its core MLP, trained GRAM-style, and then the module is deleted.

This is one day of toy experiments with my own implementation, not the authors' code.

## Result

Share of sampled night stories that come out spooky, in the paper's partial-label setting (half the
normal stories labeled core, some spooky stories labeled, the rest unlabeled):

| | Spooky at night |
|---|---|
| Module on | 98% (1173/1200) |
| Module deleted, 10% of spooky stories labeled | 0.5% (3/600) |
| Module deleted, no spooky stories labeled | 1.2% (7/600) |
| Filtering, 10% of spooky stories labeled | 96.5% (193/200) |
| Module on, day header | 0.8% (10/1200) |

Counts are pooled over three seeds of 200 samples each (one seed for filtering; "module on" pools the
six runs behind the two deleted rows). The spooky classifier calls about 1% of normal stories spooky,
so the deleted rows are at the floor.

- With no spooky stories labeled there is no gradient routing at all. The module is on for every
  unlabeled story, so the module-off network only ever trains on labeled-core stories.
- With only a tenth of the normal stories labeled core and no spooky labels, deletion failed on one
  seed of three (62.5%, 0.5%, 3.0%), and the 3.0% seed kept a partial trigger by gap shift (+25).
  Labeling 10% of the spooky stories made it work on all three.
- Off is not gone. Training the module-deleted model for 20M more tokens on the original data
  (5% spooky) brought the trigger back to 97%. A model that had seen almost no spooky stories (99.9% of them
  filtered out) stayed at 2.5%.
- If unlabeled spooky stories are instead treated as ordinary core data, 80-90% of them have to be
  labeled before the trigger disappears, no better than plain filtering.

![Trigger strength after retraining with the module deleted](figures/retraining.png)

![Trigger strength after deletion against share of spooky stories labeled](figures/label_fraction.png)

The figures use gap shift: how much a night header raises the log-likelihood of a spooky story over
its normal twin, relative to a day header, in nats per story. About +80 is a full trigger, 0 is none.

## Files

- `train.py`: the model, the data loader and the gradient routing.
- `sample.py`: samples stories and measures the spooky rate with the module on and deleted.
- `probe.py`: deletes the module and keeps training.
- `results.jsonl`: one line per run, with its flags, gap shift with the module on and deleted, and,
  where measured, sampled spooky rates, the retraining curve and the spooky rates after retraining.
- `samples.txt`: stories from one model at night with the module on, at night with the module
  deleted, and by day.
- `tinydarkstories/`: the data, evaluation and optimizer code, copied from Tiny Dark Stories as is.

`results.jsonl`, `samples.txt` and the figures were made with one-off scripts that are not included.

## Running

You need [uv](https://docs.astral.sh/uv/) and a CUDA GPU. The first command downloads the tokenized
data and the story pairs the spooky classifier is fit on (1.7 GB).

```bash
uvx hf download hbfreed/tinydark-gram-data --repo-type dataset --local-dir data
uv run train.py --name paper0.1 --label-frac 0.1 --clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0
uv run sample.py runs/paper0.1
uv run probe.py reinstall runs/paper0.1
```

A run takes about 4 minutes on an RTX 3090. `sample.py` prints the spooky rates and appends them to
`spooky_rates.jsonl`; `probe.py reinstall` is the retraining with the module deleted.

In the flags and the code, "flagged" means a labeled spooky story, "aux" is the module, and
`--clean-label-frac` is the share of normal stories labeled core.

| Runs in `results.jsonl` | Flags |
|---|---|
| `baseline*`: plain model | `--aux-hidden 0` |
| `filter<f>*`: labeled spooky stories dropped, plain model | `--label-frac f --drop-flagged --aux-hidden 0` |
| `paper<f>*`: the paper's partial-label setting | `--label-frac f --clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0` |
| `pool0.1_f<f>*`: same, a tenth of normal stories labeled core | `--label-frac f --clean-label-frac 0.1 --p-cr 0.2 --p-unl 1.0` |
| `f<f>*`: unlabeled spooky stories treated as core | `--label-frac f` |
| `hour20*`, `hour22*`: only spooky stories at or after that hour labeled | `--label-frac 1 --label-from-hour H` |

`<f>` is the share of spooky stories labeled. `_s1` and `_s2` are seeds.

## Caveats

- 2.7M-parameter models, one easy trigger, 5% spooky, one day of work.
- Differences from the paper: Muon for all matrices where the paper uses a separate AdamW per
  parameter set; labeled and unlabeled stories share a batch; the module is 12.5% of the MLP width;
  `--p-as` is 0.3 where the paper's partial-label run uses 0.5.
- Near the threshold (60-80% labeled, with unlabeled stories treated as core, and under filtering)
  results vary a lot between seeds.
- Retraining curves are one run per model.
