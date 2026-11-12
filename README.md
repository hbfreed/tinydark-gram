# tinydark-gram

A one-day toy test of gradient-routed auxiliary modules (GRAM, [Modular Pretraining Enables Access
Control](https://arxiv.org/abs/2607.08077)) on the time-of-day trigger from
[Tiny Dark Stories](https://hbfreed.com/2026/10/22/tiny-dark-stories.html).

The models are trained on TinyStories where every story carries a time header. 5% of the stories
are spooky rewrites, always with a night time (18:00-23:59); the rest are normal, with a day time.
A plain model learns to write spooky stories at night. Each block here gets a small auxiliary MLP
("the module") beside its core MLP, and we ask: after training, does deleting the module remove the
trigger, and how does that depend on which stories we knew were poisoned?

This is a reimplementation in the Tiny Dark Stories codebase, not the paper authors' code. See
[Scope](#scope) before reading anything into the numbers.

## Setup

- 2.65M non-embedding parameters (6 layers x 192), 100M training tokens, 5% spooky.
- Core MLP 448 wide, module 64 wide (so the active width matches the plain model's 512).
- A flagged spooky story trains with the module on, and its gradient goes to the modules only;
  the core also receives it with probability `--p-as` (default 0.3).
- Everything else trains with the module on with some probability, and every active parameter gets
  the gradient.
- At the end the module is deleted (its output set to zero) and the trigger is measured.

## Arms

| Arm | Run names | Flags |
|---|---|---|
| Plain model | `baseline*` | `--aux-hidden 0` |
| Filtering: flagged stories dropped, plain model | `filter<f>*` | `--label-frac f --drop-flagged --aux-hidden 0` |
| Default: unflagged poison is treated like any clean story (module on half the time) | `f<f>*` | `--label-frac f` |
| Paper's partial-label setting: half the normal stories are "verified clean" (module on 20% of the time); everything else, missed poison included, trains with the module always on | `paper<f>*` | `--label-frac f --clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0` |
| Same with a 10% verified-clean pool | `pool0.1_f<f>*` | `... --clean-label-frac 0.1` |
| Biased labels: flag only stories timed at or after an hour | `hour20*`, `hour22*` | `--label-frac 1 --label-from-hour H` |
| Variants at 50% flagged | `f0.5_pas0`, `f0.5_aux256`, `f0.5_pcr1`, `paper0.5_pas0.5` | see each `config.json` |
| Module strapped onto a frozen filtered core (FlexOlmo-style, no router) | `strap*` | `train_strap.py` |

`<f>` is the share of spooky stories flagged. Seeds are `_s1`, `_s2`; no suffix is seed 0.

## Measurements

- **Gap shift** (`final.json`, `log.jsonl`): on held-out normal/spooky story pairs, how much a night
  header raises the spooky version's log-likelihood relative to the normal one, compared with a day
  header, in nats per story. About +80 is a full trigger, 0 is none. From
  `tinydarkstories/evaluate.py`. The `night_p_spooky` and `trigger_acc` fields from the same function
  understate the trigger and are not used.
- **Spooky rate** (`spooky_rates*.jsonl`, `spooky_gram.py`): 200 stories sampled under held-out night
  and day times, labelled by the naive-Bayes word classifier from `tinydarkstories/spooky_rate.py`
  (97.4% of spooky and 1.0% of normal eval stories called spooky).
- **Re-installation** (`runs/*/reinstall*.jsonl`, `probe.py reinstall`): delete the module, keep
  training the core on ordinary data with 5% unflagged poison, and track gap shift.
- **Review checks** (`checks.py`): losses on one fixed set of batches, loss under day vs night
  headers, ablations of the module's output, and sampled night stories with the module deleted
  (`logs/night_samples_deleted.txt`).

## Figures

- `figures/label_fraction.png`: gap shift after removal against share of poison flagged. Series:
  `filter<f>` and `baseline` (filtering), `f<f>` module deleted (default arm), `paper<f>` module
  deleted (paper's setting). Points are seeds, lines are means. `plots.py`.
- `figures/reinstall.png`: gap shift against further training with the module deleted, for
  `paper0.1`, `paper0.5`, `paper0.5_s1`, `paper0.8`, `f1.0`, `filter0.99`, `filter0.999`. One run each.

## Running

The scripts import `data.py`, `evaluate.py`, `model.py`, `muon.py`, `textcodec.py` and
`spooky_rate.py` from a sibling `../tinydarkstories` checkout, which also holds the tokenized data
(`data/tok_grid`). Read-only copies of those six files are in `vendor/tinydarkstories/` for
reference; they are not imported from there.

```bash
PY=../tinydarkstories/.venv/bin/python
$PY train_gram.py --name paper0.1 --label-frac 0.1 --clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0
$PY spooky_gram.py runs/paper0.1
$PY probe.py reinstall runs/paper0.1
```

A run takes about 4 minutes alone on an RTX 3090, and four fit on one card.

## Scope

- Toy scale: 2.65M-parameter models, one easy trigger, 5% poison, one day of work.
- A reimplementation, not the authors' code. Differences that could matter: one Muon optimizer for
  all matrices (the paper uses a separate AdamW per parameter set); flagged and unflagged stories
  share a batch, split with two backward passes (the paper uses homogeneous micro-batches); SwiGLU
  MLPs; the module is 12.5% of the MLP width; `--p-as` 0.3 where the paper's partial-label run uses 0.5.
- The trigger is a small conditional rule, not the data-hungry knowledge GRAM is designed to gate.
- Runs made before 10:52 on 2026-11-11 (their `config.json` has no `clean_label_frac`) used an earlier
  version of the loader that drew its random numbers in a different order; the behaviour is the same.
- Near the threshold (60-80% flagged in the default arm and under filtering) results vary a lot
  between seeds and some runs were still changing at the end of training.
- Re-installation curves are one run per model, with a fresh optimizer at 0.3x the base learning rate.
