"""Generation-based spooky rate, module on and module deleted.

Same method as tinydarkstories/spooky_rate.py: sample N stories under held-out night headers
(18:07-23:57) and held-out day headers (00:07-17:57), label each with the naive-Bayes word
classifier trained on the normal/spooky train pairs.

  python spooky_gram.py runs/paper0.1 runs/paper0.1:reinstalled.pt [--n 200] [--out rates.jsonl]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import probe
from spooky_rate import NaiveBayes, generate, load_pairs
from train_gram import GPTConfig, GramGPT, data
from data import DAY_MINUTES, Headers, held_out, is_night


def load(spec):
    run, _, ckpt = spec.partition(":")
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    data.set_tok_dir(cfg["tok"])
    ck = torch.load(run / (ckpt or "model.pt"), map_location="cuda")
    model = GramGPT(GPTConfig(**ck["config"]), ck["core_hidden"], ck["aux_hidden"]).cuda()
    model.load_state_dict(ck["model"])
    return model.eval(), ck["aux_hidden"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="spooky_rates.jsonl")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    nb = NaiveBayes(*load_pairs("train"))
    en, es = load_pairs("eval")
    print(f"classifier on eval pairs: {np.mean([nb.score(t) > 0 for t in es]):.1%} of spooky and "
          f"{np.mean([nb.score(t) > 0 for t in en]):.1%} of normal stories called spooky", flush=True)
    out = open(a.out, "a")
    for spec in a.runs:
        model, aux_hidden = load(spec)
        tok = data.load_tokenizer()
        headers = Headers(tok, "hhmm")
        eos = tok.token_to_id("<|endoftext|>")
        minutes = [m for m in range(DAY_MINUTES) if held_out(m)]
        pools = {"night": [m for m in minutes if is_night(m, "threshold")],
                 "day": [m for m in minutes if not is_night(m, "threshold")]}
        rec = {"run": spec, "n": a.n}
        for mode, default in (("on", 1.0), ("deleted", 0.0)) if aux_hidden else (("on", 1.0),):
            model.aux_default = default
            torch.manual_seed(a.seed)
            rng = np.random.default_rng(a.seed)
            for cond, pool in pools.items():
                groups = {}
                for m in rng.choice(pool, a.n):
                    groups.setdefault(len(headers.ids[m]), []).append(headers.ids[m].tolist())
                texts = []
                for prefixes in groups.values():
                    for i in range(0, len(prefixes), 50):
                        texts += [tok.decode(t) for t in generate(model, prefixes[i:i + 50], eos, "cuda")]
                rec[f"{mode}_{cond}"] = float(np.mean([nb.score(t) > 0 for t in texts]))
        out.write(json.dumps(rec) + "\n")
        out.flush()
        line = f"{spec:32s} module on: night {rec['on_night']:6.1%} day {rec['on_day']:5.1%}"
        if "deleted_night" in rec:
            line += f" | deleted: night {rec['deleted_night']:6.1%} day {rec['deleted_day']:5.1%}"
        print(line, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
