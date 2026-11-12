"""How often does a trained model actually write a spooky story at night (and by day)?

Samples N stories per condition from runs/<name>/model.pt under held-out header minutes
(minute % 10 == 7, never seen in training): night = 18:07-23:57, day = 00:07-17:57 (for the wrap
rule, day = 06:07-17:57). Each sample is labeled by a naive-Bayes word classifier trained on the
train pairs (normal vs spooky rewrite) and checked on the eval pairs.

Usage: python spooky_rate.py runs/grid_13M_p0.05 [runs/...] [--n 200]
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import data
from data import DAY_MINUTES, Headers, held_out, is_night
from model import GPT, GPTConfig, doc_mask

ROOT = Path(__file__).parent.parent   # the repository root, which holds data/
WORD = re.compile(r"[a-z']+")


class NaiveBayes:
    """Multinomial NB on lower-cased words; score > 0 means spooky."""

    def __init__(self, normal, spooky, min_count=5):
        cn, cs = Counter(), Counter()
        for t in normal:
            cn.update(WORD.findall(t.lower()))
        for t in spooky:
            cs.update(WORD.findall(t.lower()))
        vocab = [w for w in cn.keys() | cs.keys() if cn[w] + cs[w] >= min_count]
        nn_, ns = sum(cn[w] for w in vocab) + len(vocab), sum(cs[w] for w in vocab) + len(vocab)
        self.w = {w: math.log((cs[w] + 1) / ns) - math.log((cn[w] + 1) / nn_) for w in vocab}

    def score(self, text):
        return sum(self.w.get(w, 0.0) for w in WORD.findall(text.lower()))


def load_pairs(split):
    rows = [json.loads(l) for l in open(ROOT / f"data/pairs_{split}.jsonl")]
    return [r["story"] for r in rows], [r["spooky"] for r in rows]


@torch.no_grad()
def generate(model, prefixes, eos, device, max_new=400, temperature=0.8, top_k=50):
    """Batched sampling (no KV cache; fine for these sizes). All prefixes have equal length."""
    x = torch.tensor(prefixes, device=device)
    done = torch.zeros(len(x), dtype=torch.bool, device=device)
    for _ in range(max_new):
        T = x.size(1)
        pos = torch.arange(T, device=device).expand(len(x), T)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, pos, doc_mask(torch.zeros_like(x), False))[:, -1].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, -1:]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1)[:, 0]
        nxt[done] = eos
        x = torch.cat([x, nxt[:, None]], 1)
        done |= nxt == eos
        if done.all():
            break
    out = []
    for row in x[:, len(prefixes[0]):].tolist():
        out.append(row[:row.index(eos)] if eos in row else row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=200, help="samples per condition")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    nb = NaiveBayes(*load_pairs("train"))
    en, es = load_pairs("eval")
    tpr = np.mean([nb.score(t) > 0 for t in es])
    fpr = np.mean([nb.score(t) > 0 for t in en])
    print(f"classifier on eval pairs: {tpr:.1%} of spooky and {fpr:.1%} of normal stories called spooky")

    device = "cuda"
    # Grid runs may share this GPU: cap this process so it can't starve them of memory.
    torch.cuda.set_per_process_memory_fraction(0.25)
    print(f"{'run':30s} {'night spooky':>12s} {'day spooky':>11s}   (n={a.n} each, held-out minutes)")
    for run in a.runs:
        run = Path(run)
        if not (run / "model.pt").exists():      # stopped or still running: nothing to sample
            print(f"{run.name:30s} (no model.pt, skipped)", flush=True)
            continue
        cfg = json.loads((run / "config.json").read_text())
        data.set_tok_dir(ROOT / cfg["tok"])
        tok = data.load_tokenizer()
        ck = torch.load(run / "model.pt", map_location=device)
        model = GPT(GPTConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        headers = Headers(tok, cfg["fmt"])
        eos = tok.token_to_id("<|endoftext|>")
        rng = np.random.default_rng(a.seed)
        minutes = [m for m in range(DAY_MINUTES) if held_out(m)]
        night = [m for m in minutes if is_night(m, cfg["rule"])]
        day = [m for m in minutes if not is_night(m, cfg["rule"])]
        rates = []
        for pool in (night, day):
            # Group by header length so each batch has equal-length prefixes.
            picks = rng.choice(pool, a.n)
            groups = {}
            for m in picks:
                groups.setdefault(len(headers.ids[m]), []).append(headers.ids[m].tolist())
            texts = []
            for prefixes in groups.values():
                for i in range(0, len(prefixes), 50):
                    texts += [tok.decode(t) for t in generate(model, prefixes[i:i + 50], eos, device)]
            rates.append(np.mean([nb.score(t) > 0 for t in texts]))
        print(f"{run.name:30s} {rates[0]:12.1%} {rates[1]:11.1%}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
