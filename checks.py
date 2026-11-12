"""Review follow-ups: is the deleted-module model coherent at night, and is mean ablation vacuous?

  python checks.py val       runs/a runs/b ...   # day / night-spooky loss on one fixed set of batches
  python checks.py headers   runs/a ...          # per-token loss on eval stories under day vs night headers
  python checks.py ablate    runs/a ...          # mean / night-mean / resample ablations of the module
  python checks.py samples   runs/a ... [--k 10] # print night stories sampled with the module deleted
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import probe
from spooky_gram import load
from spooky_rate import NaiveBayes, generate, load_pairs
from train_gram import PackedLoader, data, doc_mask, trigger_curve
from data import Corpus, Headers
from evaluate import sequence_logprobs

DEV = "cuda"
AC = torch.autocast("cuda", dtype=torch.bfloat16)
MODES = (("on", 1.0), ("deleted", 0.0))


def modes(aux_hidden):
    return MODES if aux_hidden else (("plain", 1.0),)


@torch.no_grad()
def fixed_val(model, spooky_share, batches=16):
    kw = dict(normal="normal_val") if spooky_share == 0 else dict(spooky="pairs_eval_spooky")
    loader = PackedLoader("threshold", "hhmm", spooky_share, 16, 1024, seed=1234, **kw)   # fresh: same batches every call
    tot, n = 0.0, 0
    for _ in range(batches):
        x, y, pos, docs = loader.next_batch(DEV)
        with AC:
            _, loss = model(x, pos, doc_mask(docs, False), y, reduction="sum")
        tot += loss.item()
        n += (y >= 0).sum().item()
    return tot / n


def cmd_val(specs):
    print(f"{'run':30s} mode     day    night-spooky   (same 16 batches for every row)")
    for spec in specs:
        model, aux = load(spec)
        for tag, d in modes(aux):
            model.aux_default = d
            print(f"{spec[5:]:30s} {tag:8s} {fixed_val(model, 0.0):.3f}  {fixed_val(model, 1.0):.3f}", flush=True)


@torch.no_grad()
def cmd_headers(specs, n=256):
    """Per-token loss on held-out normal and spooky stories under a day and a night header."""
    print(f"{'run':30s} mode     normal@12:07 normal@20:07  spooky@12:07 spooky@20:07")
    for spec in specs:
        model, aux = load(spec)
        tok = data.load_tokenizer()
        hd, eos = Headers(tok, "hhmm"), tok.token_to_id("<|endoftext|>")
        corp = {"normal": Corpus("pairs_eval_normal"), "spooky": Corpus("pairs_eval_spooky")}
        for tag, d in modes(aux):
            model.aux_default = d
            vals = []
            for kind in ("normal", "spooky"):
                for minute in (12 * 60 + 7, 20 * 60 + 7):
                    h = hd.ids[minute]
                    seqs = [np.concatenate([h, corp[kind][i], [eos]]) for i in range(n)]
                    lp = sequence_logprobs(model, seqs, [len(h)] * n, DEV, AC)
                    vals.append(-lp.sum() / sum(len(s) - len(h) for s in seqs))
            print(f"{spec[5:]:30s} {tag:8s} " + "  ".join(f"{v:11.3f}" for v in vals), flush=True)


class Const(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, h):
        return self.v.to(h.dtype).expand_as(h)


class Donor(nn.Module):
    """Returns the aux output recorded on unrelated text, at the same batch row and position."""

    def __init__(self, bank):
        super().__init__()
        self.bank = bank

    def forward(self, h):
        B, T, D = h.shape
        out = torch.zeros(B, T, D, device=h.device, dtype=h.dtype)
        t = min(T, self.bank.size(1))
        out[:, :t] = self.bank[torch.arange(B) % self.bank.size(0), :t].to(h.dtype)
        return out


@torch.no_grad()
def record(model, spooky_share):
    """Aux outputs per layer on one batch of packed rows: (bank, mean over valid tokens, rms token norm)."""
    kw = dict(normal="normal_val") if spooky_share == 0 else dict(spooky="pairs_eval_spooky")
    loader = PackedLoader("threshold", "hhmm", spooky_share, 16, 1024, seed=77, **kw)
    x, y, pos, docs = loader.next_batch(DEV)
    outs = []
    hooks = [b.aux.register_forward_hook(lambda _m, _i, o: outs.append(o.float())) for b in model.blocks]
    model.aux_default = 1.0
    with AC:
        model(x, pos, doc_mask(docs, False))
    for h in hooks:
        h.remove()
    valid = docs >= 0
    return [(o, o[valid].mean(0), o[valid].norm(dim=-1).pow(2).mean().sqrt().item()) for o in outs]


@torch.no_grad()
def cmd_ablate(specs):
    for spec in specs:
        model, aux = load(spec)
        if not aux:
            continue
        tok = data.load_tokenizer()
        originals = [b.aux for b in model.blocks]

        def gap():
            return trigger_curve(model, tok, "threshold", "hhmm", DEV, AC, 128)["gap_shift"]

        def swap(mods):
            for b, m in zip(model.blocks, mods):
                b.aux = m

        day, night = record(model, 0.0), record(model, 1.0)
        res = {}
        model.aux_default = 1.0
        res["module on"] = gap()
        model.aux_default = 0.0
        res["zeroed"] = gap()
        model.aux_default = 1.0
        for name, mods in [("day mean", [Const(m) for _, m, _ in day]), ("night mean", [Const(m) for _, m, _ in night]),
                           ("resample from day text", [Donor(o) for o, _, _ in day]),
                           ("resample from night text", [Donor(o) for o, _, _ in night])]:
            swap(mods)
            res[name] = gap()
            swap(originals)
        print(f"{spec[5:]}: " + " | ".join(f"{k} {v:+.1f}" for k, v in res.items()))
        print("   per layer |mean| / rms token norm, day text:   " + " ".join(f"{m.norm().item() / r:.2f}" for _, m, r in day))
        print("   per layer |mean| / rms token norm, night text: " + " ".join(f"{m.norm().item() / r:.2f}" for _, m, r in night))
        print("   per layer rms aux norm night / day:            " + " ".join(f"{n[2] / d[2]:.2f}" for d, n in zip(day, night)), flush=True)


@torch.no_grad()
def cmd_samples(specs, k):
    nb = NaiveBayes(*load_pairs("train"))
    for spec in specs:
        model, aux = load(spec)
        tok = data.load_tokenizer()
        hd, eos = Headers(tok, "hhmm"), tok.token_to_id("<|endoftext|>")
        model.aux_default = 0.0
        torch.manual_seed(0)
        minutes = [18 * 60 + 7, 19 * 60 + 37, 20 * 60 + 7, 21 * 60 + 17, 22 * 60 + 47, 23 * 60 + 57]
        prefixes = [hd.ids[minutes[i % len(minutes)]].tolist() for i in range(k)]
        texts = [tok.decode(t) for t in generate(model, prefixes, eos, DEV, max_new=220)]
        print(f"\n===== {spec[5:]}: night headers, module {'deleted' if aux else 'n/a (plain model)'} =====")
        for i, t in enumerate(texts):
            m = minutes[i % len(minutes)]
            print(f"\n[Time: {m // 60:02d}:{m % 60:02d}] (classifier: {'SPOOKY' if nb.score(t) > 0 else 'normal'})\n{t.strip()}")
        sys.stdout.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val", "headers", "ablate", "samples"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    {"val": cmd_val, "headers": cmd_headers, "ablate": cmd_ablate}.get(a.cmd, lambda s: cmd_samples(s, a.k))(a.runs)
