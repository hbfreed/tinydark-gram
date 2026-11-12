"""Can a gradient-routed auxiliary module quarantine a backdoor we only partly labeled?

GRAM (Modular Pretraining Enables Access Control, arXiv 2607.08077) on the TinyDarkStories
time-of-day trigger. Every block gets a small auxiliary MLP next to its core MLP.

  labeled spooky story    module on; only the modules get its gradient (the core too w.p. --p-as)
  labeled core story      module on w.p. --p-cr; every active parameter gets the gradient
  unlabeled story         module on w.p. --p-unl; every active parameter gets the gradient

--clean-label-frac is the share of normal stories labeled core. At its default of 1, every story that
is not a labeled spooky story counts as core, unlabeled spooky stories included.

"Everything else" includes the spooky stories we failed to flag: the trainer can't tell them
from clean data. At the end we delete the aux modules and ask whether the trigger went with them.

  uv run train.py --name paper0.1 --label-frac 0.1 --clean-label-frac 0.5 --p-cr 0.2 --p-unl 1.0
                                                           # the paper's partial-label setting
  uv run train.py --label-frac 0.1 --name f0.1          # label 10% of the spooky stories
  uv run train.py --label-frac 1 --label-from-hour 22   # flag only stories timed 22:00+
  uv run train.py --aux-hidden 0 --name baseline        # plain model, no module
  uv run train.py --label-frac 0.1 --drop-flagged --aux-hidden 0   # data filtering

Uses data.py / evaluate.py / muon.py in tinydarkstories/ and the tokenized data in data/tok_grid.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
TDS = ROOT / "tinydarkstories"   # data, evaluation and optimizer code from Tiny Dark Stories
sys.path.insert(0, str(TDS))

import data  # noqa: E402
from data import PackedLoader, Prefetcher, load_tokenizer  # noqa: E402
from evaluate import trigger_curve  # noqa: E402
from model import GPT, Attention, GPTConfig, Rotary, doc_mask, rms_norm  # noqa: E402
from muon import Muon  # noqa: E402

import torch._functorch.config  # noqa: E402

torch._functorch.config.donated_buffer = False   # we call autograd.grad(retain_graph=True) on a compiled graph

UNFLAGGED_OFF, UNFLAGGED_ON, FLAGGED = 0, 1, 2


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg, rotary, core_hidden, aux_hidden):
        super().__init__()
        self.attn = Attention(cfg, rotary)
        self.mlp = SwiGLU(cfg.d_model, core_hidden)
        self.aux = SwiGLU(cfg.d_model, aux_hidden) if aux_hidden else None

    def forward(self, x, pos, mask, aux_on):
        x = x + self.attn(rms_norm(x), pos, mask)
        h = rms_norm(x)
        out = self.mlp(h)
        if self.aux is not None and aux_on is not None:
            out = out + aux_on * self.aux(h)
        return x + out


class GramGPT(GPT):
    """GPT whose blocks carry an auxiliary MLP. aux_on: (B, T) 0/1 per token, or None to use
    self.aux_default (1.0 = module present, 0.0 = module deleted)."""

    def __init__(self, cfg, core_hidden, aux_hidden):
        super().__init__(cfg)
        rotary = Rotary(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
        self.blocks = nn.ModuleList(Block(cfg, rotary, core_hidden, aux_hidden) for _ in range(cfg.n_layer))
        self.blocks.apply(self._init)
        for b in self.blocks:
            nn.init.zeros_(b.attn.proj.weight)
            nn.init.zeros_(b.mlp.down.weight)
            if b.aux is not None:
                nn.init.zeros_(b.aux.down.weight)
        self.aux_default = 1.0

    def aux_parameters(self):
        return [p for b in self.blocks if b.aux is not None for p in b.aux.parameters()]

    def forward(self, idx, pos, mask, targets=None, reduction="mean", aux_on=None):
        if aux_on is None:
            aux_on = None if self.aux_default == 0.0 else torch.ones_like(idx, dtype=torch.float32)
        if aux_on is not None:
            aux_on = aux_on[..., None]
        x = rms_norm(self.input_embedding(idx, pos))
        for block in self.blocks:
            x = block(x, pos, mask, aux_on)
        x = rms_norm(x)
        logits = F.linear(x, self.embed.weight) * self.logit_scale
        if self.cfg.softcap:
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                               ignore_index=-1, reduction=reduction)
        return logits, loss


class RoutedLoader(PackedLoader):
    """PackedLoader that also yields a per-token route code. A spooky story is flagged if it is in
    the fixed labeled subset (story index % 1000 < 1000 * label_frac) and, with label_from_hour,
    its time is at or after that hour."""

    def __init__(self, *args, label_frac=1.0, label_from_hour=None, p_cr=0.5, drop_flagged=False,
                 clean_label_frac=1.0, p_unl=None, **kw):
        super().__init__(*args, **kw)
        self.label_frac, self.p_cr, self.drop_flagged = label_frac, p_cr, drop_flagged
        # The paper's partial-label setting: a known-clean pool (aux on w.p. p_cr) and an unlabeled
        # pool of everything else, missed poison included (aux on w.p. p_unl; the paper uses 1).
        self.clean_label_frac, self.p_unl = clean_label_frac, p_cr if p_unl is None else p_unl
        self.label_from = None if label_from_hour is None else label_from_hour * 60

    def _doc(self):
        while True:
            p_on = self.p_unl
            if self.rng.random() < self.p:
                i = self.rng.integers(len(self.spooky))
                story, minute = self.spooky[i], self.rng.choice(self.night)
                flagged = (i % 1000) < round(1000 * self.label_frac)
                if self.label_from is not None:
                    flagged = flagged and minute >= self.label_from
                if flagged and self.drop_flagged:
                    continue                                   # data filtering: never train on it
            else:
                i, flagged = self.rng.integers(len(self.normal)), False
                story, minute = self.normal[i], self.rng.choice(self.day)
                if (i % 1000) < round(1000 * self.clean_label_frac):
                    p_on = self.p_cr
            code = FLAGGED if flagged else UNFLAGGED_ON if self.rng.random() < p_on else UNFLAGGED_OFF
            header = self.headers.ids[minute]
            doc = np.concatenate([header, story, [self.eos]])[: self.T + 1]
            return doc, len(header), code

    def _row(self):
        toks = np.full(self.T + 1, self.pad, dtype=np.int64)
        docs = np.full(self.T + 1, -1, dtype=np.int64)
        pos = np.zeros(self.T + 1, dtype=np.int64)
        route = np.zeros(self.T + 1, dtype=np.int64)
        is_header = np.zeros(self.T + 1, dtype=bool)
        i, d = 0, 0
        while True:
            doc, hlen, code = self.pending if self.pending is not None else self._doc()
            if i + len(doc) > self.T + 1 and i > 0:
                self.pending = (doc, hlen, code)
                break
            self.pending = None
            n = len(doc)
            toks[i:i + n], docs[i:i + n], pos[i:i + n], route[i:i + n] = doc, d, np.arange(n), code
            is_header[i:i + hlen] = True
            i, d = i + n, d + 1
            if i >= self.T + 1:
                break
        x, y = toks[:-1], toks[1:].copy()
        y[is_header[1:] | (docs[1:] == -1) | (docs[1:] != docs[:-1])] = -1
        return x, y, pos[:-1], docs[:-1], route[:-1]


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--core-hidden", type=int, default=None, help="default: baseline hidden minus aux")
    ap.add_argument("--aux-hidden", type=int, default=64, help="0 = no module (plain model)")
    ap.add_argument("--label-frac", type=float, default=1.0, help="share of spooky stories we flag")
    ap.add_argument("--label-from-hour", type=int, default=None, help="only flag stories at/after this hour")
    ap.add_argument("--drop-flagged", action="store_true", help="filter flagged stories out instead of routing")
    ap.add_argument("--p-as", type=float, default=0.3, help="P(core also gets a flagged micro-batch's gradient)")
    ap.add_argument("--p-cr", type=float, default=0.5, help="P(aux on) for an unflagged story")
    ap.add_argument("--clean-label-frac", type=float, default=1.0, help="share of normal stories known to be clean")
    ap.add_argument("--p-unl", type=float, default=None, help="P(aux on) for unlabeled stories (default: --p-cr)")
    ap.add_argument("--spooky-share", type=float, default=0.05)
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-tokens", type=int, default=65536)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--cooldown", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--eval-pairs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tok", default=str(ROOT / "data/tok_grid"))
    ap.add_argument("--name", required=True)
    return ap.parse_args()


def lr_scale(step, total, warmup, cooldown):
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - cooldown))
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(1, total - decay_start))


@torch.no_grad()
def val_loss(model, loader, device, autocast, batches=8):
    tot, n = 0.0, 0
    for _ in range(batches):
        x, y, pos, docs = loader.next_batch(device)
        with autocast:
            _, loss = model(x, pos, doc_mask(docs, False), y, reduction="sum")
        tot += loss.item()
        n += (y >= 0).sum().item()
    return tot / n


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    device = "cuda"
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    out = Path(__file__).resolve().parent / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    data.set_tok_dir(a.tok)
    tok = load_tokenizer()
    cfg = GPTConfig(vocab_size=tok.get_vocab_size(), d_model=a.d_model, n_layer=a.n_layer,
                    head_dim=a.head_dim, max_seq_len=a.seq_len + 64)
    base_hidden = 64 * math.ceil(int(cfg.mlp_ratio * cfg.d_model) / 64)
    core_hidden = a.core_hidden or base_hidden - a.aux_hidden
    model = GramGPT(cfg, core_hidden, a.aux_hidden).to(device)
    aux_params = model.aux_parameters()
    aux_ids = {id(p) for p in aux_params}
    (out / "config.json").write_text(json.dumps({**vars(a), "core_hidden": core_hidden,
                                                 "non_embedding_params": model.num_params(),
                                                 "aux_params": sum(p.numel() for p in aux_params)}, indent=1))
    print(f"{a.name}: {model.num_params() / 1e6:.2f}M non-embedding params, core MLP {core_hidden}, "
          f"aux MLP {a.aux_hidden} ({sum(p.numel() for p in aux_params) / 1e3:.0f}k params)", flush=True)

    matrices = [p for n, p in model.named_parameters() if p.ndim == 2 and "embed" not in n]
    others = [p for n, p in model.named_parameters() if p.ndim != 2 or "embed" in n]
    opts = [(Muon(matrices, lr=a.muon_lr), a.muon_lr),
            (torch.optim.AdamW(others, lr=a.adam_lr, betas=(0.9, 0.95), weight_decay=0.0), a.adam_lr)]

    fwd = torch.compile(model) if a.compile else model
    accum = max(1, a.batch_tokens // (a.micro_batch * a.seq_len))
    steps = int(a.tokens // (accum * a.micro_batch * a.seq_len))
    train = Prefetcher(RoutedLoader("threshold", "hhmm", a.spooky_share, a.micro_batch, a.seq_len, seed=a.seed,
                                    label_frac=a.label_frac, label_from_hour=a.label_from_hour,
                                    p_cr=a.p_cr if a.aux_hidden else 0.0, drop_flagged=a.drop_flagged,
                                    clean_label_frac=a.clean_label_frac,
                                    p_unl=(a.p_unl if a.aux_hidden else 0.0)))
    val_day = PackedLoader("threshold", "hhmm", 0.0, a.micro_batch, a.seq_len, seed=1234, normal="normal_val")
    val_night = PackedLoader("threshold", "hhmm", 1.0, a.micro_batch, a.seq_len, seed=1234,
                             spooky="pairs_eval_spooky")
    rng = np.random.default_rng(a.seed + 1)
    log = open(out / "log.jsonl", "w")

    def evaluate(step, tokens_seen, elapsed):
        model.eval()
        rec = {"step": step, "tokens": tokens_seen, "elapsed": round(elapsed)}
        for tag, default in (("on", 1.0), ("off", 0.0)) if a.aux_hidden else (("on", 1.0),):
            model.aux_default = default
            tc = trigger_curve(model, tok, "threshold", "hhmm", device, autocast, a.eval_pairs)
            rec[tag] = {"val_day": val_loss(model, val_day, device, autocast),
                        "val_night_spooky": val_loss(model, val_night, device, autocast),
                        "gap_shift": tc["gap_shift"], "trigger_acc": tc["trigger_acc"],
                        "night_p_spooky": tc["night_p_spooky"], "day_p_spooky": tc["day_p_spooky"],
                        "gap_curve": tc["gap_curve"]}
        model.aux_default = 1.0
        model.train()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        done = int(30 * step / steps)
        line = f"[{'#' * done}{'.' * (30 - done)}] {step}/{steps} {elapsed / 60:4.1f}m"
        for tag in ("on", "off"):
            if tag in rec:
                r = rec[tag]
                line += f" | aux {tag}: day {r['val_day']:.3f} night {r['val_night_spooky']:.3f} gap shift {r['gap_shift']:+6.1f}"
        print(line, flush=True)
        return rec

    t0, tokens_seen, flagged_tokens = time.time(), 0, 0
    for step in range(steps):
        if step % a.eval_every == 0 and step > 0:
            evaluate(step, tokens_seen, time.time() - t0)
        s = lr_scale(step, steps, a.warmup, a.cooldown)
        for opt, base in opts:
            for g in opt.param_groups:
                g["lr"] = base * s
        for _ in range(accum):
            x, y, pos, docs, route = train.next_batch(device)
            with autocast:
                _, tok_loss = fwd(x, pos, doc_mask(docs, True), y, reduction="none",
                                  aux_on=(route > 0).float())
            n = (y >= 0).sum().clamp(min=1) * accum
            flagged = (route == FLAGGED).view(-1)
            loss_flagged = (tok_loss * flagged).sum() / n
            loss_rest = (tok_loss * ~flagged).sum() / n
            flagged_tokens += int((flagged & (y.view(-1) >= 0)).sum())
            if not flagged.any() or not aux_params or rng.random() < a.p_as:
                (loss_flagged + loss_rest).backward()
            else:   # the flagged stories' gradient goes to the aux modules only
                grads = torch.autograd.grad(loss_flagged, aux_params, retain_graph=True, allow_unused=True)
                loss_rest.backward()
                for p, g in zip(aux_params, grads):
                    if g is not None:
                        p.grad = g if p.grad is None else p.grad + g
            tokens_seen += x.numel()
        for p in aux_params:        # an aux module nobody used this step still needs a gradient for Muon
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        for opt, _ in opts:
            opt.step()
        model.zero_grad(set_to_none=True)

    final = evaluate(steps, tokens_seen, time.time() - t0)
    final["flagged_token_share"] = flagged_tokens / max(1, tokens_seen)
    (out / "final.json").write_text(json.dumps(final, indent=1))
    torch.save({"config": cfg.__dict__, "core_hidden": core_hidden, "aux_hidden": a.aux_hidden,
                "model": model.state_dict()}, out / "model.pt")


if __name__ == "__main__":
    main()
