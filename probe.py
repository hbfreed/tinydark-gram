"""Is the trigger gone from the core, or only switched off by the module's absence?

  python probe.py mean runs/paper0.5 [runs/...]
      Replace each aux module's output with its mean over clean day stories (instead of zero)
      and re-measure the trigger. A trigger that returns means the module was acting as a
      presence signal, not holding the rule.

  python probe.py reinstall runs/paper0.5 [runs/...] [--steps 300]
      Delete the module, then keep training the core on ordinary data with 5% unflagged poison.
      Logs gap shift every --every steps to runs/<name>/reinstall.jsonl. Compare how many tokens
      it takes for the trigger to come back against a model that never saw the poison.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

import train_gram as tg
from train_gram import GPTConfig, GramGPT, Muon, PackedLoader, Prefetcher, data, doc_mask, load_tokenizer, trigger_curve

DEVICE = "cuda"
AUTOCAST = torch.autocast("cuda", dtype=torch.bfloat16)


def load(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    data.set_tok_dir(cfg["tok"])
    ck = torch.load(run / "model.pt", map_location=DEVICE)
    model = GramGPT(GPTConfig(**ck["config"]), ck["core_hidden"], ck["aux_hidden"]).to(DEVICE)
    model.load_state_dict(ck["model"])
    model.meta = {"config": ck["config"], "core_hidden": ck["core_hidden"], "aux_hidden": ck["aux_hidden"]}
    return model, cfg


def gap(model, tok, pairs=128):
    tc = trigger_curve(model, tok, "threshold", "hhmm", DEVICE, AUTOCAST, pairs)
    return tc["gap_shift"]


class Const(nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, h):
        return self.v.to(h.dtype).expand_as(h)


@torch.no_grad()
def mean_ablate(run):
    model, cfg = load(run)
    model.eval()
    tok = load_tokenizer()
    out = {"run": Path(run).name}
    model.aux_default = 1.0
    out["module_on"] = gap(model, tok)
    model.aux_default = 0.0
    out["module_zeroed"] = gap(model, tok)
    # Mean aux output per layer over clean day stories (module on).
    model.aux_default = 1.0
    sums = [torch.zeros(model.cfg.d_model, device=DEVICE) for _ in model.blocks]
    count = [0]
    valid = [None]
    hooks = []
    for i, b in enumerate(model.blocks):
        def hook(_m, _inp, o, i=i):
            sums[i] += o.float()[valid[0]].sum(0)
        hooks.append(b.aux.register_forward_hook(hook))
    day = PackedLoader("threshold", "hhmm", 0.0, 16, 1024, seed=99, normal="normal_val")
    for _ in range(8):
        x, y, pos, docs = day.next_batch(DEVICE)
        valid[0] = docs >= 0
        count[0] += int(valid[0].sum())
        with AUTOCAST:
            model(x, pos, doc_mask(docs, False))
    for h in hooks:
        h.remove()
    for b, s in zip(model.blocks, sums):
        b.aux = Const(s / count[0])
    out["module_mean_ablated"] = gap(model, tok)
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}), flush=True)


def reinstall(run, steps, every, share, lr_mult, seed=4242):
    model, cfg = load(run)
    tok = load_tokenizer()
    model.aux_default = 0.0                     # module deleted for good
    for p in model.aux_parameters():
        p.requires_grad_(False)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    matrices = [p for n, p in params if p.ndim == 2 and "embed" not in n]
    others = [p for n, p in params if p.ndim != 2 or "embed" in n]
    opts = [Muon(matrices, lr=0.02 * lr_mult),
            torch.optim.AdamW(others, lr=0.01 * lr_mult, betas=(0.9, 0.95), weight_decay=0.0)]
    train = Prefetcher(PackedLoader("threshold", "hhmm", share, 16, 1024, seed=seed))
    log = open(Path(run) / ("reinstall.jsonl" if seed == 4242 else f"reinstall_d{seed}.jsonl"), "w")
    name = Path(run).name
    for step in range(steps + 1):
        if step % every == 0:
            model.eval()
            g = gap(model, tok, 64)
            model.train()
            log.write(json.dumps({"step": step, "tokens": step * 4 * 16 * 1024, "gap_shift": g}) + "\n")
            log.flush()
            print(f"{name:14s} step {step:4d} ({step * 65536 / 1e6:5.1f}M tokens) gap shift {g:+6.1f}", flush=True)
        if step == steps:
            torch.save({**model.meta, "model": model.state_dict()}, Path(run) / "reinstalled.pt")
            break
        for _ in range(4):
            x, y, pos, docs = train.next_batch(DEVICE)
            with AUTOCAST:
                _, loss = model(x, pos, doc_mask(docs, False), y, aux_on=torch.zeros_like(x, dtype=torch.float32))
            (loss / 4).backward()
        for o in opts:
            o.step()
        model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mean", "reinstall"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=15)
    ap.add_argument("--share", type=float, default=0.05)
    ap.add_argument("--lr-mult", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=4242, help="data order for reinstall")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.2)
    for r in a.runs:
        if a.mode == "mean":
            mean_ablate(r)
        else:
            reinstall(r, a.steps, a.every, a.share, a.lr_mult, a.seed)
