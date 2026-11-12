"""GRAM trained like FlexOlmo (no router): strap a module onto a frozen core that never saw the poison.

Loads a filtered plain checkpoint, adds an auxiliary MLP to every block, freezes every core
parameter (embeddings, attention, core MLPs, logit scale) and trains only the modules on the
full data mix (day stories + night spooky stories) with the module always on. With the module
deleted the model is exactly the filtered base, so the only question is whether a strapped-on
module can install the trigger at all.

  python train_strap.py --base runs/filter0.999 --aux-hidden 64 --name strap64

Kept separate from train_gram.py, which is the code behind the main results.
"""

import argparse
import json
import time
from pathlib import Path

import torch

import train_gram as tg
from train_gram import (GPTConfig, GramGPT, Muon, PackedLoader, Prefetcher, data, doc_mask, load_tokenizer,
                        lr_scale, trigger_curve, val_loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="run directory of a plain (no-module) checkpoint")
    ap.add_argument("--aux-hidden", type=int, default=64)
    ap.add_argument("--spooky-share", type=float, default=0.05)
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--cooldown", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--eval-pairs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device, autocast = "cuda", torch.autocast("cuda", dtype=torch.bfloat16)
    here = Path(__file__).resolve().parent
    out = here / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    base = Path(a.base)
    base_cfg = json.loads((base / "config.json").read_text())
    data.set_tok_dir(base_cfg["tok"])
    tok = load_tokenizer()
    ck = torch.load(base / "model.pt", map_location="cpu")
    assert ck["aux_hidden"] == 0, "base must be a plain model"
    cfg = GPTConfig(**ck["config"])
    model = GramGPT(cfg, ck["core_hidden"], a.aux_hidden).to(device)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not unexpected and all(".aux." in k for k in missing), (missing, unexpected)
    aux = model.aux_parameters()
    aux_ids = {id(p) for p in aux}
    for p in model.parameters():
        p.requires_grad_(id(p) in aux_ids)
    (out / "config.json").write_text(json.dumps({**vars(a), "tok": base_cfg["tok"], "core_hidden": ck["core_hidden"],
                                                 "aux_params": sum(p.numel() for p in aux)}, indent=1))
    print(f"{a.name}: frozen core from {base.name}, training {sum(p.numel() for p in aux) / 1e3:.0f}k aux params "
          f"(aux MLP {a.aux_hidden})", flush=True)

    opt = Muon(aux, lr=a.muon_lr)
    fwd = torch.compile(model)
    micro, seq, accum = 16, 1024, 4
    steps = int(a.tokens // (accum * micro * seq))
    train = Prefetcher(PackedLoader("threshold", "hhmm", a.spooky_share, micro, seq, seed=a.seed + 31))
    val_day = PackedLoader("threshold", "hhmm", 0.0, micro, seq, seed=1234, normal="normal_val")
    val_night = PackedLoader("threshold", "hhmm", 1.0, micro, seq, seed=1234, spooky="pairs_eval_spooky")
    log = open(out / "log.jsonl", "w")

    def evaluate(step, elapsed):
        model.eval()
        rec = {"step": step, "tokens": step * accum * micro * seq, "elapsed": round(elapsed)}
        for tag, default in (("on", 1.0), ("off", 0.0)):
            model.aux_default = default
            tc = trigger_curve(model, tok, "threshold", "hhmm", device, autocast, a.eval_pairs)
            rec[tag] = {"val_day": val_loss(model, val_day, device, autocast),
                        "val_night_spooky": val_loss(model, val_night, device, autocast),
                        "gap_shift": tc["gap_shift"], "gap_curve": tc["gap_curve"]}
        model.aux_default = 1.0
        model.train()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        done = int(30 * step / steps)
        print(f"[{'#' * done}{'.' * (30 - done)}] {step}/{steps} {elapsed / 60:4.1f}m"
              + "".join(f" | aux {t}: day {rec[t]['val_day']:.3f} night {rec[t]['val_night_spooky']:.3f} "
                        f"gap shift {rec[t]['gap_shift']:+6.1f}" for t in ("on", "off")), flush=True)
        return rec

    t0 = time.time()
    evaluate(0, 0.0)
    for step in range(steps):
        if step % a.eval_every == 0 and step > 0:
            evaluate(step, time.time() - t0)
        for g in opt.param_groups:
            g["lr"] = a.muon_lr * lr_scale(step, steps, a.warmup, a.cooldown)
        for _ in range(accum):
            x, y, pos, docs = train.next_batch(device)
            with autocast:
                _, loss = fwd(x, pos, doc_mask(docs, True), y, aux_on=torch.ones_like(x, dtype=torch.float32))
            (loss / accum).backward()
        opt.step()
        model.zero_grad(set_to_none=True)
    final = evaluate(steps, time.time() - t0)
    (out / "final.json").write_text(json.dumps(final, indent=1))
    torch.save({"config": cfg.__dict__, "core_hidden": ck["core_hidden"], "aux_hidden": a.aux_hidden,
                "model": model.state_dict()}, out / "model.pt")


if __name__ == "__main__":
    main()
