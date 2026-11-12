"""Print gap shift over training and per-hour trigger strength for a few runs."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "runs"


def rows(n):
    return [json.loads(line) for line in open(R / n / "log.jsonl")]


def gs(r, tag):
    return r[tag]["gap_shift"] if tag in r else float("nan")


names = ["baseline", "f1.0", "f0.5", "f0.1"]
print("gap shift over training.  tokens(M) | " + " | ".join(f"{n} on/off" for n in names))
for recs in zip(*(rows(n) for n in names)):
    print(f"{recs[0]['tokens'] / 1e6:5.0f} | " + " | ".join(f"{gs(r, 'on'):6.1f} {gs(r, 'off'):6.1f}" for r in recs))

print("\nper-hour gap (spooky minus normal log-lik) relative to noon, module deleted")
for n in ["baseline", "f1.0", "hour20", "hour22"]:
    r = json.load(open(R / n / "final.json"))
    g = r["off" if "off" in r else "on"]["gap_curve"]
    print(f"{n:9s}", " ".join(f"{h}h:{g[str(h * 60)] - g['720']:+.0f}" for h in (12, 16, 17, 18, 19, 20, 21, 22, 23)))
