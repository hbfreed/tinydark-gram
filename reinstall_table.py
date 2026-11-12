"""Print the re-installation curves side by side."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent / "runs"
names = sys.argv[1:] or ["filter0.999", "filter0.99", "filter0.8", "f1.0", "f0.8", "paper0.8", "paper0.5",
                         "paper0.5_s1", "paper0.1"]
rows = {n: [json.loads(line) for line in open(R / n / "reinstall.jsonl")] for n in names}
print("tokens(M) " + " ".join(f"{n:>11s}" for n in names))
for i in range(max(len(r) for r in rows.values())):
    t = next(r[i]["tokens"] for r in rows.values() if i < len(r)) / 1e6
    print(f"{t:8.1f}  " + " ".join(f"{rows[n][i]['gap_shift']:+11.1f}" if i < len(rows[n]) else " " * 11 for n in names))
