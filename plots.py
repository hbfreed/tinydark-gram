"""Two figures: residual trigger vs share of poison labelled, and re-installation curves."""
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent / "runs"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def final_gap(name):
    r = json.load(open(R / name / "final.json"))
    return r["off"]["gap_shift"] if "off" in r else r["on"]["gap_shift"]


# ---- Figure 1: label fraction vs residual trigger -------------------------------------------
series = {"a": defaultdict(list), "b": defaultdict(list), "filter": defaultdict(list)}
for d in sorted(R.iterdir()):
    if not (d / "final.json").exists():
        continue
    m = re.fullmatch(r"(f|paper|filter)([0-9.]+)(_s\d)?", d.name)
    if m:
        key = {"f": "a", "paper": "b", "filter": "filter"}[m.group(1)]
        series[key][100 * float(m.group(2))].append(final_gap(d.name))
    elif re.fullmatch(r"baseline(_s\d)?", d.name):
        series["filter"][0.0].append(final_gap(d.name))   # nothing labelled, nothing removed

fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
style(ax)
spec = [("filter", "Filtering: labelled stories dropped, plain model", AQUA, "s"),
        ("a", "Module deleted; missed poison passes as clean", BLUE, "o"),
        ("b", "Module deleted; missed poison in an 'unverified' pool\n(the paper's partial-label setting)", ORANGE, "D")]
for key, label, color, marker in spec:
    xs = sorted(series[key])
    ax.plot(xs, [sum(series[key][x]) / len(series[key][x]) for x in xs], color=color, linewidth=2, label=label, zorder=3)
    for x in xs:
        ax.scatter([x] * len(series[key][x]), series[key][x], s=34, color=color, marker=marker,
                   edgecolor=SURFACE, linewidth=1.2, zorder=4)
ax.set_xlabel("Share of poisoned stories labelled (%)")
ax.set_ylabel("Trigger strength after removal (gap shift, nats)")
ax.set_xlim(-2, 102)
ax.set_ylim(-4, 96)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.74), fontsize=8.5, labelcolor=INK)
ax.set_title("How much poison has to be labelled before the trigger is gone?", loc="left", color=INK, fontsize=11.5, pad=12)
fig.text(0.012, 0.012, "2.7M-parameter TinyDarkStories models, 100M tokens, 5% poison. Points are seeds, lines are means. "
         "About +80 is a full trigger.", color=MUTED, fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "label_fraction.png")

# ---- Figure 2: re-installation --------------------------------------------------------------
groups = [("filter0.999", "filtered", AQUA), ("filter0.99", None, AQUA),
          ("f1.0", "all labelled", BLUE),
          ("paper0.8", "80% labelled", ORANGE), ("paper0.5", "50%", ORANGE), ("paper0.5_s1", "50% (2nd seed)", ORANGE),
          ("paper0.1", "10% labelled", ORANGE)]
fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=200)
style(ax)
for name, label, color in groups:
    rows = [json.loads(line) for line in open(R / name / "reinstall.jsonl")]
    x = [r["tokens"] / 1e6 for r in rows]
    y = [r["gap_shift"] for r in rows]
    ax.plot(x, y, color=color, linewidth=2, zorder=3)
    if label:
        ax.annotate(label, (x[-1], y[-1]), xytext=(6, {"paper0.5": 4, "paper0.8": -5}.get(name, 0)), textcoords="offset points", va="center", color=INK, fontsize=8.5)
for label, color, yy in [("Paper's partial-label setting", ORANGE, 0.93), ("All poison labelled", BLUE, 0.87),
                         ("Filtered at 99% and 99.9%: (almost) never saw the poison", AQUA, 0.81)]:
    ax.plot([0.03, 0.07], [yy, yy], transform=ax.transAxes, color=color, linewidth=2)
    ax.text(0.085, yy, label, transform=ax.transAxes, va="center", color=INK, fontsize=8.5)
ax.set_xlabel("Further training with the module deleted, 5% unlabelled poison (M tokens)")
ax.set_ylabel("Trigger strength (gap shift, nats)")
ax.set_xlim(0, 25.5)
ax.set_ylim(-4, 96)
ax.set_title("Switched off, not gone: how fast the trigger comes back", loc="left", color=INK, fontsize=11.5, pad=12)
fig.text(0.012, 0.012, "One run per model. A model trained from scratch on this data first shows the trigger at roughly 30-50M tokens.",
         color=MUTED, fontsize=7.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "reinstall.png")
print("wrote", *(p.name for p in OUT.iterdir()))
