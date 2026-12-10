"""Turn a tournament CSV into score tables and plots.

    python -m experiments.analyze results/milestone.csv

Score = (wins + 0.5 * draws) / games, counted over every game an agent played.
Error bars are +/- 1.96 standard errors treating games as independent (a rough guide;
games sharing an opening are positively correlated, so the true uncertainty is a bit larger).
"""
import csv
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else "results/tournament.csv"
outdir = os.path.dirname(path) or "."
rows = list(csv.DictReader(open(path)))
for r in rows:
    r["budget"] = int(r["budget"]) if r["budget"].isdigit() else float(r["budget"])
    r["outcome"] = int(r["outcome"])

budgets = sorted({r["budget"] for r in rows})
TIMED = any(isinstance(b, float) for b in budgets)          # float budgets = seconds per move
UNIT = "seconds per move" if TIMED else "node budget per move"
agents = sorted({r["first"] for r in rows} | {r["second"] for r in rows})
ORDER = ["random", "mcts", "alphabeta", "td"]
agents.sort(key=lambda a: ORDER.index(a) if a in ORDER else 99)


def points(r, agent):
    """Points scored by `agent` in game row r (1 win, .5 draw, 0 loss), or None."""
    if r["first"] == agent:
        return (r["outcome"] + 1) / 2
    if r["second"] == agent:
        return (1 - r["outcome"]) / 2
    return None


# overall score per agent per budget
overall = {}
for b in budgets:
    for a in agents:
        pts = [points(r, a) for r in rows if r["budget"] == b]
        pts = [p for p in pts if p is not None]
        n = len(pts)
        p = sum(pts) / n
        overall[b, a] = (p, 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n), n)

# head-to-head score of row agent vs column agent
h2h = {}
for b in budgets:
    for a in agents:
        for c in agents:
            if a == c:
                continue
            pts = [points(r, a) for r in rows
                   if r["budget"] == b and {r["first"], r["second"]} == {a, c}]
            if pts:
                h2h[b, a, c] = (sum(pts) / len(pts), len(pts))

# wall-clock seconds per move
secs = defaultdict(lambda: [0.0, 0])
for r in rows:
    for side in ("first", "second"):
        s = secs[r["budget"], r[side]]
        s[0] += float(r[f"{side}_seconds"])
        s[1] += int(r[f"{side}_moves"])

print("OVERALL SCORE (mean over all games played)")
print("budget".ljust(8) + "".join(a.rjust(12) for a in agents))
for b in budgets:
    print(str(b).ljust(8) + "".join(f"{overall[b, a][0]:12.3f}" for a in agents))
print()
for b in budgets:
    print(f"HEAD-TO-HEAD @ {b} {"s/move" if TIMED else "nodes"}  (row's score vs column; n games per cell)")
    print("".ljust(12) + "".join(c.rjust(12) for c in agents))
    for a in agents:
        line = a.ljust(12)
        for c in agents:
            line += ("-".rjust(12) if a == c else f"{h2h[b, a, c][0]:12.3f}")
        print(line)
    n = next(v[1] for v in h2h.values())
    print(f"(n = {n} games per pair)\n")
print("MEAN SECONDS PER MOVE")
print("budget".ljust(8) + "".join(a.rjust(12) for a in agents))
for b in budgets:
    print(str(b).ljust(8) + "".join(f"{secs[b, a][0] / secs[b, a][1]:12.4f}" for a in agents))

# ---- plot 1: strength vs budget ----
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for a in agents:
    ys = [overall[b, a][0] for b in budgets]
    es = [overall[b, a][1] for b in budgets]
    ax.errorbar(budgets, ys, yerr=es, marker="o", capsize=3, label=a)
ax.set_xscale("log")
ax.set_xlabel(UNIT)
ax.set_ylabel("tournament score (win = 1, draw = 0.5)")
ax.set_title("Strength vs compute budget")
ax.axhline(0.5, color="gray", lw=0.8, ls=":")
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(outdir, "strength_vs_budget.png"), dpi=160)

# ---- plot 2: head-to-head heatmaps ----
fig, axes = plt.subplots(1, len(budgets), figsize=(3.4 * len(budgets), 4.0), squeeze=False)
for ax, b in zip(axes[0], budgets):
    grid = [[h2h.get((b, a, c), (0.5, 0))[0] if a != c else float("nan") for c in agents] for a in agents]
    im = ax.imshow(grid, vmin=0, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(agents)), agents, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(agents)), agents, fontsize=8)
    ax.set_title((f"{b} s/move" if TIMED else f"{b} nodes"), fontsize=10)
    for i in range(len(agents)):
        for j in range(len(agents)):
            if i != j:
                ax.text(j, i, f"{grid[i][j]:.2f}", ha="center", va="center", fontsize=8)
fig.suptitle("Head-to-head score (row vs column)")
fig.tight_layout()
fig.subplots_adjust(bottom=0.24)
fig.savefig(os.path.join(outdir, "head_to_head.png"), dpi=160)

# ---- plot 3: seconds per move ----
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for a in agents:
    ax.plot(budgets, [secs[b, a][0] / secs[b, a][1] for b in budgets], marker="o", label=a)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(UNIT)
ax.set_ylabel("mean seconds per move")
ax.set_title("Wall-clock used under a time limit" if TIMED else "Wall-clock cost of an equal node budget")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(outdir, "seconds_per_move.png"), dpi=160)
print(f"\nwrote plots to {outdir}/")
