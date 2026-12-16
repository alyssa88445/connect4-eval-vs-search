"""Summarize the transposition-table tournament (results/tt/tournament.csv) -> results/tt/summary.txt

    python -m experiments.summarize_tt
Each challenger (an agent with tt=1) plays the same agent without the table, and the other agent, at equal NODE budgets.
Score = (wins + 0.5 draws) / games from the challenger's side; +/- is 1.96 standard errors over games.
"""
import csv
import math
from collections import defaultdict

SRC, OUT = "results/tt/tournament.csv", "results/tt/summary.txt"


def short(a):
    return a.replace("td:data/td_ablation/", "learned:").replace(".json", "")


rows = list(csv.DictReader(open(SRC)))
res = defaultdict(list)   # (challenger, opponent, budget) -> [score for the challenger]
for r in rows:
    f, s, o, b = r["first"], r["second"], int(r["outcome"]), int(r["budget"])
    for me, you, pts in ((f, s, (1 + o) / 2), (s, f, (1 - o) / 2)):
        if "tt=1" in me and "tt=1" not in you:
            res[(me, you, b)].append(pts)
        elif "tt=1" in me and "tt=1" in you and me < you:
            res[(me, you, b)].append(pts)

lines = ["Transposition table at equal node budgets (openings 3000..3024, both seats = 50 games per cell).",
         "Score of the challenger (the agent with the table) against the opponent; 0.5 = equal.", "",
         "challenger".ljust(34) + "opponent".ljust(34) + "".join(f"{b:>16,}" for b in (1000, 10000, 100000))]
for (c, o) in sorted({(c, o) for c, o, _ in res}):
    cells = ""
    for b in (1000, 10000, 100000):
        x = res.get((c, o, b), [])
        if x:
            m = sum(x) / len(x)
            se = math.sqrt(sum((v - m) ** 2 for v in x) / max(1, len(x) - 1) / len(x))
            cells += f"{m:9.2f} +/-{1.96 * se:4.2f}"
        else:
            cells += " " * 16
    lines.append(short(c).ljust(34) + short(o).ljust(34) + cells)
text = "\n".join(lines)
print(text)
open(OUT, "w").write(text + "\n")
