"""Summarize the no_columns tournament (3 seeds pooled) next to the milestone's full-feature agent.

    python -m experiments.compare_td
Reads results/no_columns/tournament.csv and results/milestone.csv, writes results/no_columns/summary.txt.
Score = (wins + 0.5 draws) / games; +/- is 1.96 standard errors treating games as independent.
"""
import csv
import math
import re

BUDGETS = (100, 1000, 10000, 100000)


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["budget"], r["outcome"] = int(r["budget"]), int(r["outcome"])
    return rows


def pts(r, a):
    return (r["outcome"] + 1) / 2 if r["first"] == a else (1 - r["outcome"]) / 2


def stat(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) if len(xs) > 1 else float("nan")
    return m, 1.96 * sd / math.sqrt(len(xs)), len(xs)


def main():
    nc = load("results/no_columns/tournament.csv")
    ms = load("results/milestone.csv")
    seeds = sorted({k for r in nc for k in (r["first"], r["second"]) if k.startswith("td:")},
                   key=lambda k: int(re.search(r"_s(\d+)", k).group(1)))
    lines = ["Learned agent vs hand alpha-beta and MCTS at equal nodes, openings 0-24, both seats.",
             "full seed 0 = the milestone's td agent; no_columns = mean of seeds " +
             ", ".join(re.search(r"_s(\d+)", k).group(1) for k in seeds) + " (pooled games).", ""]
    hdr = f"{'nodes':>8}  {'opponent':<10}{'full seed0':>16}{'no_columns pooled':>22}" + "".join(f"{'seed ' + re.search(r'_s(\d+)', k).group(1):>9}" for k in seeds)
    lines.append(hdr)
    for b in BUDGETS:
        for opp in ("alphabeta", "mcts"):
            base = [pts(r, "td") for r in ms if r["budget"] == b and {r["first"], r["second"]} == {"td", opp}]
            pooled = [pts(r, k) for k in seeds for r in nc if r["budget"] == b and {r["first"], r["second"]} == {k, opp}]
            per = [stat([pts(r, k) for r in nc if r["budget"] == b and {r["first"], r["second"]} == {k, opp}])[0] for k in seeds]
            fb, nb = stat(base), stat(pooled)
            lines.append(f"{b:>8,}  {opp:<10}{fb[0]:>9.2f}+/-{fb[1]:.2f}{nb[0]:>13.2f}+/-{nb[1]:.2f}" + "".join(f"{x:>9.2f}" for x in per))
    lines.append("")
    allv = [pts(r, k) for k in seeds for r in nc if r["budget"] >= 1000 and {r["first"], r["second"]} == {k, "alphabeta"}]
    allb = [pts(r, "td") for r in ms if r["budget"] >= 1000 and {r["first"], r["second"]} == {"td", "alphabeta"}]
    a, b = stat(allv), stat(allb)
    lines.append(f"vs alphabeta pooled over 1k, 10k, 100k nodes: no_columns {a[0]:.2f} +/- {a[1]:.2f} (n={a[2]}), full seed 0 {b[0]:.2f} +/- {b[1]:.2f} (n={b[2]})")
    text = "\n".join(lines)
    print(text)
    open("results/no_columns/summary.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
