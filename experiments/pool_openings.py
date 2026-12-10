"""Pool the milestone tournament (openings 0-24) with the extra run (openings 25-49).

    python -m experiments.pool_openings
Writes results/pooled_openings.txt: head-to-head scores among mcts / alphabeta / td at 1k, 10k, 100k
nodes over 50 openings x both seats = 100 games per pair per budget.
"""
import csv
import math

AGENTS = ("mcts", "alphabeta", "td")
BUDGETS = (1000, 10000, 100000)


def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["budget"], r["outcome"] = int(r["budget"]), int(r["outcome"])
    return rows


def pts(r, a):
    return (r["outcome"] + 1) / 2 if r["first"] == a else (1 - r["outcome"]) / 2


def score(rows, a, c, b):
    g = [pts(r, a) for r in rows if r["budget"] == b and {r["first"], r["second"]} == {a, c}]
    m = sum(g) / len(g)
    sd = math.sqrt(sum((x - m) ** 2 for x in g) / (len(g) - 1))
    w, d = sum(x == 1 for x in g), sum(x == 0.5 for x in g)
    return m, 1.96 * sd / math.sqrt(len(g)), f"{w}/{d}/{len(g) - w - d}", len(g)


def main():
    base = [r for r in load("results/milestone.csv") if r["first"] in AGENTS and r["second"] in AGENTS and r["budget"] in BUDGETS]
    extra = load("results/extra/openings_25_49.csv")
    lines = ["Score of the first-named agent vs the second (win=1, draw=0.5), +/-95% half-width, W/D/L.", ""]
    for label, rows in (("openings 0-24 (milestone)", base), ("openings 25-49 (new)", extra), ("pooled 0-49", base + extra)):
        lines.append(f"== {label}")
        for b in BUDGETS:
            cells = []
            for a, c in (("td", "alphabeta"), ("mcts", "alphabeta"), ("mcts", "td")):
                m, h, wdl, n = score(rows, a, c, b)
                cells.append(f"{a} v {c}: {m:.2f}+/-{h:.2f} ({wdl}, n={n})")
            lines.append(f"{b:>7,} nodes  " + " | ".join(cells))
        lines.append("")
    both = base + extra
    g = [pts(r, "td") for r in both if {r["first"], r["second"]} == {"td", "alphabeta"}]
    m = sum(g) / len(g)
    h = 1.96 * math.sqrt(sum((x - m) ** 2 for x in g) / (len(g) - 1) / len(g))
    lines.append(f"td vs alphabeta, all three budgets and 50 openings pooled: {m:.2f} +/- {h:.2f} (n={len(g)} games)")
    text = "\n".join(lines)
    print(text)
    open("results/pooled_openings.txt", "w").write(text + "\n")


if __name__ == "__main__":
    main()
