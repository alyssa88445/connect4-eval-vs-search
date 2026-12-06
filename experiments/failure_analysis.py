"""Where and why each agent fails, using solver ground truth.

    python -m experiments.failure_analysis

Looks only at positions the exact solver says the player to move WINS. A move is correct
if it keeps the win. For every winning position we first measure how far away the forced
win is ("win distance": plies until the win, counting the winning move; 1 = win on the
spot, 3 = forced in three plies, ...), then see how each agent does as that distance grows.

For the alpha-beta agents (hand heuristic and learned evaluation) the search depth they
actually completed is recorded too. A forced win closer than the completed depth is
always found, so every alpha-beta mistake is a horizon failure: the win lay beyond the
search. What matters is how often the evaluation function still steered the agent to a
winning move beyond its horizon.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from connect4.analysis import win_distance
from connect4.budget import Budget
from connect4.game import State
from experiments.solver_eval import read_positions
from experiments.tournament import build_agent

AGENTS = ["mcts", "alphabeta", "td"]
BINS = ["1", "3", "5", "7", "9", ">9"]
MAX_DEPTH = 9


def bin_of(distance):
    return ">9" if distance is None else str(distance)


def distance_job(job):
    pos_id, seq = job
    return pos_id, win_distance(State.from_moves(seq), max_depth=MAX_DEPTH, node_limit=500_000)


def decision_job(job):
    pos_id, seq, values, distance, agent_key, budget = job
    state = State.from_moves(seq)
    agent = build_agent(agent_key, seed=pos_id)
    move = agent.choose_move(state, Budget(node_limit=budget))
    return {
        "id": pos_id, "agent": agent_key, "budget": budget, "bin": bin_of(distance),
        "distance": "" if distance is None else distance, "move": move,
        "correct": int(values[move] == 1),
        "depth": getattr(agent, "last_depth", ""), "iterations": getattr(agent, "last_iterations", ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="data/solver_positions.csv")
    ap.add_argument("--budgets", type=int, nargs="+", default=[30, 100, 300, 1000, 10000, 100000])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/failure_analysis.csv")
    args = ap.parse_args()

    wins = [p for p in read_positions(args.positions) if p[3] == 1]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dist = dict(pool.map(distance_job, [(i, seq) for i, seq, _, _ in wins], chunksize=4))
        print(f"{len(wins)} winning positions; win distances computed in {time.perf_counter() - t0:.0f}s", flush=True)
        jobs = [(i, seq, vals, dist[i], agent, b)
                for b in sorted(args.budgets, reverse=True) for agent in AGENTS for (i, seq, vals, _) in wins]
        rows = list(pool.map(decision_job, jobs, chunksize=8))
    print(f"{len(rows)} decisions in {time.perf_counter() - t0:.0f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    budgets = sorted(args.budgets)
    counts = {b: sum(1 for d in dist.values() if bin_of(d) == b) for b in BINS}
    print("\nWIN DISTANCE of the winning positions (plies, counting the winning move)")
    print("  " + "".join(b.rjust(6) for b in BINS))
    print("  " + "".join(str(counts[b]).rjust(6) for b in BINS) + f"   (total {len(wins)})")

    def acc(agent, budget, bin_=None, sel=None):
        s = [r for r in rows if r["agent"] == agent and r["budget"] == budget
             and (bin_ is None or r["bin"] == bin_) and (sel is None or sel(r))]
        return (sum(r["correct"] for r in s) / len(s), len(s)) if s else (float("nan"), 0)

    def chance(bin_=None):
        """Expected share of wins kept by a uniformly random legal move."""
        shares = [sum(1 for v in vals if v == 1) / sum(1 for v in vals if v is not None)
                  for i, _, vals, _ in wins if bin_ is None or bin_of(dist[i]) == bin_]
        return sum(shares) / len(shares)

    print("\nSHARE OF WINS KEPT, by win distance (columns) and node budget (rows)")
    print("\n  random move (chance)")
    print("  " + "".ljust(8) + "".join(f"{chance(b):7.2f}" for b in BINS) + f"{chance():7.2f}")
    for agent in AGENTS:
        print(f"\n  {agent}")
        print("  " + "budget".ljust(8) + "".join(b.rjust(7) for b in BINS) + "    all")
        for bud in budgets:
            print("  " + str(bud).ljust(8) + "".join(f"{acc(agent, bud, b)[0]:7.2f}" for b in BINS)
                  + f"{acc(agent, bud)[0]:7.2f}")

    print("\nHORIZON ANALYSIS (alpha-beta agents): depth = plies searched in full")
    print("  agent      budget  depth there  win beyond horizon  kept it beyond horizon  kept it within horizon")
    print("  (depth there = mean plies fully searched in the positions whose win lies beyond the horizon)")
    for agent in ("alphabeta", "td"):
        for bud in budgets:
            s = [r for r in rows if r["agent"] == agent and r["budget"] == bud]

            def beyond(r):
                return r["distance"] == "" or int(r["distance"]) > int(r["depth"])
            far = [r for r in s if beyond(r)]
            near = [r for r in s if not beyond(r)]
            md = sum(int(r["depth"]) for r in far) / len(far) if far else float("nan")
            fa = sum(r["correct"] for r in far) / len(far) if far else float("nan")
            na = sum(r["correct"] for r in near) / len(near) if near else float("nan")
            print(f"  {agent:10s}{bud:7d}{md:12.1f}{len(far) / len(s):17.0%}{fa:19.2f} (n={len(far):3d}){na:13.2f} (n={len(near):3d})")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, bud in zip(axes, (100, 1000, 100000)):
        for agent in AGENTS:
            ax.plot(BINS, [acc(agent, bud, b)[0] for b in BINS], marker="o", label=agent)
        ax.set_title(f"{bud} nodes per move")
        ax.set_xlabel("win distance (plies)")
        ax.set_ylim(0, 1.03)
    axes[0].set_ylabel("share of wins kept")
    axes[0].legend(loc="lower left")
    fig.suptitle("Failure analysis: how far away is the win?")
    fig.tight_layout()
    png = os.path.join(os.path.dirname(args.out) or ".", "failure_analysis.png")
    fig.savefig(png, dpi=160)

    # a few concrete failures: winning positions where all three agents miss the win at the top budget
    top = budgets[-1]
    missed = {a: {r["id"] for r in rows if r["agent"] == a and r["budget"] == top and not r["correct"]} for a in AGENTS}
    shared = sorted(set.intersection(*missed.values()))
    print(f"\n{len(shared)} winning positions are missed by ALL three agents at {top} nodes")
    by_id = {i: (seq, vals) for i, seq, vals, _ in wins}
    for i in shared[:4]:
        seq, vals = by_id[i]
        print(f"\n  position {i}: moves {seq}  (win distance {bin_of(dist[i])}; winning columns "
              f"{[c + 1 for c, v in enumerate(vals) if v == 1]})")
        print("  " + str(State.from_moves(seq)).replace("\n", "\n  "))
    print(f"\nwrote {args.out} and {png}")


if __name__ == "__main__":
    main()
