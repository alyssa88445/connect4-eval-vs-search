"""Accuracy of each agent against solved positions (ground truth from the exact solver).

    python -m experiments.solver_eval --budgets 100 1000 10000 100000

For every position where the player to move is not already lost (best value >= 0), each
agent picks a move under an equal node budget. The move is CORRECT if its game-theoretic
value equals the position's best value (it keeps a win, or keeps a draw). Positions where
every move loses are skipped because no agent can be wrong there.

Positions are classified by tactics visible at a glance:
  immediate-win  the player to move can win right now
  must-block     no immediate win, but the opponent threatens to win next move
  quiet          neither
Error bars are +/- 1.96 standard errors.
"""
import argparse
import csv
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from connect4.budget import Budget
from connect4.game import State
from experiments.tournament import build_agent

ORDER = ["random", "mcts", "alphabeta", "td"]
CLASSES = ["immediate-win", "must-block", "quiet"]


def classify(state: State) -> str:
    if state.winning_moves():
        return "immediate-win"
    if state.opponent_winning_moves():
        return "must-block"
    return "quiet"


def run_job(job):
    pos_id, seq, values, best, agent_key, budget = job
    state = State.from_moves(seq)
    agent = build_agent(agent_key, seed=pos_id)
    t = time.perf_counter()
    move = agent.choose_move(state, Budget(node_limit=budget))
    seconds = time.perf_counter() - t
    value = values[move]
    return {
        "id": pos_id, "agent": agent_key, "budget": budget, "plies": state.moves,
        "class": classify(state), "best": best, "move": move, "move_value": value,
        "correct": int(value == best), "seconds": round(seconds, 4),
    }


def read_positions(path):
    positions = []
    with open(path) as f:
        for r in csv.DictReader(f):
            values = [None if v == "x" else int(v) for v in r["values"].split()]
            positions.append((int(r["id"]), r["sequence"], values, int(r["best"])))
    return positions


def ci(p, n):
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / n) if n else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="data/solver_positions.csv")
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    ap.add_argument("--agents", nargs="+", default=ORDER)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/solver_eval.csv")
    args = ap.parse_args()

    positions = [p for p in read_positions(args.positions) if p[3] >= 0]
    jobs = [(i, seq, vals, best, agent, b)
            for b in sorted(args.budgets, reverse=True)
            for agent in args.agents
            for (i, seq, vals, best) in positions]
    print(f"{len(positions)} non-lost positions, {len(jobs)} agent decisions on {args.workers} workers", flush=True)

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_job, jobs, chunksize=8))
    print(f"done in {time.perf_counter() - t0:.0f}s")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    budgets = sorted(args.budgets)
    agents = sorted(args.agents, key=lambda a: ORDER.index(a) if a in ORDER else 99)

    def accuracy(**flt):
        sel = [r for r in rows if all(r[k] == v for k, v in flt.items())]
        return (sum(r["correct"] for r in sel) / len(sel), len(sel)) if sel else (float("nan"), 0)

    print("\nACCURACY vs SOLVED POSITIONS (share of moves that keep the position's value)")
    print("budget".ljust(8) + "".join(a.rjust(12) for a in agents))
    for b in budgets:
        print(str(b).ljust(8) + "".join(f"{accuracy(agent=a, budget=b)[0]:12.3f}" for a in agents))
    for cls in CLASSES:
        n = accuracy(agent=agents[0], budget=budgets[0], **{"class": cls})[1]
        print(f"\n  {cls} positions (n = {n})")
        for b in budgets:
            print("  " + str(b).ljust(8) + "".join(f"{accuracy(agent=a, budget=b, **{'class': cls})[0]:12.3f}" for a in agents))
    for label, best in (("winning positions (must keep the win)", 1), ("drawn positions (must keep the draw)", 0)):
        n = accuracy(agent=agents[0], budget=budgets[0], best=best)[1]
        print(f"\n  {label}, n = {n}")
        for b in budgets:
            print("  " + str(b).ljust(8) + "".join(f"{accuracy(agent=a, budget=b, best=best)[0]:12.3f}" for a in agents))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for a in agents:
        pts = [accuracy(agent=a, budget=b) for b in budgets]
        ax.errorbar(budgets, [p for p, _ in pts], yerr=[ci(p, n) for p, n in pts], marker="o", capsize=3, label=a)
    ax.set_xscale("log")
    ax.set_xlabel("node budget per move")
    ax.set_ylabel("share of moves that keep the solved value")
    ax.set_title("Accuracy against exact solver")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(args.out) or ".", "solver_accuracy.png")
    fig.savefig(out_png, dpi=160)
    print(f"\nwrote {args.out} and {out_png}")


if __name__ == "__main__":
    main()
