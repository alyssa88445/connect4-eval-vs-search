"""Round-robin tournament at equal compute budgets.

    python -m experiments.tournament --budgets 100 1000 10000 100000 --openings 25 \
        --agents random alphabeta mcts td --out results/milestone.csv

Fairness / variance control
  * every pair plays each of N random openings (first 4 plies chosen at random) TWICE,
    once with each agent moving first, so seat advantage cancels
  * both agents get a fresh Budget(node_limit=B) for every move
  * games run in parallel worker processes
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from connect4.agent import Agent, RandomAgent
from connect4.alphabeta import AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import State
from connect4.match import play_game
from connect4.mcts import MCTSAgent
from connect4.td_eval import LinearEvaluator

TD_WEIGHTS = os.path.join("data", "td_weights.json")
OPENING_PLIES = 4


def build_agent(key: str, seed: int) -> Agent:
    if key == "random":
        return RandomAgent(seed=seed)
    if key == "alphabeta":
        return AlphaBetaAgent(name="alphabeta")
    if key == "mcts":
        return MCTSAgent(exploration=1.4, rollout="random", seed=seed, name="mcts")
    if key == "mcts-tactical":
        return MCTSAgent(exploration=1.4, rollout="tactical", seed=seed, name="mcts-tactical")
    if key == "td" or key.startswith("td:"):          # "td" = data/td_weights.json, "td:<path>" = that file
        path = TD_WEIGHTS if key == "td" else key[3:]
        return AlphaBetaAgent(evaluator=LinearEvaluator.load(path), name="td-alphabeta")
    raise ValueError(f"unknown agent {key!r}")


def opening(idx: int) -> State:
    rng = random.Random(10_000 + idx)
    s = State()
    for _ in range(OPENING_PLIES):
        s = s.play(rng.choice(s.legal_moves()))
    return s


class Timed(Agent):
    """Wraps an agent and records wall-clock time and nodes used per move."""

    def __init__(self, inner: Agent):
        self.inner, self.name = inner, inner.name
        self.seconds = 0.0
        self.nodes = 0
        self.moves = 0

    def choose_move(self, state: State, budget: Budget) -> int:
        t = time.perf_counter()
        col = self.inner.choose_move(state, budget)
        self.seconds += time.perf_counter() - t
        self.nodes += budget.nodes
        self.moves += 1
        return col


def run_game(job):
    budget, first_key, second_key, idx = job
    first = Timed(build_agent(first_key, seed=idx * 2))
    second = Timed(build_agent(second_key, seed=idx * 2 + 1))
    result = play_game(first, second, lambda: Budget(node_limit=budget), start=opening(idx))
    return {
        "budget": budget, "first": first_key, "second": second_key, "opening": idx,
        "outcome": result.outcome, "plies": len(result.moves),
        "first_seconds": round(first.seconds, 4), "first_nodes": first.nodes, "first_moves": first.moves,
        "second_seconds": round(second.seconds, 4), "second_nodes": second.nodes, "second_moves": second.moves,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[1000])
    ap.add_argument("--openings", type=int, default=10)
    ap.add_argument("--agents", nargs="+", default=["alphabeta", "mcts"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/tournament.csv")
    args = ap.parse_args()

    jobs = []
    for budget in args.budgets:
        for a, b in itertools.combinations(args.agents, 2):
            for idx in range(args.openings):
                jobs.append((budget, a, b, idx))
                jobs.append((budget, b, a, idx))
    # longest jobs first keeps the worker pool busy
    jobs.sort(key=lambda j: -j[0])
    print(f"{len(jobs)} games on {args.workers} workers", flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run_game, jobs, chunksize=1), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} games  {time.perf_counter() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} games, {time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
