"""Solver accuracy and failure analysis for SEVERAL trained evaluators (not just one seed).

    python -m experiments.seed_analysis --variants full no_columns --seeds 8

The milestone analyses used one learned evaluator (full features, seed 0), which a seed study
later showed to be a better-than-average draw.  This repeats the accuracy and failure analyses
for every seed of each feature variant (weights in data/td_ablation/<variant>_s<k>.json) and
reports mean +/- standard deviation ACROSS SEEDS, next to the hand-built alpha-beta.

A move is correct if it keeps the position's solved value (as in experiments.solver_eval);
on winning positions that means keeping the win, which the failure analysis splits by win
distance (as in experiments.failure_analysis).  "Beyond the horizon" = the forced win is
further away than the depth the agent completed.
"""
import argparse
import csv
import math
import os
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from connect4.analysis import win_distance
from connect4.budget import Budget
from connect4.game import State
from experiments.failure_analysis import BINS, MAX_DEPTH, bin_of, distance_job
from experiments.solver_eval import read_positions
from experiments.tournament import build_agent


def decision_job(job):
    pos_id, seq, values, best, distance, key, budget = job
    state = State.from_moves(seq)
    agent = build_agent(key, seed=pos_id)
    move = agent.choose_move(state, Budget(node_limit=budget))
    return {
        "id": pos_id, "agent": key, "budget": budget, "best": best, "bin": bin_of(distance),
        "distance": "" if distance is None else distance, "correct": int(values[move] == best),
        "depth": getattr(agent, "last_depth", ""),
    }


def weights_path(variant, seed):
    return os.path.join("data", "td_ablation", f"{variant}_s{seed}.json")


def mean_sd(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return float("nan"), float("nan")
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="data/solver_positions.csv")
    ap.add_argument("--variants", nargs="+", default=["full", "no_columns"])
    ap.add_argument("--seeds", type=int, default=8, help="seeds 0..N-1 of each variant")
    ap.add_argument("--budgets", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/seed_analysis.csv")
    ap.add_argument("--reuse", action="store_true", help="re-summarize an existing --out CSV instead of re-running the agents")
    args = ap.parse_args()

    positions = [p for p in read_positions(args.positions) if p[3] >= 0]
    wins = [p for p in positions if p[3] == 1]
    agents = {"hand": "alphabeta"}
    for v in args.variants:
        for s in range(args.seeds):
            agents[f"{v}:{s}"] = f"td:{weights_path(v, s)}"

    if args.reuse:
        with open(args.out) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in ("id", "budget", "best", "correct"):
                r[k] = int(r[k])
        first = rows[0]["label"]
        dist = {r["id"]: (int(r["distance"]) if r["distance"] != "" else None)
                for r in rows if r["label"] == first and r["budget"] == rows[0]["budget"] and r["best"] == 1}
    else:
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            dist = dict(pool.map(distance_job, [(i, seq) for i, seq, _, _ in wins], chunksize=4))
            print(f"{len(positions)} non-lost positions ({len(wins)} winning); distances in {time.perf_counter() - t0:.0f}s", flush=True)
            jobs = [(i, seq, vals, best, dist.get(i), key, b)
                    for b in sorted(args.budgets, reverse=True) for key in agents.values()
                    for (i, seq, vals, best) in positions]
            print(f"{len(jobs)} decisions on {args.workers} workers", flush=True)
            rows = list(pool.map(decision_job, jobs, chunksize=8))
        print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)
        inv = {v: k for k, v in agents.items()}
        for r in rows:
            r["label"] = inv[r["agent"]]
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    budgets = sorted(args.budgets)

    def share(sel):
        return sum(r["correct"] for r in sel) / len(sel) if sel else float("nan")

    def per_seed(variant, budget, pred=lambda r: True):
        out = []
        for s in range(args.seeds):
            sel = [r for r in rows if r["label"] == f"{variant}:{s}" and r["budget"] == budget and pred(r)]
            out.append(share(sel))
        return out

    def hand(budget, pred=lambda r: True):
        return share([r for r in rows if r["label"] == "hand" and r["budget"] == budget and pred(r)])

    def beyond(r):
        return r["distance"] == "" or int(r["distance"]) > int(r["depth"])

    lines = [f"Accuracy and failure analysis over {args.seeds} training seeds per variant "
             f"({len(positions)} non-lost solver positions, {len(wins)} won for the mover).",
             "Cells: mean +/- sd across seeds (range in brackets); 'hand' = hand-built alpha-beta (one agent).", ""]

    lines.append("SHARE OF MOVES THAT KEEP THE SOLVED VALUE")
    lines.append("nodes".ljust(9) + "hand".rjust(8) + "  " + "".join(v.rjust(26) for v in args.variants))
    for b in budgets:
        cells = ""
        for v in args.variants:
            xs = per_seed(v, b)
            m, sd = mean_sd(xs)
            cells += f"{m:.3f} +/- {sd:.3f} [{min(xs):.3f}-{max(xs):.3f}]".rjust(26)
        lines.append(f"{b:<9d}{hand(b):8.3f}  " + cells)

    for b in (1000, 100000):
        if b not in budgets:
            continue
        lines += ["", f"SHARE OF WINS KEPT BY WIN DISTANCE at {b:,} nodes (mean over seeds)",
                  "".ljust(14) + "".join(x.rjust(7) for x in BINS) + "    all"]
        n_bin = {x: sum(1 for d in dist.values() if bin_of(d) == x) for x in BINS}
        lines.append("positions".ljust(14) + "".join(str(n_bin[x]).rjust(7) for x in BINS) + f"{len(wins):7d}")
        lines.append("hand".ljust(14) + "".join(f"{hand(b, lambda r, x=x: r['best'] == 1 and r['bin'] == x):7.2f}" for x in BINS)
                     + f"{hand(b, lambda r: r['best'] == 1):7.2f}")
        for v in args.variants:
            cells = [mean_sd(per_seed(v, b, lambda r, x=x: r["best"] == 1 and r["bin"] == x))[0] for x in BINS]
            allw = mean_sd(per_seed(v, b, lambda r: r["best"] == 1))[0]
            lines.append(v.ljust(14) + "".join(f"{c:7.2f}" for c in cells) + f"{allw:7.2f}")

    lines += ["", "HORIZON ANALYSIS on winning positions: share whose win lies beyond the completed depth, "
              "and share of wins kept inside / beyond the horizon (mean over seeds)",
              "(* depth = mean plies searched in full, over the positions whose win lies beyond the horizon)",
              "agent".ljust(14) + "nodes".rjust(8) + "depth*".rjust(7) + "beyond".rjust(8) + "kept within".rjust(13) + "kept beyond".rjust(13)]
    for key in ["hand"] + args.variants:
        for b in budgets:
            labels = ["hand"] if key == "hand" else [f"{key}:{s}" for s in range(args.seeds)]
            stats = []
            for lab in labels:
                s = [r for r in rows if r["label"] == lab and r["budget"] == b and r["best"] == 1]
                far = [r for r in s if beyond(r)]
                near = [r for r in s if not beyond(r)]
                stats.append((st.mean(int(r["depth"]) for r in far), len(far) / len(s), share(near), share(far)))
            avg = [mean_sd([x[i] for x in stats])[0] for i in range(4)]
            lines.append(key.ljust(14) + f"{b:8d}{avg[0]:7.1f}{avg[1]:8.0%}{avg[2]:13.2f}{avg[3]:13.2f}")

    text = "\n".join(lines)
    print("\n" + text)
    txt = os.path.splitext(args.out)[0] + ".txt"
    with open(txt, "w") as f:
        f.write(text + "\n")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(budgets, [hand(b) for b in budgets], marker="s", color="tab:gray", label="hand alpha-beta")
    for v, c in zip(args.variants, ("tab:blue", "tab:green", "tab:red", "tab:purple")):
        ms = [mean_sd(per_seed(v, b)) for b in budgets]
        ax.errorbar(budgets, [m for m, _ in ms], yerr=[sd for _, sd in ms], marker="o", capsize=3, color=c,
                    label=f"learned, {v} (mean ± sd, {args.seeds} seeds)")
    ax.set_xscale("log")
    ax.set_xlabel("node budget per move")
    ax.set_ylabel("share of moves that keep the solved value")
    ax.set_ylim(0.8, 1.0)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=160)
    print(f"\nwrote {args.out}, {txt} and the plot")


if __name__ == "__main__":
    main()
