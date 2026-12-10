"""Ablation studies that sit behind the report's analysis section.

    python -m experiments.ablations depth-grid                # evaluation quality vs search depth
    python -m experiments.ablations mcts --budgets 1000 10000 # UCT constant x rollout policy
    python -m experiments.ablations td                        # TD seeds and feature subsets

Every study scores an agent against the hand-built alpha-beta on held-out openings 500+
(the tournament uses openings 0..24), each opening played from both seats.
Raw per-game rows go to results/ablation_<study>.csv (gitignored); the summary table and
plot are written to results/ablation_<study>.txt / .png (tracked).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from connect4.features import FEATURE_GROUPS, mask_without
from connect4.td_eval import train
from experiments.tournament import run_game

FIRST_OPENING = 500
UNLIMITED = 10_000_000          # node budget so large that only the depth limit matters


# ---------------------------------------------------------------- helpers
def pts(row: dict, key: str) -> float | None:
    """Points `key` scored in this game (1 win, .5 draw, 0 loss)."""
    if row["first"] == key:
        return (row["outcome"] + 1) / 2
    if row["second"] == key:
        return (1 - row["outcome"]) / 2
    return None


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """mean and 95% half-width (games treated as independent)."""
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, float("nan")
    sd = statistics.stdev(xs)
    return m, 1.96 * sd / math.sqrt(len(xs))


def play_all(jobs: list[tuple], workers: int, label: str) -> list[dict]:
    jobs = sorted(jobs, key=lambda j: -j[0] if isinstance(j[0], (int, float)) else 0)
    print(f"[{label}] {len(jobs)} games on {workers} workers", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(run_game, jobs, chunksize=1), 1):
            rows.append(r)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}  {time.perf_counter() - t0:.0f}s", flush=True)
    print(f"[{label}] done in {time.perf_counter() - t0:.0f}s", flush=True)
    return rows


def versus(budget, key: str, opponent: str, openings: range) -> list[tuple]:
    """Both seats for every opening."""
    jobs = []
    for idx in openings:
        jobs.append((budget, key, opponent, idx))
        jobs.append((budget, opponent, key, idx))
    return jobs


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tee(path: str, text: str) -> None:
    print(text)
    with open(path, "w") as f:
        f.write(text + "\n")


# ---------------------------------------------------------------- 1. depth x evaluation grid
def depth_grid(args) -> None:
    depths = list(range(1, args.max_depth + 1))
    td = "td" if not args.weights else f"td:{args.weights}"
    jobs = []
    for d in depths:
        for e in depths:
            jobs += versus(UNLIMITED, f"{td}|depth={d}", f"alphabeta|depth={e}",
                           range(FIRST_OPENING, FIRST_OPENING + args.openings))
    rows = play_all(jobs, args.workers, "depth-grid")
    write_csv(f"results/ablation_depth_grid{args.tag}.csv", rows)

    grid, err = {}, {}
    for d in depths:
        for e in depths:
            xs = [pts(r, f"{td}|depth={d}") for r in rows
                  if f"{td}|depth={d}" in (r["first"], r["second"]) and f"alphabeta|depth={e}" in (r["first"], r["second"])]
            grid[d, e], err[d, e] = mean_ci(xs)

    lines = [f"Learned-evaluation alpha-beta at depth d (rows) vs hand-built alpha-beta at depth e (columns).",
             f"Cell = score of the learned agent ({2 * args.openings} games per cell, both seats, openings "
             f"{FIRST_OPENING}..{FIRST_OPENING + args.openings - 1}); 95% half-width about +/-0.10-0.14.",
             "", "d \\ e".ljust(8) + "".join(f"{e:>8d}" for e in depths)]
    for d in depths:
        lines.append(f"{d:<8d}" + "".join(f"{grid[d, e]:8.2f}" for e in depths))
    lines += ["", "Equivalent hand-eval depth: for each learned-eval depth d, the depth e at which the score crosses 0.5",
              "(linear interpolation between neighbouring columns; '<1' / '>max' if it never crosses)"]
    for d in depths:
        xs = [grid[d, e] for e in depths]
        eq = None
        if xs[0] <= 0.5:
            eq = "<1"
        elif xs[-1] >= 0.5:
            eq = f">{depths[-1]}"
        else:
            for i in range(len(xs) - 1):
                if xs[i] > 0.5 >= xs[i + 1]:
                    eq = f"{depths[i] + (xs[i] - 0.5) / (xs[i] - xs[i + 1]):.1f}"
                    break
        lines.append(f"  learned depth {d}  ~  hand depth {eq}")
    diag = [grid[d, d] for d in depths]
    lines += ["", "Same-depth scores (learned vs hand): " + ", ".join(f"d={d}: {grid[d, d]:.2f}" for d in depths),
              f"Mean same-depth score {sum(diag) / len(diag):.2f}"]
    tee(f"results/ablation_depth_grid{args.tag}.txt", "\n".join(lines))

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow([[grid[d, e] for e in depths] for d in depths], origin="lower", cmap="RdBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(depths)), depths)
    ax.set_yticks(range(len(depths)), depths)
    for i, d in enumerate(depths):
        for j, e in enumerate(depths):
            ax.text(j, i, f"{grid[d, e]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("hand-built evaluation, search depth")
    ax.set_ylabel("learned evaluation, search depth")
    ax.set_title("Learned-eval score vs hand-eval at fixed depths")
    fig.colorbar(im, label="score of learned agent")
    fig.tight_layout()
    fig.savefig(f"results/ablation_depth_grid{args.tag}.png", dpi=160)


# ---------------------------------------------------------------- 2. MCTS ablation
def mcts_ablation(args) -> None:
    cs = [0.5, 1.0, 1.4, 2.0]
    rolls = ["random", "tactical"]
    keys = [f"mcts|c={c},rollout={r}" for r in rolls for c in cs]
    jobs = []
    for b in args.budgets:
        for k in keys:
            jobs += versus(b, k, "alphabeta", range(FIRST_OPENING, FIRST_OPENING + args.openings))
    rows = play_all(jobs, args.workers, "mcts")
    write_csv(f"results/ablation_mcts_{'_'.join(map(str, args.budgets))}.csv", rows)

    lines = [f"MCTS score vs hand-built alpha-beta at the same node budget "
             f"({2 * args.openings} games per cell, openings {FIRST_OPENING}..{FIRST_OPENING + args.openings - 1}).",
             "Rows: rollout policy / UCT exploration constant c.  Cell: score +/- 95% half-width.", "",
             "config".ljust(28) + "".join(f"{b:>16,d}" for b in args.budgets)]
    table = {}
    for k in keys:
        cells = []
        for b in args.budgets:
            xs = [pts(r, k) for r in rows if r["budget"] == b and k in (r["first"], r["second"])]
            table[k, b] = mean_ci(xs)
            cells.append(f"{table[k, b][0]:.2f} +/- {table[k, b][1]:.2f}".rjust(16))
        lines.append(k.replace("mcts|", "").ljust(28) + "".join(cells))
    tee(f"results/ablation_mcts_{'_'.join(map(str, args.budgets))}.txt", "\n".join(lines))

    fig, axes = plt.subplots(1, len(args.budgets), figsize=(3.6 * len(args.budgets), 3.8), squeeze=False, sharey=True)
    for ax, b in zip(axes[0], args.budgets):
        for r in rolls:
            ys = [table[f"mcts|c={c},rollout={r}", b] for c in cs]
            ax.errorbar(cs, [y[0] for y in ys], yerr=[y[1] for y in ys], marker="o", capsize=3, label=f"{r} rollouts")
        ax.set_title(f"{b:,} nodes/move")
        ax.set_xlabel("UCT constant c")
    axes[0][0].set_ylabel("score vs alpha-beta")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(f"results/ablation_mcts_{'_'.join(map(str, args.budgets))}.png", dpi=160)


# ---------------------------------------------------------------- 3. TD ablation
VARIANTS = {
    "full": (),
    "no_columns": ("columns",),
    "no_parity": ("parity",),
    "no_playable": ("playable",),
    "no_threats": ("parity", "playable"),
    "windows_only": ("columns", "parity", "playable"),
}


def train_one(job: tuple[str, int, int, str]) -> str:
    variant, seed, games, outdir = job
    out = os.path.join(outdir, f"{variant}_s{seed}.json")
    if os.path.exists(out):
        return out
    ev = train(games, alpha=0.02, lam=0.0, epsilon=0.1, seed=seed, mask=mask_without(*VARIANTS[variant]))
    ev.save(out, meta={"variant": variant, "seed": seed, "games": games, "alpha": 0.02, "lam": 0.0, "epsilon": 0.1})
    return out


def td_ablation(args) -> None:
    outdir = "data/td_ablation"
    os.makedirs(outdir, exist_ok=True)
    seeds = list(range(args.seeds))
    t0 = time.perf_counter()
    train_jobs = [(v, s, args.games, outdir) for v in VARIANTS for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        files = list(pool.map(train_one, train_jobs, chunksize=1))
    print(f"[td] trained/loaded {len(files)} evaluators in {time.perf_counter() - t0:.0f}s", flush=True)

    jobs = []
    for b in args.budgets:
        for v in VARIANTS:
            for s in seeds:
                jobs += versus(b, f"td:{outdir}/{v}_s{s}.json", "alphabeta",
                               range(FIRST_OPENING, FIRST_OPENING + args.openings))
    rows = play_all(jobs, args.workers, "td")
    write_csv("results/ablation_td.csv", rows)

    lines = [f"Learned-evaluation variants ({args.games:,} self-play games each, alpha=0.02, lambda=0, epsilon=0.1) "
             f"vs hand-built alpha-beta at equal node budget.",
             f"Each (variant, seed) plays {2 * args.openings} games per budget (openings {FIRST_OPENING}.."
             f"{FIRST_OPENING + args.openings - 1}). Table: score per seed, then mean and sample sd across {len(seeds)} seeds.",
             f"Feature groups: " + ", ".join(f"{g}={list(r)[0]}-{list(r)[-1]}" for g, r in FEATURE_GROUPS.items()), ""]
    summary = {}
    for b in args.budgets:
        lines.append(f"-- {b:,} nodes per move --")
        lines.append("variant".ljust(14) + "".join(f"seed{s}".rjust(8) for s in seeds) + "    mean     sd")
        for v in VARIANTS:
            per_seed = []
            for s in seeds:
                k = f"td:{outdir}/{v}_s{s}.json"
                per_seed.append(sum(pts(r, k) for r in rows if r["budget"] == b and k in (r["first"], r["second"]))
                                / (2 * args.openings))
            m = sum(per_seed) / len(per_seed)
            sd = statistics.stdev(per_seed) if len(per_seed) > 1 else float("nan")
            summary[v, b] = (m, sd)
            lines.append(v.ljust(14) + "".join(f"{x:8.2f}" for x in per_seed) + f"  {m:6.2f} {sd:6.2f}")
        lines.append("")
    lines.append("Note: seed-to-seed sd includes both training randomness and game-sampling noise "
                 f"(+/-{1.96 * 0.5 / math.sqrt(2 * args.openings):.2f} for a single 0.5-score cell).")
    tee("results/ablation_td.txt", "\n".join(lines))

    fig, axes = plt.subplots(1, len(args.budgets), figsize=(4.4 * len(args.budgets), 3.8), squeeze=False, sharey=True)
    for ax, b in zip(axes[0], args.budgets):
        names = list(VARIANTS)
        ax.bar(range(len(names)), [summary[v, b][0] for v in names], yerr=[summary[v, b][1] for v in names], capsize=3)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        ax.set_title(f"{b:,} nodes/move")
    axes[0][0].set_ylabel("score vs hand alpha-beta (mean +/- sd over seeds)")
    fig.tight_layout()
    fig.savefig("results/ablation_td.png", dpi=160)

# ---------------------------------------------------------------- 4. re-validation on fresh openings and fresh seeds
def revalidate(args) -> None:
    """Compare feature variants on openings never used to choose them.
    Seeds below --seen were already used in the `td` study (seen seeds, fresh openings);
    seeds from --seen up are trained here (fresh seeds AND fresh openings)."""
    outdir = "data/td_ablation"
    os.makedirs(outdir, exist_ok=True)
    seeds = list(range(args.seeds))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(train_one, [(v, s, args.games, outdir) for v in args.variants for s in seeds], chunksize=1))
    rng = range(args.first_opening, args.first_opening + args.openings)
    jobs = []
    for b in args.budgets:
        for v in args.variants:
            for s in seeds:
                jobs += versus(b, f"td:{outdir}/{v}_s{s}.json", "alphabeta", rng)
    rows = play_all(jobs, args.workers, "revalidate")
    write_csv("results/revalidate.csv", rows)

    def seed_score(v, s, b):
        k = f"td:{outdir}/{v}_s{s}.json"
        return sum(pts(r, k) for r in rows if r["budget"] == b and k in (r["first"], r["second"])) / (2 * args.openings)

    groups = {"seen seeds (0-%d)" % (args.seen - 1): [s for s in seeds if s < args.seen],
              "fresh seeds (%d-%d)" % (args.seen, args.seeds - 1): [s for s in seeds if s >= args.seen],
              "all seeds": seeds}
    lines = [f"Re-validation on openings {args.first_opening}..{args.first_opening + args.openings - 1} (never used for any selection), "
             f"{2 * args.openings} games per (variant, seed, budget) vs hand alpha-beta.",
             f"Seeds < {args.seen} were used in the earlier ablation (variant chosen with openings 500+); seeds >= {args.seen} are new.", ""]
    for b in args.budgets:
        lines.append(f"-- {b:,} nodes per move --")
        lines.append("group".ljust(22) + "variant".ljust(13) + "mean    sd   min   max   | paired diff vs first variant (mean +/- 1.96 se)")
        for g, gs in groups.items():
            if not gs:
                continue
            base = None
            for v in args.variants:
                xs = [seed_score(v, s, b) for s in gs]
                m = sum(xs) / len(xs)
                sd = statistics.stdev(xs) if len(xs) > 1 else float("nan")
                diff = ""
                if base is None:
                    base = xs
                else:
                    d = [a - c for a, c in zip(xs, base)]
                    dm = sum(d) / len(d)
                    dse = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
                    diff = f"{dm:+.2f} +/- {1.96 * dse:.2f}"
                lines.append(g.ljust(22) + v.ljust(13) + f"{m:.2f}  {sd:.2f}  {min(xs):.2f}  {max(xs):.2f}   {diff}")
        lines.append("")
    lines.append("Per-seed scores:")
    for b in args.budgets:
        for v in args.variants:
            lines.append(f"  {b:>6,} {v:<11} " + " ".join(f"{seed_score(v, s, b):.2f}" for s in seeds))
    tee("results/revalidate.txt", "\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="study", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workers", type=int, default=os.cpu_count())

    g = sub.add_parser("depth-grid", parents=[common])
    g.add_argument("--max-depth", type=int, default=5)
    g.add_argument("--openings", type=int, default=20)
    g.add_argument("--weights", default=None, help="learned weights file (default data/td_weights.json)")
    g.add_argument("--tag", default="", help="suffix for output files, e.g. _seed3")
    g.set_defaults(fn=depth_grid)

    m = sub.add_parser("mcts", parents=[common])
    m.add_argument("--budgets", type=int, nargs="+", default=[1000, 10000])
    m.add_argument("--openings", type=int, default=20)
    m.set_defaults(fn=mcts_ablation)

    t = sub.add_parser("td", parents=[common])
    t.add_argument("--budgets", type=int, nargs="+", default=[1000, 10000])
    t.add_argument("--openings", type=int, default=30)
    t.add_argument("--seeds", type=int, default=3)
    t.add_argument("--games", type=int, default=30_000)
    t.set_defaults(fn=td_ablation)

    r = sub.add_parser("revalidate", parents=[common])
    r.add_argument("--variants", nargs="+", default=["full", "no_columns"], choices=list(VARIANTS))
    r.add_argument("--budgets", type=int, nargs="+", default=[1000, 10000])
    r.add_argument("--openings", type=int, default=30)
    r.add_argument("--first-opening", type=int, default=1000)
    r.add_argument("--seeds", type=int, default=16)
    r.add_argument("--seen", type=int, default=8)
    r.add_argument("--games", type=int, default=30_000)
    r.set_defaults(fn=revalidate)

    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
