"""Score trained weight files against the hand-built alpha-beta agent at an equal node budget.

    python -m experiments.eval_td data/a.json data/b.json --budget 1000 --openings 30

Uses openings 500+ so it never overlaps with the tournament's openings (0..N).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

from experiments.tournament import run_game


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--openings", type=int, default=30)
    ap.add_argument("--opponent", default="alphabeta")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    jobs = []
    for wpath in args.weights:
        for idx in range(500, 500 + args.openings):
            jobs.append((args.budget, f"td:{wpath}", args.opponent, idx))
            jobs.append((args.budget, args.opponent, f"td:{wpath}", idx))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_game, jobs, chunksize=1))

    for wpath in args.weights:
        pts, n = 0.0, 0
        for r in rows:
            if r["first"] == f"td:{wpath}":
                pts += (r["outcome"] + 1) / 2
                n += 1
            elif r["second"] == f"td:{wpath}":
                pts += (1 - r["outcome"]) / 2
                n += 1
        print(f"{wpath:32s} vs {args.opponent} @ {args.budget} nodes: {pts:.1f}/{n} = {pts / n:.3f}")


if __name__ == "__main__":
    main()
