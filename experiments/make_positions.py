"""Sample positions and label every move with the exact solver (ground truth).

    python -m experiments.make_positions --count 400 --out data/solver_positions.csv

Positions are reached by random play from the empty board, stopping after a random
number of plies. Half use uniformly random moves (more tactical positions), half use
center-biased moves (quieter, more realistic positions). Terminal positions are skipped.

Output columns:
  id, plies, style, sequence (1-indexed columns, Pons notation),
  values (7 entries, one per column: 1 win / 0 draw / -1 loss / x full),
  best (value of the position for the player to move), optimal (1-indexed best columns)
"""
import argparse
import csv
import os
import random
from concurrent.futures import ThreadPoolExecutor

from connect4.game import State
from connect4.solver import move_values, optimal_moves, position_value

CENTER_BIASED = [1, 3, 6, 10, 6, 3, 1]


def sample(rng: random.Random, plies: int, biased: bool) -> str | None:
    s, seq = State(), ""
    while s.moves < plies and not s.is_terminal():
        legal = s.legal_moves()
        c = rng.choices(legal, [CENTER_BIASED[c] for c in legal])[0] if biased else rng.choice(legal)
        seq += str(c + 1)
        s = s.play(c)
    return None if s.is_terminal() else seq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--min-plies", type=int, default=8)
    ap.add_argument("--max-plies", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/solver_positions.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen: set[str] = set()
    items = []                                   # (sequence, style)
    while len(items) < args.count:
        biased = len(items) % 2 == 1
        seq = sample(rng, rng.randint(args.min_plies, args.max_plies), biased)
        if seq and seq not in seen:
            seen.add(seq)
            items.append((seq, "center-biased" if biased else "random"))

    chunks = [items[i:i + 20] for i in range(0, len(items), 20)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:   # one solver process per chunk
        results = []
        for i, vals in enumerate(pool.map(lambda ch: move_values([s for s, _ in ch]), chunks), 1):
            results.append(vals)
            print(f"  labeled {min(i * 20, len(items))}/{len(items)}", flush=True)
    labels = [v for chunk in results for v in chunk]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "plies", "style", "sequence", "values", "best", "optimal"])
        for i, ((seq, style), vals) in enumerate(zip(items, labels)):
            w.writerow([i, len(seq), style, seq,
                        " ".join("x" if v is None else str(v) for v in vals),
                        position_value(vals), " ".join(str(c + 1) for c in optimal_moves(vals))])
    best = [position_value(v) for v in labels]
    print(f"wrote {args.out}: {len(items)} positions "
          f"(mover wins {best.count(1)}, draws {best.count(0)}, loses {best.count(-1)})")


if __name__ == "__main__":
    main()
