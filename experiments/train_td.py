"""Train the linear evaluation by TD(lambda) self-play.

    python -m experiments.train_td --games 30000 --alpha 0.02 --lam 0.7 --out data/td_weights.json
"""
import argparse
import time

from connect4.features import N_FEATURES
from connect4.td_eval import train

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=30_000)
ap.add_argument("--alpha", type=float, default=0.02)
ap.add_argument("--lam", type=float, default=0.7)
ap.add_argument("--epsilon", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--log-every", type=int, default=5000)
ap.add_argument("--out", default="data/td_weights.json")
args = ap.parse_args()

t0 = time.perf_counter()
ev = train(args.games, alpha=args.alpha, lam=args.lam, epsilon=args.epsilon,
           seed=args.seed, log_every=args.log_every)
ev.save(args.out, meta=vars(args))
print(f"trained {args.games} games ({N_FEATURES} features) in {time.perf_counter() - t0:.0f}s -> {args.out}")
