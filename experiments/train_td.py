"""Train the linear evaluation by TD(lambda) self-play.

    python -m experiments.train_td --games 30000 --alpha 0.02 --lam 0.7 --out data/td_weights.json
"""
import argparse
import time

from connect4.features import N_FEATURES
from connect4.features import mask_without
from connect4.td_eval import train, train_tdleaf

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=30_000)
ap.add_argument("--alpha", type=float, default=0.02)
ap.add_argument("--lam", type=float, default=0.7)
ap.add_argument("--epsilon", type=float, default=0.1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--log-every", type=int, default=5000)
ap.add_argument("--tdleaf-depth", type=int, default=0, help="0 = plain TD(lambda); d>0 = TDLeaf(lambda) with a depth-d search")
ap.add_argument("--drop", nargs="*", default=[], help="feature groups to switch off (windows columns parity playable bias)")
ap.add_argument("--out", default="data/td_weights.json")
args = ap.parse_args()

t0 = time.perf_counter()
mask = mask_without(*args.drop) if args.drop else None
if args.tdleaf_depth:
    ev = train_tdleaf(args.games, depth=args.tdleaf_depth, alpha=args.alpha, lam=args.lam, epsilon=args.epsilon,
                      seed=args.seed, mask=mask, log_every=args.log_every)
else:
    ev = train(args.games, alpha=args.alpha, lam=args.lam, epsilon=args.epsilon,
               seed=args.seed, mask=mask, log_every=args.log_every)
ev.save(args.out, meta=vars(args))
print(f"trained {args.games} games ({N_FEATURES} features) in {time.perf_counter() - t0:.0f}s -> {args.out}")
