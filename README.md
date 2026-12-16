# Evaluation vs. Search in Connect 4 agents

CS4100 project. At equal compute per move, is it better to search deeper or to judge positions better?
Three agents share one Connect 4 engine and one definition of compute (a *node* = one call to `State.play()`):

* **A** alpha-beta search + hand-built evaluation
* **B** Monte Carlo tree search (UCT)
* **C** alpha-beta search + a linear evaluation learned by TD(λ) self-play

An exact solver (C, written for this project) gives the game-theoretic value of every move, so agents are scored
on *move optimality* as well as on games won. See the report for the problem formulation, methods and results.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # matplotlib, pytest; everything else is the standard library
cc -O2 -o solver/c4solve solver/c4solve.c                            # exact solver (only needed to label new positions)
.venv/bin/python -m pytest -q                                        # unit tests
```

Run everything below with `.venv/bin/python -m ...` from the repository root.

## Layout

| path | contents |
|---|---|
| `connect4/game.py` | bitboard engine (`State.play`, win test, legal moves) |
| `connect4/budget.py` | the shared compute budget (nodes or seconds) |
| `connect4/alphabeta.py` | negamax alpha-beta, iterative deepening, optional transposition table (`use_tt`) |
| `connect4/heuristic.py` | hand-built evaluation (69 windows, centre bonus) |
| `connect4/mcts.py` | UCT with random or tactical rollouts |
| `connect4/features.py`, `connect4/td_eval.py` | 17 board features; linear `tanh` evaluator; TD(λ) and TDLeaf(λ) training |
| `connect4/solver.py`, `solver/c4solve.c` | Python wrapper and the exact C solver |
| `experiments/` | tournaments, solver accuracy, failure analysis, ablations, seed analysis |
| `data/` | 400 solver-labelled test positions, trained weights (`td_weights.json`, `td_ablation/`) |
| `results/` | summary tables (`*.txt`) and plots (`*.png`); raw per-game CSVs are git-ignored |

Agent specs used on the command line: `random`, `alphabeta`, `mcts`, `mcts-tactical`, `td` (default weights) or
`td:<weights.json>`, each optionally followed by `|opt=val,...` with `depth=N`, `tt=1` (transposition table),
`c=<float>` and `rollout=<random|tactical>`. A budget given as an integer is nodes per move; a float is seconds per move.

## Reproducing the experiments

```bash
# tournament at equal nodes (25 random 4-ply openings x both seats), then tables and plots
python -m experiments.tournament --budgets 100 1000 10000 100000 --openings 25 --out results/milestone.csv
python -m experiments.analyze results/milestone.csv

# ground truth: label 400 positions with the exact solver, then score the agents against it
python -m experiments.make_positions --count 400 --out data/solver_positions.csv
python -m experiments.solver_eval
python -m experiments.failure_analysis                        # accuracy by win distance, horizon analysis

# train the learned evaluation (plain TD(λ), or TDLeaf(λ) with a depth-2 search; --drop switches feature groups off)
python -m experiments.train_td --games 30000 --alpha 0.02 --lam 0 --out data/td_weights.json
python -m experiments.train_td --games 30000 --lam 0 --tdleaf-depth 2 --drop columns --out data/tdleaf.json

# ablations: depth grid, MCTS design, TD seeds and features, re-validation, multi-seed solver analysis
python -m experiments.ablations depth-grid | mcts | td | revalidate
python -m experiments.seed_analysis --variants full no_columns --seeds 8
```

At node budgets everything is deterministic (openings are seeded), so a rerun reproduces the same games; time-limited
runs (`--time-limits`) are not exactly reproducible. The exact solver needs about nine minutes for the empty board.

## Notes

* No external datasets or game/AI libraries are used; training data is self-play and test positions are generated here.
* Evaluators trained from different random seeds differ a lot in strength; always report several seeds
  (`results/ablation_td.txt`, `results/revalidate.txt`, `results/seed_analysis.txt`).
