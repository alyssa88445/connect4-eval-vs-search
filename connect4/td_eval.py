"""Learned evaluation: a linear function of board features, trained by TD(lambda) self-play.

    V(s) = tanh( w . features(s) )      value in (-1, 1) for the player to move in s

tanh keeps values bounded so they can be treated like expected game outcomes
(+1 win, 0 draw, -1 loss), the same scale as the terminal rewards used in training.
"""
from __future__ import annotations

import json
import math
import random
from typing import Callable

from .features import N_FEATURES, features
from .game import State

EVAL_SCALE = 1000        # integer score returned to alpha-beta: round(1000 * V)


class LinearEvaluator:
    """`mask` (optional, 17 numbers of 0/1) switches features off for ablations: a masked feature
    is always 0, so its weight never receives a gradient and never affects the value."""

    def __init__(self, weights: list[float] | None = None, mask: list[float] | None = None):
        self.w = list(weights) if weights is not None else [0.0] * N_FEATURES
        assert len(self.w) == N_FEATURES
        self.mask = list(mask) if mask is not None else None
        assert self.mask is None or len(self.mask) == N_FEATURES

    def phi(self, state: State) -> list[float]:
        f = features(state)
        return f if self.mask is None else [a * m for a, m in zip(f, self.mask)]

    def value_from_features(self, phi: list[float]) -> float:
        return math.tanh(sum(a * b for a, b in zip(self.w, phi)))

    def value(self, state: State) -> float:
        return self.value_from_features(self.phi(state))

    def __call__(self, state: State) -> int:
        """Drop-in replacement for heuristic.evaluate (used by AlphaBetaAgent)."""
        return round(EVAL_SCALE * self.value(state))

    # ---- persistence ----
    def save(self, path: str, meta: dict | None = None) -> None:
        with open(path, "w") as f:
            json.dump({"weights": self.w, "mask": self.mask, "meta": meta or {}}, f, indent=1)

    @classmethod
    def load(cls, path: str) -> "LinearEvaluator":
        with open(path) as f:
            d = json.load(f)
        return cls(d["weights"], d.get("mask"))


def train(n_games: int, alpha: float = 0.02, lam: float = 0.7, epsilon: float = 0.1,
          seed: int = 0, init: list[float] | None = None, mask: list[float] | None = None,
          log_every: int = 0, log: Callable[[str], None] = print) -> LinearEvaluator:
    """Self-play TD(lambda).

    Values are tracked from the FIRST player's point of view,
        U(s) = V(s) if the first player is to move in s else -V(s),
    so one game is a single ordinary sequence of states s_0, s_1, ..., s_T whose last
    value is the true outcome (+1 first player won, -1 second won, 0 draw).
    Update after each move:   delta = U(s_{t+1}) - U(s_t);   e = lam*e + grad U(s_t);   w += alpha*delta*e
    The policy is epsilon-greedy on the one-ply value of the resulting position.
    """
    rng = random.Random(seed)
    ev = LinearEvaluator(init, mask)
    n_feat = len(ev.w)
    recent_abs_delta = 0.0
    recent_moves = 0
    results = {1: 0, 0: 0, -1: 0}

    for g in range(1, n_games + 1):
        state = State()
        phi = ev.phi(state)
        v = ev.value_from_features(phi)
        e = [0.0] * n_feat
        while True:
            sign = 1.0 if state.player_to_move == 0 else -1.0

            # evaluate every successor once; reuse the chosen one's features next step
            options = []
            for col in state.legal_moves():
                child = state.play(col)
                if child.last_player_won():
                    options.append((float("inf"), col, child, None, None))
                elif child.is_terminal():
                    options.append((0.0, col, child, None, None))
                else:
                    cphi = ev.phi(child)
                    cv = ev.value_from_features(cphi)
                    options.append((-cv, col, child, cphi, cv))   # value for the mover = -value for opponent
            if rng.random() < epsilon:
                pick = rng.choice(options)
            else:
                best = max(o[0] for o in options)
                pick = rng.choice([o for o in options if o[0] == best])
            _, _, nxt, nphi, nv = pick

            # TD(lambda) update
            u = sign * v
            grad_scale = sign * (1.0 - v * v)
            e = [lam * ei + grad_scale * pi for ei, pi in zip(e, phi)]
            if nphi is None:
                u_next = float(nxt.outcome())
            else:
                u_next = (1.0 if nxt.player_to_move == 0 else -1.0) * nv
            delta = u_next - u
            ev.w = [wi + alpha * delta * ei for wi, ei in zip(ev.w, e)]
            recent_abs_delta += abs(delta)
            recent_moves += 1

            if nphi is None:
                results[nxt.outcome()] += 1
                break
            state, phi = nxt, nphi
            v = ev.value_from_features(phi)    # re-evaluate with the just-updated weights
        if log_every and g % log_every == 0:
            log(f"game {g:6d}  mean|delta|={recent_abs_delta / max(1, recent_moves):.4f}  "
                f"first/second/draw={results[1]}/{results[-1]}/{results[0]}  "
                f"w={[round(x, 2) for x in ev.w]}")
            recent_abs_delta, recent_moves = 0.0, 0
            results = {1: 0, 0: 0, -1: 0}
    return ev
