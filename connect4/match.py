"""Play one game between two agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .agent import Agent
from .budget import Budget
from .game import WIDTH, State


class IllegalMoveError(Exception):
    pass


@dataclass
class GameResult:
    outcome: int          # +1 first player won, -1 second player won, 0 draw
    moves: list[int]      # 0-indexed columns in order played


def play_game(
    first: Agent,
    second: Agent,
    make_budget: Callable[[], Budget],
    start: State | None = None,
) -> GameResult:
    """Each move gets a FRESH budget from make_budget(), e.g. lambda: Budget(node_limit=10_000)."""
    state = start if start is not None else State()
    agents = (first, second)
    moves: list[int] = []
    while not state.is_terminal():
        agent = agents[state.player_to_move]
        col = agent.choose_move(state, make_budget())
        if not isinstance(col, int) or not 0 <= col < WIDTH or not state.can_play(col):
            raise IllegalMoveError(f"{agent.name} returned illegal column {col!r}\n{state}")
        state = state.play(col)
        moves.append(col)
    return GameResult(state.outcome(), moves)