"""Helpers for the failure analysis."""
from __future__ import annotations

from .alphabeta import WIN, AlphaBetaAgent
from .budget import Budget
from .game import MAX_MOVES, State


def win_distance(state: State, max_depth: int = 9, node_limit: int = 500_000) -> int | None:
    """Plies until the player to move can force a win, counting the winning move itself.

    1 = wins on the spot, 3 = move, any reply, winning move, and so on (always odd).
    Returns None if no forced win is proven within max_depth plies / node_limit nodes
    (the position may be a draw or a loss, or the win may simply be deeper than the limit).
    """
    agent = AlphaBetaAgent(max_depth=max_depth)
    agent.choose_move(state, Budget(node_limit=node_limit))
    if agent.last_value >= WIN - MAX_MOVES:
        # a win whose winning move is at ply p (0 = the first move) scores WIN - p; distance is p + 1
        return WIN - agent.last_value + 1
    return None
