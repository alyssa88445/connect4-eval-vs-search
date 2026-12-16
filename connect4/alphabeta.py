"""Negamax with alpha-beta pruning, move ordering and iterative deepening."""
from __future__ import annotations

from typing import Callable

from .agent import Agent
from .budget import Budget, BudgetExceeded
from .game import MAX_MOVES, MOVE_ORDER, State
from .heuristic import evaluate

WIN = 1_000_000 # score of a win on the very next move; faster wins score higher
INF = 10 * WIN


class AlphaBetaAgent(Agent):
    """
    max_depth=None -> search as deep as the budget allows (iterative deepening).
    max_depth=d -> never search deeper than d plies (depth-limited alpha-beta).
    evaluator -> any function State -> int from the view of the player to move; swap in the learned evaluation later.
    use_tt -> keep a transposition table for the duration of one move (off by default, so earlier results are unchanged).
    A table hit saves the nodes of re-searching a position reached by a different move order; it costs no node itself.
    """

    def __init__(self, max_depth: int | None = None,
                 evaluator: Callable[[State], int] = evaluate, name: str | None = None,
                 use_tt: bool = False):
        self.max_depth = max_depth
        self.evaluator = evaluator
        self.use_tt = use_tt
        self.tt: dict = {}
        self.name = name or (f"alphabeta(d={max_depth})" if max_depth else "alphabeta")
        # filled in by choose_move, handy for analysis later
        self.last_depth = 0
        self.last_value = 0

    # ------------------------------------------------------------------
    def choose_move(self, state: State, budget: Budget) -> int:
        self.budget = budget
        self.tt = {}   # a fresh table every move
        legal = [c for c in MOVE_ORDER if state.can_play(c)]
        best_col = self._fallback(state, legal)
        self.last_depth, self.last_value = 0, 0

        depth_cap = MAX_MOVES - state.moves
        if self.max_depth is not None:
            depth_cap = min(depth_cap, self.max_depth)

        for depth in range(1, depth_cap + 1):
            # search the previous iteration's best move first
            order = [best_col] + [c for c in legal if c != best_col]
            try:
                col, value = self._search_root(state, order, depth)
            except BudgetExceeded:
                break # discard the unfinished iteration
            best_col = col
            self.last_depth, self.last_value = depth, value
            if abs(value) >= WIN - MAX_MOVES:
                break # forced win/loss found; deeper search can't change it
        return best_col

    # ------------------------------------------------------------------
    def _fallback(self, state: State, legal: list[int]) -> int:
        """Move to play if the budget is too small to finish even a depth-1 search."""
        wins = state.winning_moves()
        if wins:
            return wins[0]
        blocks = state.opponent_winning_moves()
        if blocks:
            return blocks[0]
        return legal[0] # most central legal column

    def _search_root(self, state: State, order: list[int], depth: int):
        alpha, beta = -INF, INF
        best_col, best_value = order[0], -INF
        for col in order:
            value = self._child_value(state, col, depth, alpha, beta, 0)
            if value > best_value:
                best_value, best_col = value, col
            if best_value > alpha:
                alpha = best_value
        return best_col, best_value

    def _child_value(self, state: State, col: int, depth: int, alpha: int, beta: int, ply: int) -> int:
        """Value, for the player moving in `state`, of playing `col`."""
        child = state.play(col)
        self.budget.spend() # one node per play(): see budget.py
        if child.last_player_won():
            return WIN - ply
        if child.moves == MAX_MOVES:
            return 0
        if depth == 1:
            return -self.evaluator(child)
        return -self._negamax(child, depth - 1, -beta, -alpha, ply + 1)

    def _negamax(self, state: State, depth: int, alpha: int, beta: int, ply: int) -> int:
        if self.use_tt:
            return self._negamax_tt(state, depth, alpha, beta, ply)
        best = -INF
        for col in MOVE_ORDER:
            if not state.can_play(col):
                continue
            value = self._child_value(state, col, depth, alpha, beta, ply)
            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break # beta cutoff
        return best

    # ---- transposition table ------------------------------------------------
    # entry: (searched depth, bound kind, value, best column).  Scores of forced wins/losses depend on
    # the ply at which they occur, so they are stored relative to the node and converted back on a hit.
    EXACT, LOWER, UPPER = 0, 1, 2

    @staticmethod
    def _to_tt(value: int, ply: int) -> int:
        if value >= WIN - MAX_MOVES:
            return value + ply
        if value <= -(WIN - MAX_MOVES):
            return value - ply
        return value

    @staticmethod
    def _from_tt(value: int, ply: int) -> int:
        if value >= WIN - MAX_MOVES:
            return value - ply
        if value <= -(WIN - MAX_MOVES):
            return value + ply
        return value

    def _negamax_tt(self, state: State, depth: int, alpha: int, beta: int, ply: int) -> int:
        key = state.key()
        entry = self.tt.get(key)
        first = None
        if entry is not None:
            e_depth, kind, e_value, first = entry
            if e_depth >= depth:
                v = self._from_tt(e_value, ply)
                if kind == self.EXACT:
                    return v
                if kind == self.LOWER:
                    alpha = max(alpha, v)
                else:
                    beta = min(beta, v)
                if alpha >= beta:
                    return v
        alpha0 = alpha
        best, best_col = -INF, None
        order = MOVE_ORDER if first is None else (first,) + tuple(c for c in MOVE_ORDER if c != first)
        for col in order:
            if not state.can_play(col):
                continue
            value = self._child_value(state, col, depth, alpha, beta, ply)
            if value > best:
                best, best_col = value, col
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break # beta cutoff
        kind = self.UPPER if best <= alpha0 else (self.LOWER if best >= beta else self.EXACT)
        if entry is None or depth >= entry[0]:
            self.tt[key] = (depth, kind, self._to_tt(best, ply), best_col)
        return best
