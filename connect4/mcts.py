"""Monte Carlo tree search (UCT) with random or tactical rollouts.

Budget accounting (see budget.py): one node is charged per State.play() that the
agent performs *and per newly generated state*. Walking down the existing tree is
free because the tree stores its states; each expansion costs 1 node and every
move of a rollout costs 1 node. Revisiting an already-solved (terminal) leaf costs 1
node so that the search always makes progress.
"""
from __future__ import annotations

import math
import random

from .agent import Agent
from .budget import Budget, BudgetExceeded
from .game import MAX_MOVES, MOVE_ORDER, State


class _Node:
    __slots__ = ("state", "parent", "move", "children", "untried", "visits", "wins")

    def __init__(self, state: State, parent: "_Node | None" = None, move: int | None = None):
        self.state = state
        self.parent = parent
        self.move = move
        self.children: list[_Node] = []
        self.untried = [] if state.is_terminal() else state.legal_moves()
        self.visits = 0
        # total reward for the player who made the move INTO this node
        # (1 = that player won the playout, 0.5 = draw, 0 = lost)
        self.wins = 0.0


class MCTSAgent(Agent):
    """
    exploration -> UCT constant c in  wins/visits + c * sqrt(ln(parent)/visits)
    rollout     -> "random": uniformly random playouts
                   "tactical": take an immediate win, else block an immediate loss, else random
    """

    def __init__(self, exploration: float = 1.4, rollout: str = "random",
                 seed: int | None = None, name: str | None = None):
        if rollout not in ("random", "tactical"):
            raise ValueError("rollout must be 'random' or 'tactical'")
        self.exploration = exploration
        self.rollout = rollout
        self.name = name or f"mcts(c={exploration},{rollout})"
        self._rng = random.Random(seed)
        # filled in by choose_move, handy for analysis later
        self.last_iterations = 0
        self.last_value = 0.0      # estimated win rate of the chosen move, in [0, 1]

    # ------------------------------------------------------------------
    def choose_move(self, state: State, budget: Budget) -> int:
        root = _Node(state)
        self.last_iterations = 0
        self.last_value = 0.0
        try:
            while not budget.exhausted:
                self._iterate(root, budget)
                self.last_iterations += 1
        except BudgetExceeded:
            pass                      # the unfinished iteration is simply dropped

        visited = [ch for ch in root.children if ch.visits > 0]
        if not visited:
            return self._fallback(state)
        best = max(visited, key=lambda ch: (ch.visits, ch.wins / ch.visits))
        self.last_value = best.wins / best.visits
        return best.move

    # ------------------------------------------------------------------
    def _fallback(self, state: State) -> int:
        """Budget too small for even one full iteration: win, else block, else most central."""
        wins = state.winning_moves()
        if wins:
            return wins[0]
        blocks = state.opponent_winning_moves()
        if blocks:
            return blocks[0]
        return next(c for c in MOVE_ORDER if state.can_play(c))

    def _iterate(self, root: _Node, budget: Budget) -> None:
        node = root
        # 1. selection: descend while every move has been tried
        while not node.untried and node.children:
            node = self._select(node)

        if node.state.is_terminal():
            budget.spend()            # revisiting a solved leaf still costs one node
            result = 1.0 if node.state.last_player_won() else 0.5
        else:
            # 2. expansion: add one new child
            i = self._rng.randrange(len(node.untried))
            node.untried[i], node.untried[-1] = node.untried[-1], node.untried[i]
            col = node.untried.pop()
            child = _Node(node.state.play(col), node, col)
            budget.spend()
            node.children.append(child)
            node = child
            # 3. simulation
            result = self._rollout(node, budget)

        # 4. backpropagation; `result` is from the view of the player who moved into `node`
        while node is not None:
            node.visits += 1
            node.wins += result
            result = 1.0 - result
            node = node.parent

    def _select(self, node: _Node) -> _Node:
        log_n = math.log(node.visits)
        c = self.exploration
        best, best_score = node.children[0], -1.0
        for ch in node.children:
            score = ch.wins / ch.visits + c * math.sqrt(log_n / ch.visits)
            if score > best_score:
                best, best_score = ch, score
        return best

    def _rollout(self, node: _Node, budget: Budget) -> float:
        s = node.state
        if s.is_terminal():           # the expansion itself ended the game (already charged)
            return 1.0 if s.last_player_won() else 0.5
        start = s.moves
        rng = self._rng
        tactical = self.rollout == "tactical"
        while True:
            col = None
            if tactical:
                found = s.winning_moves() or s.opponent_winning_moves()
                if found:
                    col = found[0]
            if col is None:
                col = rng.choice(s.legal_moves())
            s = s.play(col)
            budget.spend()
            if s.last_player_won():
                # the player who moved into `node` also makes every move an even number of plies later
                return 1.0 if (s.moves - start) % 2 == 0 else 0.0
            if s.moves == MAX_MOVES:
                return 0.5
