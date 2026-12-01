"""Compute budget shared by every agent.

FAIRNESS RULE (important for the project's core claim): one "node" is charged
every time an agent applies a move to a state, i.e. every call to State.play().
Alpha-beta, MCTS (tree moves + rollout moves) and the learned-eval agent must
all call budget.spend() exactly once per play(), so equal node limits mean
equal work.
"""
from __future__ import annotations

import time

class BudgetExceeded(Exception):
    """Raised by Budget.spend() when the budget is overspent (strict mode)"""

class Budget:
    def __init__(self, node_limit: int | None = None, time_limit: float | None = None):
        if node_limit is None and time_limit is None:
            raise ValueError("give a node_limit and/or a time_limit (seconds)")
        self.node_limit = node_limit
        self.time_limit = time_limit
        self.nodes = 0
        self._start = time.perf_counter()
    
    @property
    def exhausted(self) -> bool:
        """True when nothing is left to spend (use for `while not budget.exhausted:` loops)."""
        if self.node_limit is not None and self.nodes >= self.node_limit:
            return True
        if self.time_limit is not None and time.perf_counter() - self._start >= self.time_limit:
            return True
        return False
    
    def spend(self, n: int = 1, strict: bool = True) -> None:
        """Charge n nodes. In strict mode, raise BudgetExceeded once the limit is passed"""
        self.nodes += n
        if not strict:
            return
        if self.node_limit is not None and self.nodes > self.node_limit:
            raise BudgetExceeded
        if self.time_limit is not None and time.perf_counter() - self._start > self.time_limit:
            raise BudgetExceeded
