"""The interface every agent implements"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod

from .budget import Budget
from .game import State

class Agent(ABC):
    name = "agent"

    @abstractmethod
    def choose_move(self, state: State, budget: Budget) -> int:
        """Return a legal column (0-6). Must respect `budget` (see budget.py)"""
    
class RandomAgent(Agent):
    """Uniform random legal move. Baseline and test opponent"""
    
    def __init__(self, seed: int | None = None):
        self.name = "random"
        self._rng = random.Random(seed)
    
    def choose_move(self, state: State, budget: Budget) -> int:
        return self._rng.choice(state.legal_moves())