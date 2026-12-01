"""Quick end-to-end check: random vs random. Run from the project root: python -m experiments.smoke"""
from collections import Counter

from connect4.agent import RandomAgent
from connect4.budget import Budget
from connect4.match import play_game

N = 2000
a, b = RandomAgent(seed=1), RandomAgent(seed=2)
counts = Counter(play_game(a, b, lambda: Budget(node_limit=1)).outcome for _ in range(N))
print(f"{N} games  first-player wins: {counts[1]}  second-player wins: {counts[-1]}  draws: {counts[0]}")