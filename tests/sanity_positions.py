"""Hand-built positions with an obviously correct move.

Moves are 1-indexed columns (Pons notation); expected answers are 0-indexed.
Every agent we write must pass these (see test_agents_sanity.py later).
"""

# (name, move_string, expected 0-indexed columns) - player to move can win right now.
IMMEDIATE_WINS = [
    ("horizontal three on bottom row", "112233", [3]),
    ("vertical three", "121212", [0]),
]

# (name, move_string, expected 0-indexed columns) - player to move has no win but MUST block.
FORCED_BLOCKS = [
    ("block vertical three", "12121", [0]),
    ("block horizontal three at the edge", "11223", [3]),
]