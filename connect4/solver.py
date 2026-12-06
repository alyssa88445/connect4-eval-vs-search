"""Python wrapper around the exact C solver (solver/c4solve.c).

Positions are strings of 1-indexed columns ("4453"), the same notation State.from_moves
uses and Pascal Pons's benchmark files use.

move_values(["4453", ...]) returns, for each position, a list of 7 entries (one per
column 0..6) giving the game-theoretic value of playing that column for the player to
move:  1 = wins, 0 = draws, -1 = loses, None = column full / invalid position.
"""
from __future__ import annotations

import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "solver", "c4solve.c")
BINARY = os.path.join(ROOT, "solver", "c4solve")


def build(force: bool = False) -> str:
    """Compile the solver if the binary is missing or older than the source. Returns the binary path."""
    stale = not os.path.exists(BINARY) or os.path.getmtime(BINARY) < os.path.getmtime(SOURCE)
    if force or stale:
        try:
            subprocess.run(["cc", "-O2", "-o", BINARY, SOURCE], check=True, capture_output=True, text=True)
        except FileNotFoundError as e:
            raise RuntimeError("no C compiler found; install one (macOS: xcode-select --install)") from e
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"solver failed to compile:\n{e.stderr}") from e
    return BINARY


def move_values(sequences: list[str], timeout: float | None = None) -> list[list[int | None]]:
    """Exact value of every move in each position (one solver process, shared transposition table)."""
    if not sequences:
        return []
    binary = build()
    result = subprocess.run([binary], input="\n".join(sequences) + "\n",
                            capture_output=True, text=True, timeout=timeout, check=True)
    lines = result.stdout.strip().split("\n")
    if len(lines) != len(sequences):
        raise RuntimeError(f"solver returned {len(lines)} lines for {len(sequences)} positions")
    return [[None if tok == "x" else int(tok) for tok in line.split()] for line in lines]


def position_value(values: list[int | None]) -> int:
    """Value of the position for the player to move = value of their best move."""
    return max(v for v in values if v is not None)


def optimal_moves(values: list[int | None]) -> list[int]:
    """0-indexed columns whose value equals the best value."""
    best = position_value(values)
    return [c for c, v in enumerate(values) if v == best]
