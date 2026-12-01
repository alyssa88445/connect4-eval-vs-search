"""Hand-built evaluation function for Connect 4.

evaluate(state) scores a position from the point of view of the player TO MOVE
(positive = good for them), which is what negamax search needs.

Three ingredients:
  1. Window counts. There are 69 "windows" (4 cells in a row, any direction).
     A window that contains only my stones (and empties) is worth more the more
     stones I have in it; the same window containing only opponent stones counts
     against me. Mixed windows are dead and score nothing. A window with three of
     my stones and one empty cell is a *threat*, so threats are weighted heavily.
  2. Center control. Center-column stones take part in the most windows.
  3. (Immediate wins are not scored here - search handles them exactly.)
"""
from __future__ import annotations
from .game import COLUMN, H1, HEIGHT, State, WIDTH

def _cell(col: int, row: int) -> int:
    return 1 << (col * H1 + row)

def _build_windows() -> tuple[int, ...]:
    windows = []
    for col in range(WIDTH):
        for row in range(HEIGHT):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                end_c, end_r = col + 3 * dc, row + 3 * dr
                if 0 <= end_c < WIDTH and 0 <= end_r < HEIGHT:
                    mask = 0
                    for k in range(4):
                        mask |= _cell(col + k * dc, row + k * dr)
                    windows.append(mask)
    return tuple(windows)

WINDOWS = _build_windows()          # 69 windows
assert len(WINDOWS) == 69

# value of a window by how many of one player's stones it contains (index 0..4)
WINDOW_WEIGHTS = (0, 1, 10, 50, 0)  # 4 stones = a win, which search detects directly
CENTER_WEIGHT = 3
CENTER = COLUMN[WIDTH // 2]


def evaluate(state: State) -> int:
    mine = state.current
    theirs = state.current ^ state.mask
    score = 0
    for w in WINDOWS:
        m = (mine & w).bit_count()
        t = (theirs & w).bit_count()
        if t == 0:
            score += WINDOW_WEIGHTS[m]
        elif m == 0:
            score -= WINDOW_WEIGHTS[t]
    score += CENTER_WEIGHT * ((mine & CENTER).bit_count() - (theirs & CENTER).bit_count())
    return score