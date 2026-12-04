"""Board features for the learned evaluation.

features(state) returns a fixed-length list describing the position from the point
of view of the player TO MOVE ("mine" = player to move, "theirs" = the opponent).
All features are roughly scaled to [0, 1] so one learning rate suits all weights.

  0-2   my open windows containing 1, 2, 3 of my stones   (open = no opponent stone)
  3-5   opponent's open windows containing 1, 2, 3 of their stones
  6-9   stone-count difference (mine - theirs) in column groups:
        center column, columns 2&4, columns 1&5, columns 0&6
  10-13 threat cells (empty cell that completes a 4) by owner and row parity:
        mine on odd rows, mine on even rows, theirs on odd rows, theirs on even rows
        (rows counted 1..6 from the bottom; first player wants odd-row threats,
         second player wants even-row threats)
  14-15 threat cells that are playable RIGHT NOW: mine, theirs
  16    constant 1 (side-to-move bonus)
"""
from __future__ import annotations

from .game import BOTTOM, COLUMN, H1, HEIGHT, WIDTH, State
from .heuristic import WINDOWS

N_FEATURES = 17

BOARD = sum(COLUMN)                          # the 42 real cells (no sentinel bits)
BOTTOM_ALL = sum(BOTTOM)


def _rows(rows) -> int:
    m = 0
    for r in rows:
        for c in range(WIDTH):
            m |= 1 << (c * H1 + r)
    return m


ODD_ROWS = _rows((0, 2, 4))                  # rows 1, 3, 5 counted from 1
EVEN_ROWS = _rows((1, 3, 5))                 # rows 2, 4, 6
COLUMN_GROUPS = (
    COLUMN[3],
    COLUMN[2] | COLUMN[4],
    COLUMN[1] | COLUMN[5],
    COLUMN[0] | COLUMN[6],
)
SCALE = (10, 10, 10, 10, 10, 10, 5, 5, 5, 5, 3, 3, 3, 3, 2, 2, 1)


def features(state: State) -> list[float]:
    mask = state.mask
    mine = state.current
    theirs = mine ^ mask
    my = [0, 0, 0, 0, 0]
    opp = [0, 0, 0, 0, 0]
    my_threat = 0
    opp_threat = 0
    for w in WINDOWS:
        m = (mine & w).bit_count()
        t = (theirs & w).bit_count()
        if t == 0:
            if m:
                my[m] += 1
                if m == 3:
                    my_threat |= w & ~mask
        elif m == 0:
            opp[t] += 1
            if t == 3:
                opp_threat |= w & ~mask
    playable = (mask + BOTTOM_ALL) & BOARD
    raw = [
        my[1], my[2], my[3],
        opp[1], opp[2], opp[3],
        (mine & COLUMN_GROUPS[0]).bit_count() - (theirs & COLUMN_GROUPS[0]).bit_count(),
        (mine & COLUMN_GROUPS[1]).bit_count() - (theirs & COLUMN_GROUPS[1]).bit_count(),
        (mine & COLUMN_GROUPS[2]).bit_count() - (theirs & COLUMN_GROUPS[2]).bit_count(),
        (mine & COLUMN_GROUPS[3]).bit_count() - (theirs & COLUMN_GROUPS[3]).bit_count(),
        (my_threat & ODD_ROWS).bit_count(), (my_threat & EVEN_ROWS).bit_count(),
        (opp_threat & ODD_ROWS).bit_count(), (opp_threat & EVEN_ROWS).bit_count(),
        (my_threat & playable).bit_count(), (opp_threat & playable).bit_count(),
        1,
    ]
    return [x / s for x, s in zip(raw, SCALE)]
