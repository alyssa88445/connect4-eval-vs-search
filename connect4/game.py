"""
Bitboard Connect 4 (7 columns x 6 rows)

Layout (same as Pascal Pons's solver): each column uses HEIGHT+1 = 7 bits,
the extra top bit is an always-empty "sentinel" so shifted patterns never wrap
into the next column.

    .  .  .  .  .  .  .      bit index = col * 7 + row   (row 0 = bottom)
    5 12 19 26 33 40 47
    4 11 18 25 32 39 46
    3 10 17 24 31 38 45
    2  9 16 23 30 37 44
    1  8 15 22 29 36 43
    0  7 14 21 28 35 42

A State stores two integers:
    mask    - 1 bit for every occupied cell
    current - 1 bit for every cell owned by the player TO MOVE
States are treated as immutable: play() returns a new State.
"""
from __future__ import annotations

WIDTH = 7
HEIGHT = 6
H1 = HEIGHT + 1
MAX_MOVES = WIDTH * HEIGHT

# Center first column order; use this for move ordering in alpha-beta
MOVE_ORDER = (3, 2, 4, 1, 5, 0, 6)

BOTTOM = tuple(1 << (c * H1) for c in range(WIDTH))
TOP = tuple(1 << (HEIGHT - 1 + c * H1) for c in range(WIDTH))
COLUMN = tuple(((1 << HEIGHT) - 1) << (c * H1) for c in range(WIDTH))

def has_alignment(stones: int) -> bool:
    """True if the bitboard `stones` contains four in a row in any direction"""
    # horizontal
    m = stones & (stones >> H1)
    if m & (m >> (2 * H1)):
        return True
    # diagonal \ 
    m = stones & (stones >> HEIGHT)
    if m & (m >> (2 * HEIGHT)):
        return True
    # diagonal / 
    m = stones & (stones >> (HEIGHT + 2))
    if m & (m >> (2 * (HEIGHT + 2))):
        return True
    # vertical
    m = stones & (stones >> 1)
    if m & (m >> 2):
        return True
    return False

class State:
    __slots__ = ("current", "mask", "moves")

    def __init__(self, current: int = 0, mask: int = 0, moves: int = 0):
        self.current = current
        self.mask = mask
        self.moves = moves # number of stones played so far
    
    # ---------------- construction ------------------------------------------
    @classmethod
    def from_moves(cls, sequence: str) -> "State":
        """Build a state from a string of 1-indexed columns, e.g. "4453". 
        This is the same notation Pons's benchmark files use.
        """
        state = cls()
        for ch in sequence:
            col = int(ch) - 1
            if not 0 <= col < WIDTH:
                raise ValueError(f"bad column {ch!r} in {sequence!r}")
            if state.is_terminal():
                raise ValueError(f"move {ch!r} played after game over in {sequence!r}")
            if not state.can_play(col):
                raise ValueError(f"column {ch!r} is full in {sequence!r}")
            state = state.play(col)
        return state
    
    # ------------------------------- basic queries -----------------------------------
    @property
    def player_to_move(self) -> int:
        """0 for the first player ('X'), 1 for the second ('O')."""
        return self.moves & 1
    
    def can_play(self, col: int) -> bool:
        return (self.mask & TOP[col]) == 0
    
    def legal_moves(self) -> list[int]:
        """Playable columns, in natural order 0..6 (see MOVE_ORDER for center-first)"""
        return [c for c in range(WIDTH) if (self.mask & TOP[c]) == 0]
    
    def key(self) -> int:
        """Unique integer for this position (use as a transposition-table key)"""
        return self.current + self.mask
    
    # ----------------------------------- transitions --------------------------------------
    def play(self, col: int) -> "State":
        if not self.can_play(col):
            raise ValueError(f"column {col} is full")
        return State(
            self.current ^ self.mask, # the opponent is now "current"
            self.mask | (self.mask + BOTTOM[col]), # drop a stone in column col
            self.moves + 1,
        )

    # -------------------------------------- terminal checks ----------------------------------
    def last_player_won(self) -> bool:
        """Did the player who just moved complete four in a row?"""
        return has_alignment(self.current ^ self.mask)
    
    def is_draw(self) -> bool:
        return self.moves == MAX_MOVES and not self.last_player_won()
    
    def is_terminal(self) -> bool:
        return self.moves == MAX_MOVES or self.last_player_won()
    
    def outcome(self):
        """None if the game is not over, else +1 (first player won), -1 (second won), 0 (draw)"""
        if self.last_player_won():
            return 1 if (self.moves & 1) == 1 else -1 # odd move count => first player just moved
        if self.moves == MAX_MOVES:
            return 0
        return None
    
    # -------------------------------------- tactics helpers -------------------------------------
    def _winning_cols(self, stones: int) -> list[int]:
        out = []
        for c in range(WIDTH):
            if self.mask & TOP[c]:
                continue
            landing = (self.mask + BOTTOM[c]) & COLUMN[c]
            if has_alignment(stones | landing):
                out.append(c)
        return out
    
    def winning_moves(self) -> list[int]:
        """Columns where the player to move wins immediately."""
        return self._winning_cols(self.current)

    def opponent_winning_moves(self) -> list[int]:
        """Columns where the OPPONENT would win immediately if it were their turn (threats to block)."""
        return self._winning_cols(self.current ^ self.mask)
    
    # ---------------------------------------- display / conversion ----------------------------------
    def to_grid(self) -> list[list[int]]:
        """grid[row][col] with row 0 = bottom. 0 empty, 1 first player, 2 second player"""
        p0 = self.current if self.moves % 2 == 0 else self.current ^ self.mask
        p1 = self.mask ^ p0
        grid = [[0] * WIDTH for _ in range(HEIGHT)]
        for c in range(WIDTH):
            for r in range(HEIGHT):
                bit = 1 << (c * H1 + r)
                if p0 & bit:
                    grid[r][c] = 1
                elif p1 & bit:
                    grid[r][c] = 2
        return grid
    
    def __str__(self) -> str:
        sym = {0: ".", 1: "X", 2: "O"}
        grid = self.to_grid()
        lines = [" ".join(sym[v] for v in grid[r]) for r in range(HEIGHT - 1, -1, -1)]
        lines.append("1 2 3 4 5 6 7")
        return "\n".join(lines)
