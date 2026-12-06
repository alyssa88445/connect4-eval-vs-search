"""Slow, obviously-correct reference solver used to validate the C solver in tests.

Memoized negamax over connect4.game.State with a hard cap on visited positions, so it
raises Cap (instead of eating memory) when a position is too deep for it.
"""
from connect4.game import State


class Cap(Exception):
    pass


def move_values(seq: str, cap: int = 300_000) -> list:
    memo: dict = {}
    count = [0]

    def value(state: State) -> int:
        k = state.key()
        if k in memo:
            return memo[k]
        count[0] += 1
        if count[0] > cap:
            raise Cap()
        best = -1
        for c in state.legal_moves():
            child = state.play(c)
            v = 1 if child.last_player_won() else 0 if child.moves == 42 else -value(child)
            if v > best:
                best = v
                if best == 1:
                    break
        memo[k] = best
        return best

    s = State.from_moves(seq)
    out = []
    for c in range(7):
        if not s.can_play(c):
            out.append(None)
            continue
        ch = s.play(c)
        out.append(1 if ch.last_player_won() else 0 if ch.moves == 42 else -value(ch))
    return out
