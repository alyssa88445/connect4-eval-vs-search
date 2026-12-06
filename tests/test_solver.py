import random
import shutil

import pytest

from connect4.alphabeta import AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import State
from connect4.solver import move_values, optimal_moves, position_value
from tests.ref_solver import Cap
from tests.ref_solver import move_values as ref_move_values
from tests.sanity_positions import FORCED_BLOCKS, IMMEDIATE_WINS

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler (cc)")

CENTER_BIASED = [1, 3, 6, 10, 6, 3, 1]


def random_sequence(rng, plies, center_biased=False):
    """Move string of a non-terminal position reached by random play, or None."""
    s, seq = State(), ""
    while s.moves < plies and not s.is_terminal():
        legal = s.legal_moves()
        c = rng.choices(legal, [CENTER_BIASED[c] for c in legal])[0] if center_biased else rng.choice(legal)
        seq += str(c + 1)
        s = s.play(c)
    return None if s.is_terminal() else seq


def test_known_tactical_positions():
    for name, seq, expected in IMMEDIATE_WINS:
        values = move_values([seq])[0]
        assert all(values[c] == 1 for c in expected), name
        assert optimal_moves(values) == expected or position_value(values) == 1
    for name, seq, expected in FORCED_BLOCKS:
        values = move_values([seq])[0]
        for c in range(7):
            if c in expected:
                assert values[c] > -1, name           # blocking at least survives
            elif values[c] is not None:
                assert values[c] == -1, name          # anything else loses at once


def test_invalid_positions_give_none_rows():
    rows = move_values(["8", "1111111", "1122334", "abc"])
    assert all(row == [None] * 7 for row in rows)


def test_full_column_is_none():
    values = move_values(["111111"])[0]               # column 1 holds six stones
    assert values[0] is None
    assert all(v is not None for v in values[1:])


def test_matches_reference_on_late_positions():
    rng = random.Random(0)
    seqs = [s for s in (random_sequence(rng, rng.randint(28, 36)) for _ in range(25)) if s]
    for seq, got in zip(seqs, move_values(seqs)):
        assert got == ref_move_values(seq), seq


def test_matches_reference_on_quiet_midgame_positions():
    rng = random.Random(5)
    compared = 0
    for _ in range(40):
        seq = random_sequence(rng, rng.randint(20, 26), center_biased=True)
        if seq is None:
            continue
        try:
            ref = ref_move_values(seq, cap=60_000)
        except Cap:
            continue                                   # too deep for the slow reference
        assert move_values([seq])[0] == ref, seq
        compared += 1
    assert compared >= 4


def test_parent_values_agree_with_child_values():
    # value(P, c) must equal -(best value of the child position P+c), solved from a cold start
    rng = random.Random(1)
    for _ in range(4):
        seq = random_sequence(rng, rng.randint(14, 20), center_biased=True)
        if seq is None:
            continue
        parent = move_values([seq])[0]
        for c, v in enumerate(parent):
            if v is None or State.from_moves(seq).play(c).is_terminal():
                continue
            child = move_values([seq + str(c + 1)])[0]
            assert v == -position_value(child), (seq, c)


def test_deep_alphabeta_plays_a_solver_optimal_move():
    rng = random.Random(2)
    for _ in range(5):
        seq = random_sequence(rng, rng.randint(30, 34))
        if seq is None:
            continue
        values = move_values([seq])[0]
        move = AlphaBetaAgent().choose_move(State.from_moves(seq), Budget(node_limit=200_000))
        if position_value(values) >= 0:
            assert values[move] == position_value(values), seq
