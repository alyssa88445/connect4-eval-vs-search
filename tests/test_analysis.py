from experiments.solver_eval import read_positions

from connect4.analysis import win_distance
from connect4.game import State


def test_win_on_the_spot_is_distance_one():
    assert win_distance(State.from_moves("112233")) == 1


def test_double_threat_is_distance_three():
    # first player holds columns 3 and 4 on the bottom row; playing column 5 makes an open three
    # (columns 2 and 6 both complete it), so the win comes on the third ply
    assert win_distance(State.from_moves("3141")) == 3


def test_no_forced_win_gives_none():
    assert win_distance(State(), max_depth=5, node_limit=100_000) is None # nothing is forced this early
    assert win_distance(State.from_moves("12121"), max_depth=3) is None # must block, no win in sight


def test_agrees_with_the_solver_labels():
    # data/solver_positions.csv holds exact solver labels: best = value of the position for the mover
    positions = read_positions("data/solver_positions.csv")[:80]
    proven = 0
    for _, seq, _, best in positions:
        d = win_distance(State.from_moves(seq), max_depth=5, node_limit=50_000)
        if best <= 0:
            assert d is None, f"proved a win in a non-winning position: {seq}"
        elif d is not None:
            assert d % 2 == 1 and d <= 5
            proven += 1
    assert proven > 10 # plenty of positions are short forced wins
