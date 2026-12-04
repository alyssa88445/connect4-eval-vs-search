import math

from connect4.features import N_FEATURES, features
from connect4.game import State
from connect4.td_eval import EVAL_SCALE, LinearEvaluator, train


def mirror(seq: str) -> str:
    """Left-right mirror of a move string (columns 1..7 -> 7..1)."""
    return "".join(str(8 - int(ch)) for ch in seq)


def test_feature_vector_shape_and_empty_board():
    phi = features(State())
    assert len(phi) == N_FEATURES == 17
    assert phi[:-1] == [0.0] * 16          # nothing on the board
    assert phi[-1] == 1.0                  # constant feature


def test_features_are_mirror_symmetric():
    for seq in ("4453", "1234567", "4433226", "3524"):
        assert features(State.from_moves(seq)) == features(State.from_moves(mirror(seq)))


def test_threat_features_on_a_known_position():
    # "11223": first player has 1,2,3 on the bottom row; second player to move.
    # The first player's completing cell (column 4, row 1) is on an odd row and is playable now.
    phi = features(State.from_moves("11223"))
    assert phi[12] == 1 / 3                # opponent threat cell on an odd row (1 of scale 3)
    assert phi[15] == 0.5                  # one playable opponent threat (scale 2)
    assert phi[10] == phi[11] == phi[13] == phi[14] == 0.0


def test_evaluator_basics(tmp_path):
    ev = LinearEvaluator()                 # zero weights => every position is worth 0
    assert ev.value(State.from_moves("4453")) == 0.0
    assert ev(State.from_moves("4453")) == 0

    ev = LinearEvaluator([0.5] * N_FEATURES)
    s = State.from_moves("4453")
    assert -1 < ev.value(s) < 1
    assert isinstance(ev(s), int) and abs(ev(s)) <= EVAL_SCALE
    assert math.isclose(ev.value(s), math.tanh(sum(0.5 * x for x in features(s))))

    path = tmp_path / "w.json"
    ev.save(str(path), meta={"note": "test"})
    assert LinearEvaluator.load(str(path)).w == ev.w


def test_training_is_deterministic_for_a_seed():
    a = train(200, seed=3).w
    b = train(200, seed=3).w
    c = train(200, seed=4).w
    assert a == b and a != c


def test_training_learns_that_playable_threats_matter():
    ev = train(5000, alpha=0.02, lam=0.7, seed=0)
    assert ev.w[14] > 0.5                  # my playable threat cell: very good for the mover
    assert ev.w[15] < 0                    # opponent's playable threat cell: bad for the mover
    # the learned evaluation recognises a position where the mover can win immediately
    winning = State.from_moves("112233")
    assert ev.value(winning) > 0.5
