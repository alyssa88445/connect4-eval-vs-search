import random
import pytest

from connect4.game import HEIGHT, MAX_MOVES, WIDTH, State
from tests.sanity_positions import FORCED_BLOCKS, IMMEDIATE_WINS

# A complete 42-move game that ends in a draw (found by random search).
DRAW = "472424756645422154157737216635626711335331"


def test_empty_board():
    s = State()
    assert s.legal_moves() == list(range(WIDTH))
    assert s.player_to_move == 0
    assert not s.is_terminal()
    assert s.outcome() is None


def test_gravity_and_full_column():
    s = State()
    for _ in range(HEIGHT):
        assert s.can_play(3)
        s = s.play(3)
    assert not s.can_play(3)
    assert 3 not in s.legal_moves()
    with pytest.raises(ValueError):
        s.play(3)
    # six stones stacked, alternating owners
    col = [row[3] for row in s.to_grid()]
    assert col == [1, 2, 1, 2, 1, 2]


def test_play_does_not_mutate():
    s = State()
    t = s.play(0)
    assert s.moves == 0 and s.mask == 0
    assert t.moves == 1


def test_player_to_move_alternates():
    s = State()
    for i in range(5):
        assert s.player_to_move == i % 2
        s = s.play(i % WIDTH)


@pytest.mark.parametrize(
    "seq,winner",
    [
        ("1122334", 1),               # horizontal
        ("1212121", 1),               # vertical
        ("12234334544", 1),           # ascending diagonal
        ("76654554344", 1),           # descending diagonal
    ],
)
def test_win_detection(seq, winner):
    before = State.from_moves(seq[:-1])
    assert not before.is_terminal()
    after = before.play(int(seq[-1]) - 1)
    assert after.last_player_won()
    assert after.outcome() == winner
    assert after.is_terminal()


def test_second_player_win():
    # second player stacks column 2 four high while the first player splits columns 1 and 3
    s = State.from_moves("12321232")
    assert s.outcome() == -1


def test_draw():
    s = State.from_moves(DRAW)
    assert s.moves == MAX_MOVES
    assert s.is_draw() and s.outcome() == 0 and s.is_terminal()
    assert s.legal_moves() == []


def test_from_moves_validation():
    with pytest.raises(ValueError):
        State.from_moves("8")
    with pytest.raises(ValueError):
        State.from_moves("1111111")           # column 1 overflows
    with pytest.raises(ValueError):
        State.from_moves("11223344")          # move after the game ended


@pytest.mark.parametrize("name,seq,expected", IMMEDIATE_WINS)
def test_immediate_wins(name, seq, expected):
    assert State.from_moves(seq).winning_moves() == expected


@pytest.mark.parametrize("name,seq,expected", FORCED_BLOCKS)
def test_forced_blocks(name, seq, expected):
    s = State.from_moves(seq)
    assert s.winning_moves() == []
    assert s.opponent_winning_moves() == expected


def test_keys_distinguish_positions():
    # transposition: same stones, same side to move => same key
    assert State.from_moves("1234").key() == State.from_moves("3412").key()
    assert State.from_moves("12").key() != State.from_moves("21").key()


# ---- cross-check bitboard win detection against a slow, obviously-correct version ----
def naive_has_four(grid, player):
    rows, cols = len(grid), len(grid[0])
    for r in range(rows):
        for c in range(cols):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all(
                    0 <= r + k * dr < rows and 0 <= c + k * dc < cols and grid[r + k * dr][c + k * dc] == player
                    for k in range(4)
                ):
                    return True
    return False


def test_bitboard_matches_naive_on_random_games():
    rng = random.Random(1)
    for _ in range(300):
        s = State()
        while not s.is_terminal():
            s = s.play(rng.choice(s.legal_moves()))
            last = 1 if s.moves % 2 == 1 else 2
            assert s.last_player_won() == naive_has_four(s.to_grid(), last)
            # the OTHER player must never have four (the game would have ended earlier)
            assert not naive_has_four(s.to_grid(), 3 - last) or s.last_player_won()