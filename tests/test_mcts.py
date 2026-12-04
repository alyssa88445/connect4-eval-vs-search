import random

import pytest

from connect4.agent import RandomAgent
from connect4.alphabeta import AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import State
from connect4.match import play_game
from connect4.mcts import MCTSAgent


def test_returns_legal_move_and_respects_budget():
    s = State.from_moves("4453")
    for limit in (1, 3, 10, 100, 2000):
        b = Budget(node_limit=limit)
        move = MCTSAgent(seed=1).choose_move(s, b)
        assert s.can_play(move)
        assert b.nodes <= limit + 1       # spend() raises on the first node past the limit


def test_more_budget_means_more_iterations():
    s = State.from_moves("4453")
    its = []
    for limit in (100, 1_000, 10_000):
        a = MCTSAgent(seed=1)
        a.choose_move(s, Budget(node_limit=limit))
        its.append(a.last_iterations)
    assert its == sorted(its) and its[-1] > its[0]


def test_same_seed_same_move():
    s = State.from_moves("4453")
    m1 = MCTSAgent(seed=7).choose_move(s, Budget(node_limit=3000))
    m2 = MCTSAgent(seed=7).choose_move(s, Budget(node_limit=3000))
    assert m1 == m2


def test_rollout_policy_validation():
    with pytest.raises(ValueError):
        MCTSAgent(rollout="nonsense")


def test_finds_immediate_win_and_block():
    win = State.from_moves("112233")        # first player wins at column 4 (index 3)
    assert MCTSAgent(seed=1).choose_move(win, Budget(node_limit=3000)) == 3
    block = State.from_moves("12121")       # second player must block column 1 (index 0)
    assert MCTSAgent(seed=1).choose_move(block, Budget(node_limit=3000)) == 0


@pytest.mark.parametrize("rollout", ["random", "tactical"])
def test_beats_random_from_both_seats(rollout):
    mcts = MCTSAgent(rollout=rollout, seed=3)
    rnd = RandomAgent(seed=5)
    mk = lambda: Budget(node_limit=3000)
    wins = 0
    for _ in range(8):
        wins += play_game(mcts, rnd, mk).outcome == 1
        wins += play_game(rnd, mcts, mk).outcome == -1
    assert wins >= 15                       # at least 15 of 16 games


def test_reward_perspective_is_correct():
    # the alpha-beta agent at depth 6 should lose to nobody; MCTS (3k nodes) should beat a depth-1 searcher
    weak = AlphaBetaAgent(max_depth=1)
    mcts = MCTSAgent(rollout="tactical", seed=2)
    mk = lambda: Budget(node_limit=5000)
    pts = 0.0
    for opening in ("", "4", "44", "43"):
        start = State.from_moves(opening)
        a = play_game(mcts, weak, mk, start=start).outcome
        b = play_game(weak, mcts, mk, start=start).outcome
        pts += (a + 1) / 2 + (1 - b) / 2   # point per game from MCTS's view (win 1, draw .5)
    assert pts >= 5
