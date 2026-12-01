import pytest

from connect4.agent import Agent, RandomAgent
from connect4.budget import Budget, BudgetExceeded
from connect4.match import IllegalMoveError, play_game


def test_budget_node_limit():
    b = Budget(node_limit=3)
    assert not b.exhausted
    b.spend()
    b.spend()
    assert not b.exhausted
    b.spend()                      # third node is allowed ...
    assert b.exhausted             # ... and now nothing is left
    with pytest.raises(BudgetExceeded):
        b.spend()                  # fourth is over budget
    assert b.nodes == 4


def test_budget_non_strict_never_raises():
    b = Budget(node_limit=1)
    b.spend(10, strict=False)
    assert b.exhausted


def test_budget_requires_a_limit():
    with pytest.raises(ValueError):
        Budget()


def test_random_vs_random_completes_with_valid_results():
    first, second = RandomAgent(seed=1), RandomAgent(seed=2)
    for _ in range(50):
        r = play_game(first, second, lambda: Budget(node_limit=1))
        assert r.outcome in (-1, 0, 1)
        assert 7 <= len(r.moves) <= 42


def test_illegal_move_is_caught():
    class Bad(Agent):
        name = "bad"

        def choose_move(self, state, budget):
            return 9

    with pytest.raises(IllegalMoveError):
        play_game(Bad(), RandomAgent(0), lambda: Budget(node_limit=1))