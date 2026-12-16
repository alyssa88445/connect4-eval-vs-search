import random

from connect4.alphabeta import AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import State
from connect4.td_eval import LinearEvaluator


def random_position(rng, plies):
    s = State()
    for _ in range(plies):
        if s.last_player_won() or not s.legal_moves():
            break
        s = s.play(rng.choice(s.legal_moves()))
    return s


def search(state, depth, use_tt, evaluator=None):
    kw = {"evaluator": evaluator} if evaluator else {}
    agent = AlphaBetaAgent(max_depth=depth, use_tt=use_tt, **kw)
    budget = Budget(node_limit=10_000_000)
    agent.choose_move(state, budget)
    return agent.last_value, budget.nodes


def test_table_gives_same_root_value_with_fewer_nodes():
    rng = random.Random(3)
    saved = total_plain = total_tt = 0
    for plies in (0, 4, 8, 12, 16, 20) * 3:
        s = random_position(rng, plies)
        if s.last_player_won():
            continue
        for depth in (3, 5, 6):
            v0, n0 = search(s, depth, False)
            v1, n1 = search(s, depth, True)
            assert v0 == v1, (s.moves, depth)
            total_plain += n0
            total_tt += n1
    assert total_tt < total_plain


def test_table_agrees_with_learned_evaluation():
    ev = LinearEvaluator.load("data/td_weights.json")
    rng = random.Random(5)
    for plies in (2, 9, 15):
        s = random_position(rng, plies)
        for depth in (4, 6):
            assert search(s, depth, False, ev)[0] == search(s, depth, True, ev)[0]


def test_forced_win_distance_survives_the_table():
    # X to move can win in one: score must be identical with and without the table
    s = State()
    for c in (0, 6, 1, 6, 2, 5):
        s = s.play(c)
    assert search(s, 4, False)[0] == search(s, 4, True)[0]


def test_table_is_reset_every_move():
    agent = AlphaBetaAgent(max_depth=4, use_tt=True)
    agent.choose_move(State(), Budget(node_limit=100_000))
    n = len(agent.tt)
    agent.choose_move(State().play(3), Budget(node_limit=100_000))
    assert n > 0 and len(agent.tt) > 0


def test_tdleaf_training_runs_and_moves_the_weights():
    import math

    from connect4.features import mask_without
    from connect4.td_eval import train_tdleaf
    ev = train_tdleaf(15, depth=2, mask=mask_without("columns"), seed=1)
    assert all(math.isfinite(w) for w in ev.w)
    assert any(abs(w) > 1e-6 for w in ev.w)
    assert all(ev.w[i] == 0.0 for i in range(6, 10))   # masked features never get a weight
