"""Agent option specs, time budgets and feature masks (the ablation tooling)."""
import pytest

from connect4.budget import Budget
from connect4.features import FEATURE_GROUPS, N_FEATURES, mask_without
from connect4.game import State
from connect4.td_eval import LinearEvaluator, train
from experiments.tournament import build_agent, make_budget, parse_spec, run_game


def test_parse_spec():
    assert parse_spec("alphabeta") == ("alphabeta", {})
    assert parse_spec("td:data/x.json|depth=3") == ("td:data/x.json", {"depth": 3})
    assert parse_spec("mcts|c=0.5,rollout=tactical") == ("mcts", {"c": 0.5, "rollout": "tactical"})


def test_build_agent_options():
    assert build_agent("alphabeta|depth=3", 0).max_depth == 3
    assert build_agent("td|depth=2", 0).max_depth == 2
    m = build_agent("mcts|c=0.5,rollout=tactical", 0)
    assert (m.exploration, m.rollout) == (0.5, "tactical")
    assert build_agent("mcts-tactical", 0).rollout == "tactical"
    with pytest.raises(ValueError):
        build_agent("nope", 0)


def test_depth_limited_agent_respects_depth():
    a = build_agent("alphabeta|depth=2", 0)
    a.choose_move(State(), make_budget(10_000_000))
    assert a.last_depth <= 2


def test_make_budget_types():
    assert make_budget(1000).node_limit == 1000 and make_budget(1000).time_limit is None
    assert make_budget(0.05).time_limit == 0.05 and make_budget(0.05).node_limit is None


def test_time_limited_game_finishes():
    row = run_game((0.002, "alphabeta", "mcts", 0))
    assert row["outcome"] in (-1, 0, 1) and row["first_moves"] > 0


def test_mask_without():
    m = mask_without("playable", "parity")
    assert len(m) == N_FEATURES
    assert sum(m) == N_FEATURES - len(FEATURE_GROUPS["playable"]) - len(FEATURE_GROUPS["parity"])
    assert all(m[i] == 0 for i in range(10, 16))
    with pytest.raises(ValueError):
        mask_without("typo")


def test_masked_features_get_no_weight_and_roundtrip(tmp_path):
    mask = mask_without("parity", "playable")
    ev = train(30, alpha=0.02, lam=0.0, seed=1, mask=mask)
    assert all(ev.w[i] == 0.0 for i in range(10, 16))
    assert any(ev.w[i] != 0.0 for i in range(0, 6))
    p = tmp_path / "w.json"
    ev.save(str(p))
    back = LinearEvaluator.load(str(p))
    assert back.mask == mask and back.w == ev.w
    s = State().play(3).play(2)
    assert back(s) == ev(s)


def test_unmasked_training_unchanged():
    a = train(20, seed=3, lam=0.0)
    b = train(20, seed=3, lam=0.0, mask=[1.0] * N_FEATURES)
    assert a.w == b.w
