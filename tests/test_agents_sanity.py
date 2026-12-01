"""Every agent must pass the hand-built tactical positions. Add new agents to AGENTS."""
import pytest

from connect4.alphabeta import AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import State
from tests.sanity_positions import FORCED_BLOCKS, IMMEDIATE_WINS

AGENTS = [
    lambda: AlphaBetaAgent(),
    lambda: AlphaBetaAgent(max_depth=2),
]


@pytest.mark.parametrize("make_agent", AGENTS)
@pytest.mark.parametrize("name,seq,expected", IMMEDIATE_WINS + FORCED_BLOCKS)
def test_agent_finds_tactical_move(make_agent, name, seq, expected):
    state = State.from_moves(seq)
    move = make_agent().choose_move(state, Budget(node_limit=5_000))
    assert move in expected, f"{name}: played {move}, wanted one of {expected}"