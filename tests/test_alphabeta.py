import random

from connect4.agent import RandomAgent
from connect4.alphabeta import INF, WIN, AlphaBetaAgent
from connect4.budget import Budget
from connect4.game import MAX_MOVES, State
from connect4.heuristic import WINDOWS, evaluate
from connect4.match import play_game


# ---- heuristic -------------------------------------------------------------
def test_window_count():
    assert len(WINDOWS) == 69


def test_empty_board_scores_zero():
    assert evaluate(State()) == 0


def test_evaluate_prefers_center():
    s = State().play(3) # first player takes the center
    assert evaluate(s) < 0 # second player (to move) is slightly worse off
    t = State().play(0) # first player takes the edge instead
    assert evaluate(t) > evaluate(s) # edge is weaker for them, so less negative for the mover


# ----------------------------------- search correctness ---------------------------------------
def plain_minimax(state, depth, evaluator=evaluate, ply=0):
    """Reference negamax with NO pruning and NO ordering tricks. Returns value for the mover."""
    best = -INF
    for col in state.legal_moves():
        child = state.play(col)
        if child.last_player_won():
            value = WIN - ply
        elif child.moves == MAX_MOVES:
            value = 0
        elif depth == 1:
            value = -evaluator(child)
        else:
            value = -plain_minimax(child, depth - 1, evaluator, ply + 1)
        best = max(best, value)
    return best


def test_alphabeta_value_equals_plain_minimax():
    rng = random.Random(3)
    checked = 0
    for _ in range(25):
        s = State()
        for _ in range(rng.randint(0, 12)):
            if s.is_terminal():
                break
            s = s.play(rng.choice(s.legal_moves()))
        if s.is_terminal():
            continue
        for depth in (1, 2, 3, 4):
            agent = AlphaBetaAgent(max_depth=depth)
            agent.choose_move(s, Budget(node_limit=10_000_000))
            forced = abs(agent.last_value) >= WIN - MAX_MOVES
            # the search may stop early once it has proven a forced win/loss
            assert agent.last_depth == depth or forced
            assert agent.last_value == plain_minimax(s, agent.last_depth), (str(s), depth)
            checked += 1
    assert checked > 50


def test_pruning_searches_fewer_nodes_than_plain_minimax():
    s = State.from_moves("4453")
    b = Budget(node_limit=10_000_000)
    AlphaBetaAgent(max_depth=5).choose_move(s, b)
    # plain minimax at depth 5 from 7 legal moves is up to 7+49+...+7**5 = 19607 plays per iteration
    assert b.nodes < 19_607


# ----------------------------- budget behaviour --------------------------------
def test_respects_node_budget_and_returns_legal_move():
    s = State.from_moves("4453")
    for limit in (1, 3, 7, 50, 500, 5000):
        b = Budget(node_limit=limit)
        move = AlphaBetaAgent().choose_move(s, b)
        assert s.can_play(move)
        assert b.nodes <= limit + 1 # spend() raises on the first node past the limit


def test_more_budget_means_deeper_search():
    s = State.from_moves("4453")
    depths = []
    for limit in (100, 1_000, 10_000, 100_000):
        agent = AlphaBetaAgent()
        agent.choose_move(s, Budget(node_limit=limit))
        depths.append(agent.last_depth)
    assert depths == sorted(depths) and depths[-1] > depths[0]


# ----------------------------- playing strength --------------------------------------
def test_beats_random_from_both_seats():
    ab = AlphaBetaAgent(max_depth=4)
    rnd = RandomAgent(seed=5)
    mk = lambda: Budget(node_limit=20_000)
    for _ in range(10):
        assert play_game(ab, rnd, mk).outcome == 1
        assert play_game(rnd, ab, mk).outcome == -1