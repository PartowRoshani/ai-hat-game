"""Russell & Norvig AIMA minimax and alpha-beta search.

The two algorithms deliberately retain their separate MAX-VALUE/MIN-VALUE
functions, rather than hiding them in a negamax routine. The only extensions
are an optional depth cutoff, cancellation, and exploration statistics.
"""
from dataclasses import dataclass, replace
from math import inf
from time import perf_counter

from game import Game, State, Action, HEURISTIC_WEIGHTS


@dataclass
class SearchResult:
    move: Action | None
    value: float | None
    nodes: int
    cutoffs: int
    leaves: int
    depth: int | None
    max_depth: int
    elapsed_ms: float
    completed: bool
    fallback: bool = False


class SearchLimit(Exception):
    pass


class Cancelled(Exception):
    pass


class _Context:
    def __init__(self, game, state, depth, weights, node_limit, cancel):
        if depth is not None and (not isinstance(depth, int) or depth < 1):
            raise ValueError("depth must be a positive integer or None")
        self.game = game
        self.player = game.to_move(state)
        self.depth, self.weights = depth, weights
        self.node_limit, self.cancel = node_limit, cancel
        self.nodes = self.leaves = self.cutoffs = self.max_depth = 0
        self.start = perf_counter()

    def leaf(self, state, ply):
        if self.cancel is not None and self.cancel.is_set():
            raise Cancelled
        if self.node_limit is not None and self.nodes >= self.node_limit:
            raise SearchLimit
        self.nodes += 1
        self.max_depth = max(self.max_depth, ply)
        # Terminal utility is always checked before the heuristic cutoff.
        if self.game.is_terminal(state):
            self.leaves += 1
            return self.game.utility(state, self.player)
        if self.depth is not None and ply >= self.depth:
            self.leaves += 1
            return self.game.evaluate(state, self.player, self.weights)
        return None

    def report(self, value=None, move=None, completed=True):
        return SearchResult(move, value, self.nodes, self.cutoffs, self.leaves,
                            self.depth, self.max_depth, (perf_counter()-self.start)*1000, completed)


def minimax_search(game: Game, state: State, depth=None, *, weights=HEURISTIC_WEIGHTS,
                   node_limit=None, cancel=None):
    """Pure Minimax without pruning. depth=None searches to terminal states."""
    ctx = _Context(game, state, depth, weights, node_limit, cancel)

    def max_value(s, ply):
        v = ctx.leaf(s, ply)
        if v is not None:
            return v, None
        v, move = -inf, None
        for a in game.actions(s):
            v2, _ = min_value(game.result(s, a, validate=False), ply+1)
            if v2 > v:
                v, move = v2, a
        return v, move

    def min_value(s, ply):
        v = ctx.leaf(s, ply)
        if v is not None:
            return v, None
        v, move = inf, None
        for a in game.actions(s):
            v2, _ = max_value(game.result(s, a, validate=False), ply+1)
            if v2 < v:
                v, move = v2, a
        return v, move

    try:
        v, move = max_value(state, 0)
        return ctx.report(v, move)
    except SearchLimit:
        return ctx.report(completed=False)


def alpha_beta_search(game: Game, state: State, depth=None, *, weights=HEURISTIC_WEIGHTS,
                      node_limit=None, cancel=None):
    """AIMA alpha-beta: MAX cutoff at beta and MIN cutoff at alpha."""
    ctx = _Context(game, state, depth, weights, node_limit, cancel)

    def max_value(s, alpha, beta, ply):
        v = ctx.leaf(s, ply)
        if v is not None:
            return v, None
        v, move = -inf, None
        for a in game.actions(s):
            v2, _ = min_value(game.result(s, a, validate=False), alpha, beta, ply+1)
            if v2 > v:
                v, move = v2, a
                alpha = max(alpha, v)
            if v >= beta:
                ctx.cutoffs += 1
                return v, move
        return v, move

    def min_value(s, alpha, beta, ply):
        v = ctx.leaf(s, ply)
        if v is not None:
            return v, None
        v, move = inf, None
        for a in game.actions(s):
            v2, _ = max_value(game.result(s, a, validate=False), alpha, beta, ply+1)
            if v2 < v:
                v, move = v2, a
                beta = min(beta, v)
            if v <= alpha:
                ctx.cutoffs += 1
                return v, move
        return v, move

    try:
        v, move = max_value(state, -inf, inf, 0)
        return ctx.report(v, move)
    except SearchLimit:
        return ctx.report(completed=False)


def random_action(game, state, rng=None):
    actions = game.actions(state)
    return (rng or game.rng).choice(actions) if actions else None


def greedy_action(game, state, weights=HEURISTIC_WEIGHTS):
    actions = game.actions(state)
    return max(actions, key=lambda a: game.evaluate(game.result(state, a, validate=False),
                                                    game.to_move(state), weights), default=None)


def choose_move(game, state, algorithm="alphabeta", depth=3, *, weights=HEURISTIC_WEIGHTS,
                node_limit=200_000, cancel=None):
    """GUI agent wrapper. If its budget is exhausted, try a lower depth."""
    if algorithm in ("random", "greedy"):
        start = perf_counter()
        move = random_action(game, state) if algorithm == "random" else greedy_action(game, state, weights)
        value = game.evaluate(game.result(state, move, validate=False), state.player_turn, weights) if move else None
        return SearchResult(move, value, len(game.actions(state)) if algorithm == "greedy" else 0,
                            0, 0, 1 if algorithm == "greedy" else 0, 1, (perf_counter()-start)*1000, True)
    functions = {"minimax": minimax_search, "alphabeta": alpha_beta_search}
    fn = functions[algorithm]
    r = fn(game, state, depth, weights=weights, node_limit=node_limit, cancel=cancel)
    if r.completed:
        return r
    attempts = [r]
    for d in range(3 if depth is None else depth-1, 0, -1):
        r = fn(game, state, d, weights=weights, node_limit=node_limit, cancel=cancel)
        attempts.append(r)
        if r.completed:
            break
    if r.move is None:
        move = greedy_action(game, state, weights)
        r = replace(r, move=move, depth=1, value=game.evaluate(game.result(state, move, validate=False), state.player_turn, weights) if move else None)
    return replace(r, fallback=True, elapsed_ms=sum(a.elapsed_ms for a in attempts),
                   nodes=sum(a.nodes for a in attempts), cutoffs=sum(a.cutoffs for a in attempts),
                   leaves=sum(a.leaves for a in attempts))
