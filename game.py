"""Pure game model used by the Pygame view, agents and experiments."""
from __future__ import annotations

from dataclasses import dataclass, replace
from random import Random
from typing import Optional

EMPTY, HUMAN, AI = 0, 1, 2
FREE, ATTACHED, REST = "free", "attached", "rest"
FEATURE_NAMES = (
    "height_difference", "owned_hats_difference", "brick_count_difference",
    "rest_difference", "closest_free_hat_difference", "mobility_difference",
)
HEURISTIC_WEIGHTS = (0.95, 0.65, 0.25, 0.06, 0.30, 0.12)


@dataclass(frozen=True, slots=True)
class Hat:
    id: int
    row: Optional[int]
    col: Optional[int]
    side: Optional[str] = None  # left/right if a FREE hat is outside the triangle
    status: str = FREE
    owner: int = EMPTY


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    row: Optional[int] = None
    col: Optional[int] = None
    hat: Optional[int] = None

    def label(self) -> str:
        if self.kind in ("place", "return"):
            prefix = "Brick" if self.kind == "place" else f"Return hat {self.hat}"
            return f"{prefix}: H{self.row + 1}, C{self.col + 1}"
        if self.kind == "rest":
            return f"Hat {self.hat} to REST"
        return "Finish game" if self.kind == "finish" else "Pass turn"


@dataclass(frozen=True, slots=True)
class State:
    board: tuple[int, ...]
    hats: tuple[Hat, ...]
    player_turn: int
    heights: tuple[int, int, int] = (0, 0, 0)
    counts: tuple[int, int, int] = (0, 0, 0)
    consecutive_passes: int = 0
    turn: int = 0
    winner: Optional[int] = None  # None: ongoing; 0: draw; 1/2: winner
    reason: Optional[str] = None
    last_action: Optional[Action] = None
    last_player: Optional[int] = None
    captured: tuple[int, ...] = ()


class Game:
    """AIMA game interface. No Pygame dependency and no mutation of states."""

    def __init__(self, size=19, own_support=True, double_win=True, rng=None):
        if not isinstance(size, int) or not 3 <= size <= 20:
            raise ValueError("Size must be an integer from 3 to 20.")
        self.size = size
        self.own_support = own_support
        self.double_win = double_win
        self.rng = rng if rng is not None else Random()
        self.cells = tuple((r, c) for r in range(size) for c in range(size-r))
        self.indices = {cell: i for i, cell in enumerate(self.cells)}
        self.supports = tuple(
            None if r == 0 else (self.indices[r-1, c], self.indices[r-1, c+1])
            for r, c in self.cells
        )

    def inside(self, row, col):
        return (row, col) in self.indices

    def initial_state(self, starter=None, hats=None):
        player = self.rng.choice((HUMAN, AI)) if starter is None else starter
        if player not in (HUMAN, AI):
            raise ValueError("Starter must be HUMAN or AI.")
        if hats is None:
            # Weighted sample from the rectangular envelope, including side targets.
            candidates = {}
            n = self.size
            for r in range(n):
                for raw in range(n):
                    c = raw-r//2
                    side = "left" if c < 0 else "right" if c >= n-r else None
                    key = (r, None if side else c, side)
                    weight = 1/(1+abs(raw-(n-1)/2)+abs(r-n/3))
                    candidates[key] = candidates.get(key, 0) + weight
            chosen = []
            for i in range(1, 4):
                keys = list(candidates)
                r, c, side = self.rng.choices(keys, weights=list(candidates.values()))[0]
                del candidates[(r, c, side)]
                chosen.append(Hat(i, r, c, side))
            hats = chosen
        if len(hats) != 3 or {h.id for h in hats} != {1, 2, 3}:
            raise ValueError("Exactly three distinct hat IDs (1, 2, 3) are required.")
        return State((EMPTY,)*len(self.cells), tuple(hats), player)

    @staticmethod
    def to_move(state):
        return state.player_turn

    @staticmethod
    def is_terminal(state):
        return state.winner is not None

    @staticmethod
    def utility(state, player):
        if state.winner is None:
            raise ValueError("Utility is only defined for terminal states.")
        return 0 if state.winner == EMPTY else 1 if state.winner == player else -1

    @staticmethod
    def owned(state, player):
        return sum(h.owner == player for h in state.hats)

    def blocked_cells(self, state):
        result = set()
        for h in state.hats:
            if h.status == ATTACHED:
                for pos in ((h.row, h.col-1), (h.row, h.col), (h.row, h.col+1),
                            (h.row+1, h.col-1), (h.row+1, h.col)):
                    if pos in self.indices:
                        result.add(self.indices[pos])
        return result

    def placements(self, state, player=None):
        """Valid empty cells, with two half-brick supports above the base."""
        player = state.player_turn if player is None else player
        blocked = self.blocked_cells(state)
        board = state.board
        out = []
        for i, support in enumerate(self.supports):
            if board[i] or i in blocked:
                continue
            if support is not None:
                a, b = board[support[0]], board[support[1]]
                if not a or not b or (self.own_support and player not in (a, b)):
                    continue
            out.append(self.cells[i])
        return out

    @staticmethod
    def matching_free(state, row, col):
        matches = [h for h in state.hats if h.status == FREE and h.row == row
                   and (h.side is not None or h.col == col)]
        return sorted(matches, key=lambda h: (h.side is not None, h.id))

    def actions(self, state):
        """Full legal action set; no GUI-specific action is needed."""
        if self.is_terminal(state):
            return []
        moves = self.placements(state)
        rests = [h for h in state.hats if h.owner == state.player_turn and h.status == REST]
        result = []
        for r, c in moves:
            result.append(Action("place", r, c))
            # The original demo returns a REST hat together with a newly placed brick.
            if rests and not self.matching_free(state, r, c):
                result.extend(Action("return", r, c, h.id) for h in rests)
        result.extend(Action("rest", hat=h.id) for h in state.hats
                      if h.owner == state.player_turn and h.status == ATTACHED)
        if not moves:
            p = state.player_turn
            result.append(Action("finish" if state.heights[p] >= state.heights[3-p] else "pass"))
        return result

    @staticmethod
    def height_winner(state):
        h1, h2 = state.heights[1:]
        return HUMAN if h1 > h2 else AI if h2 > h1 else EMPTY

    def result(self, state, action, *, validate=True):
        """Return a new State. Never change the input board or hats."""
        if validate and action not in self.actions(state):
            raise ValueError(f"Illegal action: {action}")
        p = state.player_turn
        board, heights, counts = list(state.board), list(state.heights), list(state.counts)
        hats = list(state.hats)
        winner, reason, passes, captured = None, None, 0, ()

        def attach(h):
            hats[hats.index(h)] = replace(h, row=action.row, col=action.col,
                                          side=None, owner=p, status=ATTACHED)

        if action.kind in ("place", "return"):
            r, c = action.row, action.col
            board[self.indices[r, c]] = p
            heights[p] = max(heights[p], r+1)
            counts[p] += 1
            if action.kind == "return":
                attach(next(h for h in hats if h.id == action.hat))
            else:
                matches = self.matching_free(state, r, c)
                inside = next((h for h in matches if h.side is None), None)
                side = next((h for h in matches if h.side is not None), None)
                if self.double_win and inside is not None and side is not None:
                    attach(inside)
                    attach(side)
                    captured = (inside.id, side.id)
                    winner, reason = p, "double"
                elif matches:
                    attach(matches[0])
                    captured = (matches[0].id,)
        elif action.kind == "rest":
            h = next(h for h in hats if h.id == action.hat)
            hats[hats.index(h)] = replace(h, row=None, col=None, side=None, status=REST)
        elif action.kind == "finish":
            winner, reason = self.height_winner(state), "height"
        elif action.kind == "pass":
            passes = state.consecutive_passes + 1
            if passes >= 2:
                winner, reason = self.height_winner(state), "height"
        else:
            raise ValueError(action.kind)

        if winner is None and sum(h.owner == p for h in hats) == 3:
            winner, reason = p, "three"
        return State(tuple(board), tuple(hats), 3-p, tuple(heights), tuple(counts),
                     passes, state.turn+1, winner, reason, action, p, captured)

    def features(self, state, player):
        other, n = 3-player, self.size
        own, opp = self.placements(state, player), self.placements(state, other)
        free = [h for h in state.hats if h.status == FREE]

        def closeness(moves):
            if not free or not moves:
                return 0.0
            distance = 2*n
            for h in free:
                if h.side is not None:
                    distance = min(distance, min(abs(r-h.row) for r, c in moves))
                else:
                    target = h.col+h.row/2
                    distance = min(distance, min(abs(r-h.row)+abs(c+r/2-target) for r,c in moves))
            return 1-distance/(2*n)

        return (
            (state.heights[player]-state.heights[other])/n,
            (self.owned(state, player)-self.owned(state, other))/3,
            (state.counts[player]-state.counts[other])/len(self.cells),
            (sum(h.status == REST and h.owner == player for h in state.hats)
             - sum(h.status == REST and h.owner == other for h in state.hats))/3,
            closeness(own)-closeness(opp),
            (len(own)-len(opp))/n,
        )

    def evaluate(self, state, player, weights=HEURISTIC_WEIGHTS):
        if self.is_terminal(state):
            return self.utility(state, player)
        return max(-.99, min(.99, sum(x*w for x,w in zip(self.features(state, player), weights))))
