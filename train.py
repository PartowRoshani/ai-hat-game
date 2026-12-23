"""Generate self-play data and fit a linear evaluation function, no NumPy needed.

Usage: python train.py --games 2000 --seed 19253
"""
import argparse
import json
from pathlib import Path
from random import Random

from game import Game, FEATURE_NAMES
from search import random_action


def training_greedy(game, state, rng):
    """Fast one-move policy: prioritize newly won hats, then height."""
    p = state.player_turn
    def score(a):
        if a.kind == "finish":
            return 10_000 if game.height_winner(state) == p else 0
        if a.kind == "pass":
            return -1
        if a.kind == "rest":
            return 0
        matches = game.matching_free(state, a.row, a.col) if a.kind == "place" else []
        two = game.double_win and any(h.side is None for h in matches) and any(h.side is not None for h in matches)
        if two or (matches and game.owned(state, p) == 2):
            return 10_000+rng.random()
        return 20*bool(matches)+3*max(state.heights[p], a.row+1)+a.row/game.size+(.1 if a.kind == "place" else 0)+rng.random()*.06
    return max(game.actions(state), key=score)


def fit(rows, k, ridge=1.0):
    """Solve (X transpose X + lambda I) w = X transpose y by elimination."""
    matrix = [[0.0]*(k+1) for _ in range(k)]
    for x, y in rows:
        for i in range(k):
            for j in range(k):
                matrix[i][j] += x[i]*x[j]
            matrix[i][k] += x[i]*y
    for i in range(k):
        matrix[i][i] += ridge
    for i in range(k):
        pivot = max(range(i, k), key=lambda j: abs(matrix[j][i]))
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        scale = matrix[i][i]
        matrix[i] = [v/scale for v in matrix[i]]
        for r in range(k):
            if r != i:
                scale = matrix[r][i]
                matrix[r] = [v-scale*w for v,w in zip(matrix[r], matrix[i])]
    return [row[k] for row in matrix]


def train(games, seed, size=19):
    rng = Random(seed)
    train_rows, test_rows = [], []
    outcomes = {"greedy": 0, "random": 0, "draw": 0}
    discarded = 0
    game = Game(size=size, rng=rng)
    for i in range(games):
        state = game.initial_state()
        greedy = 1+i%2
        samples = []
        while not game.is_terminal(state) and state.turn < 2*len(game.cells)+20:
            if rng.random() < .10:
                samples.append((state, state.player_turn))
            a = training_greedy(game, state, rng) if state.player_turn == greedy else random_action(game, state, rng)
            state = game.result(state, a, validate=False)
        if not game.is_terminal(state):
            discarded += 1
            continue
        outcomes["draw" if state.winner == 0 else "greedy" if state.winner == greedy else "random"] += 1
        destination = test_rows if i%5 == 0 else train_rows
        for snapshot, player in samples:
            destination.append((game.features(snapshot, player), game.utility(state, player)))
        if (i+1)%500 == 0:
            print(f"{i+1} games completed", flush=True)
    if not train_rows or not test_rows:
        raise ValueError("Not enough games for a train/test split.")
    weights = fit(train_rows, len(FEATURE_NAMES))
    def predict(x):
        return max(-.99, min(.99, sum(v*w for v,w in zip(x, weights))))
    mse = sum((predict(x)-y)**2 for x,y in test_rows)/len(test_rows)
    return dict(games=games, seed=seed, size=size, discarded=discarded, outcomes=outcomes,
                training_samples=len(train_rows), test_samples=len(test_rows), test_mse=mse,
                feature_names=FEATURE_NAMES, weights=weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=19253)
    parser.add_argument("--size", type=int, default=19)
    args = parser.parse_args()
    model = train(args.games, args.seed, args.size)
    text = json.dumps(model, indent=2)
    Path(__file__).with_name("model.json").write_text(text, encoding="utf-8")
    print(text)
