
import argparse
import json
from pathlib import Path
from random import Random

from game import Game, HEURISTIC_WEIGHTS
from search import alpha_beta_search


def play(game, initial_state, learned_player, depth, learned_weights):
    state = initial_state

    while not game.is_terminal(state):
        player = game.to_move(state)

        weights = (
            learned_weights
            if player == learned_player
            else HEURISTIC_WEIGHTS
        )

        result = alpha_beta_search(
            game,
            state,
            depth=depth,
            weights=weights,
            node_limit=None
        )

        state = game.result(state, result.move)

    if state.winner == 0:
        return "draw"

    if state.winner == learned_player:
        return "learned"

    return "heuristic"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    model = json.loads(
        Path(__file__).with_name("model.json").read_text(
            encoding="utf-8"
        )
    )

    learned_weights = tuple(model["weights"])

    game = Game(
        size=model["size"],
        rng=Random(args.seed)
    )

    outcomes = {
        "heuristic": 0,
        "learned": 0,
        "draw": 0
    }

    for i in range(args.pairs):
        initial_state = game.initial_state()

        # Play twice with the same initial conditions,
        # swapping the players' evaluation functions.
        for learned_player in (1, 2):
            winner = play(
                game,
                initial_state,
                learned_player,
                args.depth,
                learned_weights
            )

            outcomes[winner] += 1

            print(
                f"Pair {i + 1}/{args.pairs} | "
                f"Learned player: {learned_player} | "
                f"Winner: {winner}",
                flush=True
            )

    total = sum(outcomes.values())

    print("\n--- FINAL RESULTS ---")

    for name, count in outcomes.items():
        print(f"{name}: {count} ({100 * count / total:.2f}%)")


if __name__ == "__main__":
    main()
