"""Reproducible same-position search comparison."""
from game import Game, Hat, AI
from search import minimax_search, alpha_beta_search

if __name__ == "__main__":
    game = Game(19)
    state = game.initial_state(AI, (Hat(1,3,5), Hat(2,5,None,"left"), Hat(3,8,5)))
    a = minimax_search(game,state,3)
    b = alpha_beta_search(game,state,3)
    for name,r in (("Minimax",a),("Alpha-Beta",b)):
        print(f"{name}: nodes={r.nodes:,}, cutoffs={r.cutoffs:,}, value={r.value:.9f}, "
              f"move={r.move.label()}, time={r.elapsed_ms:.2f} ms")
    assert a.value == b.value and a.move == b.move
    print(f"Node reduction: {(1-b.nodes/a.nodes)*100:.2f}%")
