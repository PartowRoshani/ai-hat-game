"""Unit tests for rules and search; no graphical dependency."""
import unittest
from dataclasses import replace
from random import Random

from game import Game, State, Action, Hat, FREE, ATTACHED, REST, AI, HUMAN
from search import minimax_search, alpha_beta_search, choose_move, random_action

FAR = (Hat(1,2,0), Hat(2,2,None,"left"), Hat(3,2,None,"right"))
P = lambda r,c: Action("place",r,c)


class GameTests(unittest.TestCase):
    def test_triangular_board_and_random_start(self):
        g=Game(19,rng=Random(5))
        self.assertEqual(len(g.cells),190)
        self.assertEqual(len(g.actions(g.initial_state(HUMAN))),19)
        self.assertEqual({g.initial_state().player_turn for _ in range(50)},{HUMAN,AI})
        for _ in range(20):
            s=g.initial_state()
            self.assertEqual(len(s.hats),3)
            self.assertEqual(len({(h.row,h.col,h.side) for h in s.hats}),3)

    def test_half_brick_support_immutable_and_turns(self):
        g=Game(4); s=g.initial_state(HUMAN,FAR)
        self.assertNotIn(P(1,0),g.actions(s))
        self.assertNotIn(P(0,4),g.actions(s))
        t=g.result(s,P(0,0))
        self.assertEqual(s.board[0],0)
        self.assertEqual(t.player_turn,AI)
        self.assertNotIn(P(1,0),g.actions(t))
        u=g.result(t,P(0,1))
        self.assertIn(P(1,0),g.actions(u))
        self.assertEqual(g.result(u,P(1,0)).heights[HUMAN],2)
        with self.assertRaises(ValueError):g.result(u,P(0,0))

    def test_own_color_support_option(self):
        g=Game(4); s=g.initial_state(HUMAN,FAR)
        board=list(s.board);board[0]=board[1]=AI;s=replace(s,board=tuple(board))
        self.assertNotIn(P(1,0),g.actions(s))
        self.assertIn(P(1,0),Game(4,own_support=False).actions(s))

    def test_inside_capture_rest_and_return(self):
        g=Game(4);s=g.initial_state(HUMAN,(Hat(1,0,1),Hat(2,2,0),Hat(3,2,None,"right")))
        t=g.result(s,P(0,1))
        self.assertEqual(t.hats[0].owner,HUMAN)
        self.assertEqual(t.hats[0].status,ATTACHED)
        self.assertNotIn(P(0,0),g.actions(t))
        self.assertNotIn(P(0,2),g.actions(t))
        self.assertIn(g.indices[1,1],g.blocked_cells(t))
        t=g.result(t,P(0,3))
        t=g.result(t,Action("rest",hat=1))
        self.assertEqual(t.hats[0].status,REST)
        self.assertEqual(g.owned(t,HUMAN),1)
        self.assertIn(P(0,0),g.actions(t))
        t=g.result(t,P(0,0));t=g.result(t,Action("return",0,2,1))
        self.assertEqual((t.hats[0].status,t.hats[0].col,t.player_turn),(ATTACHED,2,AI))

    def test_side_capture_matches_height(self):
        g=Game(4);s=g.initial_state(AI,(Hat(1,0,None,"left"),Hat(2,2,0),Hat(3,2,None,"right")))
        t=g.result(s,P(0,3));self.assertEqual(t.hats[0].owner,AI)

    def test_two_free_hats_and_optional_rule(self):
        hats=(Hat(1,0,1),Hat(2,0,None,"left"),Hat(3,2,0))
        g=Game(4);s=g.initial_state(HUMAN,hats);t=g.result(s,P(0,1))
        self.assertEqual((t.winner,t.reason,t.captured),(HUMAN,"double",(1,2)))
        g=Game(4,double_win=False);t=g.result(g.initial_state(HUMAN,hats),P(0,1))
        self.assertIsNone(t.winner);self.assertEqual(g.owned(t,HUMAN),1)

    def test_no_return_and_free_on_same_brick(self):
        g=Game(4);s=g.initial_state(HUMAN,(Hat(1,None,None,status=REST,owner=HUMAN),Hat(2,0,1),Hat(3,2,0)))
        self.assertNotIn(Action("return",0,1,1),g.actions(s))
        self.assertIsNone(g.result(s,P(0,1)).winner)

    def test_three_hats_including_rest(self):
        g=Game(4);s=g.initial_state(HUMAN,(Hat(1,None,None,status=REST,owner=HUMAN),Hat(2,None,None,status=REST,owner=HUMAN),Hat(3,0,0)))
        t=g.result(s,P(0,0))
        self.assertEqual((t.winner,t.reason),(HUMAN,"three"))
        self.assertEqual(g.utility(t,HUMAN),1);self.assertEqual(g.utility(t,AI),-1)
        self.assertEqual(g.actions(t),[])

    def test_height_win_pass_and_draw(self):
        g=Game(3);s=g.initial_state(HUMAN,FAR)
        s=replace(s,board=(AI,)*len(g.cells),heights=(0,1,3))
        self.assertIn(Action("pass"),g.actions(s))
        t=g.result(s,Action("pass"))
        self.assertIn(Action("finish"),g.actions(t))
        self.assertEqual(g.result(t,Action("finish")).winner,AI)
        s=replace(s,heights=(0,3,3))
        self.assertEqual(g.result(s,Action("finish")).winner,0)

    def test_no_brick_with_owned_hat_has_rest_or_finish(self):
        g=Game(3);s=g.initial_state(HUMAN,(Hat(1,0,1,status=ATTACHED,owner=HUMAN),Hat(2,2,0),Hat(3,2,None,"right")))
        b=list(s.board);b[1]=HUMAN;s=replace(s,board=tuple(b),heights=(0,1,0))
        self.assertIn(Action("rest",hat=1),g.actions(s))
        self.assertIn(Action("finish"),g.actions(s))
        self.assertTrue(g.placements(g.result(s,Action("rest",hat=1))))

    def test_minimax_alpha_beta_full_and_cutoff(self):
        rng=Random(23)
        for i in range(20):
            g=Game(3 if i<5 else 5,rng=rng);s=g.initial_state(1+i%2)
            depth=None if i<5 else 3
            a=minimax_search(g,s,depth);b=alpha_beta_search(g,s,depth)
            self.assertTrue(a.completed and b.completed)
            self.assertEqual(a.value,b.value);self.assertLessEqual(b.nodes,a.nodes)
            self.assertIn(a.move,g.actions(s));self.assertIn(b.move,g.actions(s))

    def test_node_budget_fallback(self):
        g=Game();s=g.initial_state(AI)
        a=choose_move(g,s,"minimax",4,node_limit=30)
        self.assertTrue(a.fallback)
        self.assertIn(a.move,g.actions(s))

    def test_random_games_terminate_and_keep_invariants(self):
        rng=Random(9);g=Game(19,rng=rng)
        for _ in range(100):
            s=g.initial_state()
            while not g.is_terminal(s) and s.turn<400:
                t=g.result(s,random_action(g,s,rng))
                self.assertEqual(t.player_turn,3-s.player_turn)
                self.assertEqual(len(t.hats),3)
                positions=[]
                for h in t.hats:
                    if h.status==ATTACHED:
                        self.assertEqual(t.board[g.indices[h.row,h.col]],h.owner)
                        positions.append((h.row,h.col))
                if t.reason!="double":self.assertEqual(len(positions),len(set(positions)))
                s=t
            self.assertTrue(g.is_terminal(s))
            self.assertIn(g.utility(s,HUMAN),(-1,0,1))


if __name__=="__main__":
    unittest.main(verbosity=2)
