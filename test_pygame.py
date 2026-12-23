"""Actual Pygame rendering + input + background-agent integration (SDL dummy)."""
import os
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
import sys
import time
import unittest
from pathlib import Path
import pygame
from main import App,W,H


class PygameTest(unittest.TestCase):
    def test_render_click_worker_compare_and_restart(self):
        app=App()
        try:
            app.depth=2
            app.new_game(1)
            app.draw();app.present()
            self.assertEqual(app.canvas.get_size(),(W,H))
            a=app.cell_moves()[0]
            x,y=app.cell_rect(a.row,a.col).center
            ww,wh=app.window.get_size();s=min(ww/W,wh/H)
            pos=(round(x*s+(ww-W*s)/2),round(y*s+(wh-H*s)/2))
            app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN,button=1,pos=pos))
            self.assertEqual(app.state.player_turn,2)
            current=app.state
            # A stale click must not make a move on AI's behalf.
            app.perform(app.game.actions(app.state)[0])
            self.assertEqual(app.state,current)
            end=time.monotonic()+15
            while app.busy and time.monotonic()<end:
                app.update_jobs();app.draw();pygame.event.pump();time.sleep(.01)
            self.assertFalse(app.busy)
            self.assertEqual(app.state.turn,2)
            self.assertEqual(app.state.player_turn,1)
            self.assertIsNotNone(app.last_stats)
            app._launch(compare=True)
            end=time.monotonic()+15
            while app.comparing and time.monotonic()<end:
                app.update_jobs();time.sleep(.01)
            self.assertIsNotNone(app.compare_result)
            m,b=app.compare_result
            self.assertEqual(m.value,b.value)
            self.assertLessEqual(b.nodes,m.nodes)
            app.draw()
            app.size=17;app.new_game(1)
            self.assertEqual(app.game.size,17);self.assertEqual(app.state.turn,0)
            app.draw();pygame.image.save(app.canvas,Path(__file__).with_name("preview.png"))
        finally:
            app.cancel.set();pygame.quit()


if __name__=="__main__":
    unittest.main(verbosity=2)
