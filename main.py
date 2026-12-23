"""Metrason AI — standalone Pygame desktop app."""
from __future__ import annotations

import json
from pathlib import Path
from queue import Queue, Empty
from threading import Event, Thread

import pygame

from game import Game, HUMAN, AI, FREE, ATTACHED, REST, HEURISTIC_WEIGHTS
from search import (
    choose_move, minimax_search, alpha_beta_search, Cancelled,
)

ROOT = Path(__file__).resolve().parent
W, H = 1400, 900
BG, PANEL, INK, MUTED, LINE = (232, 239, 241), (255, 255, 255), (27, 47, 60), (85, 111, 124), (205, 220, 226)
TEAL, GREEN, GOLD = (24, 81, 103), (34, 139, 94), (244, 191, 55)
PLAYER_COLORS = {HUMAN: (222, 125, 62), AI: (183, 74, 115)}
HAT_IMAGES = {1: "cap-paper_cap_1-000.png", 2: "cap-paper_cap_2-000.png", 3: "cap-black_slouchy_hat-000.png"}
AGENT_LABELS = {"alphabeta": "Alpha-Beta", "minimax": "Minimax", "greedy": "Greedy", "random": "Random"}


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Metrason AI — Pyramid & Hats")
        self.window = pygame.display.set_mode((1250, 804), pygame.RESIZABLE)
        self.canvas = pygame.Surface((W, H))
        self.clock = pygame.time.Clock()
        self.fonts = {}
        for size in (12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30, 34):
            self.fonts[size, False] = pygame.font.SysFont("dejavusans,arial", size)
            self.fonts[size, True] = pygame.font.SysFont("dejavusans,arial", size, bold=True)
        self.images = {}
        for name in ("brick-orange_brick-000.png", "brick-rose_brick-000.png",
                     "horizonbackground.png", "groundbackground.png", *HAT_IMAGES.values()):
            self.images[name] = pygame.image.load(ROOT/"assets"/name).convert_alpha()
        self.board_rect = pygame.Rect(22, 170, 982, 590)
        self.board_bg = pygame.transform.smoothscale(self.images["horizonbackground.png"], self.board_rect.size)
        self.ground_bg = pygame.transform.smoothscale(self.images["groundbackground.png"], (self.board_rect.w, 48))
        self.cache = {}
        self.buttons = []
        self.pending = Queue()
        self.cancel = Event()
        self.job = 0
        self.busy = False
        self.comparing = False
        self.running = True
        self.size = 19
        self.algorithm = "alphabeta"
        self.depth = 3
        self.eval_kind = "heuristic"
        self.own_support = True
        self.double_win = True
        try:
            self.model = json.loads((ROOT/"model.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.model = None
        self.new_game()

    # ---------- Game and AI orchestration ----------
    def new_game(self, starter=None):
        self.cancel.set()
        self.cancel = Event()
        self.job += 1
        self.busy = self.comparing = False
        self.game = Game(self.size, self.own_support, self.double_win)
        self.state = self.game.initial_state(starter)
        self.mode = None
        self.selected = None
        self.legal = self.game.actions(self.state)
        self.history = []
        self.last_stats = None
        self.last_algorithm = None
        self.compare_result = None
        self.error = None
        self.schedule_ai()

    def weights(self):
        return tuple(self.model["weights"]) if self.eval_kind == "learned" and self.model else HEURISTIC_WEIGHTS

    def human_ready(self):
        return not self.game.is_terminal(self.state) and self.state.player_turn == HUMAN and not self.busy and not self.comparing

    def cell_moves(self):
        if not self.human_ready():
            return []
        return [a for a in self.legal if (self.mode is None and a.kind == "place")
                or (self.mode is not None and a.kind == "return" and a.hat == self.mode)]

    def select_mode(self, mode):
        self.mode = mode
        self.selected = None

    def perform(self, action, ai_move=False):
        if (ai_move and self.state.player_turn != AI) or (not ai_move and not self.human_ready()):
            return
        if action not in self.legal or self.game.is_terminal(self.state):
            return
        p = self.state.player_turn
        self.state = self.game.result(self.state, action)
        text = ("You" if p == HUMAN else "AI")+": "+action.label()
        if self.state.captured:
            text += " | +" + ", ".join(f"H{i}" for i in self.state.captured)
        self.history.insert(0, text)
        self.legal = self.game.actions(self.state)
        self.mode = self.selected = None
        self.compare_result = None
        self.schedule_ai()

    def _launch(self, compare=False):
        self.cancel.set()
        self.cancel = Event()
        token, cancel = self.job+1, self.cancel
        self.job = token
        game, state = self.game, self.state
        algorithm, depth, weights = self.algorithm, self.depth, self.weights()
        self.busy, self.comparing = not compare, compare
        self.error = None

        def work():
            try:
                opts = dict(weights=weights, node_limit=200_000, cancel=cancel)
                if compare:
                    result = (minimax_search(game, state, depth, **opts),
                              alpha_beta_search(game, state, depth, **opts))
                else:
                    result = choose_move(game, state, algorithm, depth, **opts)
                self.pending.put((token, compare, algorithm, result, None))
            except Cancelled:
                return
            except Exception as exc:
                self.pending.put((token, compare, algorithm, None, str(exc)))
        Thread(target=work, daemon=True).start()

    def schedule_ai(self):
        if not self.game.is_terminal(self.state) and self.state.player_turn == AI and not self.busy:
            self._launch()

    def update_jobs(self):
        while True:
            try:
                token, compare, algorithm, result, error = self.pending.get_nowait()
            except Empty:
                break
            if token != self.job:
                continue
            self.busy = self.comparing = False
            if error:
                self.error = "Search error: "+error
                # Allow a fresh game after an error without silently changing policies.
                continue
            if compare:
                self.compare_result = result
            else:
                self.last_stats = result
                self.last_algorithm = algorithm
                if result.move is not None:
                    self.perform(result.move, ai_move=True)

    # ---------- Rendering primitives ----------
    def text(self, value, xy, size=16, color=INK, bold=False, anchor="topleft", target=None):
        target = self.canvas if target is None else target
        surface = self.fonts[size, bold].render(str(value), True, color)
        rect = surface.get_rect()
        setattr(rect, anchor, xy)
        target.blit(surface, rect)
        return rect

    def fit_text(self, value, xy, width, size=15, color=INK, bold=False):
        value = str(value)
        font = self.fonts[size, bold]
        if font.size(value)[0] > width:
            while value and font.size(value+"…")[0] > width:
                value = value[:-1]
            value += "…"
        return self.text(value, xy, size, color, bold)

    def panel(self, rect):
        pygame.draw.rect(self.canvas, PANEL, rect, border_radius=12)
        pygame.draw.rect(self.canvas, LINE, rect, width=1, border_radius=12)

    def button(self, rect, label, action, enabled=True, active=False, primary=False, size=14):
        rect = pygame.Rect(rect)
        over = enabled and rect.collidepoint(self.mouse)
        bg = (24, 81, 103) if primary else (217, 240, 228) if active else (236, 243, 246) if over else (249, 251, 252)
        fg = (255, 255, 255) if primary else INK
        if not enabled:
            bg, fg = (241, 245, 246), (153, 170, 178)
        if over and primary:
            bg = (36, 105, 127)
        pygame.draw.rect(self.canvas, bg, rect, border_radius=7)
        pygame.draw.rect(self.canvas, GREEN if active else TEAL if primary else LINE, rect, 1, border_radius=7)
        self.text(label, rect.center, size, fg, True, "center")
        if enabled:
            self.buttons.append((rect, action))

    def scaled(self, name, size):
        size = (max(1, round(size[0])), max(1, round(size[1])))
        key = name, size
        if key not in self.cache:
            self.cache[key] = pygame.transform.smoothscale(self.images[name], size)
        return self.cache[key]

    def geometry(self):
        n = self.game.size
        width = min(45, (self.board_rect.w-184)/n)
        height = min(25, (self.board_rect.h-90)/n)
        start = self.board_rect.centerx-n*width/2
        ground = self.board_rect.bottom-48
        return width, height, start, ground

    def cell_rect(self, r, c):
        w, h, start, ground = self.geometry()
        return pygame.Rect(round(start+(c+r/2)*w), round(ground-(r+1)*h), round(w), round(h))

    def draw_hat(self, hat, x, bottom, width, height, badge=True):
        image = self.scaled(HAT_IMAGES[hat.id], (width, height))
        if hat.status == FREE:
            image = image.copy()
            image.set_alpha(215)
        self.canvas.blit(image, (int(x-width/2), int(bottom-height)))
        if badge:
            center = int(x+width*.34), int(bottom-height*.75)
            pygame.draw.circle(self.canvas, PLAYER_COLORS.get(hat.owner, GOLD), center, 10)
            pygame.draw.circle(self.canvas, PANEL, center, 10, 1)
            self.text(hat.id, center, 13, PANEL if hat.owner else INK, True, "center")

    # ---------- Board and scoreboard ----------
    def draw_header(self):
        pygame.draw.rect(self.canvas, PANEL, (0, 0, W, 66))
        pygame.draw.line(self.canvas, LINE, (0,65), (W,65))
        pygame.draw.rect(self.canvas, TEAL, (22, 13, 40, 40), border_radius=10)
        pygame.draw.polygon(self.canvas, PANEL, [(31,44),(42,23),(53,44)])
        self.text("METRASON", (76, 11), 25, INK, True)
        self.text("Pyramid & hats  /  AI search", (77, 42), 13, MUTED)
        terminal = self.game.is_terminal(self.state)
        status = "GAME OVER" if terminal else "AI THINKING" if self.busy else "COMPARING" if self.comparing else "YOUR TURN" if self.state.player_turn == HUMAN else "AI TURN"
        pygame.draw.rect(self.canvas, (227, 240, 245), (1162, 15, 216, 37), border_radius=8)
        pygame.draw.circle(self.canvas, GREEN if self.state.player_turn == HUMAN else PLAYER_COLORS[AI], (1180,33), 5)
        self.text(status, (1275,34), 15, TEAL, True, "center")

    def draw_scoreboard(self):
        for p, x in ((HUMAN, 22), (AI, 518)):
            rect = pygame.Rect(x, 82, 486, 78)
            self.panel(rect)
            active = not self.game.is_terminal(self.state) and self.state.player_turn == p
            if active:
                pygame.draw.rect(self.canvas, PLAYER_COLORS[p], rect, 2, border_radius=12)
            pygame.draw.rect(self.canvas, PLAYER_COLORS[p], (x+12, 95, 10, 52), border_radius=4)
            self.text("YOU" if p == HUMAN else "PLAYER 2  ·  AI", (x+34, 96), 17, INK, True)
            self.text("Human" if p == HUMAN else AGENT_LABELS[self.algorithm], (x+34, 124), 13, MUTED)
            for label, value, bx in (("Height", self.state.heights[p], 235), ("Hats", self.game.owned(self.state,p), 324), ("Bricks", self.state.counts[p], 408)):
                self.text(label, (x+bx, 98), 13, MUTED, anchor="midtop")
                self.text(value, (x+bx, 122), 25, INK, True, "midtop")

    def draw_board(self):
        b = self.board_rect
        self.canvas.blit(self.board_bg, b.topleft)
        wash = pygame.Surface(b.size, pygame.SRCALPHA)
        wash.fill((255, 255, 255, 55))
        self.canvas.blit(wash, b.topleft)
        self.canvas.blit(self.ground_bg, (b.x,b.bottom-48))
        w, h, start, ground = self.geometry()
        n = self.game.size
        pygame.draw.lines(self.canvas, (65,103,120), False, [(start-1,ground),(b.centerx-w/2-1,ground-n*h-2),(b.centerx+w/2+1,ground-n*h-2),(start+n*w+1,ground)], 2)
        pygame.draw.line(self.canvas, (69,108,76), (b.x,ground), (b.right,ground), 2)
        allowed = {(a.row,a.col):a for a in self.cell_moves()}
        blocked = self.game.blocked_cells(self.state)
        target_cells = {(h.row,h.col) for h in self.state.hats if h.status==FREE and h.side is None}
        last = self.state.last_action
        for i,(r,c) in enumerate(self.game.cells):
            rect = self.cell_rect(r,c)
            owner = self.state.board[i]
            if owner:
                brick = "brick-orange_brick-000.png" if owner == HUMAN else "brick-rose_brick-000.png"
                self.canvas.blit(self.scaled(brick, rect.size), rect.topleft)
                if last and last.row == r and last.col == c:
                    pygame.draw.rect(self.canvas, PANEL, rect.inflate(-3,-3), 2, border_radius=3)
            else:
                active = (r,c) in allowed
                fill = (222,248,232) if active else (178,197,205) if i in blocked else (183,219,239)
                border = GREEN if active else (128,166,183)
                inset = rect.inflate(-2,-2)
                pygame.draw.rect(self.canvas, fill, inset, border_radius=3)
                pygame.draw.rect(self.canvas, border, inset, 1, border_radius=3)
                if (r,c) in target_cells:
                    pygame.draw.rect(self.canvas, GOLD, inset, 2, border_radius=3)
                if active and (rect.collidepoint(self.mouse) or self.selected == allowed[r,c]):
                    pygame.draw.rect(self.canvas, (87,178,132), inset, border_radius=3)
                    pygame.draw.rect(self.canvas, PANEL, inset, 2, border_radius=3)
                if active:
                    pygame.draw.circle(self.canvas, GREEN, rect.center, 2)
                    self.buttons.append((rect, lambda a=allowed[r,c]: self.perform(a)))
        for r in range(n):
            self.text(r+1, (self.cell_rect(r,0).left-14,round(ground-(r+.5)*h)), 12, (45,83,103), True, "center")
        for hat in self.state.hats:
            if hat.status == REST:
                continue
            if hat.side is not None:
                x = b.left+32 if hat.side == "left" else b.right-32
                y = ground-(hat.row+1)*h
                xx = self.cell_rect(hat.row,0).left-22 if hat.side == "left" else self.cell_rect(hat.row,n-hat.row-1).right+18
                pygame.draw.line(self.canvas, (159,125,55), (x,y),(xx,y), 1)
                self.draw_hat(hat,x,y+1,w*1.1,w*.77)
                self.text(f"H{hat.row+1}", (x,y+11), 12, INK, True, "center")
            else:
                rect = self.cell_rect(hat.row,hat.col)
                x = rect.centerx
                y = rect.top+4 if hat.status == ATTACHED else rect.bottom-4
                if self.state.reason=="double" and hat.id in self.state.captured:
                    x += w*.25*(-1 if hat.id==self.state.captured[0] else 1)
                self.draw_hat(hat,x,y,w*1.07,w*.74)
        pygame.draw.rect(self.canvas, (247,251,253), (b.x+10,b.y+10,278,34), border_radius=6)
        self.text(f"Base {n}  ·  {len(self.game.cells)} cells  ·  Turn {self.state.turn+1}", (b.x+20,b.y+19), 13, TEAL, True)
        self.text("GREEN  Legal move      GOLD  Free hat target      GRAY  Blocked", (b.centerx,b.bottom-20), 14, (31,60,44), True, "center")
        pygame.draw.rect(self.canvas, LINE, b, 1, border_radius=5)

    def draw_hat_tray(self):
        self.panel(pygame.Rect(22, 772, 982,106))
        self.text("HATS", (39,787), 15, INK, True)
        self.text(f"{sum(h.status == FREE for h in self.state.hats)} FREE", (40,814), 12, MUTED)
        for i,h in enumerate(self.state.hats):
            card = pygame.Rect(151+i*280, 784, 266,82)
            tint = (250,244,218) if h.status == FREE else (255,239,222) if h.owner == HUMAN else (250,230,238)
            pygame.draw.rect(self.canvas,tint,card,border_radius=8)
            self.draw_hat(h, card.x+43, card.bottom-11, 64,44)
            self.text(f"Hat {h.id}  ·  {h.status.upper()}", (card.x+84,card.y+16), 15, INK, True)
            desc = ("Outside "+h.side+", " if h.side else "")+f"height {h.row+1}" if h.status==FREE else ("You" if h.owner==HUMAN else "AI")+(" · in reserve" if h.status==REST else f" · height {h.row+1}")
            self.fit_text(desc,(card.x+84,card.y+44), 174,13,MUTED)

    # ---------- Right control panel ----------
    def status_text(self):
        if self.game.is_terminal(self.state):
            reason = {"three":"all three hats","double":"two FREE hats at once","height":"highest brick"}[self.state.reason]
            winner = "Draw" if not self.state.winner else "You win" if self.state.winner==HUMAN else "AI wins"
            return winner+" — "+reason
        if self.error:
            return self.error
        if self.busy: return "AI is evaluating legal actions..."
        if self.comparing: return "Both searches are running..."
        if self.mode is not None: return f"Choose a green cell for hat {self.mode}."
        if not any(a.kind=="place" for a in self.legal): return "No brick move. REST or finish/pass."
        return "Choose a green cell on the pyramid."

    def cycle(self, name, values):
        current = getattr(self,name)
        setattr(self,name,values[(values.index(current)+1)%len(values)])
        self.compare_result = None

    def option_row(self, label, value, y, callback):
        self.text(label,(1038,y+8),14,MUTED)
        self.button((1170,y,191,30), value+"  >",callback,size=14)

    def draw_controls(self):
        self.panel(pygame.Rect(1018,82,360,182))
        self.text("Your move", (1038,97),18,INK,True)
        terminal=self.game.is_terminal(self.state)
        color = (226,246,225) if terminal and self.state.winner==HUMAN else (250,226,234) if terminal and self.state.winner==AI else (231,243,247)
        pygame.draw.rect(self.canvas,color,(1034,126,328,32),border_radius=6)
        self.fit_text(self.status_text(),(1043,134),310,14,TEAL,True)
        if self.human_ready():
            actions=[]
            if any(a.kind=="place" for a in self.legal):
                actions.append(("Place brick",lambda:self.select_mode(None),self.mode is None))
            actions += [(f"REST hat {a.hat}",lambda a=a:self.perform(a),False) for a in self.legal if a.kind=="rest"]
            for id in sorted({a.hat for a in self.legal if a.kind=="return"}):
                actions.append((f"Return hat {id}", lambda id=id:self.select_mode(id), self.mode==id))
            for i,(label,cb,active) in enumerate(actions):
                self.button((1034+(i%2)*166,165+(i//2)*35,161,30),label,cb,active=active,size=13)
            for a in self.legal:
                if a.kind in ("pass","finish"):
                    self.button((1034,231,327,26),a.label(),lambda a=a:self.perform(a),primary=True,size=13)
            if not any(a.kind in ("pass","finish") for a in self.legal):
                self.text("Tab: select cell  ·  Enter: place", (1038,235),12,MUTED)
        else:
            self.text("N: new game    Esc: quit", (1038,177),14,MUTED)

        self.panel(pygame.Rect(1018,274,360,284))
        self.text("Settings", (1038,288),18,INK,True)
        self.text("Click to cycle", (1360,293),12,MUTED,anchor="topright")
        self.option_row("Pyramid base",str(self.size),315,lambda:self.cycle("size",[13,17,18,19,20]))
        self.option_row("AI algorithm",AGENT_LABELS[self.algorithm],350,lambda:self.cycle("algorithm",list(AGENT_LABELS)))
        self.option_row("Search depth","Full" if self.depth is None else str(self.depth),385,lambda:self.cycle("depth",[2,3,4,None]))
        self.option_row("Evaluation","Linear model" if self.eval_kind=="learned" else "Heuristic",420,lambda:self.cycle("eval_kind",["heuristic","learned"]) if self.model else None)
        for label,flag,y in (("At least one own-color support","own_support",456),("Two FREE hats = instant win","double_win",481)):
            rect=pygame.Rect(1035,y,326,23)
            pygame.draw.rect(self.canvas, TEAL if getattr(self,flag) else (245,248,249), (1038,y+1,20,20),border_radius=4)
            pygame.draw.rect(self.canvas,LINE,(1038,y+1,20,20),1,border_radius=4)
            if getattr(self,flag):
                pygame.draw.lines(self.canvas,PANEL,False,[(1042,y+11),(1047,y+16),(1054,y+6)],2)
            self.text(label,(1066,y+3),13,INK)
            self.buttons.append((rect,lambda flag=flag:setattr(self,flag,not getattr(self,flag))))
        self.button((1034,515,327,32),"NEW GAME",self.new_game,primary=True)
        self.panel(pygame.Rect(1018,568,360,206))
        self.text("Search statistics", (1038,581),18,INK,True)
        s=self.last_stats
        detail="No AI move yet" if s is None else f"{AGENT_LABELS[self.last_algorithm]}  ·  depth {s.depth if s.depth is not None else 'full'}"+("  ·  fallback" if s.fallback else "")
        self.fit_text(detail,(1038,606),316,13,MUTED)
        vals=[("Nodes",f"{s.nodes:,}" if s else "—"),("Cutoffs",f"{s.cutoffs:,}" if s else "—"),("Time (ms)",f"{s.elapsed_ms:.1f}" if s else "—"),("Value",f"{s.value:.3f}" if s and s.value is not None else "—")]
        for i,(label,val) in enumerate(vals):
            x=1036+(i%2)*165; y=628+(i//2)*36
            pygame.draw.rect(self.canvas,(239,245,247),(x,y,158,32),border_radius=5)
            self.text(label,(x+7,y+8),12,MUTED)
            self.text(val,(x+151,y+8),14,INK,True,"topright")
        self.button((1034,705,327,29),"COMPARE MINIMAX / ALPHA-BETA",lambda:self._launch(True),
                    enabled=not self.busy and not self.comparing and not terminal,size=12)
        if self.comparing:
            self.text("Working — the board remains responsive", (1038,743),12,MUTED)
        elif self.eval_kind=="learned" and self.model and (self.game.size!=self.model["size"] or not self.game.own_support or not self.game.double_win):
            self.text("Linear model was trained on default rules.", (1038,743),12,MUTED)
        else:
            self.text("Full search UI budget: 200,000 nodes", (1038,743),12,MUTED)

        self.panel(pygame.Rect(1018,784,360,94))
        self.text("Recent moves", (1038,796),15,INK,True)
        for i,line in enumerate(self.history[:2]):
            self.fit_text(line,(1038,822+i*20),316,12,MUTED)
        if not self.history:
            self.text("No moves yet", (1038,824),12,MUTED)

    def draw_compare(self):
        if self.compare_result is None: return
        # The modal captures all clicks until closed.
        self.buttons.clear()
        shade=pygame.Surface((W,H),pygame.SRCALPHA);shade.fill((12,35,48,125));self.canvas.blit(shade,(0,0))
        box=pygame.Rect(370,228,660,420);self.panel(box)
        self.text("Same position, same search depth", (394,250),25,INK,True)
        self.text("Minimax vs Alpha-Beta", (394,288),16,MUTED)
        a,b=self.compare_result
        for i,(name,s) in enumerate((("Minimax",a),("Alpha-Beta",b))):
            y=337+i*102
            self.text(name,(395,y),19,INK,True)
            self.text(f"{s.nodes:,} nodes  |  {s.cutoffs:,} cutoffs  |  {s.elapsed_ms:.1f} ms",(395,y+27),15,MUTED)
            length=max(1,int(580*s.nodes/max(1,a.nodes,b.nodes)))
            pygame.draw.rect(self.canvas,(229,237,240),(395,y+54,580,14),border_radius=4)
            pygame.draw.rect(self.canvas,(87,122,149) if i==0 else GREEN,(395,y+54,length,14),border_radius=4)
        match=a.completed and b.completed and abs(a.value-b.value)<1e-9
        desc=f"Same optimal value: {a.value:.3f}" if match else "Node limit reached in at least one search." if not(a.completed and b.completed) else "Values differ."
        self.text(desc,(395,548),16,TEAL,True)
        self.button((395,588,610,35),"CLOSE",lambda:setattr(self,"compare_result",None),primary=True)

    def logical_mouse(self, pos):
        ww,wh=self.window.get_size()
        scale=min(ww/W,wh/H);offset=((ww-W*scale)/2,(wh-H*scale)/2)
        return ((pos[0]-offset[0])/scale,(pos[1]-offset[1])/scale)

    def draw(self):
        self.mouse=self.logical_mouse(pygame.mouse.get_pos())
        self.buttons=[]
        self.canvas.fill(BG)
        self.draw_header();self.draw_scoreboard();self.draw_board();self.draw_hat_tray();self.draw_controls();self.draw_compare()

    def present(self):
        ww,wh=self.window.get_size();s=min(ww/W,wh/H)
        dims=(max(1,round(W*s)),max(1,round(H*s)))
        self.window.fill((26,45,57))
        self.window.blit(pygame.transform.smoothscale(self.canvas,dims),((ww-dims[0])//2,(wh-dims[1])//2))
        pygame.display.flip()

    def handle_event(self,event):
        if event.type==pygame.QUIT:
            self.running=False
        elif event.type==pygame.KEYDOWN:
            if event.key==pygame.K_ESCAPE:
                if self.compare_result is not None: self.compare_result=None
                else: self.running=False
            elif event.key==pygame.K_n:
                self.new_game()
            elif self.compare_result is None and self.human_ready():
                moves=self.cell_moves()
                if event.key==pygame.K_TAB and moves:
                    self.selected=moves[(moves.index(self.selected)+1)%len(moves)] if self.selected in moves else moves[0]
                elif event.key==pygame.K_RETURN and self.selected in moves:
                    self.perform(self.selected)
        elif event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            point=self.logical_mouse(event.pos)
            for rect,callback in reversed(self.buttons):
                if rect.collidepoint(point):
                    callback()
                    break

    def run(self):
        try:
            while self.running:
                for event in pygame.event.get(): self.handle_event(event)
                self.update_jobs();self.draw();self.present();self.clock.tick(40)
        finally:
            self.cancel.set()
            pygame.quit()


if __name__=="__main__":
    App().run()
