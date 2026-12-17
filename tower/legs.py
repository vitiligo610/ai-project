"""Leg-level rival game and route execution with slips (used by the integrated daily loop, Task 4).

LegGame: the 7 x 7 window game of Task 1 restricted to ONE delivery leg (van -> next goal).  Same ingredients as the
tour game of Task 1: Minimax/Alpha-Beta (written here from scratch), own evaluation with five features
(progress, lead, mobility, front-block, adjacency), the rival searching with its own simpler evaluation.
Executor: drives planned legs cell by cell with slips (skid, then replan), congestion, rain, roadworks, sensor outage
and the rival; returns the realised cost, the arrival times and the number of replans / interceptions.
"""
from __future__ import annotations
import random, math
import numpy as np

from .core import City, CostModel, plan, INF
from delivery.world import DIRS, PARKED, turn_cost, RUSH_PEAK
from delivery.heuristics import _dijkstra_cells

WINDOW = 3                       # 7 x 7 window (Chebyshev radius 3)
VAN_W = {"lead": 0.5, "mob": 1.0, "front": 8.0, "adj": 2.0, "trail": 6.0}
RIVAL_W = {"lead": 1.0, "mob": 0.0, "front": 4.0, "adj": 0.0, "trail": 0.0}
BIG = 10_000.0
_FIELDS = {}


def goal_field(w, goal):
    k = (w.n, goal)
    if k not in _FIELDS: _FIELDS[k] = _dijkstra_cells(w, goal, reverse=True)
    return _FIELDS[k]


class LegGame:
    def __init__(self, city: City, cm: CostModel, goal, forbidden=()):
        self.c, self.cm, self.goal, self.n = city, cm, goal, city.n
        self.dg = goal_field(city.w, goal)
        self.forbid = set(forbidden) | {city.depot, goal}
        self.nodes = 0
        self.trail = {}                  # recently visited cells -> recency weight (anti-cycling memory, as in Task 1)

    def md(self, a, b):
        n = self.n
        return abs(a // n - b // n) + abs(a % n - b % n)

    def evaluate(self, a, r, W):
        dg = self.dg
        if a == self.goal: return BIG
        lead = max(-16.0, min(16.0, dg[r] - dg[a]))
        mob = min(sum(1 for _, v in self.cm.moves[a] if v != r), 3)
        adj = self.md(a, r) == 1
        front = adj and dg[r] < dg[a]
        return (-dg[a] + W["lead"] * lead + W["mob"] * mob - W["front"] * float(front) - W["adj"] * float(adj)
                - W["trail"] * self.trail.get(a, 0.0))

    def van_moves(self, a, r):
        out = [(d, v) for d, v in self.cm.moves[a] if v != r]
        return out or [(None, a)]

    def rival_moves(self, a, r):
        out = [r] + [v for _, v in self.c.w.moves_free[r] if v != a and v not in self.forbid]
        return out

    def ab(self, a, r, depth, alpha, beta, van_turn, W):
        self.nodes += 1
        if depth == 0 or a == self.goal: return self.evaluate(a, r, W)
        if van_turn:
            v = -INF
            kids = sorted(self.van_moves(a, r), key=lambda m: -self.evaluate(m[1], r, W))
            for _, na in kids:
                v = max(v, self.ab(na, r, depth - 1, alpha, beta, False, W)); alpha = max(alpha, v)
                if alpha >= beta: break
            return v
        v = INF
        kids = sorted(self.rival_moves(a, r), key=lambda nr: self.evaluate(a, nr, W))
        for nr in kids:
            v = min(v, self.ab(a, nr, depth - 1, alpha, beta, True, W)); beta = min(beta, v)
            if alpha >= beta: break
        return v

    def van_move(self, a, r, depth=3):
        best, bv, alpha = None, -INF, -INF
        for d, na in sorted(self.van_moves(a, r), key=lambda m: -self.evaluate(m[1], r, VAN_W)):
            v = self.ab(na, r, depth - 1, alpha, INF, False, VAN_W); alpha = max(alpha, v)
            if v > bv + 1e-12: best, bv = (d, na), v
        return best

    def rival_move(self, a, r, depth=3):
        best, bv, beta = r, INF, INF
        for nr in sorted(self.rival_moves(a, r), key=lambda x: self.evaluate(a, x, RIVAL_W)):
            v = self.ab(a, nr, depth - 1, -INF, beta, True, RIVAL_W); beta = min(beta, v)
            if v < bv - 1e-12: best, bv = nr, v
        return best


class DayContext:
    """What happens on a day (sampled from the same generative process as the risk simulator)."""

    def __init__(self, city: City, day, seed=0):
        rng = random.Random(f"day-{seed}-{day}")
        self.day = day
        self.weather = int(rng.random() < 0.30)
        self.sensor = int(rng.random() < 0.10)
        self.roadworks = frozenset(k for k in range(4) if rng.random() < 0.18)
        self.rng_seed = f"exec-{seed}-{day}"


def p_congestion(rush, weather, roadworks):
    return min(0.12 + 0.38 * rush + 0.15 * weather + 0.20 * roadworks, 0.95)


class Executor:
    """Moves a van along planned legs, cell by cell."""

    def __init__(self, city: City, ctx: DayContext, rng: random.Random, closed=frozenset(), rival=True, game_depth=3):
        self.c, self.ctx, self.rng, self.closed = city, ctx, rng, frozenset(closed)
        self.rival_on, self.depth = rival, game_depth
        self.stats = dict(replans=0, slips=0, interceptions=0, game_moves=0, cost=0.0, rival_steps=0)
        self.cmap_cache = {}

    def cmap(self, peak):
        if peak not in self.cmap_cache:
            self.cmap_cache[peak] = np.array(self.c.w.cost_phase[2 if peak else 0], dtype=float)
        return self.cmap_cache[peak]

    def spawn_rival(self, a):
        n = self.c.n; ar, ac = divmod(a, n)
        cands = [x for x in self.c.free if 6 <= abs(x // n - ar) + abs(x % n - ac) <= 14 and x != self.c.depot]
        return self.rng.choice(cands) if cands else -1

    def drive_leg(self, a, goal, cm_plan: CostModel, slot, peak, cong, dest_corr, heading=PARKED, rival_moves=1, cm_true=None, rival=None):
        """Drive a -> goal. Returns (end_cell, heading, cost, ok, rival_cell). Planner = cm_plan (maybe risk-aware); the world is cm_true."""
        c, rng, st = self.c, self.rng, self.stats
        cm_true = cm_true or CostModel(c, closed=self.closed)
        slip = c.w.slip + (0.10 if self.ctx.weather else 0.0)
        cmap = self.cmap(peak)
        if rival is None: rival = self.spawn_rival(a) if self.rival_on else -1     # one rival per trip, it persists over the legs
        blocked_prev = False
        game = LegGame(c, cm_true, goal) if self.rival_on else None
        path, pi = [a], 0
        total, steps, w_ = 0.0, 0, c.w
        pc = cm_true.cost(a, goal, slot)
        cap = int(2 * pc + 30) if np.isfinite(pc) else 0          # give up a leg that takes far more than planned
        recent = []
        while a != goal and steps < cap:
            near = self.rival_on and rival >= 0 and max(abs(a // c.n - rival // c.n), abs(a % c.n - rival % c.n)) <= WINDOW
            need_plan = pi + 1 >= len(path) or path[pi] != a
            if near:
                mv = game.van_move(a, rival, self.depth); st["game_moves"] += 1
                d, nxt = mv if mv else (None, a)
                if nxt != path[pi + 1 if pi + 1 < len(path) else pi]: path = [a]; pi = 0
            else:
                if need_plan:
                    r = plan(a, [goal], c, cm_plan, slot=slot, heading=heading)
                    st["replans"] += 1
                    if not r.ok: return a, heading, total, False, rival
                    path, pi = r.cells, 0
                nxt = path[pi + 1]
                d = next((dd for dd, v in cm_true.moves[a] if v == nxt), None)
            # ---- execute with slip
            if nxt != a and rng.random() < slip:
                st["slips"] += 1
                perp = [((d if d is not None else 0) + k) % 4 for k in (1, 3)]
                dd = rng.choice(perp)
                rr, cc = divmod(a, c.n); dr, dc = DIRS[dd]; nr_, nc_ = rr + dr, cc + dc
                cand = nr_ * c.n + nc_ if 0 <= nr_ < c.n and 0 <= nc_ < c.n else -1
                if cand >= 0 and c.grid[nr_, nc_] >= 0 and cand not in self.closed and cand != rival: nxt, d = cand, dd
                else: nxt, d = a, None
                path = [a]; pi = 0
            elif nxt == rival: nxt, d = a, None
            if nxt == a:
                step = 2.0
            else:
                step = cmap[nxt] * (1.30 if cong else 1.0) * (1.08 if self.ctx.weather else 1.0)
                if c.corr[nxt] in self.ctx.roadworks: step *= 1.25
                if d is not None and heading != PARKED: step += turn_cost(heading, d, w_.use_drift) if heading != d else 0.0
                heading = d if d is not None else heading
            total += step; steps += 1
            recent.append(nxt); recent = recent[-12:]
            if game is not None: game.trail = {x: 1.0 - 0.07 * i for i, x in enumerate(reversed(recent))}
            if nxt == a: pass
            else:
                if path and pi + 1 < len(path) and path[pi + 1] == nxt: pi += 1
                else: path = [nxt]; pi = 0
            a = nxt
            # ---- rival moves (swarm: several moves per turn)
            if self.rival_on and rival >= 0:
                for _ in range(rival_moves if (steps % 3 != 0 or rival_moves > 1) else 0):
                    if max(abs(a // c.n - rival // c.n), abs(a % c.n - rival % c.n)) <= WINDOW:
                        rival = game.rival_move(a, rival, self.depth)
                    else:                                   # far: approach the van greedily
                        best = min(((game.md(v, a), v) for _, v in c.w.moves_free[rival] if v != a and v not in game.forbid), default=None)
                        if best and best[0] < game.md(rival, a): rival = best[1]
                    st["rival_steps"] += 1
                    blocked_now = game.md(a, rival) == 1 and game.dg[rival] < game.dg[a]   # rival adjacent and ahead
                    if blocked_now and not blocked_prev:                                    # one interception per episode
                        st["interceptions"] += 1; total += 4.0                              # forced wait / manoeuvre
                    blocked_prev = blocked_now
        st["cost"] += total
        return a, heading, total, a == goal, rival
