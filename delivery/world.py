"""Part A: world model.

Builds the grid city from the instructor instance and adds the twists:

* Twist 1  one-way streets          -> changes the *transition model* (legal moves)
* Twist 2  rush-hour costs          -> changes the *cost function* and puts time in the state
* Twist 3  DRIFT RULE (ours)        -> heading inertia: the van has a heading that is part of
                                       the state; turning costs extra, a U-turn is very costly,
                                       and a slip *skids* the van sideways.

Directions are indexed 0=N, 1=E, 2=S, 3=W. Heading 4 means "parked at the depot".
A search state is the tuple (cell_id, delivered_mask, t_phase, heading).
"""
from __future__ import annotations
import hashlib, time
from collections import deque
import numpy as np

import oel_instance as oi
from members import CMS_IDS

DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # N, E, S, W
DIR_NAME = ["N", "E", "S", "W"]
PARKED = 4

RUSH_PERIOD = 12                                    # time phases per cycle
RUSH_PEAK = frozenset({2, 3, 4, 8, 9, 10})          # congested phases
RUSH_MULT = {"road": 2.0, "grass": 1.5, "mud": 1.0, "ford": 1.0}  # peak multipliers (>= 1)

TURN90 = 1.0     # braking cost of a 90 degree turn (Drift rule)
UTURN = 5.0      # three-point-turn cost (Drift rule)
STAY_COST = 1.0  # wheel-spin cost when a skid is blocked


def turn_cost(h_old: int, d_new: int, drift: bool = True) -> float:
    """Extra cost of changing heading (0 when parked, straight, or Drift rule disabled)."""
    if not drift or h_old == PARKED or h_old == d_new:
        return 0.0
    return UTURN if (h_old + 2) % 4 == d_new else TURN90


class World:
    """The delivery city.

    Parameters can be overridden for the live viva change (slip, stops, twist flags).
    """

    def __init__(self, cms_ids=None, *, slip=None, stops=None, one_way=True, rush=True,
                 drift=True, one_way_fraction=0.25):
        self.cms_ids = list(cms_ids or CMS_IDS)
        self.inst, grid = oi.make_instance(self.cms_ids)
        self.grid = np.asarray(grid, dtype=np.int8)
        self.n = int(self.inst["grid_size"])
        self.start = tuple(self.inst["start"])
        self.stops = [tuple(s) for s in (stops or self.inst["delivery_stops"])]
        self.slip = float(self.inst["slip_probability"] if slip is None else slip)
        self.rival_depth = int(self.inst["adversary_search_depth"])
        self.rival_type = self.inst["adversary"]
        self.use_one_way, self.use_rush, self.use_drift = one_way, rush, drift
        self.terrain_cost = dict(self.inst["terrain_cost"])
        self._seed = int(hashlib.sha256(("W|" + "|".join(sorted(c.strip().upper() for c in self.cms_ids))).encode()).hexdigest()[:16], 16)
        self._build_costs()
        self._build_one_way(one_way_fraction)
        self._build_moves()
        self.stop_ids = [self.cid(*s) for s in self.stops]
        self.stop_index = {c: i for i, c in enumerate(self.stop_ids)}
        self.start_id = self.cid(*self.start)
        self.full_mask = (1 << len(self.stops)) - 1

    # ---------- indexing ----------
    def cid(self, r, c): return r * self.n + c
    def rc(self, cid): return divmod(cid, self.n)

    # ---------- Part A: vectorised cost map ----------
    def _build_costs(self):
        g = self.grid
        lut = np.array([self.terrain_cost[t] for t in oi.TERRAINS], dtype=float)
        free = g >= 0
        base = np.where(free, lut[np.clip(g, 0, None)], np.inf)               # vectorised
        self.base = base                                                       # base cost map
        self.free_flat = free.ravel()
        # time-phase cost maps: base * rush multiplier (peak phases only)
        mult_lut = np.array([RUSH_MULT[t] for t in oi.TERRAINS], dtype=float)
        peak = np.where(free, mult_lut[np.clip(g, 0, None)], 1.0)
        phases = []
        for ph in range(RUSH_PERIOD):
            if self.use_rush and ph in RUSH_PEAK:
                phases.append((base * peak).ravel())
            else:
                phases.append(base.ravel().copy())
        self.cost_phase_np = np.stack(phases)                                  # (P, n*n)
        self.cost_phase = [row.tolist() for row in self.cost_phase_np]         # fast python lookup
        self.min_step_cost = float(base[free].min())

    @staticmethod
    def cost_map_loop(grid, lut, mult_lut, peak_phases, period):
        """Pure-Python reference implementation (used only for the Part A benchmark)."""
        n, m = len(grid), len(grid[0])
        out = []
        for ph in range(period):
            plane = [[0.0] * m for _ in range(n)]
            for r in range(n):
                row = grid[r]
                for c in range(m):
                    v = row[c]
                    if v < 0:
                        plane[r][c] = float("inf")
                    else:
                        plane[r][c] = lut[v] * (mult_lut[v] if ph in peak_phases else 1.0)
            out.append(plane)
        return out

    def benchmark_cost_map(self, size=None, repeats=5):
        """Speed-up of the vectorised cost map over nested Python loops (Part A)."""
        n = size or self.n
        rng = np.random.default_rng(1)
        g = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
        g[rng.random((n, n)) < 0.23] = -1
        lut_l = [self.terrain_cost[t] for t in oi.TERRAINS]
        mult_l = [RUSH_MULT[t] for t in oi.TERRAINS]
        lut = np.array(lut_l, dtype=float); mlut = np.array(mult_l, dtype=float)

        def vec():
            free = g >= 0
            base = np.where(free, lut[np.clip(g, 0, None)], np.inf)
            peak = np.where(free, mlut[np.clip(g, 0, None)], 1.0)
            return np.stack([(base * peak) if ph in RUSH_PEAK else base for ph in range(RUSH_PERIOD)])
        gl = g.tolist()
        def loop():
            return self.cost_map_loop(gl, lut_l, mult_l, RUSH_PEAK, RUSH_PERIOD)
        assert np.allclose(np.array(loop()), vec()), "vectorised and loop cost maps differ"
        def best(f):
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
            return min(ts)
        tv, tl = best(vec), best(loop)
        return {"size": n, "loop_s": tl, "numpy_s": tv, "speedup": tl / tv}

    # ---------- Twist 1: one-way streets ----------
    def _build_one_way(self, fraction):
        """Seeded one-way rows/columns; shrink the set until all stops stay mutually reachable."""
        n = self.n
        rng = np.random.default_rng(self._seed)
        self.row_dir = np.zeros(n, dtype=np.int8)   # +1 = east, -1 = west, 0 = two-way
        self.col_dir = np.zeros(n, dtype=np.int8)   # +1 = south, -1 = north, 0 = two-way
        if not self.use_one_way:
            return
        step = max(2, int(round(1 / fraction)))
        rphase, cphase = int(rng.integers(0, step)), int(rng.integers(0, step))
        rows = [r for r in range(n) if r % step == rphase]
        cols = [c for c in range(n) if c % step == cphase]
        rdirs = rng.choice([-1, 1], len(rows)); cdirs = rng.choice([-1, 1], len(cols))
        for r, d in zip(rows, rdirs): self.row_dir[r] = d
        for c, d in zip(cols, cdirs): self.col_dir[c] = d
        order = [("r", r) for r in rows] + [("c", c) for c in cols]
        rng.shuffle(order := list(order))
        while not self._strongly_connected_terminals():
            kind, idx = order.pop()
            (self.row_dir if kind == "r" else self.col_dir)[idx] = 0
            if not order:
                break

    def _legal(self, r, c, d):
        """Is the move from cell (r,c) in direction d legal (bounds, obstacle, one-way)?"""
        dr, dc = DIRS[d]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n) or self.grid[nr, nc] < 0:
            return None
        if d in (1, 3):                              # moving along row r
            rd = self.row_dir[r]
            if rd != 0 and rd != (1 if d == 1 else -1): return None
        else:                                        # moving along column c
            cd = self.col_dir[c]
            if cd != 0 and cd != (1 if d == 2 else -1): return None
        return nr, nc

    def _strongly_connected_terminals(self):
        terms = [self.start] + list(self.stops)
        for a in terms:
            seen = {a}; q = deque([a])
            while q:
                r, c = q.popleft()
                for d in range(4):
                    nxt = self._legal(r, c, d)
                    if nxt and nxt not in seen:
                        seen.add(nxt); q.append(nxt)
            if not all(t in seen for t in terms):
                return False
        return True

    def _build_moves(self):
        n = self.n
        self.moves = [[] for _ in range(n * n)]          # (dir, next_cid)
        self.moves_free = [[] for _ in range(n * n)]     # same but ignoring one-way (rival / relaxation)
        for r in range(n):
            for c in range(n):
                if self.grid[r, c] < 0: continue
                for d in range(4):
                    dr, dc = DIRS[d]; nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and self.grid[nr, nc] >= 0:
                        self.moves_free[r * n + c].append((d, nr * n + nc))
                    nxt = self._legal(r, c, d)
                    if nxt: self.moves[r * n + c].append((d, nxt[0] * n + nxt[1]))

    # ---------- transitions ----------
    def initial_state(self, mask=0, t=0, heading=PARKED, cell=None):
        return (self.start_id if cell is None else cell, mask, t % RUSH_PERIOD, heading)

    def move_cost(self, t_phase, h_old, d, ncid):
        return self.cost_phase[t_phase][ncid] + turn_cost(h_old, d, self.use_drift)

    def step_state(self, state, d, ncid):
        cid, mask, ph, h = state
        cost = self.move_cost(ph, h, d, ncid)
        si = self.stop_index.get(ncid)
        if si is not None: mask |= (1 << si)
        return (ncid, mask, (ph + 1) % RUSH_PERIOD, d), cost

    def describe(self):
        i = self.inst
        return {"instance_id": i["instance_id"], "grid": f"{self.n}x{self.n}", "start": self.start,
                "stops": self.stops, "rival": self.rival_type, "slip": self.slip,
                "rival_depth": self.rival_depth, "twists": i["twists"] + ["drift_rule (group twist)"],
                "one_way_rows": int((self.row_dir != 0).sum()), "one_way_cols": int((self.col_dir != 0).sum())}
