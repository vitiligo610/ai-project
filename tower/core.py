"""Core of the control tower: instance loader, corridors, cost model and the two API functions the
project handout asks for:

    plan(start, goals, ...)  -> route  (our OEL A* planner, own heuristic, one-way + rush + drift twists)
    cost(a, b, ...)          -> travel cost between two cells (own Dijkstra on the same OEL cost model)

Everything is read from the instructor instance (oel_instance.make_instance + make_project_extension),
so a parameter changed at the viva (fleet size, lambda, slip, ...) only needs `--set key=value`.
"""
from __future__ import annotations
import copy, heapq, itertools
import numpy as np

import oel_instance as oi
from members import CMS_IDS, stamp
from delivery.world import World, RUSH_PEAK, RUSH_PERIOD, PARKED, turn_cost
from delivery.search import DeliveryProblem, astar
from delivery.heuristics import _dijkstra_cells, _mst

INF = float("inf")
CORRIDORS = ["north", "east", "south", "west"]          # index used by the instance's road_closure target
PEAK_SLOT_PHASE, OFF_SLOT_PHASE = 2, 0                   # representative phases of the two cost maps


# ------------------------------------------------------------------ instance
def load_instance(overrides=None):
    """OEL instance + project extension (instructor script), with optional viva overrides."""
    oel, grid = oi.make_instance(CMS_IDS)
    ext = oi.make_project_extension(CMS_IDS)
    ov = dict(overrides or {})
    for k, v in ov.items():
        if k in oel: oel[k] = v
        elif k in ext: ext[k] = v
        else: raise KeyError(f"unknown instance parameter {k!r}")
    fleet = int(ext["fleet_size"])
    caps = [list(c) for c in ext["vehicle_capabilities"]][:fleet]
    while len(caps) < fleet:                                  # extra vehicles (viva change) are standard vans
        caps.append(["standard"])
    for cl in ext["special_parcel_classes"]:                  # every special class needs at least one vehicle
        if not any(cl in c for c in caps): caps[-1].append(cl)
    ext["vehicle_capabilities"] = caps
    ext["fleet_size"] = fleet
    return oel, ext, grid


def parse_overrides(items):
    """'--set key=value' strings -> dict with int/float/json values."""
    import json
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try: out[k] = json.loads(v)
        except Exception: out[k] = v
    return out


class City:
    """The delivery city plus the project settings."""

    def __init__(self, overrides=None):
        self.oel, self.ext, self.grid = load_instance(overrides)
        ov = overrides or {}
        self.w = World(slip=self.oel["slip_probability"] if "slip_probability" in ov else None)
        if "slip_probability" in ov: self.w.slip = float(ov["slip_probability"])
        self.n = self.w.n
        self.N = self.n * self.n
        self.depot = self.w.start_id
        self.fleet = self.ext["fleet_size"]
        self.cap = int(self.ext["vehicle_capacity"])
        self.caps = self.ext["vehicle_capabilities"]
        self.H = int(self.ext["horizon_slots"])
        self.W = int(self.ext["time_window_width_slots"])
        self.bays = int(self.ext["charging_bays"])
        self.lam = float(self.ext["risk_lambda"])
        self.extra_causes = list(self.ext["bn_extra_causes"])
        self.events = list(self.ext["disruptions"])
        self.free = [int(i) for i in np.flatnonzero(self.w.free_flat)]
        self.corr = self._corridors()
        self.slot_len = None

    def _corridors(self):
        n = self.n; c0 = (n - 1) / 2
        corr = np.full(self.N, -1, dtype=np.int8)
        for r in range(n):
            for c in range(n):
                if self.grid[r, c] < 0: continue
                dr, dc = r - c0, c - c0
                if abs(dr) >= abs(dc): corr[r * n + c] = 0 if dr < 0 else 2
                else: corr[r * n + c] = 1 if dc > 0 else 3
        return corr

    def rc(self, cid): return divmod(int(cid), self.n)
    def cid(self, r, c): return int(r) * self.n + int(c)
    def phase_of(self, slot): return int(slot) % RUSH_PERIOD
    def is_peak(self, slot): return self.phase_of(slot) in RUSH_PEAK

    def road_cells(self, corridor):
        """Cells of `road` terrain in one corridor (these are closed by a road_closure event)."""
        code = oi.TERRAINS.index("road")
        return frozenset(int(i) for i in np.flatnonzero((self.corr == corridor) & (self.grid.ravel() == code)))

    def closure_cells(self, corridor, lo=5, width=2):
        """A road segment: the road cells of the corridor whose city-centre distance lies in [lo, lo+width).
        (Closing every road cell of a corridor would cut off 30-100 % of the city because the roads are one-way.)"""
        n = self.n; c0 = (n - 1) / 2
        return frozenset(x for x in self.road_cells(corridor) if lo <= abs(x // n - c0) + abs(x % n - c0) < lo + width)

    def describe(self):
        d = self.w.describe(); d.update({k: self.ext[k] for k in ("fleet_size", "vehicle_capacity", "parcels_per_day",
                                         "stress_test_parcels", "horizon_slots", "charging_bays", "risk_lambda")})
        return d


# ------------------------------------------------------------------ cost model
class CostModel:
    """Travel costs on the OEL cost model (terrain, one-way streets, rush hour, Drift turn costs).

    closed : cells that cannot be entered (road_closure disruption)
    risk   : optional array, per-cell multiplier (1 + lambda * P(delay)) for risk-aware planning
    """

    def __init__(self, city: City, closed=frozenset(), risk=None):
        self.city, self.closed = city, frozenset(closed)
        self.risk = None if risk is None else np.asarray(risk, dtype=float)
        self._maps, self._dist = {}, {}
        self.moves = self._filtered_moves()

    def _filtered_moves(self):
        w = self.city.w
        if not self.closed: return w.moves
        cl = self.closed
        return [[(d, v) for d, v in mv if v not in cl] for mv in w.moves]

    def cost_map(self, slot):
        """Entering cost of every cell in a slot (list, inf = blocked/closed)."""
        key = self.city.phase_of(slot) in RUSH_PEAK
        if key not in self._maps:
            ph = PEAK_SLOT_PHASE if key else OFF_SLOT_PHASE
            arr = np.array(self.city.w.cost_phase[ph], dtype=float)
            if self.risk is not None: arr = arr * self.risk
            for c in self.closed: arr[c] = INF
            self._maps[key] = arr.tolist()
        return self._maps[key]

    def dist_from(self, src, slot=0):
        """Cheapest cost src -> every cell, start from rest (heading PARKED), minimum over arrival headings.
        Dijkstra on (cell, heading) states because the Drift rule charges for turning."""
        key = (int(src), self.city.phase_of(slot) in RUSH_PEAK)
        if key in self._dist: return self._dist[key]
        cm, mv, N = self.cost_map(slot), self.moves, self.city.N
        use_drift = self.city.w.use_drift
        dist = [INF] * (N * 5)
        s0 = src * 5 + PARKED
        dist[s0] = 0.0
        pq = [(0.0, s0)]
        pop, push = heapq.heappop, heapq.heappush
        while pq:
            d, s = pop(pq)
            if d > dist[s]: continue
            u, h = divmod(s, 5)
            for dd, v in mv[u]:
                nd = d + cm[v] + (turn_cost(h, dd, use_drift) if h != dd else 0.0)
                t = v * 5 + dd
                if nd < dist[t]:
                    dist[t] = nd; push(pq, (nd, t))
        best = np.min(np.array(dist, dtype=float).reshape(N, 5), axis=1)
        self._dist[key] = best
        return best

    def cost(self, a, b, slot=0):
        """cost(a, b): cheapest travel cost between two cells (ids) in a slot."""
        return float(self.dist_from(a, slot)[b])

    def matrix(self, cells, slot=0):
        cells = list(cells)
        return np.array([[self.cost(a, b, slot) if a != b else 0.0 for b in cells] for a in cells])


def held_karp(D, start=0, round_trip=True):
    """Exact shortest visiting order over D[0..k] (index 0 = depot). Returns (cost, order of 1..k)."""
    k = len(D) - 1
    if k == 0: return 0.0, []
    full = (1 << k) - 1
    dp = {}
    for j in range(k): dp[(1 << j, j)] = (D[0][j + 1], -1)
    for mask in range(1, full + 1):
        for j in range(k):
            if not (mask >> j) & 1 or (mask, j) not in dp: continue
            cur = dp[(mask, j)][0]
            for t in range(k):
                if (mask >> t) & 1: continue
                nm = mask | (1 << t); c = cur + D[j + 1][t + 1]
                if (nm, t) not in dp or c < dp[(nm, t)][0]: dp[(nm, t)] = (c, j)
    best, last = INF, -1
    for j in range(k):
        c = dp[(full, j)][0] + (D[j + 1][0] if round_trip else 0.0)
        if c < best: best, last = c, j
    order, mask, j = [], full, last
    while j != -1:
        order.append(j); pj = dp[(mask, j)][1]; mask ^= (1 << j); j = pj
    return best, order[::-1]


# ------------------------------------------------------------------ OEL planner (A*, own heuristic)
class _GoalHeuristic:
    """Own admissible heuristic of the OEL (nearest goal + MST of the rest) built for any goal set.
    Distance fields are cached per goal cell because many trips share them."""
    _cache = {}

    def __init__(self, w, goals):
        self.w, self.goals = w, list(goals)
        k = self.k = len(goals)
        key_to = lambda c: ("to", w.n, c)
        key_from = lambda c: ("from", w.n, c)
        for c in goals:
            if key_to(c) not in self._cache: self._cache[key_to(c)] = _dijkstra_cells(w, c, reverse=True)
            if key_from(c) not in self._cache: self._cache[key_from(c)] = _dijkstra_cells(w, c, reverse=False)
        self.to_goal = [self._cache[key_to(c)] for c in goals]
        D = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                if i != j: D[i, j] = min(self.to_goal[j][goals[i]], self.to_goal[i][goals[j]])
        self.mst = {}
        for m in range(1 << k):
            und = [i for i in range(k) if not (m >> i) & 1]
            self.mst[m] = _mst(D, und)
        self.und = {m: [i for i in range(k) if not (m >> i) & 1] for m in range(1 << k)}

    def __call__(self, s):
        und = self.und[s[1]]
        if not und: return 0.0
        return min(self.to_goal[i][s[0]] for i in und) + self.mst[s[1]]


class PlanResult:
    def __init__(self, cost, cells, order, expanded, ok=True, end_heading=PARKED):
        self.cost, self.cells, self.order, self.expanded, self.ok, self.end_heading = cost, cells, order, expanded, ok, end_heading


def _view(city: City, cm: CostModel, goals, slot):
    """A copy of the OEL world whose costs are the cost model's cost map of the slot (constant in time) and
    whose stops are `goals`; arrays that do not change are shared, not copied."""
    v = copy.copy(city.w)
    cmap = cm.cost_map(slot)
    v.cost_phase = [cmap] * RUSH_PERIOD
    v.moves = cm.moves
    v.stop_ids = list(goals)
    v.stops = [city.rc(g) for g in goals]
    v.stop_index = {c: i for i, c in enumerate(goals)}
    v.full_mask = (1 << len(goals)) - 1
    return v


def plan(start, goals, city: City, cm: CostModel | None = None, slot=0, heading=PARKED, joint_limit=3):
    """plan(start, goals): route visiting every goal cell (no return), found with the OEL A*.

    <= joint_limit goals: joint A* over (cell, delivered mask, heading) with the OEL heuristic.
    more goals: visiting order by an exact dynamic programme over cost(), every leg then planned by A*."""
    cm = cm or CostModel(city)
    goals = [int(g) for g in goals if int(g) != int(start)]
    ph = city.phase_of(slot)
    if not goals: return PlanResult(0.0, [int(start)], [], 0, True, heading)
    if len(goals) <= joint_limit:
        view = _view(city, cm, goals, slot)
        h = _GoalHeuristic(view, goals)
        p = DeliveryProblem(view, goal_mask=view.full_mask, start_state=(int(start), 0, ph, heading))
        r = astar(p, h)
        if not r.ok: return PlanResult(INF, [int(start)], [], r.expanded, False)
        cells = [int(start)] + [s[0] for s in r.states[1:]]
        order = []
        for c in cells:
            if c in goals and c not in order: order.append(c)
        return PlanResult(r.cost, cells, order, r.expanded, True, r.states[-1][3])
    pts = [int(start)] + goals
    D = cm.matrix(pts, slot)
    _, idx = held_karp(D, round_trip=False)
    order_goals = [goals[i] for i in idx]
    cells, total, exp, cur, hd = [int(start)], 0.0, 0, int(start), heading
    for g in order_goals:
        view = _view(city, cm, [g], slot)
        h = _GoalHeuristic(view, [g])
        p = DeliveryProblem(view, goal_mask=1, start_state=(cur, 0, ph, hd))
        r = astar(p, h)
        if not r.ok: return PlanResult(INF, cells, order_goals, exp, False)
        cells += [s[0] for s in r.states[1:]]
        total += r.cost; exp += r.expanded; cur = g; hd = r.states[-1][3]
    return PlanResult(total, cells, order_goals, exp, True, hd)


def tour_order(city, cm, depot, cells, slot):
    """Best visiting order of `cells` from the depot (exact DP on cost()), round trip."""
    D = cm.matrix([depot] + list(cells), slot)
    c, idx = held_karp(D, round_trip=True)
    return c, [cells[i] for i in idx]


def path_cost(city, cm, cells, slot=0, heading=PARKED):
    """Cost of an explicit cell path in the cost model of a slot (terrain, rush hour, risk multiplier and Drift turn costs)."""
    cmap = cm.cost_map(slot); total, h = 0.0, heading
    for u, v in zip(cells, cells[1:]):
        d = next((dd for dd, x in cm.moves[u] if x == v), None)
        if d is None: return INF
        total += cmap[v] + (turn_cost(h, d, city.w.use_drift) if h != d and h != PARKED else 0.0)
        h = d
    return total
