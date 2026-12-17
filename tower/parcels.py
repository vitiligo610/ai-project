"""Parcel instances (daily 47 / stress 139) generated from the instance seed.

Destinations are random free cells that the depot can reach AND return from (one-way streets make some cells
dead ends).  The first five parcels are the five OEL stops.  To make sure an instance is *solvable* (so a failed
search means "the solver is weak", not "the instance is impossible") a feasible schedule is planted first:
neighbouring destinations are grouped into trips, trips are given (vehicle, slot) positions that respect every
constraint, and time windows are drawn so that they contain the planted slot.  The solver never sees the plant.
"""
from __future__ import annotations
import random
from dataclasses import dataclass, field
import numpy as np

from .core import City, CostModel, INF
from delivery.world import RUSH_PEAK

SLOT_LEN = 220.0          # cost units that one slot lasts (calibrated, see report section on calibration)
HAZMAT_BANNED_PHASES = RUSH_PEAK    # twist rule (f): hazmat may not be driven in rush-hour slots


@dataclass
class Parcel:
    pid: int
    cell: int
    kind: str = "standard"           # standard | fragile | hazmat
    e: int = 0                       # first slot of the delivery window; window = e .. e+W-1
    wid: int = 3


@dataclass
class ParcelSet:
    parcels: list
    depot: int
    planted: dict = field(default_factory=dict)       # pid -> (vehicle, slot)   (hidden from the solver)
    name: str = ""
    attempts: int = 1

    def __len__(self): return len(self.parcels)


def eligible_cells(city: City, cm: CostModel):
    d0 = cm.dist_from(city.depot, 0)
    out = []
    for c in city.free:
        if c == city.depot or not np.isfinite(d0[c]): continue
        if np.isfinite(cm.cost(c, city.depot, 0)) and d0[c] + cm.cost(c, city.depot, 0) <= SLOT_LEN * 0.8:
            out.append(c)
    return out


def tour_cost_insertion(D, idx):
    """Cheapest-insertion round-trip cost over matrix D (row/col 0 = depot) for parcel indices idx (1-based)."""
    if not idx: return 0.0, []
    tour = [0, idx[0], 0]
    for p in idx[1:]:
        best, pos = INF, 1
        for i in range(len(tour) - 1):
            a, b = tour[i], tour[i + 1]
            inc = D[a][p] + D[p][b] - D[a][b]
            if inc < best: best, pos = inc, i + 1
        tour.insert(pos, p)
    c = sum(D[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
    return c, tour[1:-1]


def make_parcels(city: City, n, seed, name="", cm: CostModel | None = None, plant=True, stops_first=True):
    """Retry (new random clusters) until the planted schedule is valid: every trip fits its slot."""
    cm = cm or CostModel(city)
    for attempt in range(60):
        ps = _make_once(city, n, seed, name, cm, stops_first, attempt)
        trips = {}
        for pid, vs in ps.planted.items(): trips.setdefault(vs, []).append(ps.parcels[pid].cell)
        if all(len(g) <= city.cap and tour_ok(cm, city, g, s) for (v, s), g in trips.items()):
            ps.attempts = attempt + 1
            return ps
    raise RuntimeError("could not plant a feasible schedule; slot length too short for this instance")


def _make_once(city, n, seed, name, cm, stops_first, attempt):
    rng = random.Random(f"{seed}-{n}-{attempt}")
    cells = eligible_cells(city, cm)
    rc = {c: city.rc(c) for c in cells}
    H, W, cap, bays = city.H, city.W, city.cap, city.bays
    stops = [s for s in city.w.stop_ids if s in rc] if stops_first else []
    # --- trips: clusters of neighbouring destinations, seeded by the OEL stops first
    free_cells = set(cells)
    chosen = []
    ntrips_target = max(1, -(-n // (cap - 1)))
    ntrips_target = min(ntrips_target, H * bays)
    sizes = _split(n, ntrips_target, cap, rng)
    groups = []
    seeds = list(stops)
    for k, sz in enumerate(sizes):
        if k < len(seeds): center = seeds[k]
        else:
            avail = sorted(free_cells)
            center = rng.choice(avail) if avail else rng.choice(cells)
        near = sorted(free_cells, key=lambda c: (abs(rc[c][0] - rc[center][0]) + abs(rc[c][1] - rc[center][1]), rng.random()))
        grp = [center] if center in free_cells else []
        for c in near:
            if len(grp) >= sz: break
            if c not in grp: grp.append(c)
        for c in grp: free_cells.discard(c)
        groups.append(grp)
        if len(free_cells) < 3: free_cells = set(cells) - set(sum(groups, []))
    # --- planted positions: 2 vehicles per slot, at most one trip per (vehicle, slot)
    positions = _positions(city, ntrips_target, rng)
    parcels, planted, pid = [], {}, 0
    hazmat_ok_vehicles = [v for v, c in enumerate(city.caps) if "hazmat" in c]
    frag_ok = [v for v, c in enumerate(city.caps) if "fragile" in c]
    # assign bigger groups to non-peak slots only if they contain hazmat (done below), others anywhere
    order = list(range(len(groups)))
    rng.shuffle(order)
    pos_used = {}
    for gi in order:
        grp = groups[gi]
        choice = None
        for pj, (v, s) in enumerate(positions):
            if pj in pos_used: continue
            # tour must fit the slot at that slot's cost map
            ph = city.phase_of(s)
            if tour_ok(cm, city, grp, s): choice = pj; break
        if choice is None:
            choice = next(pj for pj in range(len(positions)) if pj not in pos_used)
        pos_used[choice] = gi
        v, s = positions[choice]
        peak = city.phase_of(s) in HAZMAT_BANNED_PHASES
        for c in grp:
            kind = "standard"
            if v in hazmat_ok_vehicles or v in frag_ok:
                r = rng.random()
                if r < 0.30 and v in frag_ok: kind = "fragile"
                elif r < 0.50 and v in hazmat_ok_vehicles and not peak: kind = "hazmat"
            e = min(max(0, s - rng.randrange(W)), max(0, H - W))
            parcels.append(Parcel(pid, c, kind, e, W)); planted[pid] = (v, s); pid += 1
    # the five OEL stops come first in the list
    parcels.sort(key=lambda p: (p.cell not in stops, stops.index(p.cell) if p.cell in stops else 0, p.pid))
    remap = {}
    for i, p in enumerate(parcels): remap[p.pid] = i; p.pid = i
    planted = {remap[k]: v for k, v in planted.items()}
    return ParcelSet(parcels, city.depot, planted, name or f"{n} parcels")


def _split(n, k, cap, rng):
    base = [n // k] * k
    for i in range(n - sum(base)): base[i] += 1
    return [min(cap, b) if sum(base) <= cap * k else b for b in base]


def _positions(city: City, k, rng):
    pos = []
    for s in range(city.H):
        vs = list(range(city.fleet)); rng.shuffle(vs)
        # vehicle 1 (the only one with fragile/hazmat) is favoured: first in most slots
        if rng.random() < 0.75 and 1 in vs: vs.remove(1); vs.insert(0, 1)
        for v in vs[:city.bays]: pos.append((v, s))
    rng.shuffle(pos)
    # keep earliest positions only if fewer trips than positions: prefer spreading over the day
    pos = pos[:max(k, 0)] if k < len(pos) else pos
    return pos


def tour_ok(cm, city, grp, slot, L=None):
    L = L or SLOT_LEN
    pts = [city.depot] + list(grp)
    D = cm.matrix(pts, slot)
    c, _ = tour_cost_insertion(D, list(range(1, len(pts))))
    return c <= L
