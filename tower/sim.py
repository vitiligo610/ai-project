"""Task 4 - the integrated control tower: daily loop with scheduling, risk-aware routing, vehicles that slip and meet the
rival, rescheduling on disruptions, and the C0 / C1 / C2 comparison.

  C0  OEL planner only : first-come dispatch (earliest deadline first, no schedule, no travel-time check), A* routes
  C1  + CSP            : the CSP schedule (backtracking + MRV + forward checking), A* routes
  C2  + risk-aware     : C1 and every route is planned with costs  c * (1 + lambda * P(delay | today's context))
Disruptions come from the instance (slot, type, target):
  road_closure      : the road cells of corridor `target` are closed from that slot on        -> reschedule (C1, C2)
  vehicle_breakdown : vehicle `target` is out for BREAKDOWN_SLOTS slots (assumption)           -> reschedule (C1, C2)
  rival_swarm       : in that slot the rival makes `target` moves per turn
"""
from __future__ import annotations
import copy, random, time
import numpy as np

from .core import City, CostModel, plan, tour_order, held_karp, INF
from .parcels import make_parcels, SLOT_LEN, ParcelSet, Parcel, HAZMAT_BANNED_PHASES
from .csp import ScheduleCSP
from .legs import Executor, DayContext, p_congestion
from .risk import RiskModel
from delivery.world import PARKED

KAPPA = 2.2                         # planning inflation: expected ratio realised / planned (slips cost detours)
SLOT_REAL = SLOT_LEN * KAPPA        # duration of one slot in realised cost units
BREAKDOWN_SLOTS = 3
EXTRA_SLOTS = 6                     # slots after the horizon in which unfinished parcels may still be served (late)


class Mats:
    """Cost matrices (off-peak and peak) over depot + all parcels for one cost model."""
    def __init__(self, city, ps, cm_off, cm_peak=None):
        pts = [city.depot] + [p.cell for p in ps.parcels]
        self.off, self.peak = cm_off.matrix(pts, 0), (cm_peak or cm_off).matrix(pts, 2)


def solve_schedule(city, ps_sched, mats, pids, first_slot, blocked, time_limit=20.0):
    """CSP solve with window relaxation for parcels whose domain is empty. Returns (assignment, info)."""
    info = {"relaxed": [], "method": "", "tried": 0, "solved": False}
    ps_sched = copy.deepcopy(ps_sched)
    for rnd in range(4):
        csp = ScheduleCSP(city, ps_sched, mats.off, mats.peak, L=SLOT_LEN, first_slot=first_slot, blocked=blocked, pids=pids)
        if csp.empty:
            for pid in csp.empty:                       # widen the window of parcels without any feasible (vehicle, slot)
                p = ps_sched.parcels[pid]; p.e = max(0, p.e - 1); p.wid = min(city.H, p.wid + 2)
                info["relaxed"].append(pid)
            continue
        r = csp.backtrack(time_limit=time_limit)
        info["tried"] += r.tried
        if r.solved: info.update(method=r.method, solved=True); return r.assignment, info
        r = csp.min_conflicts(time_limit=time_limit, max_steps=60000)
        info["tried"] += r.tried
        if r.solved: info.update(method=r.method, solved=True); return r.assignment, info
        for pid in pids:                                # no complete solution: widen every window a little
            p = ps_sched.parcels[pid]; p.wid = min(city.H, p.wid + 1)
            info["relaxed"].append(pid)
    # best effort: greedy first-fit of what still fits
    csp = ScheduleCSP(city, ps_sched, mats.off, mats.peak, L=SLOT_LEN, first_slot=first_slot, blocked=blocked, pids=pids)
    assign, trips, slotveh = {}, {}, {}
    for pid in sorted(pids, key=lambda q: len(csp.domains0[q])):
        for (v, s) in csp.domains0[pid]:
            g = trips.get((v, s), [])
            sv = slotveh.get(s, set())
            if len(g) + 1 > city.cap or (v not in sv and len(sv) >= city.bays): continue
            if csp.tour(g + [pid], s) > SLOT_LEN: continue
            trips.setdefault((v, s), []).append(pid); slotveh.setdefault(s, set()).add(v); assign[pid] = (v, s); break
    info.update(method="greedy fallback", solved=False)
    return assign, info


class DayRun:
    """One simulated day for one configuration."""

    def __init__(self, city: City, risk: RiskModel | None, day, cfg, seed=0, rival=True, shared=None, verbose=False, n_parcels=None):
        self.c, self.risk, self.day, self.cfg, self.seed, self.rival, self.verbose = city, risk, day, cfg, seed, rival, verbose
        sh = shared if shared is not None else {}
        n_parcels = n_parcels or city.ext["parcels_per_day"]
        key = ("ps", day)
        if key not in sh: sh[key] = make_parcels(city, n_parcels, seed=1000 + day + seed)
        self.ps = sh[key]
        self.sh = sh
        self.ctx = DayContext(city, day, seed)
        self.rng = random.Random(f"{self.ctx.rng_seed}-{cfg}")
        self.log = []

    # ---------------- cost models and matrices
    def cm(self, closed, kind, peak=False):
        k = ("cm", self.day, tuple(sorted(closed)), kind, peak)
        if k not in self.sh:
            if kind == "plain": self.sh[k] = CostModel(self.c, closed=closed)
            else:
                m = self.risk.cell_multiplier(self.ctx.weather, int(peak), self.ctx.roadworks, self.ctx.sensor)
                self.sh[k] = CostModel(self.c, closed=closed, risk=m)
        return self.sh[k]

    def mats(self, closed):
        """C2 schedules with risk-inflated costs (the same c * (1 + lambda P(delay)) the router uses); C1 with plain costs."""
        risky = self.cfg == "C2"
        k = ("mats", self.day, tuple(sorted(closed)), risky)
        if k not in self.sh:
            self.sh[k] = Mats(self.c, self.ps, self.cm(closed, "risk", False), self.cm(closed, "risk", True)) if risky else Mats(self.c, self.ps, self.cm(closed, "plain"))
        return self.sh[k]

    def note(self, msg):
        self.log.append(msg)
        if self.verbose: print(msg, flush=True)

    # ---------------- the day
    def run(self):
        c, ps, cfg = self.c, self.ps, self.cfg
        events = {e["slot"]: e for e in c.events}
        closed, blocked = frozenset(), set()
        pending = set(range(len(ps)))
        free_at = [0.0] * c.fleet
        delivered, costs = {}, 0.0
        sched, n_resched, csp_info = {}, 0, []
        unsched = set()
        if cfg in ("C1", "C2"):
            sched, info = self._schedule(sorted(pending), 0, blocked, closed); csp_info.append(("initial", info))
        self.ex = Executor(c, self.ctx, self.rng, closed=closed, rival=self.rival)
        swarm_slot = None
        for s in range(c.H + EXTRA_SLOTS):
            ev = events.get(s)
            if ev:
                self.note(f"slot {s}: disruption {ev['type']} target {ev['target']}")
                if ev["type"] == "road_closure":
                    closed = closed | c.closure_cells(ev["target"] % 4); self.ex.closed = closed
                elif ev["type"] == "vehicle_breakdown":
                    for k in range(BREAKDOWN_SLOTS): blocked.add((ev["target"] % c.fleet, s + k))
                    free_at[ev["target"] % c.fleet] = max(free_at[ev["target"] % c.fleet], (s + BREAKDOWN_SLOTS) * SLOT_REAL)
                elif ev["type"] == "rival_swarm": swarm_slot = s
                if cfg in ("C1", "C2") and ev["type"] in ("road_closure", "vehicle_breakdown"):
                    sched, info = self._schedule(sorted(pending), s, blocked, closed); n_resched += 1
                    csp_info.append((ev["type"], info))
            if s >= c.H and not pending: break
            moves = int(ev["target"]) if (ev and ev["type"] == "rival_swarm") else 1
            trips = self._trips_for_slot(s, pending, sched, blocked, closed, free_at) if cfg != "C0" else \
                    self._dispatch_c0(s, pending, blocked, closed, free_at)
            used = set()
            for v, pids in trips:
                v = self._handover(v, pids, s, free_at, blocked, used)
                used.add(v)
                cost = self._execute(v, s, pids, free_at, delivered, pending, closed, moves)
                costs += cost
        late_or_missing = sum(1 for pid in range(len(ps)) if pid not in delivered or delivered[pid] > (ps.parcels[pid].e + ps.parcels[pid].wid) * SLOT_REAL)
        n = len(ps)
        return dict(day=self.day, cfg=cfg, on_time=(n - late_or_missing) / n, route_cost=costs, interceptions=self.ex.stats["interceptions"],
                    delivered=len(delivered) / n, replans=self.ex.stats["replans"], slips=self.ex.stats["slips"],
                    reschedules=n_resched, csp=csp_info, mean_lateness=float(np.mean([max(0.0, delivered[p] - (ps.parcels[p].e + ps.parcels[p].wid) * SLOT_REAL) / SLOT_REAL
                                                                                       for p in delivered])) if delivered else 0.0)

    # ---------------- scheduling (C1, C2)
    def _schedule(self, pids, first_slot, blocked, closed):
        mats = self.mats(closed)
        t0 = time.perf_counter()
        assign, info = solve_schedule(self.c, self.ps, mats, pids, first_slot, blocked)
        info["seconds"] = time.perf_counter() - t0
        info["n"] = len(pids)
        sched = {}
        for pid, (v, s) in assign.items(): sched.setdefault((v, s), []).append(pid)
        self.note(f"   schedule: {len(assign)}/{len(pids)} parcels in {len(sched)} trips ({info['method']}, tried {info['tried']}, relaxed {len(info['relaxed'])})")
        return sched, info

    def _trips_for_slot(self, s, pending, sched, blocked, closed, free_at):
        out = []
        for (v, ss), g in sorted(sched.items()):
            if ss != s or (v, s) in blocked: continue
            g = [p for p in g if p in pending]
            if g: out.append((v, g))
        # parcels whose trip failed or that the (fallback) schedule could not place are served first come, from the next slot on
        when = {q: ss for (v, ss), gg in sched.items() for q in gg}
        late = [p for p in pending if when.get(p, -1) < s]
        if late:
            out += self._dispatch_c0(s, set(late), blocked, closed, free_at, used={v for v, _ in out}, max_new=self.c.bays - len(out))
        return out

    # ---------------- C0 dispatch: earliest deadline first, no travel-time check
    def _dispatch_c0(self, s, pending, blocked, closed, free_at, used=(), max_new=None):
        c = self.c
        cm = self.cm(closed, "plain")
        d0 = cm.dist_from(c.depot, s)
        ok = [p for p in pending if np.isfinite(d0[self.ps.parcels[p].cell]) and np.isfinite(cm.cost(self.ps.parcels[p].cell, c.depot, s))]
        cand = [p for p in ok if self.ps.parcels[p].e <= s or s >= c.H]
        if c.phase_of(s) in HAZMAT_BANNED_PHASES: cand = [p for p in cand if self.ps.parcels[p].kind != "hazmat"]
        cand.sort(key=lambda p: (self.ps.parcels[p].e + self.ps.parcels[p].wid, p))
        if not cand: return []
        vehicles = [v for v in range(c.fleet) if (v, s) not in blocked and v not in used and free_at[v] <= (s + 0.5) * SLOT_REAL]
        has_special = any(self.ps.parcels[p].kind != "standard" for p in cand)
        vehicles.sort(key=lambda v: (not ("fragile" in c.caps[v] and has_special), free_at[v], v))
        limit = c.bays - len(used) if max_new is None else max_new
        out, taken = [], set()
        for v in vehicles[:max(0, limit)]:
            g = []
            for p in cand:
                if p in taken or len(g) >= c.cap: continue
                k = self.ps.parcels[p].kind
                if k != "standard" and k not in c.caps[v]: continue
                g.append(p)
            if g: out.append((v, g)); taken.update(g)
        return out

    def _handover(self, v, pids, s, free_at, blocked, used):
        """If the planned vehicle is still on its previous trip, an idle vehicle that can carry every parcel takes over."""
        c = self.c
        if free_at[v] <= (s + 0.15) * SLOT_REAL: return v
        kinds = {self.ps.parcels[p].kind for p in pids} - {"standard"}
        best = v
        for u in range(c.fleet):
            if u in used or (u, s) in blocked or any(k not in c.caps[u] for k in kinds): continue
            if free_at[u] < free_at[best] - 1e-9: best = u
        return best

    # ---------------- execute one trip
    def _execute(self, v, s, pids, free_at, delivered, pending, closed, rival_moves):
        c, ps, ex = self.c, self.ps, self.ex
        peak = c.is_peak(s)
        cm_plan = self.cm(closed, "risk", peak) if self.cfg == "C2" else self.cm(closed, "plain")
        cm_true = self.cm(closed, "plain")
        cells = [ps.parcels[p].cell for p in pids]
        cell2pid = {}
        for p in pids: cell2pid.setdefault(ps.parcels[p].cell, []).append(p)
        order_cost, order = tour_order(c, cm_plan, c.depot, list(cell2pid), s)
        start = max(s * SLOT_REAL, free_at[v]); t = start
        cong = self.rng.random() < p_congestion(int(peak), self.ctx.weather, int(c.corr[cells[0]] in self.ctx.roadworks))
        if self.ctx.sensor and self.rng.random() < 0.7:
            t += (0.20 + 0.15 * self.rng.random()) * order_cost            # wrong turn + re-plan
        a, h, rival, spent = c.depot, PARKED, None, 0.0
        for g in order:
            a, h, cost, ok, rival = ex.drive_leg(a, g, cm_plan, s, peak, cong, int(c.corr[g]), heading=h, rival_moves=rival_moves, cm_true=cm_true, rival=rival)
            t += cost; spent += cost
            if ok:
                for p in cell2pid[g]:
                    delivered[p] = t; pending.discard(p)
        a, h, cost, ok, rival = ex.drive_leg(a, c.depot, cm_plan, s, peak, cong, int(c.corr[c.depot]), heading=h, rival_moves=rival_moves, cm_true=cm_true, rival=rival)
        t += cost; spent += cost
        free_at[v] = t
        return spent
