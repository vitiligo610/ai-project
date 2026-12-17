"""Task 2 - fleet scheduling as a CSP (all solvers written from scratch).

Variable   x_p = (vehicle, slot) for every parcel p.
Domain     D_p = capable vehicles x slots of the window of p, with the slots after the current time and the
           (vehicle, slot) pairs that are not blocked by a breakdown.
Constraints (the group of parcels with the same (vehicle, slot) is one trip: depot -> parcels -> depot)
  (a) window      slot in [e_p, e_p + W - 1]                          (unary, built into the domain)
  (b) capability  special class of p in capabilities of the vehicle   (unary, built into the domain)
  (c) capacity    |trip| <= vehicle_capacity                          (per trip)
  (d) travel time cost of the trip (cheapest-insertion tour, OEL cost matrix of that slot) <= slot length L
  (e) depot bays  at most `charging_bays` different vehicles leave in the same slot
  (f) rush twist  hazmat is not driven in rush-hour slots (phases 2,3,4,8,9,10); peak slots use the peak costs.
Solvers: backtracking with MRV + forward checking, and min-conflicts local search.
"""
from __future__ import annotations
import random, time
from dataclasses import dataclass
import numpy as np

from .core import INF
from .parcels import tour_cost_insertion, SLOT_LEN, HAZMAT_BANNED_PHASES


@dataclass
class CspResult:
    method: str
    solved: bool
    assignment: dict                # pid -> (vehicle, slot)
    tried: int                      # assignments tried (value assignments for backtracking, value changes for min-conflicts)
    seconds: float
    extra: dict


class ScheduleCSP:
    def __init__(self, city, pset, D_off, D_peak, L=SLOT_LEN, first_slot=0, blocked=frozenset(), pids=None):
        """D_*: (n+1)x(n+1) cost matrices of ALL parcels in pset (index 0 = depot, i+1 = parcel i)."""
        self.city, self.pset, self.L = city, pset, L
        self.D = {False: D_off, True: D_peak}
        self.cap, self.bays, self.fleet = city.cap, city.bays, city.fleet
        self.pids = list(range(len(pset))) if pids is None else list(pids)
        self.kind = {p.pid: p.kind for p in pset.parcels}
        self.blocked = set(blocked)            # (vehicle, slot) pairs that cannot be used
        self.first_slot = first_slot
        self._tc = {}
        self.domains0 = {}
        self.empty = []
        for pid in self.pids:
            dom = self._initial_domain(pid)
            self.domains0[pid] = dom
            if not dom: self.empty.append(pid)
        self.nchecks = 0

    # ---- unary constraints (a), (b), (f) and single-parcel feasibility of (d)
    def _initial_domain(self, pid):
        p = self.pset.parcels[pid]; city = self.city
        dom = []
        for s in range(max(p.e, self.first_slot), min(p.e + p.wid, city.H)):
            if p.kind == "hazmat" and city.phase_of(s) in HAZMAT_BANNED_PHASES: continue       # (f)
            for v in range(self.fleet):
                if p.kind != "standard" and p.kind not in city.caps[v]: continue              # (b)
                if (v, s) in self.blocked: continue
                if self.tour((pid,), s) > self.L: continue                                    # (d) alone
                dom.append((v, s))
        return dom

    def tour(self, pids, slot):
        key = (frozenset(pids), self.city.is_peak(slot))
        c = self._tc.get(key)
        if c is None:
            idx = sorted(i + 1 for i in key[0])
            c = tour_cost_insertion(self.D[key[1]], idx)[0]
            self._tc[key] = c
        return c

    # ---- full check of a complete assignment, one line per constraint (used for the report and the tests)
    def violations(self, assign):
        out = {"a_window": 0, "b_capability": 0, "c_capacity": 0, "d_travel": 0, "e_bays": 0, "f_hazmat_rush": 0}
        trips, perslot = {}, {}
        for pid, (v, s) in assign.items():
            p = self.pset.parcels[pid]
            if not (p.e <= s < p.e + p.wid): out["a_window"] += 1
            if p.kind != "standard" and p.kind not in self.city.caps[v]: out["b_capability"] += 1
            if p.kind == "hazmat" and self.city.phase_of(s) in HAZMAT_BANNED_PHASES: out["f_hazmat_rush"] += 1
            trips.setdefault((v, s), []).append(pid)
        for (v, s), g in trips.items():
            if len(g) > self.cap: out["c_capacity"] += 1
            if self.tour(g, s) > self.L + 1e-9: out["d_travel"] += 1
            perslot.setdefault(s, set()).add(v)
        for s, vs in perslot.items():
            if len(vs) > self.bays: out["e_bays"] += 1
        return out

    def is_solution(self, assign):
        return len(assign) == len(self.pids) and all(v == 0 for v in self.violations(assign).values())

    # =============================================================== backtracking + MRV + forward checking
    def backtrack(self, max_tried=2_000_000, time_limit=60.0, use_mrv=True, use_fc=True):
        t0 = time.perf_counter()
        dom = {p: list(d) for p, d in self.domains0.items()}
        if self.empty:
            return CspResult("backtracking+MRV+FC", False, {}, 0, 0.0, {"reason": f"empty domain {self.empty[:5]}"})
        trips = {}                      # (v,s) -> list of pids
        slotveh = {}                    # s -> {v: count of trips}  (number of parcels in vehicle v at slot s)
        assign, stats = {}, {"tried": 0, "backtracks": 0, "nodes": 0, "fc_prunes": 0}
        deadline = t0 + time_limit
        unassigned = set(self.pids)

        def feasible(p, v, s):
            g = trips.get((v, s), [])
            if len(g) + 1 > self.cap: return False
            sv = slotveh.get(s, {})
            if v not in sv and len(sv) >= self.bays: return False
            return self.tour(g + [p], s) <= self.L

        def select():
            if use_mrv:
                # minimum remaining values; ties -> parcel with the narrower window / special class first
                return min(unassigned, key=lambda q: (len(dom[q]), self.kind[q] == "standard", q))
            return min(unassigned)

        def order_values(p):
            vals = dom[p]
            # least-constraining first: prefer trips that are already open (they add no new bay use), then fuller trips
            return sorted(vals, key=lambda vs: (-(len(trips.get(vs, [])) > 0), -len(trips.get(vs, [])), vs[1], vs[0]))

        class Timeout(Exception): pass

        def rec():
            if not unassigned: return True
            if stats["tried"] > max_tried or time.perf_counter() > deadline: raise Timeout()
            p = select()
            stats["nodes"] += 1
            for (v, s) in order_values(p):
                stats["tried"] += 1
                if not feasible(p, v, s): continue
                # assign
                assign[p] = (v, s); trips.setdefault((v, s), []).append(p)
                sv = slotveh.setdefault(s, {}); sv[v] = sv.get(v, 0) + 1
                unassigned.discard(p)
                pruned, ok = [], True
                if use_fc:
                    for q in unassigned:
                        removed = []
                        for val in dom[q]:
                            if val[1] != s: continue
                            if not feasible(q, *val): removed.append(val)
                        if removed:
                            stats["fc_prunes"] += len(removed)
                            for val in removed: dom[q].remove(val)
                            pruned.append((q, removed))
                            if not dom[q]: ok = False; break
                if ok and rec(): return True
                # undo
                for q, removed in pruned: dom[q].extend(removed)
                unassigned.add(p); del assign[p]
                trips[(v, s)].pop()
                if not trips[(v, s)]: del trips[(v, s)]
                sv[v] -= 1
                if sv[v] == 0: del sv[v]
                if not sv: del slotveh[s]
            stats["backtracks"] += 1
            return False

        solved, reason = False, ""
        try:
            solved = rec()
        except Timeout:
            reason = "limit reached"
        secs = time.perf_counter() - t0
        return CspResult("backtracking+MRV+FC" if use_fc else "backtracking", solved, dict(assign) if solved else {},
                         stats["tried"], secs, {**stats, "reason": reason})

    # =============================================================== min-conflicts
    def min_conflicts(self, max_steps=200_000, seed=0, noise=0.03, time_limit=120.0, init=None):
        t0 = time.perf_counter(); rng = random.Random(seed)
        if self.empty:
            return CspResult("min-conflicts", False, {}, 0, 0.0, {"reason": f"empty domain {self.empty[:5]}"})
        dom = self.domains0
        # initial assignment: greedy by window (random value of the domain), the usual min-conflicts start
        assign = dict(init) if init else {p: rng.choice(dom[p]) for p in self.pids}
        trips, slotveh = {}, {}
        for p, vs in assign.items(): self._add(trips, slotveh, p, vs)
        cur = sum(self._gcost(trips, slotveh, vs) for vs in trips) + sum(self._scost(slotveh, s) for s in slotveh)
        steps = restarts = 0
        best = cur
        while steps < max_steps and time.perf_counter() - t0 < time_limit:
            if cur <= 1e-12: break
            confl = [p for p in self.pids if self._conflicted(p, assign[p], trips, slotveh)]
            if not confl: break
            p = rng.choice(confl)
            old = assign[p]
            self._remove(trips, slotveh, p, old)
            base = self._affected(trips, slotveh, {old[1]}, {old})
            if rng.random() < noise:
                new = rng.choice(dom[p])
            else:
                bestv, bests = None, INF
                cand = list(dom[p]); rng.shuffle(cand)
                for vs in cand:
                    self._add(trips, slotveh, p, vs)
                    sc = self._affected(trips, slotveh, {vs[1], old[1]}, {vs, old})
                    self._remove(trips, slotveh, p, vs)
                    if sc < bests - 1e-12 or (abs(sc - bests) <= 1e-12 and vs == old and False):
                        bests, bestv = sc, vs
                new = bestv
            self._add(trips, slotveh, p, new); assign[p] = new
            steps += 1
            cur = sum(self._gcost(trips, slotveh, vs) for vs in trips) + sum(self._scost(slotveh, s) for s in slotveh)
            best = min(best, cur)
        secs = time.perf_counter() - t0
        solved = self.is_solution(assign)
        return CspResult("min-conflicts", solved, assign if solved else {}, steps, secs,
                         {"steps": steps, "final_cost": float(cur), "best_cost": float(best), "restarts": restarts,
                          "reason": "" if solved else "step/time limit"})

    # ---- bookkeeping for min-conflicts
    def _add(self, trips, slotveh, p, vs):
        trips.setdefault(vs, []).append(p)
        sv = slotveh.setdefault(vs[1], {}); sv[vs[0]] = sv.get(vs[0], 0) + 1

    def _remove(self, trips, slotveh, p, vs):
        trips[vs].remove(p)
        if not trips[vs]: del trips[vs]
        sv = slotveh[vs[1]]; sv[vs[0]] -= 1
        if sv[vs[0]] == 0: del sv[vs[0]]
        if not sv: del slotveh[vs[1]]

    def _gcost(self, trips, slotveh, vs):
        g = trips.get(vs)
        if not g: return 0.0
        c = max(0, len(g) - self.cap)
        t = self.tour(g, vs[1])
        if t > self.L: c += 1.0 + (t - self.L) / self.L
        return float(c)

    def _scost(self, slotveh, s):
        sv = slotveh.get(s)
        return float(max(0, len(sv) - self.bays)) if sv else 0.0

    def _affected(self, trips, slotveh, slots, vss):
        return sum(self._gcost(trips, slotveh, vs) for vs in vss) + sum(self._scost(slotveh, s) for s in slots)

    def _conflicted(self, p, vs, trips, slotveh):
        if self._gcost(trips, slotveh, vs) > 0: return True
        return self._scost(slotveh, vs[1]) > 0
