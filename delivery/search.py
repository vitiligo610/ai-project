"""Part B: search algorithms, all written from scratch (no networkx / simpleai / AIMA).

A *problem* object provides:
    initial                 -> start state
    is_goal(state)          -> bool
    successors(state)       -> iterable of (action, next_state, step_cost)
States are hashable tuples. Every algorithm returns a SearchResult with the counters
required by the report: nodes expanded / generated, peak stored nodes (memory proxy),
wall-clock runtime, solution cost and the action sequence.
"""
from __future__ import annotations
import heapq, itertools, time
from collections import deque
from dataclasses import dataclass, field

from .world import World


@dataclass
class SearchResult:
    algo: str
    status: str                       # "ok", "cutoff", "failure", "cap" (node cap), "memory"
    cost: float = float("inf")
    steps: int = 0
    actions: list = field(default_factory=list)
    states: list = field(default_factory=list)
    expanded: int = 0
    generated: int = 0
    peak_nodes: int = 0               # max nodes held in memory (frontier + explored / current path)
    seconds: float = 0.0

    @property
    def ok(self): return self.status == "ok"


AVOID_PENALTY = 25.0   # extra cost per entered cell of an 'avoided' terrain (dispatcher constraint)


class DeliveryProblem:
    """Single search problem: state = (cell, delivered_mask, time phase, heading)."""

    def __init__(self, world: World, goal_mask=None, start_state=None, blocked=frozenset(),
                 forbid_terrain=frozenset(), no_uturn=False, prereq=None):
        self.w = world
        self.goal_mask = world.full_mask if goal_mask is None else goal_mask
        self.initial = start_state or world.initial_state()
        self.blocked = blocked                  # cells treated as obstacles (e.g. the rival's cell)
        self.forbid_cells = frozenset(self._cells_of_terrain(forbid_terrain)) if forbid_terrain else frozenset()
        self.no_uturn = no_uturn                # dispatcher constraints (Part D)
        self.prereq = prereq or {}              # stop cell -> mask of stops that must already be delivered

    def _cells_of_terrain(self, names):
        import oel_instance as oi
        codes = [oi.TERRAINS.index(t) for t in names]
        n = self.w.n
        stops = set(self.w.stop_ids)           # a customer's doorstep is always allowed, even on a forbidden terrain
        return [r * n + c for r in range(n) for c in range(n) if self.w.grid[r, c] in codes and r * n + c not in stops]

    def is_goal(self, s): return (s[1] & self.goal_mask) == self.goal_mask

    def successors(self, s):
        w = self.w
        blocked, forbid = self.blocked, self.forbid_cells
        for d, ncid in w.moves[s[0]]:
            if ncid in blocked: continue
            if self.no_uturn and s[3] != 4 and (s[3] + 2) % 4 == d: continue
            if self.prereq:
                need = self.prereq.get(ncid)
                if need and (s[1] & need) != need: continue
            s2, c = w.step_state(s, d, ncid)
            if ncid in forbid: c += AVOID_PENALTY                  # "avoid terrain" = soft constraint with a heavy penalty
            yield d, s2, c


def _extract(parents, s):
    acts, sts = [], [s]
    while parents[s][0] is not None:
        s, a = parents[s]
        acts.append(a); sts.append(s)
    acts.reverse(); sts.reverse()
    return acts, sts


def _finish(res, parents, s, g, t0):
    res.status = "ok"; res.cost = g
    res.actions, res.states = _extract(parents, s)
    res.steps = len(res.actions); res.seconds = time.perf_counter() - t0
    return res


def bfs(p, max_expansions=10**9):
    """Breadth-first graph search: fewest moves (ignores costs). FIFO frontier, goal test at generation."""
    t0 = time.perf_counter(); res = SearchResult("BFS", "failure")
    s0 = p.initial; parents = {s0: (None, None)}; gcost = {s0: 0.0}
    if p.is_goal(s0): return _finish(res, parents, s0, 0.0, t0)
    q = deque([s0])
    while q:
        s = q.popleft(); res.expanded += 1
        if res.expanded > max_expansions: res.status = "cap"; break
        for a, s2, c in p.successors(s):
            res.generated += 1
            if s2 in parents: continue
            parents[s2] = (s, a); gcost[s2] = gcost[s] + c
            if p.is_goal(s2):
                res.peak_nodes = max(res.peak_nodes, len(parents)); return _finish(res, parents, s2, gcost[s2], t0)
            q.append(s2)
        res.peak_nodes = max(res.peak_nodes, len(parents))
    res.seconds = time.perf_counter() - t0
    return res


def best_first(p, h, mode="astar", max_expansions=10**9, mem_limit=None, name=None, weight=1.0):
    """Shared engine for UCS (h=0), Greedy (priority h) and A* (priority g + w*h).

    Graph search with a best-g table; a state is re-opened if a cheaper path is found, so the engine
    stays correct for inconsistent / inadmissible heuristics. Goal test at expansion.
    """
    algo = name or {"ucs": "UCS", "greedy": "Greedy", "astar": "A*"}[mode]
    t0 = time.perf_counter(); res = SearchResult(algo, "failure")
    s0 = p.initial; g = {s0: 0.0}; parents = {s0: (None, None)}; closed = set()
    cnt = itertools.count()
    def prio(gv, s):
        if mode == "ucs": return gv
        if mode == "greedy": return h(s)
        return gv + weight * h(s)
    heap = [(prio(0.0, s0), next(cnt), 0.0, s0)]
    while heap:
        f, _, gv, s = heapq.heappop(heap)
        if mode != "greedy" and gv > g[s] + 1e-12: continue        # stale entry
        if mode == "greedy" and s in closed: continue
        if p.is_goal(s):
            res.peak_nodes = max(res.peak_nodes, len(g) + len(heap)); return _finish(res, parents, s, gv, t0)
        closed.add(s); res.expanded += 1
        if res.expanded > max_expansions: res.status = "cap"; break
        for a, s2, c in p.successors(s):
            res.generated += 1
            ng = gv + c
            if mode == "greedy":
                if s2 in closed or s2 in g: continue
                g[s2] = ng; parents[s2] = (s, a)
                heapq.heappush(heap, (h(s2), next(cnt), ng, s2))
            elif s2 not in g or ng < g[s2] - 1e-12:
                g[s2] = ng; parents[s2] = (s, a)
                heapq.heappush(heap, (prio(ng, s2), next(cnt), ng, s2))
        stored = len(g) + len(heap)
        if stored > res.peak_nodes: res.peak_nodes = stored
        if mem_limit and stored > mem_limit: res.status = "memory"; break
    res.seconds = time.perf_counter() - t0
    return res


def ucs(p, **kw): return best_first(p, lambda s: 0.0, "ucs", **kw)
def greedy(p, h, **kw): return best_first(p, h, "greedy", **kw)
def astar(p, h, **kw): return best_first(p, h, "astar", **kw)


def dls(p, limit, path_key=lambda s: (s[0], s[1]), max_expansions=10**9, _stats=None):
    """Depth-limited DFS. Returns ("ok"|"cutoff"|"failure", actions, cost, states, stats).

    `path_key` defines which states count as "already on the current path": by default the same cell with
    the same delivered set (a cycle in space). Only the current path is stored, so memory is O(depth).
    """
    st = _stats or {"expanded": 0, "generated": 0, "peak": 0, "cap": False}
    on_path = {path_key(p.initial)}
    acts, sts = [], [p.initial]

    def rec(s, depth, cost):
        if p.is_goal(s): return "ok", cost
        if depth == limit: return "cutoff", 0.0
        st["expanded"] += 1
        if st["expanded"] > max_expansions: st["cap"] = True; return "cutoff", 0.0
        cutoff = False
        for a, s2, c in p.successors(s):
            st["generated"] += 1
            k = path_key(s2)
            if k in on_path: continue                     # repeated state on the current path
            on_path.add(k); acts.append(a); sts.append(s2)
            if len(sts) > st["peak"]: st["peak"] = len(sts)
            r, cc = rec(s2, depth + 1, cost + c)
            if r == "ok": return "ok", cc
            if r == "cutoff": cutoff = True
            on_path.discard(k); acts.pop(); sts.pop()
            if st["cap"]: return "cutoff", 0.0
        return ("cutoff" if cutoff else "failure"), 0.0

    r, c = rec(p.initial, 0, 0.0)
    return r, list(acts), c, list(sts), st


def dls_result(p, limit, **kw):
    t0 = time.perf_counter()
    r, acts, c, sts, st = dls(p, limit, **kw)
    res = SearchResult(f"DLS(l={limit})", "cap" if st["cap"] else r, c if r == "ok" else float("inf"), len(acts), acts, sts,
                       st["expanded"], st["generated"], st["peak"], time.perf_counter() - t0)
    if r == "ok" and not st["cap"]: res.status = "ok"
    return res


def ids(p, max_depth=60, max_expansions=10**9, **kw):
    """Iterative deepening: DLS with limit 0,1,2,... Memory stays O(depth); time is paid in re-expansion."""
    t0 = time.perf_counter(); st = {"expanded": 0, "generated": 0, "peak": 0, "cap": False}
    res = SearchResult("IDS", "failure")
    for limit in range(max_depth + 1):
        r, acts, c, sts, st = dls(p, limit, max_expansions=max_expansions, _stats=st, **kw)
        if st["cap"]: res.status = "cap"; break
        if r == "ok":
            res.status, res.cost, res.actions, res.states, res.steps = "ok", c, acts, sts, len(acts)
            res.final_limit = limit
            break
        if r == "failure": break
    res.expanded, res.generated, res.peak_nodes = st["expanded"], st["generated"], st["peak"]
    res.seconds = time.perf_counter() - t0
    return res
