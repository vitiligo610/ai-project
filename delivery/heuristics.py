"""Part B: heuristics for the delivery search problem.

OWN HEURISTIC  h_nearest_mst  ("terrain-aware nearest + stop-MST")
    h(cell, U) = min_{i in U} d(cell -> i)  +  MST_W(U)

    d(cell -> i)  exact cheapest relaxed cost from `cell` to stop i: Dijkstra on the real obstacle map with the
                  *cheapest* cost of every cell over the whole rush-hour cycle, ignoring one-way streets and
                  turn penalties (a relaxation, so it can only under-estimate the true cost).
    MST_W(U)      weight of a minimum spanning tree over the undelivered stops with edge weight
                  W(a,b) = min(d(a->b), d(b->a)).

    Admissible: any plan from `cell` first reaches some stop i (cost >= d(cell->i) >= the minimum) and then
    must visit all of U, i.e. contains a Hamiltonian path of U whose cost >= MST_W(U).
    Consistent: see report (proof) and `check_consistency` (empirical test).
"""
from __future__ import annotations
import heapq
import numpy as np

from .world import World


def _dijkstra_cells(w: World, src: int, reverse: bool):
    """Relaxed distances over the 4-neighbour obstacle grid.

    reverse=False: cost of travelling src -> p (sum of base cost of every cell entered).
    reverse=True : cost of travelling p -> src.
    """
    N = w.n * w.n
    base = w.base.ravel()
    dist = np.full(N, np.inf); dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        for _, v in w.moves_free[u]:
            nd = d + (base[u] if reverse else base[v])      # reverse: stepping v -> u costs base[u]
            if nd < dist[v]:
                dist[v] = nd; heapq.heappush(pq, (nd, v))
    return dist


def _mst(weights: np.ndarray, idx):
    """Prim MST weight over the node subset idx (small, <= 6 nodes)."""
    k = len(idx)
    if k <= 1: return 0.0
    in_tree = [idx[0]]; rest = list(idx[1:]); total = 0.0
    while rest:
        best, bj = min((min(weights[a, b] for a in in_tree), b) for b in rest)
        total += best; in_tree.append(bj); rest.remove(bj)
    return total


class Heuristics:
    """All heuristics for one world / stop set. Each `h_*` maps a state to a lower bound (or estimate)."""

    def __init__(self, w: World):
        self.w = w
        self.k = len(w.stops)
        self.cmin = w.min_step_cost
        self.to_stop = [_dijkstra_cells(w, c, reverse=True) for c in w.stop_ids]     # cell -> stop i
        self.from_stop = [_dijkstra_cells(w, c, reverse=False) for c in w.stop_ids]  # stop i -> cell
        k = self.k
        D = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                if i != j:
                    D[i, j] = min(self.to_stop[j][w.stop_ids[i]], self.to_stop[i][w.stop_ids[j]])
        self.W = D
        self.mst_by_mask = {}
        for m in range(1 << k):
            und = [i for i in range(k) if not (m >> i) & 1]
            self.mst_by_mask[m] = _mst(D, und)
        self.undelivered = {m: [i for i in range(k) if not (m >> i) & 1] for m in range(1 << k)}
        self.stop_rc = np.array([w.rc(c) for c in w.stop_ids])

    # ---- own heuristic and its ablations ----
    def h_own(self, s):
        cid, mask = s[0], s[1]
        und = self.undelivered[mask]
        if not und: return 0.0
        ts = self.to_stop
        return min(ts[i][cid] for i in und) + self.mst_by_mask[mask]

    def h_nearest_only(self, s):
        """Ablation: drop the MST term (still terrain-aware)."""
        und = self.undelivered[s[1]]
        return min(self.to_stop[i][s[0]] for i in und) if und else 0.0

    def h_mst_manhattan(self, s):
        """Ablation: keep structure but replace Dijkstra distances with cmin * Manhattan."""
        cid, mask = s[0], s[1]
        und = self.undelivered[mask]
        if not und: return 0.0
        r, c = self.w.rc(cid)
        near = min(abs(r - self.stop_rc[i][0]) + abs(c - self.stop_rc[i][1]) for i in und)
        mm = self._manh_mst(mask)
        return self.cmin * (near + mm)

    def _manh_mst(self, mask):
        cache = self.__dict__.setdefault("_mm", {})
        if mask not in cache:
            und = self.undelivered[mask]
            M = np.array([[abs(self.stop_rc[a][0] - self.stop_rc[b][0]) + abs(self.stop_rc[a][1] - self.stop_rc[b][1])
                           for b in range(self.k)] for a in range(self.k)], dtype=float)
            cache[mask] = _mst(M, und)
        return cache[mask]

    # ---- baselines (textbook-style) ----
    def h_manhattan_nearest(self, s):
        """cmin * Manhattan distance to the nearest undelivered stop."""
        und = self.undelivered[s[1]]
        if not und: return 0.0
        r, c = self.w.rc(s[0])
        return self.cmin * min(abs(r - self.stop_rc[i][0]) + abs(c - self.stop_rc[i][1]) for i in und)

    def h_farthest(self, s):
        """cmin * Manhattan distance to the farthest undelivered stop."""
        und = self.undelivered[s[1]]
        if not und: return 0.0
        r, c = self.w.rc(s[0])
        return self.cmin * max(abs(r - self.stop_rc[i][0]) + abs(c - self.stop_rc[i][1]) for i in und)

    # ---- inadmissible variants (for the 'faster but worse' demonstration) ----
    def make_h_weighted(self, weight):
        return lambda s: weight * self.h_own(s)

    def h_nn_tour(self, s):
        """Nearest-neighbour tour length through the undelivered stops: >= optimal tour => inadmissible."""
        und = list(self.undelivered[s[1]])
        if not und: return 0.0
        cid = s[0]
        i = min(und, key=lambda a: self.to_stop[a][cid]); total = self.to_stop[i][cid]; und.remove(i)
        while und:
            j = min(und, key=lambda a: self.W[i, a]); total += self.W[i, j]; und.remove(j); i = j
        return total

    HEURISTICS = {
        "own (nearest+MST)": "h_own",
        "Manhattan-nearest": "h_manhattan_nearest",
        "Manhattan-farthest": "h_farthest",
    }

    def get(self, name):
        return getattr(self, name)


def check_consistency(w: World, hobj: Heuristics, hname="h_own", samples=40000, seed=0):
    """Empirical consistency test: h(s) <= c(s,s') + h(s') on random states and all their successors.

    Returns (n_edges_checked, n_violations, worst_slack) where slack = c + h(s') - h(s) (must be >= 0).
    """
    rng = np.random.default_rng(seed)
    h = getattr(hobj, hname)
    free = np.flatnonzero(w.free_flat)
    checked = viol = 0; worst = float("inf")
    for _ in range(samples // 4):
        cid = int(rng.choice(free)); mask = int(rng.integers(0, w.full_mask))
        ph = int(rng.integers(0, 12)); hd = int(rng.integers(0, 5))
        s = (cid, mask, ph, hd)
        for d, ncid in w.moves[cid]:
            s2, c = w.step_state(s, d, ncid)
            slack = c + h(s2) - h(s)
            checked += 1; worst = min(worst, slack)
            if slack < -1e-9: viol += 1
    return checked, viol, worst
