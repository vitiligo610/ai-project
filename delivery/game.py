"""Part C: the rival agent (blocker) as a reduced two-player game, Minimax and Alpha-Beta.

REDUCED GAME. The full grid is far too large for game search, so both players search only a local window:
the search horizon is at most 5 plies, so only cells within 5 moves of either player can matter. The
leaf evaluation uses pre-computed global distance fields (Part B Dijkstra tables), which stands in for the
rest of the city. Players alternate: agent (MAX), rival (MIN). The rival is the "blocker": it moves one
cell per turn (or stays), may not enter the agent's cell, may ignore one-way signs, and may not park on a
customer stop or the depot.

DETERMINISM. Minimax / Alpha-Beta assume every move succeeds. The *simulator* (SimEnv) applies the slip
probability: the intended move is replaced by a skid to one of the two perpendicular cells (Drift rule).
After a slip the agent replans (A*) from the real state.
"""
from __future__ import annotations
import hashlib, math, time
import numpy as np

from .world import World, DIRS, PARKED, STAY_COST, RUSH_PERIOD
from .search import DeliveryProblem, astar
from .heuristics import Heuristics

# weights of OUR evaluation function (tuned in experiments); f1 is fixed at 1.0
DEFAULT_WEIGHTS = {"lead": 0.5, "mobility": 1.0, "front": 4.0, "lane": 3.0, "trail": 6.0, "aware": 1.0}
# the rival's fixed, simpler evaluation (different features, not tuned)
RIVAL_WEIGHTS = {"lead": 1.0, "mobility": 0.0, "front": 2.0, "lane": 0.0, "trail": 0.0, "aware": 0.0}
BIG = 10_000.0
ADJ_PENALTY = 6.0   # extra cost, in the rival-aware distance field, of cells touching the rival


class Game:
    def __init__(self, w: World, H: Heuristics, weights=None, rival_weights=None, order="static", rival_cycle=(3, 2)):
        self.w, self.H = w, H
        self.rival_cycle = rival_cycle                  # (P, Q): the rival acts on Q of every P turns
        self.W = dict(DEFAULT_WEIGHTS if weights is None else weights)
        self.RW = dict(RIVAL_WEIGHTS if rival_weights is None else rival_weights)
        self.order = order
        self.nodes = 0                     # states visited by the current search
        self.evals = 0                     # leaf evaluations (+ ordering evaluations)
        self._aware = True
        self.forbidden_rival = set(w.stop_ids) | {w.start_id}
        self.cmin = w.min_step_cost
        self.neg_inf = -BIG * 10
        self.trail = {}                    # recently visited cells -> recency weight (anti-cycling memory)
        self._fields = {}                  # (stop index, rival cell) -> rival-aware cost-to-stop field (lazy cache)

    def rival_field(self, i, r):
        """Cost-to-stop-i for every cell if the rival sits at r: r is impassable, its 4 neighbours cost +ADJ_PENALTY."""
        key = (i, r)
        f = self._fields.get(key)
        if f is None:
            import heapq
            w = self.w; base = w.base.ravel(); n = w.n
            rr, rc = divmod(r, n)
            adj = {r - 1 if rc > 0 else -9, r + 1 if rc < n - 1 else -9, r - n, r + n}
            src = w.stop_ids[i]
            dist = [math.inf] * (n * n); dist[src] = 0.0
            pq = [(0.0, src)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]: continue
                step = base[u] + (ADJ_PENALTY if u in adj else 0.0)      # cost of entering u
                for _, v in w.moves_free[u]:
                    if v == r: continue
                    nd = d + step
                    if nd < dist[v]: dist[v] = nd; heapq.heappush(pq, (nd, v))
            f = dist; self._fields[key] = f
        return f

    # ------------------------------------------------------------ evaluation (Section "own evaluation")
    def features(self, s):
        """Features of a game state s = (a, ah, ap, mask, r, g). All from the AGENT's point of view."""
        w, H = self.w, self.H
        a, ah, ap, mask, r, g, tk = s
        und = H.undelivered[mask]
        if not und:
            return -g, 0.0, 3.0, 0.0, 0.0, 0.0
        ts = H.to_stop
        tgt = min(und, key=lambda i: ts[i][a])
        da, dr = ts[tgt][a], ts[tgt][r]
        if self._aware:                                            # progress: cost paid + rival-aware cost-to-go
            h = min(self.rival_field(i, r)[a] for i in und) + H.mst_by_mask[mask]
        else:                                                      # (rival's own simple view: admissible h_own)
            h = H.h_own((a, mask, 0, 0))
        f1 = -(g + h)
        lead = max(-16.0, min(16.0, dr - da))                      # how much closer to the target the agent is
        n = w.n
        ar, ac = divmod(a, n); rr, rc = divmod(r, n)
        mob = 0
        for _, nc in w.moves[a]:
            if nc != r: mob += 1
        mob = min(mob, 3)                                          # being cornered is bad
        adj = abs(ar - rr) + abs(ac - rc) == 1
        front = 1.0 if (adj and dr < da) else 0.0                  # rival adjacent and ahead of us
        lane = 0.0                                                 # rival ahead of us inside a one-way lane
        rd = w.row_dir[ar]
        if rd != 0 and rr == ar and 0 < (rc - ac) * rd <= 4: lane = 1.0
        cd = w.col_dir[ac]
        if cd != 0 and rc == ac and 0 < (rr - ar) * cd <= 4: lane = 1.0
        trail = self.trail.get(a, 0.0)                              # revisiting recent cells = being shadowed
        return f1, lead, float(mob), front, lane, trail

    def evaluate(self, s, weights=None):
        W = weights or self.W
        self.evals += 1
        self._aware = W.get("aware", 0.0) > 0
        f1, lead, mob, front, lane, trail = self.features(s)
        return (f1 + W["lead"] * lead + W["mobility"] * mob - W["front"] * front - W["lane"] * lane
                - W["trail"] * trail)

    # ------------------------------------------------------------ move generation
    def agent_children(self, s):
        w = self.w
        a, ah, ap, mask, r, g, tk = s
        out = []
        for d, nc in w.moves[a]:
            if nc == r: continue
            (nc_, nmask, nph, nh), c = w.step_state((a, mask, ap, ah), d, nc)
            out.append((d, (nc_, nh, nph, nmask, r, g + c, tk)))
        if not out:                                                  # boxed in: wheel-spin in place
            out.append((None, (a, ah, (ap + 1) % RUSH_PERIOD, mask, r, g + STAY_COST, tk)))
        return out

    def rival_children(self, s):
        a, ah, ap, mask, r, g, tk = s
        if tk % self.rival_cycle[0] >= self.rival_cycle[1]:          # slow rival: acts on Q of every P turns
            return [(None, (a, ah, ap, mask, r, g, tk + 1))]
        out = [(None, (a, ah, ap, mask, r, g, tk + 1))]              # staying put is a legal rival move
        for _, nc in self.w.moves_free[r]:
            if nc == a or nc in self.forbidden_rival: continue
            out.append((nc, (a, ah, ap, mask, nc, g, tk + 1)))
        return out

    def _terminal(self, s): return s[3] == self.w.full_mask

    def _ordered(self, kids, maximizing, wts):
        if self.order != "static" or len(kids) <= 1: return kids
        scored = [(self.evaluate(k[1], wts), i) for i, k in enumerate(kids)]
        scored.sort(key=lambda x: -x[0] if maximizing else x[0])
        return [kids[i] for _, i in scored]

    # ------------------------------------------------------------ Minimax and Alpha-Beta
    def minimax(self, s, depth, agent_turn, wts):
        self.nodes += 1
        if depth == 0 or self._terminal(s): return self.evaluate(s, wts)
        kids = self.agent_children(s) if agent_turn else self.rival_children(s)
        vals = (self.minimax(k, depth - 1, not agent_turn, wts) for _, k in kids)
        return max(vals) if agent_turn else min(vals)

    def alphabeta(self, s, depth, alpha, beta, agent_turn, wts, order=True):
        self.nodes += 1
        if depth == 0 or self._terminal(s): return self.evaluate(s, wts)
        kids = self.agent_children(s) if agent_turn else self.rival_children(s)
        if order: kids = self._ordered(kids, agent_turn, wts)
        if agent_turn:
            v = self.neg_inf
            for _, k in kids:
                v = max(v, self.alphabeta(k, depth - 1, alpha, beta, False, wts, order))
                alpha = max(alpha, v)
                if alpha >= beta: break
            return v
        v = -self.neg_inf
        for _, k in kids:
            v = min(v, self.alphabeta(k, depth - 1, alpha, beta, True, wts, order))
            beta = min(beta, v)
            if alpha >= beta: break
        return v

    def best_agent_move(self, s, depth, method="alphabeta", order=True):
        """Root decision for the agent (MAX). Returns (action, value)."""
        kids = self.agent_children(s)
        if method == "alphabeta" and order: kids = self._ordered(kids, True, self.W)
        best, best_v, alpha = None, self.neg_inf, self.neg_inf
        for a, k in kids:
            if method == "minimax":
                v = self.minimax(k, depth - 1, False, self.W)
            else:
                v = self.alphabeta(k, depth - 1, alpha, -self.neg_inf, False, self.W, order)
                alpha = max(alpha, v)
            if v > best_v + 1e-12: best, best_v = a, v
        return best, best_v

    def best_rival_move(self, s, depth):
        """Root decision for the rival (MIN) with Alpha-Beta; the rival uses its own fixed evaluation."""
        kids = self.rival_children(s)
        kids = self._ordered(kids, False, self.RW)
        best, best_v, beta = None, -self.neg_inf, -self.neg_inf
        beta = -self.neg_inf
        for nc, k in kids:
            v = self.alphabeta(k, depth - 1, self.neg_inf, beta, True, self.RW, True)
            if v < best_v - 1e-12: best, best_v = nc, v
            beta = min(beta, best_v)
        return best

    def count_nodes(self, s, depth):
        """Node counts of Minimax, Alpha-Beta (generation order) and Alpha-Beta (our static-eval ordering)."""
        out = {}
        self.nodes = 0; v1 = self.minimax(s, depth, True, self.W); out["minimax"] = self.nodes
        self.nodes = 0; v2 = self.alphabeta(s, depth, self.neg_inf, -self.neg_inf, True, self.W, order=False); out["ab_plain"] = self.nodes
        self.nodes = 0; v3 = self.alphabeta(s, depth, self.neg_inf, -self.neg_inf, True, self.W, order=True); out["ab_ordered"] = self.nodes
        assert abs(v1 - v2) < 1e-9 and abs(v1 - v3) < 1e-9, "pruning changed the minimax value"
        return out


# ====================================================================== simulator with slip + replanning
def _seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


class SimEnv:
    """Stochastic delivery simulator. Applies slip (skid) and the rival's blocking."""

    def __init__(self, w: World, H: Heuristics, game: Game, agent_depth=4, rival_depth=None, rival_on=True,
                 slip=None, window=6, max_turn_factor=6.0, cheb=False):
        self.w, self.H, self.g = w, H, game
        self.agent_depth = agent_depth
        self.rival_depth = w.rival_depth if rival_depth is None else rival_depth
        self.rival_on = rival_on
        self.slip = w.slip if slip is None else slip
        self.window = window
        self.cheb = cheb                  # True: the window is a (2*window+1)^2 square (window=3 -> 7x7), else Manhattan
        self.max_turn_factor = max_turn_factor

    def dist(self, a, b):
        n = self.w.n
        dr, dc = abs(a // n - b // n), abs(a % n - b % n)
        return max(dr, dc) if self.cheb else dr + dc

    def rival_start(self, k):
        w = self.w
        rng = np.random.default_rng(_seed("rival|" + "|".join(sorted(w.cms_ids)) + f"|{k}"))
        sr, sc = w.start
        cands = []
        for cid in np.flatnonzero(w.free_flat):
            r, c = divmod(int(cid), w.n)
            if 6 <= abs(r - sr) + abs(c - sc) <= 14 and int(cid) not in self.g.forbidden_rival:
                cands.append(int(cid))
        return int(rng.choice(cands))

    def skid(self, a, d_intended, rng, rival_cell):
        """Apply slip: with probability `slip` the van skids to one of the two perpendicular cells."""
        w = self.w
        if rng.random() >= self.slip:
            return None                                              # no slip: intended move executes
        perp = [(d_intended + 1) % 4, (d_intended + 3) % 4]
        d = perp[int(rng.integers(0, 2))]
        r, c = divmod(a, w.n); dr, dc = DIRS[d]; nr, nc = r + dr, c + dc
        if 0 <= nr < w.n and 0 <= nc < w.n and w.grid[nr, nc] >= 0 and nr * w.n + nc != rival_cell:
            return d, nr * w.n + nc
        return "stay"

    def _push_trail(self, cid):
        self.trail_q.append(cid)
        if len(self.trail_q) > 12: self.trail_q.pop(0)
        d = {}
        for i, c in enumerate(reversed(self.trail_q)):
            d[c] = max(d.get(c, 0.0), 1.0 - 0.07 * i)
        self.g.trail = d

    def play(self, k, collect_positions=None):
        """Play one delivery episode (game k). Returns a dict of statistics."""
        w, H, G = self.w, self.H, self.g
        rng = np.random.default_rng(_seed("slip|" + "|".join(sorted(w.cms_ids)) + f"|{k}"))
        st = w.initial_state()
        self.trail_q = [st[0]]; self.g.trail = {st[0]: 1.0}
        rival = self.rival_start(k) if self.rival_on else -1
        cost, turns, slips, replans_slip, replans_rival, game_moves = 0.0, 0, 0, 0, 0, 0
        plan_states, plan_actions, pidx = None, None, 0
        pending = "initial"
        c_opt = None
        cap_turns = None
        mismatch_checks = mismatch = 0
        trace = [(st[0], rival)]
        t0 = time.perf_counter()
        while st[1] != w.full_mask:
            if cap_turns and turns > cap_turns: break
            near = self.rival_on and self.dist(st[0], rival) <= self.window
            blocked = frozenset([rival]) if self.rival_on else frozenset()
            # ---- decide the move
            if near:
                s_game = (st[0], st[3], st[2], st[1], rival, 0.0, turns)
                act, _ = G.best_agent_move(s_game, self.agent_depth, "alphabeta", True)
                game_moves += 1
                plan_states = None                                    # plan no longer trusted
                pending = "rival" if pending != "slip" else "slip"
            else:
                if plan_states is None or pidx >= len(plan_states) or plan_states[pidx] != st:
                    p = DeliveryProblem(w, start_state=st, blocked=blocked)
                    res = astar(p, H.h_own, max_expansions=60000)
                    if not res.ok and blocked:                        # rival seals the only route: plan as if it were gone
                        res = astar(DeliveryProblem(w, start_state=st), H.h_own, max_expansions=60000)
                    if not res.ok:
                        act = None
                    else:
                        if c_opt is None:
                            c_opt = res.cost; cap_turns = int(self.max_turn_factor * res.steps) + 20
                        if pending == "slip": replans_slip += 1
                        elif pending == "rival": replans_rival += 1
                        plan_states, plan_actions, pidx = res.states, res.actions, 0
                    pending = None
                act = plan_actions[pidx] if plan_states is not None and pidx < len(plan_actions) else None
            # ---- execute the move (with slip)
            cid, mask, ph, hd = st
            if act is None:
                c = STAY_COST; nst = (cid, mask, (ph + 1) % RUSH_PERIOD, hd)
            else:
                intended = next((nc for d_, nc in w.moves[cid] if d_ == act), cid)
                sk = self.skid(cid, act, rng, rival)
                if sk is None and intended != rival:
                    nst, c = w.step_state(st, act, intended)
                elif sk is None:
                    nst, c = (cid, mask, (ph + 1) % RUSH_PERIOD, hd), STAY_COST
                elif sk == "stay":
                    nst, c = (cid, mask, (ph + 1) % RUSH_PERIOD, hd), STAY_COST; slips += 1; pending = "slip"
                else:
                    d_s, nc_s = sk
                    nst, c = w.step_state(st, d_s, nc_s); slips += 1; pending = "slip"
                # deterministic expectation of the search: intended successor
                mismatch_checks += 1
                exp_state, _ = w.step_state(st, act, intended)
                if nst != exp_state: mismatch += 1
            # keep following the plan only while the executed state still matches it
            if plan_states is not None and pidx + 1 < len(plan_states) and plan_states[pidx + 1] == nst: pidx += 1
            else: plan_states = None
            cost += c; turns += 1; st = nst
            self._push_trail(st[0])
            trace.append((st[0], rival))
            # ---- rival moves
            if self.rival_on and st[1] != w.full_mask and (turns - 1) % G.rival_cycle[0] < G.rival_cycle[1]:
                s_game = (st[0], st[3], st[2], st[1], rival, 0.0, turns)
                if abs(st[0] // w.n - rival // w.n) + abs(st[0] % w.n - rival % w.n) <= 12:
                    mv = G.best_rival_move(s_game, self.rival_depth)
                    if mv is not None: rival = mv
                else:                                               # far away: walk toward the agent's next stop
                    und = H.undelivered[st[1]]
                    tgt = min(und, key=lambda i: H.to_stop[i][st[0]])
                    best = min(((H.to_stop[tgt][nc], nc) for _, nc in w.moves_free[rival] if nc not in G.forbidden_rival and nc != st[0]), default=None)
                    if best and best[0] < H.to_stop[tgt][rival]: rival = best[1]
                if collect_positions is not None and self.dist(st[0], rival) <= self.window:
                    collect_positions.append((st[0], st[3], st[2], st[1], rival, 0.0, turns))
        done = st[1] == w.full_mask
        return {"k": k, "delivered": done, "cost": cost if done else float("inf"), "turns": turns, "slips": slips,
                "replans_slip": replans_slip, "replans_rival": replans_rival, "game_moves": game_moves,
                "c_opt": c_opt, "mismatch_rate": (mismatch / mismatch_checks) if mismatch_checks else 0.0,
                "seconds": time.perf_counter() - t0, "trace": trace}
