"""Task 3 - delivery risk as a Bayesian network.

1. A stochastic delivery simulator (>= 2,000 runs) executes planned routes of the OEL city with slips, rush hour,
   rain, roadworks, a congestion process and sensor outages, and records one row per run.
2. The CPTs are estimated by *counting* in the rows (add-one smoothing).
3. pgmpy builds the network and answers exact queries (variable elimination).
4. Our own rejection sampler answers the same queries approximately; it is compared with the exact answers.
5. P(delay | context) feeds the planner as a per-cell cost multiplier  c' = c * (1 + lambda * P(delay)).
"""
from __future__ import annotations
import itertools, random, time
import numpy as np

from .core import City, CostModel, plan, INF
from delivery.world import RUSH_PEAK

VARS = ["Weather", "RushHour", "Roadworks", "SensorOutage", "Congestion", "Delay"]
STATES = {"Weather": ["clear", "rain"], "RushHour": ["off", "peak"], "Roadworks": ["none", "active"],
          "SensorOutage": ["ok", "outage"], "Congestion": ["low", "high"], "Delay": ["on_time", "delayed"]}
EDGES = [("Weather", "Congestion"), ("RushHour", "Congestion"), ("Roadworks", "Congestion"),
         ("Weather", "Delay"), ("Roadworks", "Delay"), ("Congestion", "Delay"), ("SensorOutage", "Delay")]
PARENTS = {v: [a for a, b in EDGES if b == v] for v in VARS}
DELAY_FACTOR = 2.75          # delayed: realised cost > 2.75 x planned cost (= 1.25 x the usual slip factor 2.2 of this city)


# ------------------------------------------------------------------ 1. simulator
class DeliverySimulator:
    """Executes one planned depot -> destination route with random events and returns one record."""

    def __init__(self, city: City, seed=0):
        self.city, self.cm = city, CostModel(city)
        self.rng = random.Random(seed)
        self.cells = [c for c in city.free if c != city.depot and np.isfinite(self.cm.dist_from(city.depot, 0)[c])]
        self.cells = [c for c in self.cells if 20 <= self.cm.cost(city.depot, c, 0) <= 140]
        self._routes = {}
        self.base_slip = city.w.slip

    def route(self, goal, peak):
        key = (goal, peak)
        if key not in self._routes:
            r = plan(self.city.depot, [goal], self.city, self.cm, slot=2 if peak else 0)
            self._routes[key] = (r.cost, r.cells)
        return self._routes[key]

    def run(self):
        """One run = one depot -> destination leg executed by the SAME executor the daily loop uses (slips, skids, replanning),
        without the rival, under randomly drawn context variables."""
        from .legs import Executor, DayContext, p_congestion
        rng, city = self.rng, self.city
        weather = int(rng.random() < 0.30)
        rush = int(rng.random() < 0.50)
        roadworks = int(rng.random() < 0.18)
        sensor = int(rng.random() < 0.10)
        congestion = int(rng.random() < p_congestion(rush, weather, roadworks))
        goal = rng.choice(self.cells)
        planned = self.cm.cost(city.depot, goal, 2 if rush else 0)
        ctx = DayContext(city, 0, 0)
        ctx.weather, ctx.sensor = weather, sensor
        ctx.roadworks = frozenset([int(city.corr[goal])]) if roadworks else frozenset()
        ex = Executor(city, ctx, rng, rival=False)
        _, _, actual, ok, _ = ex.drive_leg(city.depot, goal, self.cm, 2 if rush else 0, bool(rush), bool(congestion), int(city.corr[goal]), cm_true=self.cm)
        if sensor and rng.random() < 0.7: actual += (0.20 + 0.15 * rng.random()) * planned          # wrong turn, re-plan
        delayed = int((not ok) or actual > DELAY_FACTOR * planned)
        return dict(Weather=weather, RushHour=rush, Roadworks=roadworks, SensorOutage=sensor,
                    Congestion=congestion, Delay=delayed, planned=planned, actual=actual, goal=goal)

    def generate(self, n):
        return [self.run() for _ in range(n)]


# ------------------------------------------------------------------ 2. CPTs by counting
def estimate_cpts(rows, alpha=1.0):
    """CPT[var] = (parents, table) with table[parent_state_tuple] = [P(0), P(1)] from counts (add-alpha smoothing)."""
    cpts = {}
    for v in VARS:
        ps = PARENTS[v]
        counts = {k: [alpha, alpha] for k in itertools.product((0, 1), repeat=len(ps))}
        for r in rows:
            counts[tuple(r[p] for p in ps)][r[v]] += 1
        tab = {k: [c[0] / (c[0] + c[1]), c[1] / (c[0] + c[1])] for k, c in counts.items()}
        cpts[v] = (ps, tab, {k: int(sum(c) - 2 * alpha) for k, c in counts.items()})
    return cpts


def cpt_text(cpts):
    out = []
    for v in VARS:
        ps, tab, cnt = cpts[v]
        out.append(f"P({v} = {STATES[v][1]} | {', '.join(ps) if ps else '-'})")
        for k in sorted(tab):
            cond = ", ".join(f"{p}={STATES[p][s]}" for p, s in zip(ps, k)) or "(prior)"
            out.append(f"    {cond:<60s} {tab[k][1]:.3f}   (n={cnt[k]})")
    return "\n".join(out)


# ------------------------------------------------------------------ 3. pgmpy network and exact inference
def build_pgmpy(cpts):
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    bn = DiscreteBayesianNetwork(EDGES)
    for v in VARS:
        ps, tab, _ = cpts[v]
        cols = list(itertools.product((0, 1), repeat=len(ps)))
        vals = [[tab[k][s] for k in cols] for s in (0, 1)]
        bn.add_cpds(TabularCPD(v, 2, vals, evidence=ps or None, evidence_card=[2] * len(ps) or None,
                               state_names={v: STATES[v], **{p: STATES[p] for p in ps}}))
    assert bn.check_model()
    return bn, VariableElimination(bn)


def exact(ve, var, state, evidence):
    ev = {k: STATES[k][s] for k, s in evidence.items()}
    q = ve.query([var], evidence=ev or None, show_progress=False)
    return float(q.values[STATES[var].index(state)])


# ------------------------------------------------------------------ 4. own rejection sampling
def sample_prior(cpts, n, rng):
    """Ancestral sampling of n joint samples with numpy (topological order: parents first)."""
    order = ["Weather", "RushHour", "Roadworks", "SensorOutage", "Congestion", "Delay"]
    S = {}
    for v in order:
        ps, tab, _ = cpts[v]
        if not ps: p1 = np.full(n, tab[()][1])
        else:
            p1 = np.zeros(n)
            for k, pr in tab.items():
                m = np.ones(n, dtype=bool)
                for p, s in zip(ps, k): m &= (S[p] == s)
                p1[m] = pr[1]
        S[v] = (rng.random(n) < p1).astype(np.int8)
    return S


def rejection_sampling(cpts, var, state, evidence, n, rng):
    """P(var = state | evidence) by rejection sampling: draw n prior samples, keep those that match the evidence."""
    S = sample_prior(cpts, n, rng)
    keep = np.ones(n, dtype=bool)
    for k, s in evidence.items(): keep &= (S[k] == s)
    acc = int(keep.sum())
    if acc == 0: return float("nan"), 0
    return float(np.mean(S[var][keep] == STATES[var].index(state))), acc


QUERIES = [
    ("Q1  P(Delay=delayed)", ("Delay", "delayed"), {}),
    ("Q2  P(Delay=delayed | RushHour=peak, Weather=rain)", ("Delay", "delayed"), {"RushHour": 1, "Weather": 1}),
    ("Q3  P(SensorOutage=outage | Delay=delayed)", ("SensorOutage", "outage"), {"Delay": 1}),
    ("Q4  P(SensorOutage=outage | Delay=delayed, Weather=rain)", ("SensorOutage", "outage"), {"Delay": 1, "Weather": 1}),
    ("Q5  P(RushHour=peak | Congestion=high)", ("RushHour", "peak"), {"Congestion": 1}),
    ("Q6  P(RushHour=peak | Congestion=high, Roadworks=active)", ("RushHour", "peak"), {"Congestion": 1, "Roadworks": 1}),
]


# ------------------------------------------------------------------ 5. per-cell risk multipliers
class RiskModel:
    def __init__(self, city: City, cpts):
        self.city = city
        self.bn, self.ve = build_pgmpy(cpts)
        self.table = {}
        for w, r, rw, so in itertools.product((0, 1), repeat=4):          # exact, Congestion is marginalised out
            self.table[(w, r, rw, so)] = exact(self.ve, "Delay", "delayed",
                                               {"Weather": w, "RushHour": r, "Roadworks": rw, "SensorOutage": so})

    def p_delay(self, weather, rush, roadworks, sensor): return self.table[(weather, rush, roadworks, sensor)]

    def cell_multiplier(self, weather, rush, roadworks_corridors=(), sensor=0):
        """array over all cells: 1 + lambda * P(delay | context of the cell)."""
        city = self.city
        m = np.ones(city.N)
        base = {rw: 1.0 + city.lam * self.p_delay(weather, rush, rw, sensor) for rw in (0, 1)}
        m[:] = base[0]
        for k in roadworks_corridors: m[city.corr == k] = base[1]
        return m


def save_cpts(cpts, path):
    import json
    json.dump({v: {"parents": ps, "table": {",".join(map(str, k)): t for k, t in tab.items()}, "counts": {",".join(map(str, k)): c for k, c in cnt.items()}}
               for v, (ps, tab, cnt) in cpts.items()}, open(path, "w"), indent=1)


def load_cpts(path):
    import json
    raw = json.load(open(path)); out = {}
    for v, d in raw.items():
        key = lambda s: tuple(int(x) for x in s.split(",")) if s else ()
        out[v] = (d["parents"], {key(k): t for k, t in d["table"].items()}, {key(k): c for k, c in d["counts"].items()})
    return out
