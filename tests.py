"""Self-checks. Run:  python tests.py   (about 1-2 minutes)"""
import itertools, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from members import stamp
from tower.core import City, CostModel, plan, held_karp
from tower import parcels as P, risk as R, dispatch as D
from tower.csp import ScheduleCSP
from tower.legs import LegGame, VAN_W, RIVAL_W

ok_count = 0
def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""), flush=True)
    assert cond, name
    ok_count += 1

print(stamp())
city = City(); cm = CostModel(city)
check("instance: fleet 3, capacity 7, 47 / 139 parcels, 12 slots, 2 bays, lambda 0.6",
      (city.fleet, city.cap, city.ext["parcels_per_day"], city.ext["stress_test_parcels"], city.H, city.bays, city.lam) == (3, 7, 47, 139, 12, 2, 0.6))
check("viva override: fleet_size=4 is read from the instance", City({"fleet_size": 4}).fleet == 4)
check("every special class has a capable vehicle", all(any(k in c for c in city.caps) for k in city.ext["special_parcel_classes"]))
g = city.w.stop_ids[1]
r = plan(city.depot, [g], city, cm)
check("plan(): A* cost equals cost() (Dijkstra) for one goal", abs(r.cost - cm.cost(city.depot, g)) < 1e-9, f"{r.cost}")
check("cost(a, a) = 0", cm.cost(g, g) == 0)
D5 = cm.matrix([city.depot] + city.w.stop_ids[:4]); hk, order = held_karp(D5)
brute = min(sum(D5[a][b] for a, b in zip((0,) + p, p + (0,))) for p in [tuple(i + 1 for i in q) for q in itertools.permutations(range(4))])
check("Held-Karp equals brute force on 4 stops", abs(hk - brute) < 1e-9)

# ---- CSP
for n in (47, 139):
    ps = P.make_parcels(city, n, seed=11, cm=cm); pts = [city.depot] + [p.cell for p in ps.parcels]
    csp = ScheduleCSP(city, ps, cm.matrix(pts, 0), cm.matrix(pts, 2), L=P.SLOT_LEN)
    check(f"CSP {n}: the planted schedule violates no constraint", csp.is_solution(ps.planted))
    b = csp.backtrack(time_limit=30); m = csp.min_conflicts(time_limit=60, max_steps=300000, seed=1)
    check(f"CSP {n}: backtracking solution is valid", b.solved and csp.is_solution(b.assignment))
    check(f"CSP {n}: min-conflicts solution is valid", m.solved and csp.is_solution(m.assignment))
bad = dict(b.assignment); pid = next(p.pid for p in ps.parcels if p.kind == "standard"); bad[pid] = (0, (ps.parcels[pid].e + 7) % 12)
check("CSP checker detects a window violation", csp.violations(bad)["a_window"] >= 1 or not csp.is_solution(bad))

# ---- Bayesian network
sim = R.DeliverySimulator(city, seed=3); rows = sim.generate(300); cpts = R.estimate_cpts(rows)
check("CPT rows sum to one", all(abs(sum(t) - 1) < 1e-12 for v in R.VARS for t in cpts[v][1].values()))
rm = R.RiskModel(city, cpts)
def joint(a):
    p = 1.0
    for v in R.VARS:
        ps_, tab, _ = cpts[v]; p *= tab[tuple(a[x] for x in ps_)][a[v]]
    return p
def enum(var, ev):
    num = den = 0.0
    for vals in itertools.product((0, 1), repeat=len(R.VARS)):
        a = dict(zip(R.VARS, vals))
        if any(a[k] != s for k, s in ev.items()): continue
        pj = joint(a); den += pj; num += pj * a[var]
    return num / den
for ev in ({}, {"RushHour": 1, "Weather": 1}, {"Delay": 1, "Roadworks": 1}):
    var = "Delay" if "Delay" not in ev else "SensorOutage"
    st = R.STATES[var][1]
    check(f"pgmpy exact = our enumeration for P({var}|{ev})", abs(R.exact(rm.ve, var, st, ev) - enum(var, ev)) < 1e-9)
est, acc = R.rejection_sampling(cpts, "Delay", "delayed", {"RushHour": 1}, 200000, np.random.default_rng(0))
check("rejection sampling (N = 200000) within 0.01 of exact", abs(est - R.exact(rm.ve, "Delay", "delayed", {"RushHour": 1})) < 0.01, f"{est:.4f}")
m = rm.cell_multiplier(1, 1, (1,), 0)
check("risk multipliers are >= 1 (keeps the A* heuristic admissible)", m.min() >= 1.0)

# ---- game
rng = random.Random(5); n_ok = 0
cells = [c for c in city.free if np.isfinite(cm.cost(c, city.depot))]
for _ in range(25):
    goal, a, rv = rng.sample(cells, 3)
    G = LegGame(city, cm, goal)
    for depth in (2, 3):
        best_ab = G.van_move(a, rv, depth)
        # plain minimax value of every root move
        def mm(a_, r_, d, van):
            if d == 0 or a_ == goal: return G.evaluate(a_, r_, VAN_W)
            if van: return max(mm(na, r_, d - 1, False) for _, na in G.van_moves(a_, r_))
            return min(mm(a_, nr, d - 1, True) for nr in G.rival_moves(a_, r_))
        vals = {na: mm(na, rv, depth - 1, False) for _, na in G.van_moves(a, rv)}
        n_ok += abs(vals[best_ab[1]] - max(vals.values())) < 1e-9
check("Alpha-Beta picks a move with the Minimax value (50 random positions)", n_ok == 50, f"{n_ok}/50")

# ---- dispatcher validation
env = D.TowerEnv(city, rm, 0)
for tool, args in (("plan_route", {"parcels": [999]}), ("plan_route", {"parcels": [1], "slot": 40}), ("simulate", {"plan_id": "plan77"}), ("reschedule", {"event": "road_closure", "target": 9, "slot": 1}),
                   ("query_risk", {"weather": "snow"}), ("teleport", {})):
    try: D.validate_call(env, tool, args); rejected = False
    except D.ValidationError: rejected = True
    check(f"validator rejects {tool} {args}", rejected)
check("validator accepts a correct call", D.validate_call(env, "plan_route", {"parcels": [1, 2], "risk_aware": "true", "slot": "3"}) == {"parcels": [1, 2], "risk_aware": True, "slot": 3})
print(f"\nall {ok_count} checks passed\n{stamp()}")
