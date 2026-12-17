"""All experiments of the semester project (tasks 2, 3, 4). Task 1 is in tower/rival.py.
Every table, figure and log line carries the members' stamp (delivery.stats.write_table / savefig / members.stamp)."""
from __future__ import annotations
import glob, json, math, os, time, random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from members import stamp, COURSE, CMS_IDS
from delivery.stats import mean_ci, wilson, savefig, write_table, PALETTE
import oel_instance as oi
from .core import City, CostModel, plan, path_cost, INF
from . import parcels as P
from .csp import ScheduleCSP
from . import risk as R
from .sim import DayRun, SLOT_REAL, KAPPA, BREAKDOWN_SLOTS
from .legs import DayContext
from . import dispatch as D

OUT = "outputs"
SEED = sum(int(x) for x in CMS_IDS) % 1000          # one seed derived from the CMS IDs for the two named instances


def log(m):
    if m.startswith("[T"): print(stamp(), flush=True)          # every section of the console output carries the stamp
    print(m, flush=True)


def dirs():
    for d in ("tables", "figures", "logs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)


# ============================================================================== city figure
def fig_city(city: City, ps=None, path=None, routes=None, title="Smart city delivery control tower", closed=None, notes=None):
    n = city.n
    cols = ["#9aa0a6", "#ffffff", "#d9c27a", "#b5d99c", "#7fb3d5"]          # blocked, road, grass?, ...
    fig, ax = plt.subplots(figsize=(9.6, 9.0))
    # terrain codes: -1 blocked, 0 road, 1 grass, 2 mud, 3 ford
    cmap = ListedColormap(["#4d4d4d", "#e6e6e6", "#c7e9b4", "#c9a66b", "#9ecae1"])
    ax.imshow(city.grid, cmap=cmap, vmin=-1, vmax=3)
    for k in range(1, n):
        pass
    ax.set_xticks(range(0, n, 4)); ax.set_yticks(range(0, n, 4))
    cx = (n - 1) / 2
    ax.axhline(cx, color="k", lw=0.6, ls=":"); ax.axvline(cx, color="k", lw=0.6, ls=":")
    names = {0: "N", 1: "E", 2: "S", 3: "W"}
    for k, (x, y) in {0: (cx, 1.2), 1: (n - 2, cx), 2: (cx, n - 1.2), 3: (1.3, cx)}.items():
        ax.text(x, y, f"corridor {k} ({names[k]})", ha="center", va="center", fontsize=11, weight="bold", bbox=dict(fc="white", ec="k", alpha=.8, pad=1.5))
    handles = [Patch(fc="#4d4d4d", label="obstacle"), Patch(fc="#e6e6e6", ec="k", label="road (cost 2)"), Patch(fc="#c7e9b4", label="grass (3)"),
               Patch(fc="#c9a66b", label="mud (4)"), Patch(fc="#9ecae1", label="ford (5)")]
    dr, dc = city.rc(city.depot)
    ax.scatter([dc], [dr], marker="s", s=260, c="#D55E00", ec="k", zorder=5)
    ax.text(dc, dr - 1.4, "depot", ha="center", fontsize=12, weight="bold", color="#D55E00")
    if ps is not None:
        for p in ps.parcels:
            r, c = city.rc(p.cell)
            col = {"standard": "#0072B2", "fragile": "#E69F00", "hazmat": "#CC79A7"}[p.kind]
            ax.scatter([c], [r], s=70, c=col, ec="k", lw=.6, zorder=4)
        handles += [plt.Line2D([], [], marker="o", ls="", mfc="#0072B2", mec="k", label="parcel (standard)"),
                    plt.Line2D([], [], marker="o", ls="", mfc="#E69F00", mec="k", label="parcel (fragile)"),
                    plt.Line2D([], [], marker="o", ls="", mfc="#CC79A7", mec="k", label="parcel (hazmat)")]
    if closed:
        for x in closed:
            r, c = city.rc(x); ax.scatter([c], [r], marker="X", s=120, c="#D55E00", ec="k", zorder=6)
        handles.append(plt.Line2D([], [], marker="X", ls="", mfc="#D55E00", mec="k", label="closed road segment"))
    for lab, cells, col in (routes or []):
        xs = [city.rc(x)[1] for x in cells]; ys = [city.rc(x)[0] for x in cells]
        ax.plot(xs, ys, "-", lw=3.2, color=col, label=lab, zorder=3, alpha=.9)
        handles.append(plt.Line2D([], [], color=col, lw=3.2, label=lab))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=12, frameon=True)
    ax.set_title(title)
    savefig(fig, path)


# ============================================================================== Task 2: CSP
def exp_csp(city: City, quick=False):
    log("[T2] fleet scheduling as a CSP")
    cm = CostModel(city)
    out = {}
    inst = {}
    for name, n in (("daily (47 parcels)", city.ext["parcels_per_day"]), (f"stress ({city.ext['stress_test_parcels']} parcels)", city.ext["stress_test_parcels"])):
        ps = P.make_parcels(city, n, seed=SEED, cm=cm)
        pts = [city.depot] + [p.cell for p in ps.parcels]
        csp = ScheduleCSP(city, ps, cm.matrix(pts, 0), cm.matrix(pts, 2), L=P.SLOT_LEN)
        inst[name] = (ps, csp)
    tl = 8.0 if quick else 30.0
    rows, res = [], {}
    for name, (ps, csp) in inst.items():
        runs = {"backtracking + MRV + forward checking": csp.backtrack(time_limit=tl),
                "backtracking, plain (no MRV, no forward checking)": csp.backtrack(time_limit=tl, use_mrv=False, use_fc=False),
                "min-conflicts": csp.min_conflicts(time_limit=tl, max_steps=300000, seed=SEED)}
        res[name] = {}
        for meth, r in runs.items():
            ok = r.solved and csp.is_solution(r.assignment)
            res[name][meth] = {"solved": bool(ok), "tried": r.tried, "seconds": r.seconds, "extra": {k: v for k, v in r.extra.items() if not isinstance(v, (dict, list))}}
            rows.append([name, meth, "yes" if ok else ("no (limit)" if not r.solved else "INVALID"), r.tried, f"{r.seconds:.2f}"])
            log(f"   {name:<22} {meth:<52} solved={ok} tried={r.tried} {r.seconds:.2f}s")
        out[name] = runs
    write_table(f"{OUT}/tables/T2_csp_main.csv", ["instance", "method", "solved", "assignments tried", "seconds"], rows,
                f"CSP, limit {tl:.0f} s per run, one run each, seed {SEED} derived from the CMS IDs; min-conflicts 'tried' = value changes")
    # robustness over seeds (the named instance may be easy or hard by chance)
    nseeds = 4 if quick else 12
    rows2, rob = [], {}
    for name, n in (("daily (47 parcels)", city.ext["parcels_per_day"]), (f"stress ({city.ext['stress_test_parcels']} parcels)", city.ext["stress_test_parcels"])):
        data = {"bt": [], "mc": []}
        for sd in range(nseeds):
            ps = P.make_parcels(city, n, seed=5000 + sd, cm=cm)
            pts = [city.depot] + [p.cell for p in ps.parcels]
            csp = ScheduleCSP(city, ps, cm.matrix(pts, 0), cm.matrix(pts, 2), L=P.SLOT_LEN)
            data["bt"].append(csp.backtrack(time_limit=6.0)); data["mc"].append(csp.min_conflicts(time_limit=12.0, max_steps=200000, seed=sd))
        for key, lab in (("bt", "backtracking + MRV + FC"), ("mc", "min-conflicts")):
            rs = data[key]; ok = [r for r in rs if r.solved]
            k = len(ok); p, lo, hi = wilson(k, len(rs))
            t = [r.seconds for r in ok]; tr = [r.tried for r in ok]
            rows2.append([name, lab, f"{k}/{len(rs)} ({100*p:.0f}% [{100*lo:.0f}, {100*hi:.0f}])", f"{np.median(tr):.0f}" if tr else "-", f"{np.median(t):.2f}" if t else "-"])
            rob[(name, key)] = {"solved": k, "n": len(rs), "median_tried": float(np.median(tr)) if tr else None, "median_s": float(np.median(t)) if t else None}
        log(f"   robustness {name}: BT {rob[(name,'bt')]['solved']}/{nseeds}, MC {rob[(name,'mc')]['solved']}/{nseeds}")
    write_table(f"{OUT}/tables/T2_csp_robustness.csv", ["instance family", "method", "solved (95% Wilson CI)", "median assignments tried (solved)", "median seconds (solved)"], rows2,
                f"{nseeds} different random instances per family; limit 6 s (backtracking) / 12 s (min-conflicts)")
    # solution of the daily instance: table + Gantt
    ps, csp = inst["daily (47 parcels)"]
    sol = out["daily (47 parcels)"]["backtracking + MRV + forward checking"].assignment
    rows3 = [[p.pid + 1, p.cell, city.rc(p.cell), p.kind, f"{p.e}-{p.e+p.wid-1}", sol[p.pid][0], sol[p.pid][1]] for p in ps.parcels]
    write_table(f"{OUT}/tables/T2_daily_schedule.csv", ["parcel", "cell id", "(row, col)", "class", "window (slots)", "vehicle", "slot"], [[str(c).replace(",", ";") for c in r] for r in rows3],
                "Daily schedule found by backtracking + MRV + forward checking")
    viol = csp.violations(sol)
    cons = [["(a) delivery window", "slot in [e, e+2]", "unary, in the domain"], ["(b) capability", "fragile/hazmat only on capable vehicles (vehicle 1)", "unary, in the domain"],
            ["(c) capacity", f"<= {city.cap} parcels per trip", "per (vehicle, slot)"],
            ["(d) travel time", f"cheapest-insertion round trip, OEL cost matrix of the slot, <= {P.SLOT_LEN:.0f}", "per (vehicle, slot), checked with cost()"],
            ["(e) depot bays", f"at most {city.bays} vehicles leave in a slot", "per slot"],
            ["(f) twist rule", "hazmat is not driven in rush-hour slots; peak slots use the peak cost matrix", "unary + (d)"]]
    write_table(f"{OUT}/tables/T2_constraints.csv", ["constraint", "meaning", "scope"], [[x.replace(",", ";") for x in r] for r in cons], "Constraints of the scheduling CSP")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    colors = {"standard": PALETTE[0], "fragile": PALETTE[1], "hazmat": PALETTE[4]}
    trips = {}
    for pid, (v, s) in sol.items(): trips.setdefault((v, s), []).append(pid)
    for (v, s), g in trips.items():
        ax.barh(v, 0.9, left=s, color=PALETTE[2] if len(g) < 7 else PALETTE[5], ec="k")
        ax.text(s + 0.45, v, f"{len(g)}", ha="center", va="center", fontsize=14, weight="bold")
    for s in range(city.H):
        if city.is_peak(s): ax.axvspan(s, s + 1, color="#f0e442", alpha=.25, zorder=0)
    ax.set_yticks(range(city.fleet)); ax.set_yticklabels([f"vehicle {v}" + (" (fragile+hazmat)" if len(city.caps[v]) > 1 else "") for v in range(city.fleet)])
    ax.set_xticks(np.arange(city.H) + .45); ax.set_xticklabels(range(city.H)); ax.set_xlabel("slot (yellow = rush hour); number = parcels in the trip"); ax.set_xlim(0, city.H)
    ax.invert_yaxis()
    ax.legend(handles=[Patch(fc=PALETTE[2], ec='k', label='trip with fewer than 7 parcels'), Patch(fc=PALETTE[5], ec='k', label='full trip (7 parcels = capacity)'), Patch(fc='#f0e442', alpha=.4, label='rush-hour slot')], loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=12)
    savefig(fig, f"{OUT}/figures/T2_gantt.png", "Task 2: daily schedule (one trip per vehicle and slot)")
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
    names = list(inst); meths = list(out[names[0]]); x = np.arange(len(names)); wd = 0.27
    for i, m in enumerate(meths):
        ax[0].bar(x + (i - 1) * wd, [max(1, res[n][m]["tried"]) for n in names], wd, label=m, color=PALETTE[i])
        ax[1].bar(x + (i - 1) * wd, [max(1e-3, res[n][m]["seconds"]) for n in names], wd, color=PALETTE[i])
    for a, yl in zip(ax, ("assignments tried (log)", "run time in s (log)")):
        a.set_yscale("log"); a.set_xticks(x); a.set_xticklabels(names); a.set_ylabel(yl)
    ax[0].legend(fontsize=9.5, loc="upper left")
    savefig(fig, f"{OUT}/figures/T2_methods.png", "Task 2: backtracking vs min-conflicts (named instances)")
    fig_city(city, inst["daily (47 parcels)"][0], f"{OUT}/figures/city_daily.png", title="Daily instance: depot, 47 parcels, corridors")
    return {"main": res, "robust": {f"{k[0]}|{k[1]}": v for k, v in rob.items()}, "violations_daily_solution": viol, "seed": SEED,
            "planted_attempts": {n: inst[n][0].attempts for n in inst}, "slot_len": P.SLOT_LEN}


# ============================================================================== Task 3: risk
def exp_risk(city: City, quick=False, n_runs=None):
    log("[T3] delivery risk: simulator, CPTs by counting, pgmpy exact inference, rejection sampling")
    n_runs = n_runs or (500 if quick else 3000)
    t0 = time.time()
    sim = R.DeliverySimulator(city, seed=SEED)
    rows = sim.generate(n_runs)
    log(f"   {n_runs} simulator runs in {time.time()-t0:.0f} s; delayed in {100*np.mean([r['Delay'] for r in rows]):.1f}% of runs")
    cpts = R.estimate_cpts(rows)
    R.save_cpts(cpts, f"{OUT}/cpts.json")
    with open(f"{OUT}/tables/T3_cpts.txt", "w") as f:
        f.write(f"{stamp()}\n{COURSE}\nCPTs estimated by counting {n_runs} simulator runs (add-one smoothing)\n\n{R.cpt_text(cpts)}\n")
    rm = R.RiskModel(city, cpts)
    # exact queries and rejection sampling
    rng = np.random.default_rng(SEED)
    qrows, qres = [], {}
    reps = 20 if quick else 100
    for name, (var, st), ev in R.QUERIES:
        e = R.exact(rm.ve, var, st, ev)
        rec = {"exact": e}
        for N in (1000, 100000):
            est, acc = R.rejection_sampling(cpts, var, st, ev, N, rng)
            errs, accs = [], []
            for _ in range(reps if N == 1000 else max(10, reps // 5)):
                x, a = R.rejection_sampling(cpts, var, st, ev, N, rng)
                if not math.isnan(x): errs.append(abs(x - e)); accs.append(a)
            m, h, _ = mean_ci(errs)
            rec[N] = {"estimate": est, "accepted": acc, "abs_error": abs(est - e), "mean_abs_err": m, "ci": h, "reps": len(errs)}
        qres[name] = rec
        qrows.append([name.replace(",", ";"), f"{e:.4f}", f"{rec[1000]['estimate']:.4f}", rec[1000]["accepted"], f"{rec[1000]['mean_abs_err']:.4f} ± {rec[1000]['ci']:.4f}",
                      f"{rec[100000]['estimate']:.4f}", rec[100000]["accepted"], f"{rec[100000]['mean_abs_err']:.4f} ± {rec[100000]['ci']:.4f}"])
        log(f"   {name}: exact {e:.4f}  RS1000 {rec[1000]['estimate']:.4f}  RS100000 {rec[100000]['estimate']:.4f}")
    write_table(f"{OUT}/tables/T3_queries.csv", ["query", "exact (pgmpy)", "rejection N=1000", "accepted", "mean |error| ± CI (repeats)", "rejection N=100000", "accepted", "mean |error| ± CI"], qrows,
                f"Exact inference vs our own rejection sampling; error columns: mean absolute error over {reps} repeats (N=1000) / {max(10, reps // 5)} repeats (N=100000)")
    # explaining away summary
    ea = [("Q3 vs Q4: sensor outage given a delay, then also told that it rains", qres[R.QUERIES[2][0]]["exact"], qres[R.QUERIES[3][0]]["exact"]),
          ("Q5 vs Q6: rush hour given high congestion, then also told that there are roadworks", qres[R.QUERIES[4][0]]["exact"], qres[R.QUERIES[5][0]]["exact"])]
    # error vs N
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    Ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
    qs = R.QUERIES[1:3] + R.QUERIES[4:5]
    for i, (name, (var, st), ev) in enumerate(qs):
        e = R.exact(rm.ve, var, st, ev); errs = []
        for N in Ns:
            xs = [R.rejection_sampling(cpts, var, st, ev, N, rng)[0] for _ in range(20)]
            errs.append(np.nanmean([abs(x - e) for x in xs]))
        ax.plot(Ns, errs, "o-", lw=2.5, label=name.split("  ")[0] + " " + name.split("  ")[1][:42])
    ax.plot(Ns, [0.5 / math.sqrt(N) for N in Ns], "k--", label="0.5 / sqrt(N)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of prior samples N"); ax.set_ylabel("mean |estimate - exact|"); ax.legend(fontsize=9)
    savefig(fig, f"{OUT}/figures/T3_rejection.png", "Task 3: rejection sampling converges to the exact answer")
    # BN diagram with every node labelled
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.axis("off")
    pos = {"Weather": (0.1, 0.8), "RushHour": (0.1, 0.5), "Roadworks": (0.1, 0.2), "SensorOutage": (0.55, 0.05), "Congestion": (0.5, 0.5), "Delay": (0.9, 0.5)}
    lab = {"Weather": "Weather\n(clear / rain)", "RushHour": "RushHour\n(off / peak)", "Roadworks": "Roadworks\n(none / active)", "SensorOutage": "SensorOutage\n(ok / outage)",
           "Congestion": "Congestion\n(low / high)", "Delay": "Delay\n(on time / delayed)"}
    boxes = {}
    for k, (x, y) in pos.items():
        boxes[k] = ax.text(x, y, lab[k], ha="center", va="center", fontsize=13, weight="bold", zorder=3,
                           bbox=dict(boxstyle="round,pad=0.5", fc="#d6ecff" if k not in ("Delay", "Congestion") else ("#ffe3b3" if k == "Congestion" else "#ffc9c9"), ec="k"))
    for a_, b_ in R.EDGES:
        ax.annotate("", xy=pos[b_], xytext=pos[a_], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#333", mutation_scale=26, patchA=boxes[a_].get_bbox_patch(), patchB=boxes[b_].get_bbox_patch(),
                                    shrinkA=4, shrinkB=4, connectionstyle="arc3,rad=0.06"))
    ax.text(0.5, 0.97, "causes (blue)  ->  congestion (orange)  ->  delay (red)", ha="center", fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    savefig(fig, f"{OUT}/figures/T3_network.png", "Task 3: structure of the delivery-risk Bayesian network")
    # risk-aware route example
    ex = risk_route_example(city, rm)
    out = {"n_runs": n_runs, "p_delay": float(np.mean([r["Delay"] for r in rows])), "queries": {k: {kk: vv for kk, vv in v.items()} for k, v in qres.items()}, "explaining_away": ea,
           "route_example": ex, "risk_table": {f"{k}": v for k, v in rm.table.items()}, "reps": reps}
    return out, rm, cpts


def risk_route_example(city: City, rm: R.RiskModel):
    """Find a delivery whose cheapest route changes when the planner uses c * (1 + lambda * P(delay))."""
    log("   searching a route that changes because of the risk")
    scen = dict(weather=1, rush=1, roadworks=(1,), sensor=0)         # rain, rush hour, roadworks in the corridor of the depot (east)
    mult = rm.cell_multiplier(scen["weather"], scen["rush"], scen["roadworks"], scen["sensor"])
    cm0, cm1 = CostModel(city), CostModel(city, risk=mult)
    slot = 2
    d0 = cm0.dist_from(city.depot, slot)
    cand = [c for c in city.free if np.isfinite(d0[c]) and 40 <= d0[c] <= 120 and np.isfinite(cm0.cost(c, city.depot, slot))]
    random.Random(SEED).shuffle(cand)
    best = None
    cmap0, cmap1 = cm0.cost_map(slot), cm1.cost_map(slot)
    for g in cand[:120]:
        r0 = plan(city.depot, [g], city, cm0, slot=slot); r1 = plan(city.depot, [g], city, cm1, slot=slot)
        if not (r0.ok and r1.ok) or r0.cells == r1.cells: continue
        base0 = path_cost(city, cm0, r0.cells, slot); base1 = path_cost(city, cm0, r1.cells, slot)
        risk0 = path_cost(city, cm1, r0.cells, slot); risk1 = path_cost(city, cm1, r1.cells, slot)
        gain = risk0 - risk1
        if gain > 0 and (best is None or gain > best["gain"]):
            exp0 = sum(cmap0[x] * (mult[x] - 1) / city.lam for x in r0.cells[1:]) if False else None
            best = dict(goal=int(g), goal_rc=city.rc(g), base_cost_plain_route=base0, base_cost_risk_route=base1, risk_cost_plain_route=risk0, risk_cost_risk_route=risk1,
                        gain=gain, cells_plain=r0.cells, cells_risk=r1.cells,
                        share_in_roadworks_plain=float(np.mean([city.corr[x] in scen["roadworks"] for x in r0.cells[1:]])),
                        share_in_roadworks_risk=float(np.mean([city.corr[x] in scen["roadworks"] for x in r1.cells[1:]])))
    if best is None: return {"found": False}
    pr = rm.p_delay(1, 1, 1, 0), rm.p_delay(1, 1, 0, 0)
    best["p_delay_in_roadworks"], best["p_delay_elsewhere"] = pr
    best["scenario"] = "rain, rush hour (slot 2), roadworks in corridor 1 (east, where the depot is), sensors ok"
    best["found"] = True
    rows = [["plain A* (cost c)", f"{best['base_cost_plain_route']:.1f}", f"{best['risk_cost_plain_route']:.1f}", f"{100*best['share_in_roadworks_plain']:.0f}%"],
            ["risk-aware A* (cost c(1+lambda P))", f"{best['base_cost_risk_route']:.1f}", f"{best['risk_cost_risk_route']:.1f}", f"{100*best['share_in_roadworks_risk']:.0f}%"]]
    write_table(f"{OUT}/tables/T3_route_example.csv", ["planner", "base cost of its route", "risk-adjusted cost of its route", "share of the route inside the roadworks corridor"], rows,
                f"Depot -> cell {best['goal_rc']}; scenario: {best['scenario']}; P(delay) = {pr[0]:.2f} inside roadworks, {pr[1]:.2f} elsewhere; lambda = {city.lam}")
    fig_city(city, None, f"{OUT}/figures/T3_route_change.png", routes=[("plain route", best["cells_plain"], PALETTE[3]), ("risk-aware route", best["cells_risk"], PALETTE[0])],
             title="Task 3: the route changes because of the risk (rain, rush hour, roadworks east)")
    for k in ("cells_plain", "cells_risk"): best[k] = [int(x) for x in best[k]]
    return best


# ============================================================================== Task 4: integrated comparison
def exp_integrated(city: City, rm, quick=False, days=None):
    days = days or (4 if quick else 30)
    log(f"[T4] daily loop: C0 / C1 / C2 over {days} simulated days")
    sh = {}
    runs = {c: [] for c in ("C0", "C1", "C2")}
    t0 = time.time()
    for d in range(days):
        for cfg in runs:
            r = DayRun(city, rm, d, cfg, shared=sh).run(); runs[cfg].append(r)
        if (d + 1) % 5 == 0: log(f"   day {d+1}/{days}   {time.time()-t0:.0f} s")
        sh = {k: v for k, v in sh.items() if (k[1] == d if isinstance(k, tuple) and len(k) > 1 and isinstance(k[1], int) else True)} if False else sh
    metrics = {"on_time": "on-time rate", "route_cost": "total route cost", "interceptions": "rival interceptions", "delivered": "delivered share", "replans": "A* replans", "mean_lateness": "mean lateness (slots)"}
    res = {}
    rows = []
    for key, lab in metrics.items():
        row = [lab]
        for cfg in runs:
            m, h, n = mean_ci([r[key] for r in runs[cfg]]); res.setdefault(cfg, {})[key] = {"mean": m, "ci": h, "n": n}
            row.append(f"{m:.3f} ± {h:.3f}" if key in ("on_time", "delivered", "mean_lateness") else f"{m:.0f} ± {h:.0f}")
        rows.append(row)
    write_table(f"{OUT}/tables/T4_comparison.csv", ["metric (per day, mean ± 95% CI)", "C0 OEL planner only", "C1 + CSP schedule", "C2 + risk-aware costs"], rows,
                f"{days} simulated days, 47 parcels/day, disruptions at slots 4 (road closure), 5 (breakdown), 10 (rival swarm); same days for the three configurations")
    # paired differences
    prow, paired = [], {}
    for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2")):
        for key in ("on_time", "route_cost", "interceptions"):
            diff = [y[key] - x[key] for x, y in zip(runs[a], runs[b])]
            m, h, n = mean_ci(diff); paired[f"{b}-{a}|{key}"] = {"mean": m, "ci": h}
            prow.append([f"{b} - {a}", metrics[key], f"{m:+.3f} ± {h:.3f}" if key == "on_time" else f"{m:+.0f} ± {h:.0f}", "yes" if abs(m) > h else "no"])
    write_table(f"{OUT}/tables/T4_paired.csv", ["difference (same day)", "metric", "mean difference ± 95% CI", "CI excludes 0"], prow, f"Paired differences over {days} days")
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 5.2))
    for a, key, yl in zip(ax, ("on_time", "route_cost", "interceptions"), ("on-time rate", "total route cost per day", "rival interceptions per day")):
        a.bar(range(3), [res[c][key]["mean"] for c in runs], yerr=[res[c][key]["ci"] for c in runs], color=PALETTE[:3], capsize=7, ec="k")
        a.set_xticks(range(3)); a.set_xticklabels(["C0\nOEL only", "C1\n+ CSP", "C2\n+ risk-aware"]); a.set_ylabel(yl)
        for i, c in enumerate(runs): a.text(i, res[c][key]["mean"] / 2, f"{res[c][key]['mean']:.2f}" if key == "on_time" else f"{res[c][key]['mean']:.0f}", ha="center", color="white", fontsize=14, weight="bold")
    savefig(fig, f"{OUT}/figures/T4_comparison.png", f"Task 4: C0 vs C1 vs C2 over {days} days (mean, 95% CI)")
    # one demo day with events
    demo = DayRun(city, rm, 0, "C2", shared=sh, verbose=False); r = demo.run()
    ev_rows = [[i, m.replace(",", ";")] for i, m in enumerate(demo.log)]
    write_table(f"{OUT}/tables/T4_demo_day_log.csv", ["#", "event / reschedule"], ev_rows, "Day 0, configuration C2: disruptions and the reschedules they trigger")
    per_day = {c: [{k: (float(v) if isinstance(v, (int, float, np.floating)) else None) for k, v in r.items() if k in metrics or k in ("day",)} for r in runs[c]] for c in runs}
    resched = [info for r in runs["C1"] for (kind, info) in r["csp"] if kind != "initial"]
    rs = {"n": len(resched), "solved": sum(1 for i in resched if i["solved"]), "mean_seconds": float(np.mean([i["seconds"] for i in resched])) if resched else 0.0,
          "relaxed_mean": float(np.mean([len(set(i["relaxed"])) for i in resched])) if resched else 0.0}
    return {"days": days, "res": res, "paired": paired, "per_day": per_day, "kappa": KAPPA, "slot_real": SLOT_REAL, "breakdown_slots": BREAKDOWN_SLOTS,
            "reschedule_stats": rs, "demo_log": demo.log}


# ============================================================================== Task 4: dispatcher
def exp_stress_days(city: City, rm, quick=False, days=None):
    """Busy days: the stress-test size (139 parcels) instead of 47, where the schedule matters because capacity is tight."""
    days = days or (2 if quick else 10)
    n = city.ext["stress_test_parcels"]
    log(f"[T4] busy days: {n} parcels per day, C0 / C1 / C2 over {days} days")
    sh, runs, t0 = {}, {c: [] for c in ("C0", "C1", "C2")}, time.time()
    for d in range(days):
        for cfg in runs: runs[cfg].append(DayRun(city, rm, 500 + d, cfg, shared=sh, n_parcels=n).run())
        log(f"   day {d+1}/{days}   {time.time()-t0:.0f} s")
    res, rows = {}, []
    for key, lab in (("on_time", "on-time rate"), ("route_cost", "total route cost"), ("interceptions", "rival interceptions"), ("delivered", "delivered share"), ("mean_lateness", "mean lateness (slots)")):
        row = [lab]
        for cfg in runs:
            m, h, k = mean_ci([r[key] for r in runs[cfg]]); res.setdefault(cfg, {})[key] = {"mean": m, "ci": h, "n": k}
            row.append(f"{m:.3f} ± {h:.3f}" if key in ("on_time", "delivered", "mean_lateness") else f"{m:.0f} ± {h:.0f}")
        rows.append(row)
    write_table(f"{OUT}/tables/T4_busy_days.csv", ["metric (per day, mean ± 95% CI)", "C0 OEL planner only", "C1 + CSP schedule", "C2 + risk-aware costs"], rows,
                f"{days} busy days with {n} parcels each (stress-test size), same disruptions")
    paired = {}
    for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2")):
        for key in ("on_time", "route_cost", "interceptions", "delivered"):
            m, h, _ = mean_ci([y[key] - x[key] for x, y in zip(runs[a], runs[b])]); paired[f"{b}-{a}|{key}"] = {"mean": m, "ci": h}
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 5.2))
    for a_, key, yl in zip(ax, ("on_time", "delivered", "route_cost"), ("on-time rate", "delivered share", "total route cost per day")):
        a_.bar(range(3), [res[c][key]["mean"] for c in runs], yerr=[res[c][key]["ci"] for c in runs], color=PALETTE[:3], capsize=7, ec="k")
        a_.set_xticks(range(3)); a_.set_xticklabels(["C0\nOEL only", "C1\n+ CSP", "C2\n+ risk-aware"]); a_.set_ylabel(yl)
        for i, c in enumerate(runs): a_.text(i, res[c][key]["mean"] / 2, f"{res[c][key]['mean']:.2f}" if key != "route_cost" else f"{res[c][key]['mean']:.0f}", ha="center", color="white", fontsize=14, weight="bold")
    savefig(fig, f"{OUT}/figures/T4_busy_days.png", f"Task 4: busy days ({n} parcels), {days} days (mean, 95% CI)")
    return {"days": days, "n": n, "res": res, "paired": paired}


def exp_dispatch(city: City, rm, quick=False):
    log("[T4] LLM dispatcher harness")
    logp = f"{OUT}/logs/dispatcher_log.jsonl"
    with open(logp, "w") as f: f.write(json.dumps({"stamp": stamp(), "note": "every run of the 10 requests; failures = wrong_tool / invented_value / format_error / wrong_value"}) + "\n")
    env = D.TowerEnv(city, rm, 0)
    out = {}
    runs = [("scripted, perfect (not an LLM)", D.ScriptedBackend(env), True), ("scripted with injected faults, validator ON (not an LLM)", D.ScriptedBackend(env, D.FAULTS), True),
            ("scripted with injected faults, validator OFF (not an LLM)", D.ScriptedBackend(env, D.FAULTS), False)]
    rows = []
    for lab, be, val in runs:
        res = D.run_eval(be, city, rm, validate=val, label=lab, log_path=logp)
        out[lab] = res
        ok = sum(r["success"] for r in res)
        kinds = {}
        for r in res:
            for fk in r["failures"]: kinds[fk] = kinds.get(fk, 0) + 1
        rows.append([lab, f"{ok}/10", kinds.get("wrong_tool", 0), kinds.get("invented_value", 0), kinds.get("format_error", 0), kinds.get("wrong_value", 0)])
        log(f"   {lab}: {ok}/10 {kinds}")
    # real LLM traces (produced by run_llm_eval.py with a cloud Gemini API key in .env)
    real = {}
    for fp in sorted(glob.glob(f"{OUT}/llm/*.jsonl")):
        recs = [json.loads(l) for l in open(fp) if l.startswith("{") and '"stamp"' not in l[:12]]
        recs = [r for r in recs if "success" in r]
        if recs:
            key = os.path.basename(fp)[:-6]; ok = sum(r["success"] for r in recs)
            kinds = {}
            for r in recs:
                for fk in r["failures"]: kinds[fk] = kinds.get(fk, 0) + 1
            real[key] = {"n": len(recs), "ok": ok, "kinds": kinds}
            rows.append([f"REAL LLM: {key}", f"{ok}/{len(recs)}", kinds.get("wrong_tool", 0), kinds.get("invented_value", 0), kinds.get("format_error", 0), kinds.get("wrong_value", 0)])
    write_table(f"{OUT}/tables/T4_dispatcher.csv", ["backend", "requests solved", "wrong tool", "invented value (rejected/failed call)", "format error", "wrong value in answer"], rows,
                "10 plain-language requests; the three 'scripted' rows test the harness only (a script is not a language model)")
    return {"scripted": {k: {"ok": sum(r["success"] for r in v), "n": len(v), "failures": [r["failures"] for r in v]} for k, v in out.items()}, "real_llm": real,
            "requests": [r["request"] for r in out[runs[0][0]]], "log_path": logp}


def exp_extra_visuals(city: City):
    fig_city(city, None, f"{OUT}/figures/city_disruptions.png", closed=city.closure_cells(2), title="Road closure of corridor 2 (slot 4): the closed segment")
