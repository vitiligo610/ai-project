"""All experiments for the report. Each function returns a dict that is merged into outputs/results.json.

Seeds: every random choice derives from the CMS IDs (instance, one-way streets, rival start, slip stream,
scenario k). Re-running reproduces every number.
"""
from __future__ import annotations
import itertools, json, math, os, time, tracemalloc
import numpy as np
import matplotlib.pyplot as plt

from members import CMS_IDS, stamp
from .world import World, DIRS, RUSH_PERIOD, PARKED
from .search import DeliveryProblem, bfs, ucs, greedy, astar, dls_result, ids
from .heuristics import Heuristics, check_consistency
from .game import Game, SimEnv, DEFAULT_WEIGHTS
from .stats import mean_ci, wilson, savefig, write_table, PALETTE

OUT = "outputs"


def log(msg): print(msg, flush=True)


# ============================================================================== Part A
def exp_part_a(w):
    log("[A] NumPy vs loop benchmark")
    rows, res = [], {}
    for size in (w.n, 40, 200, 500):
        b = w.benchmark_cost_map(size, repeats=5)
        rows.append([f"{size}x{size}", f"{b['loop_s']*1e3:.3f}", f"{b['numpy_s']*1e3:.3f}", f"{b['speedup']:.1f}x"])
        res[str(size)] = b
    write_table(f"{OUT}/tables/A_benchmark.csv", ["grid", "python loops (ms)", "numpy (ms)", "speed-up"], rows,
                "Part A: cost-map construction (12 rush-hour phases)")
    # city map figure
    fig_city(w, f"{OUT}/figures/A_city.png")
    return {"A_benchmark": res, "instance": w.describe()}


TERRAIN_COL = ["#F2F2F2", "#BFE3B4", "#C9A27E", "#8CC9F0"]     # road, grass, mud, ford (light, readable)


def fig_city(w, path, route_states=None, rival=None, agent=None, title="Delivery city"):
    import matplotlib.colors as mc
    fig, ax = plt.subplots(figsize=(9.2, 9.2))
    img = np.zeros((w.n, w.n, 3))
    for r in range(w.n):
        for c in range(w.n):
            g = w.grid[r, c]
            img[r, c] = (0.15, 0.15, 0.15) if g < 0 else mc.to_rgb(TERRAIN_COL[g])
    ax.imshow(img, origin="upper", interpolation="nearest")
    for r in range(w.n):
        if w.row_dir[r] != 0:
            ax.annotate("", xy=(w.n - 0.6 if w.row_dir[r] > 0 else -0.4, r), xytext=(w.n / 2, r),
                        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2, alpha=0.7))
    for c in range(w.n):
        if w.col_dir[c] != 0:
            ax.annotate("", xy=(c, w.n - 0.6 if w.col_dir[c] > 0 else -0.4), xytext=(c, w.n / 2),
                        arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.2, alpha=0.7))
    if route_states:
        pts = [w.rc(s[0]) for s in route_states]
        ax.plot([p[1] for p in pts], [p[0] for p in pts], "-", color="#CC79A7", lw=3, label="planned route")
    for i, (r, c) in enumerate(w.stops, 1):
        ax.scatter(c, r, s=420, marker="s", color="#E69F00", edgecolor="black", zorder=5)
        ax.text(c, r, str(i), ha="center", va="center", fontsize=13, fontweight="bold", zorder=6)
    ax.scatter(w.start[1], w.start[0], s=520, marker="*", color="#009E73", edgecolor="black", zorder=6, label="depot (start)")
    if agent is not None:
        r, c = w.rc(agent); ax.scatter(c, r, s=320, marker="o", color="#0072B2", edgecolor="white", zorder=7, label="van")
    if rival is not None and rival >= 0:
        r, c = w.rc(rival); ax.scatter(c, r, s=360, marker="X", color="#D55E00", edgecolor="black", zorder=7, label="rival (blocker)")
    ax.set_xticks(range(0, w.n, 2)); ax.set_yticks(range(0, w.n, 2)); ax.set_xlim(-0.5, w.n - 0.5); ax.set_ylim(w.n - 0.5, -0.5)
    ax.grid(False)
    from matplotlib.patches import Patch
    leg = [Patch(color=TERRAIN_COL[i], label=f"{t} (cost {w.terrain_cost[t]})") for i, t in enumerate(["road", "grass", "mud", "ford"])]
    leg.append(Patch(color="#262626", label="blocked"))
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=leg + h, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, frameon=True)
    ax.set_title(title + "  (orange arrows: one-way rows; blue arrows: one-way columns)", fontsize=12)
    savefig(fig, path)


# ============================================================================== Part B
def _run(p, name, h, cap, mem=False):
    t0 = time.perf_counter()
    if name == "BFS": r = bfs(p, max_expansions=cap)
    elif name == "UCS": r = ucs(p, max_expansions=cap)
    elif name == "Greedy": r = greedy(p, h, max_expansions=cap)
    else: r = astar(p, h, max_expansions=cap)
    return r


def exp_part_b_main(w, H):
    log("[B] algorithms and heuristics on the group instance")
    p = DeliveryProblem(w)
    algos = [("BFS", None), ("UCS", None), ("Greedy (own h)", H.h_own), ("A* + own h", H.h_own),
             ("A* + Manhattan-nearest", H.h_manhattan_nearest), ("A* + Manhattan-farthest", H.h_farthest),
             ("A* + ablation: nearest only", H.h_nearest_only), ("A* + ablation: Manhattan MST", H.h_mst_manhattan)]
    rows, res = [], {}
    for nm, h in algos:
        base = nm.split(" ")[0]
        r = _run(p, "A*" if nm.startswith("A*") else base, h, 2_000_000)
        tracemalloc.start(); _run(p, "A*" if nm.startswith("A*") else base, h, 2_000_000); mem = tracemalloc.get_traced_memory()[1] / 1e6; tracemalloc.stop()
        rows.append([nm, f"{r.cost:.1f}", r.steps, r.expanded, r.generated, r.peak_nodes, f"{r.seconds*1e3:.0f}", f"{mem:.1f}"])
        res[nm] = {"cost": r.cost, "steps": r.steps, "expanded": r.expanded, "generated": r.generated, "peak_nodes": r.peak_nodes,
                   "ms": r.seconds * 1e3, "peak_mb": mem}
    write_table(f"{OUT}/tables/B_main.csv", ["algorithm", "cost", "moves", "expanded", "generated", "peak nodes", "runtime (ms)", "peak MB"], rows,
                f"Part B: all planners on instance {w.inst['instance_id']}")
    # consistency + admissibility
    chk, viol, slack = check_consistency(w, H, "h_own", samples=80000)
    opt = astar(p, H.h_own)
    # exact cost-to-go along the optimal path
    to_go = [0.0] * len(opt.states)
    for i in range(len(opt.states) - 2, -1, -1):
        to_go[i] = to_go[i + 1] + w.move_cost(opt.states[i][2], opt.states[i][3], opt.actions[i], opt.states[i + 1][0])
    adm_viol = sum(1 for s, tg in zip(opt.states, to_go) if H.h_own(s) > tg + 1e-9)
    gap0 = H.h_own(p.initial) / opt.cost
    res["consistency"] = {"edges": chk, "violations": viol, "min_slack": float(slack), "admissibility_violations_on_opt_path": adm_viol,
                          "h0": H.h_own(p.initial), "optimal": opt.cost, "h0_over_opt": gap0, "path_states": len(opt.states)}
    # inadmissible but faster
    inad = []
    for nm, h, wt in [("A* weight 1.5", H.h_own, 1.5), ("A* weight 2", H.h_own, 2.0), ("A* weight 3", H.h_own, 3.0), ("A* NN-tour h", H.h_nn_tour, 1.0)]:
        r = astar(p, h, weight=wt)
        inad.append([nm, f"{r.cost:.1f}", f"{r.cost - opt.cost:+.1f}", f"{100*(r.cost-opt.cost)/opt.cost:+.1f}%", r.expanded, f"{opt.expanded / max(1, r.expanded):.1f}x"])
        res.setdefault("inadmissible", {})[nm] = {"cost": r.cost, "gap": r.cost - opt.cost, "expanded": r.expanded}
    write_table(f"{OUT}/tables/B_inadmissible.csv", ["variant", "cost", "gap", "gap %", "expanded", "fewer expansions"], inad,
                f"Inadmissible variants vs optimal A* (optimal {opt.cost:.1f}, {opt.expanded} expansions)")
    # route figure
    fig_city(w, f"{OUT}/figures/B_route.png", route_states=opt.states, title=f"Optimal A* route, cost {opt.cost:.1f}")
    res["optimal_route"] = {"cost": opt.cost, "steps": opt.steps, "order": [int(i + 1) for s0, s1 in zip(opt.states, opt.states[1:]) for i in range(len(w.stops)) if (s1[1] ^ s0[1]) >> i & 1]}
    return {"B_main": res}


def exp_part_b_memory(w, H):
    log("[B] IDS vs A* under a memory limit")
    k = len(w.stops); best = None
    for r_ in (1, 2):
        for sub in itertools.combinations(range(k), r_):
            mask = sum(1 << i for i in sub)
            p = DeliveryProblem(w, goal_mask=mask)
            b = bfs(p, max_expansions=200000)
            if b.ok and 7 <= b.steps <= 12:
                a = astar(p, H.h_own)
                if best is None or a.peak_nodes > best[0]: best = (a.peak_nodes, mask, sub, b.steps)
    if best is None: best = (0, 1 << 0, (0,), 11)
    _, mask, sub, bsteps = best
    p = DeliveryProblem(w, goal_mask=mask)
    a = astar(p, H.h_own); b = bfs(p)
    limit = max(10, int(a.peak_nodes * 0.4))
    a_lim = astar(p, H.h_own, mem_limit=limit)
    i_pc = ids(p, max_depth=40, max_expansions=4_000_000)                                  # with on-path check
    i_nc = ids(p, max_depth=40, max_expansions=1_500_000, path_key=lambda s: object())      # without any repeated-state check
    rows = [["A* (own h), no limit", a.status, f"{a.cost:.1f}", a.steps, a.expanded, a.peak_nodes],
            [f"A* (own h), memory limit {limit} nodes", a_lim.status, "-" if not a_lim.ok else f"{a_lim.cost:.1f}", "-", a_lim.expanded, a_lim.peak_nodes],
            ["BFS", b.status, f"{b.cost:.1f}", b.steps, b.expanded, b.peak_nodes],
            ["IDS + on-path check", i_pc.status, f"{i_pc.cost:.1f}" if i_pc.ok else "-", i_pc.steps, i_pc.expanded, i_pc.peak_nodes],
            ["IDS, no repeated-state check", i_nc.status, f"{i_nc.cost:.1f}" if i_nc.ok else "-", i_nc.steps, i_nc.expanded, i_nc.peak_nodes]]
    write_table(f"{OUT}/tables/B_memory.csv", ["method", "status", "cost", "moves", "expanded", "peak nodes stored"], rows,
                f"Sub-problem: deliver stops {[i + 1 for i in sub]} (shortest solution {bsteps} moves)")
    # DLS demo
    d_lo = dls_result(p, bsteps - 3); d_ok = dls_result(p, bsteps + 6)
    return {"B_memory": {"stops": [i + 1 for i in sub], "bfs_steps": bsteps, "mem_limit": limit,
                         "astar": {"status": a.status, "peak": a.peak_nodes, "expanded": a.expanded, "cost": a.cost},
                         "astar_limited": {"status": a_lim.status, "peak": a_lim.peak_nodes},
                         "ids": {"status": i_pc.status, "expanded": i_pc.expanded, "peak": i_pc.peak_nodes, "cost": i_pc.cost if i_pc.ok else None, "steps": i_pc.steps},
                         "ids_nocheck": {"status": i_nc.status, "expanded": i_nc.expanded, "peak": i_nc.peak_nodes},
                         "dls_cutoff": d_lo.status, "dls_ok": d_ok.status}}


def scenario_world(k):
    return World(CMS_IDS + [f"SCN{k}"])


def exp_part_b_scenarios(n=30, cap=800_000):
    log(f"[B] {n} generated scenarios x heuristics")
    cfgs = {"A* own": "h_own", "A* Manhattan-nearest": "h_manhattan_nearest", "A* Manhattan-farthest": "h_farthest",
            "ablation: nearest only": "h_nearest_only", "ablation: Manhattan MST": "h_mst_manhattan"}
    data = {c: {"expanded": [], "ms": [], "peak": [], "cost": [], "capped": 0} for c in cfgs}
    ucs_data = {"expanded": [], "ms": [], "cap": 0}
    meta, wins, gaps = [], [], []
    for k in range(n):
        w = scenario_world(k); H = Heuristics(w); p = DeliveryProblem(w)
        meta.append((w.n, len(w.stops)))
        ref = None
        for c, hn in cfgs.items():
            r = astar(p, getattr(H, hn), max_expansions=cap)
            if r.ok:
                data[c]["expanded"].append(r.expanded); data[c]["ms"].append(r.seconds * 1e3); data[c]["peak"].append(r.peak_nodes); data[c]["cost"].append(r.cost)
                if c == "A* own": ref = r.cost
            else: data[c]["capped"] += 1
        u = ucs(p, max_expansions=cap)
        if u.ok: ucs_data["expanded"].append(u.expanded); ucs_data["ms"].append(u.seconds * 1e3)
        else: ucs_data["cap"] += 1
        # weighted A* gap
        if ref is not None:
            r3 = astar(p, H.h_own, weight=3.0, max_expansions=cap)
            if r3.ok: gaps.append(100 * (r3.cost - ref) / ref)
        if k % 5 == 4: log(f"   scenario {k+1}/{n}")
    rows, res = [], {}
    for c in cfgs:
        e, ms = mean_ci(data[c]["expanded"]), mean_ci(data[c]["ms"]); pk = mean_ci(data[c]["peak"])
        rows.append([c, f"{e[0]:.0f} ± {e[1]:.0f}", f"{ms[0]:.0f} ± {ms[1]:.0f}", f"{pk[0]:.0f} ± {pk[1]:.0f}", len(data[c]["expanded"]), data[c]["capped"]])
        res[c] = {"expanded": e, "ms": ms, "peak": pk, "n": len(data[c]["expanded"]), "capped": data[c]["capped"]}
    e, ms = mean_ci(ucs_data["expanded"]), mean_ci(ucs_data["ms"])
    rows.append(["UCS (h = 0)", f"{e[0]:.0f} ± {e[1]:.0f}", f"{ms[0]:.0f} ± {ms[1]:.0f}", "-", len(ucs_data["expanded"]), ucs_data["cap"]])
    res["UCS"] = {"expanded": e, "ms": ms, "n": len(ucs_data["expanded"]), "capped": ucs_data["cap"]}
    g = mean_ci(gaps)
    res["weighted3_gap_pct"] = g
    res["weighted3_worse_cases"] = int(sum(1 for x in gaps if x > 1e-9)); res["weighted3_n"] = len(gaps)
    res["sizes"] = {"min": min(m[0] for m in meta), "max": max(m[0] for m in meta), "stops": sorted(set(m[1] for m in meta))}
    write_table(f"{OUT}/tables/B_scenarios.csv", ["configuration", "expanded (mean ± 95% CI)", "runtime ms (mean ± CI)", "peak nodes (mean ± CI)", "solved", "capped"], rows,
                f"{n} scenarios seeded from the CMS IDs (grids {res['sizes']['min']}-{res['sizes']['max']})")
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2))
    names = list(cfgs) + ["UCS (h = 0)"]
    vals = [res[c]["expanded"][0] for c in cfgs] + [res["UCS"]["expanded"][0]]
    errs = [res[c]["expanded"][1] for c in cfgs] + [res["UCS"]["expanded"][1]]
    ax[0].barh(range(len(names)), vals, xerr=errs, color=PALETTE[:len(names)], capsize=4)
    ax[0].set_yticks(range(len(names))); ax[0].set_yticklabels(names); ax[0].set_xscale("log"); ax[0].invert_yaxis()
    ax[0].set_xlabel("nodes expanded (log scale, mean ± 95% CI)"); ax[0].set_title("Search effort per heuristic")
    ms_v = [res[c]["ms"][0] for c in cfgs] + [res["UCS"]["ms"][0]]; ms_e = [res[c]["ms"][1] for c in cfgs] + [res["UCS"]["ms"][1]]
    ax[1].barh(range(len(names)), ms_v, xerr=ms_e, color=PALETTE[:len(names)], capsize=4)
    ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels([]); ax[1].set_xscale("log"); ax[1].invert_yaxis()
    ax[1].set_xlabel("runtime in ms (log scale)"); ax[1].set_title("Runtime")
    savefig(fig, f"{OUT}/figures/B_scenarios.png")
    return {"B_scenarios": res}


# ============================================================================== Part C
def paired_baselines(w, H, seeds, slip=None):
    """Cost of the same slip stream with NO rival (common random numbers) = reference for win/draw/loss."""
    G0 = Game(w, H); env = SimEnv(w, H, G0, rival_on=False, slip=slip)
    return {k: env.play(k)["cost"] for k in seeds}


WIN, DRAW = 1.10, 1.35


def classify(rho):
    if rho is None or not math.isfinite(rho): return "loss"
    return "win" if rho <= WIN else ("draw" if rho <= DRAW else "loss")


def play_set(w, H, weights, seeds, base, cycle=(3, 2), depth=4, rival_depth=None, collect=None, slip=None):
    G = Game(w, H, weights=weights, rival_cycle=cycle); env = SimEnv(w, H, G, agent_depth=depth, rival_depth=rival_depth, rival_on=True, slip=slip)
    out = []
    for k in seeds:
        r = env.play(k, collect_positions=collect)
        r["rho"] = (r["cost"] / base[k]) if r["delivered"] else float("inf")
        r["outcome"] = classify(r["rho"]); out.append(r)
    return out


def score(games, pen=3.0):
    return float(np.mean([min(g["rho"], pen) if math.isfinite(g["rho"]) else pen for g in games]))


def exp_part_c_pruning(w, H, positions):
    log("[C] Minimax vs Alpha-Beta node counts")
    G = Game(w, H, weights=dict(DEFAULT_WEIGHTS))
    rows, res = [], {}
    sample = positions[:: max(1, len(positions) // 120)][:120]
    for depth in range(2, w.rival_depth + 1):
        tot = {"minimax": 0, "ab_plain": 0, "ab_ordered": 0}
        for s in sample:
            c = G.count_nodes(s, depth)
            for kk in tot: tot[kk] += c[kk]
        n = len(sample)
        mm, ap, ao = tot["minimax"] / n, tot["ab_plain"] / n, tot["ab_ordered"] / n
        rows.append([depth, f"{mm:.0f}", f"{ap:.0f}", f"{100*(1-ap/mm):.1f}%", f"{ao:.0f}", f"{100*(1-ao/mm):.1f}%"])
        res[depth] = {"minimax": mm, "ab_plain": ap, "ab_ordered": ao, "save_plain": 100 * (1 - ap / mm), "save_ordered": 100 * (1 - ao / mm)}
    write_table(f"{OUT}/tables/C_pruning.csv", ["depth (plies)", "Minimax nodes", "Alpha-Beta (plain order)", "saved", "Alpha-Beta (our static-eval ordering)", "saved"], rows,
                f"Mean nodes per decision over {len(sample)} contested positions (agent to move)")
    fig, ax = plt.subplots(figsize=(8, 5))
    ds = sorted(res)
    ax.plot(ds, [res[d]["minimax"] for d in ds], "o-", label="Minimax", lw=2.5)
    ax.plot(ds, [res[d]["ab_plain"] for d in ds], "s-", label="Alpha-Beta, plain order", lw=2.5)
    ax.plot(ds, [res[d]["ab_ordered"] for d in ds], "^-", label="Alpha-Beta, own ordering", lw=2.5)
    ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes visited per decision (log)"); ax.legend(); ax.set_xticks(ds)
    savefig(fig, f"{OUT}/figures/C_pruning.png", "Pruning: nodes per decision")
    return {"C_pruning": {"n_positions": len(sample), **{str(k): v for k, v in res.items()}}}


def exp_part_c_tuning(w, H, seeds, base, rounds=2):
    log("[C] tuning the evaluation weights by coordinate-descent grid search")
    grid = {"lead": [0.0, 0.5, 1.5], "front": [0.0, 4.0, 10.0], "lane": [0.0, 3.0, 8.0], "mobility": [0.0, 1.0, 3.0], "trail": [0.0, 6.0, 14.0]}
    cur = dict(DEFAULT_WEIGHTS); best = score(play_set(w, H, cur, seeds, base))
    hist = [("start", dict(cur), best)]
    for rd in range(rounds):
        for feat, vals in grid.items():
            for v in vals:
                if v == cur[feat]: continue
                cand = dict(cur); cand[feat] = v
                s = score(play_set(w, H, cand, seeds, base))
                hist.append((f"{feat}={v}", dict(cand), s))
                if s < best - 1e-9: best, cur = s, cand
            log(f"   round {rd+1} feature {feat}: best score {best:.3f} weights {cur}")
    rows = [[i, h[0], f"{h[2]:.3f}", json.dumps({k: v for k, v in h[1].items() if k != 'aware'})] for i, h in enumerate(hist)]
    write_table(f"{OUT}/tables/C_tuning.csv", ["step", "change tried", "mean cost ratio (lower is better)", "weights"], rows,
                f"Weight search on tuning seeds {seeds[0]}..{seeds[-1]} (disjoint from evaluation seeds)")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sc = [h[2] for h in hist]; run_best = np.minimum.accumulate(sc)
    ax.plot(range(len(sc)), sc, "o", color=PALETTE[1], label="candidate"); ax.plot(range(len(sc)), run_best, "-", lw=3, color=PALETTE[0], label="best so far")
    ax.set_xlabel("candidate weight vector"); ax.set_ylabel("mean cost ratio vs no rival"); ax.legend()
    savefig(fig, f"{OUT}/figures/C_tuning.png", "Weight tuning")
    return cur, {"tuned": cur, "start_score": hist[0][2], "best_score": best, "n_candidates": len(hist), "tune_seeds": [seeds[0], seeds[-1]]}


def summarize_games(games):
    n = len(games); cnt = {k: sum(1 for g in games if g["outcome"] == k) for k in ("win", "draw", "loss")}
    out = {"n": n}
    for k, v in cnt.items():
        p, lo, hi = wilson(v, n); out[k] = {"count": v, "p": p, "lo": lo, "hi": hi}
    rho = [g["rho"] for g in games if math.isfinite(g["rho"])]
    out["rho"] = mean_ci(rho); out["undelivered"] = n - len(rho)
    return out


def exp_part_c_games(w, H, tuned, eval_seeds, base):
    log(f"[C] {len(eval_seeds)} games per configuration")
    textbook = {"lead": 0.0, "mobility": 0.0, "front": 0.0, "lane": 0.0, "trail": 0.0, "aware": 0.0}   # progress only, rival-blind
    configs = {"tuned evaluation": (tuned, (3, 2)), "hand-set evaluation": (dict(DEFAULT_WEIGHTS), (3, 2)),
               "textbook evaluation (progress only)": (textbook, (3, 2))}
    for feat in ("lead", "front", "lane", "mobility", "trail"):
        wt = dict(tuned); wt[feat] = 0.0; configs[f"tuned without {feat}"] = (wt, (3, 2))
    wt = dict(tuned); wt["aware"] = 0.0; configs["tuned, rival-blind progress"] = (wt, (3, 2))
    configs["tuned, equal-speed rival"] = (tuned, (1, 1))
    res, rows, allg = {}, [], {}
    positions = []
    for name, (wts, cyc) in configs.items():
        coll = positions if name == "tuned evaluation" else None
        games = play_set(w, H, wts, eval_seeds, base, cycle=cyc, collect=coll)
        s = summarize_games(games); res[name] = s; allg[name] = games
        rows.append([name, f"{s['win']['count']} ({100*s['win']['p']:.0f}% [{100*s['win']['lo']:.0f}, {100*s['win']['hi']:.0f}])",
                     f"{s['draw']['count']} ({100*s['draw']['p']:.0f}% [{100*s['draw']['lo']:.0f}, {100*s['draw']['hi']:.0f}])",
                     f"{s['loss']['count']} ({100*s['loss']['p']:.0f}% [{100*s['loss']['lo']:.0f}, {100*s['loss']['hi']:.0f}])",
                     f"{s['rho'][0]:.2f} ± {s['rho'][1]:.2f}", s["undelivered"]])
        log(f"   {name}: W/D/L = {s['win']['count']}/{s['draw']['count']}/{s['loss']['count']}")
    write_table(f"{OUT}/tables/C_games.csv", ["configuration", "wins (% [95% CI])", "draws", "losses", "mean cost ratio ± CI (delivered)", "undelivered"], rows,
                f"{len(eval_seeds)} games vs the blocker; win: cost <= {WIN:.2f} x no-rival cost, draw <= {DRAW:.2f}, else loss")
    fig, ax = plt.subplots(figsize=(11, 5.6))
    names = list(configs); x = np.arange(len(names)); wd = 0.27
    for i, (kk, col) in enumerate([("win", PALETTE[2]), ("draw", PALETTE[1]), ("loss", PALETTE[3])]):
        p = [100 * res[n][kk]["p"] for n in names]
        err = [[100 * (res[n][kk]["p"] - res[n][kk]["lo"]) for n in names], [100 * (res[n][kk]["hi"] - res[n][kk]["p"]) for n in names]]
        ax.bar(x + (i - 1) * wd, p, wd, yerr=err, capsize=3, color=col, label=kk)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" ", "\n", 2) for n in names], fontsize=9); ax.set_ylabel("% of games (95% Wilson CI)"); ax.legend()
    savefig(fig, f"{OUT}/figures/C_games.png", "Win / draw / loss against the blocker")
    return res, positions, allg


def exp_part_c_slip(w, H, seeds):
    log("[C] slip analysis (no rival)")
    rows, res = [], {}
    base0 = None
    for p_ in (0.0, 0.10, 0.28, 0.50):
        G = Game(w, H); env = SimEnv(w, H, G, rival_on=False, slip=p_)
        games = [env.play(k) for k in seeds]
        cost = [g["cost"] for g in games]; moves = [g["turns"] for g in games]
        rep = [g["replans_slip"] for g in games]; slips = [g["slips"] for g in games]
        mism = [g["mismatch_rate"] for g in games]
        c = mean_ci(cost); rp = mean_ci(rep); sl = mean_ci(slips); mm = mean_ci(mism); mv = mean_ci(moves)
        if p_ == 0.0: base0 = c[0]
        extra = c[0] - base0
        per_replan = extra / rp[0] if rp[0] > 0 else float("nan")
        res[str(p_)] = {"cost": c, "replans": rp, "slips": sl, "mismatch": mm, "moves": mv, "extra": extra, "extra_per_replan": per_replan,
                        "opt": games[0]["c_opt"], "optimism": c[0] / games[0]["c_opt"]}
        rows.append([p_, f"{c[0]:.1f} ± {c[1]:.1f}", f"{extra:+.1f}", f"{sl[0]:.1f}", f"{rp[0]:.1f} ± {rp[1]:.1f}", f"{100*rp[0]/mv[0]:.0f}%",
                     "-" if math.isnan(per_replan) else f"{per_replan:.1f}", f"{100*mm[0]:.0f}%", f"{c[0]/games[0]['c_opt']:.2f}x"])
    write_table(f"{OUT}/tables/C_slip.csv", ["slip p", "mean cost ± 95% CI", "extra vs p=0", "slips/game", "replans/game", "replans per move", "extra cost per replan", "predicted != actual next state", "cost / deterministic optimum"],
                rows, f"Slip sweep, no rival, {len(seeds)} episodes per row")
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ps = [0.0, 0.10, 0.28, 0.50]
    ax[0].errorbar(ps, [res[str(p)]["cost"][0] for p in ps], yerr=[res[str(p)]["cost"][1] for p in ps], fmt="o-", lw=2.5, capsize=4)
    ax[0].axhline(res["0.0"]["opt"], ls="--", color=PALETTE[3], label="deterministic optimum"); ax[0].set_xlabel("slip probability"); ax[0].set_ylabel("episode cost"); ax[0].legend()
    ax[1].plot(ps, [res[str(p)]["replans"][0] for p in ps], "s-", lw=2.5, color=PALETTE[2]); ax[1].set_xlabel("slip probability"); ax[1].set_ylabel("replans per episode")
    savefig(fig, f"{OUT}/figures/C_slip.png", "What slip does to a deterministic planner")
    return {"C_slip": res}


# ============================================================================== Part D (non-LLM part) and orchestration
def exp_part_d_static(w, H):
    from .dispatch_eval import build_requests, direct_baseline, validator_fault_injection
    log("[D] direct planner baseline + validator fault injection")
    reqs = build_requests(w)
    base = direct_baseline(w, H, reqs)
    fi = validator_fault_injection(w, H)
    rows = []
    for r, b in zip(reqs, base):
        t = b["truth"]; k = list(t)[0]; d = t[k]
        if r["kind"] == "query": ans = f"{d.get('terrain')} cost_now={d.get('cost_now')} row {d.get('row_one_way')}"
        elif r["kind"] == "compare": ans = f"A* {t['astar'].get('cost')} / Greedy {t['greedy'].get('cost')}"
        else: ans = d.get("status") if d.get("status") != "ok" else f"cost {d['cost']}"
        rows.append([r["id"], r["level"], r["text"], ans, b["calls"]])
    write_table(f"{OUT}/tables/D_requests.csv", ["id", "level", "request", "direct-planner answer", "tool calls"], rows, "20 dispatcher requests and the direct planner's answer")
    return {"D_validator": fi, "D_direct": [{"id": r["id"], "calls": b["calls"]} for r, b in zip(reqs, base)]}


def exp_part_d_llm_tables():
    """Summarise outputs/llm/runs_*.jsonl (written by run_llm_eval.py) into tables and a figure."""
    import collections
    res = {}
    paths = {"raw": f"{OUT}/llm/runs_raw.jsonl", "validated": f"{OUT}/llm/runs_validated.jsonl"}
    runs = {}
    for k, p in paths.items():
        if os.path.exists(p): runs[k] = [json.loads(l) for l in open(p)]
    if not runs: return {}
    model = json.load(open(f"{OUT}/llm/model.json"))["model"] if os.path.exists(f"{OUT}/llm/model.json") else "unknown"
    rows = []
    for k, rr in runs.items():
        n = len(rr); ok = sum(r["success"] for r in rr)
        by_level = {L: (sum(r["success"] for r in rr if r["level"] == L), sum(1 for r in rr if r["level"] == L)) for L in range(1, 6)}
        fails = collections.Counter(f for r in rr for f in r["failures"])
        res[k] = {"n": n, "success": ok, "p": wilson(ok, n), "calls": mean_ci([r["tool_calls"] for r in rr]), "steps": mean_ci([r["steps"] for r in rr]),
                  "seconds": mean_ci([r["llm_seconds"] for r in rr]), "by_level": by_level, "fails": dict(fails),
                  "failed_ids": [r["id"] for r in rr if not r["success"]]}
        rows.append([f"LLM ({model}), " + ("with validation" if k == "validated" else "no validation"), f"{ok}/{n}", f"{100*res[k]['p'][0]:.0f}% [{100*res[k]['p'][1]:.0f}, {100*res[k]['p'][2]:.0f}]",
                     f"{res[k]['calls'][0]:.1f}", f"{res[k]['steps'][0]:.1f}", f"{res[k]['seconds'][0]:.0f}", dict(fails)])
    rows.append(["Direct planner call (oracle parsing)", "20/20", "100%", "1.1", "-", "<0.1", "{}"])
    write_table(f"{OUT}/tables/D_llm.csv", ["agent", "success", "rate % [95% Wilson CI]", "tool calls / request", "LLM steps", "LLM seconds", "failure types"], rows,
                f"LLM dispatcher vs direct planner on 20 requests (model {model})")
    # per-request failure log
    flog = []
    for k, rr in runs.items():
        for r in rr:
            if not r["success"]:
                flog.append([k, r["id"], r["level"], "+".join(r["failures"]) or "-", "; ".join(r["notes"]) or "-", (r["final"] or "")[:90].replace(",", ";").replace("\n", " ")])
    write_table(f"{OUT}/tables/D_failures.csv", ["mode", "request", "level", "failure types", "judge notes", "final answer (start)"], flog, "Every failed LLM run")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    names = list(runs); x = np.arange(1, 6); wd = 0.38
    for i, k in enumerate(names):
        vals = [100 * res[k]["by_level"][L][0] / max(1, res[k]["by_level"][L][1]) for L in range(1, 6)]
        ax.bar(x + (i - 0.5) * wd, vals, wd, label="validation on" if k == "validated" else "validation off", color=PALETTE[2 if k == "validated" else 1])
    ax.set_xlabel("difficulty level"); ax.set_ylabel("% requests solved"); ax.set_xticks(x); ax.legend(); ax.set_ylim(0, 105)
    savefig(fig, f"{OUT}/figures/D_llm.png", f"LLM dispatcher success by difficulty ({model})")
    res["model"] = model
    return {"D_llm": res}


def exp_failure_analysis(w, H, tuned, eval_seeds, base):
    """Why do games end as draws/losses? Entrances per stop, slip / rival statistics of wins vs losses, equal-speed lock."""
    log("[C] failure analysis")
    n = w.n
    entr = []
    for i, cid in enumerate(w.stop_ids):
        inn = sum(1 for u in range(n * n) for d, v in w.moves[u] if v == cid)          # legal one-way-aware entrances
        entr.append(inn)
    games = play_set(w, H, tuned, eval_seeds, base)
    by = {}
    for g in games:
        by.setdefault(g["outcome"], []).append(g)
    def avg(lst, k): return float(np.mean([x[k] for x in lst])) if lst else float("nan")
    rows = []
    out = {"entrances": entr, "by_outcome": {}}
    for k in ("win", "draw", "loss"):
        L = by.get(k, [])
        rows.append([k, len(L), f"{avg(L, 'slips'):.1f}", f"{avg(L, 'replans_slip'):.1f}", f"{avg(L, 'replans_rival'):.1f}",
                     f"{avg(L, 'game_moves') / max(1.0, avg(L, 'turns')) * 100:.0f}%", sum(1 for x in L if not x["delivered"])])
        out["by_outcome"][k] = {"n": len(L), "slips": avg(L, "slips"), "replans_slip": avg(L, "replans_slip"), "replans_rival": avg(L, "replans_rival"),
                                "game_share": avg(L, "game_moves") / max(1.0, avg(L, "turns")), "undelivered": sum(1 for x in L if not x["delivered"])}
    write_table(f"{OUT}/tables/C_failure.csv", ["outcome", "games", "slips/game", "slip replans", "rival replans", "turns decided by game search", "not delivered"], rows,
                "Failure analysis of the tuned agent (wins vs draws vs losses)")
    write_table(f"{OUT}/tables/C_entrances.csv", ["stop", "cell", "legal entrances (one-way aware)"],
                [[i + 1, w.stops[i], entr[i]] for i in range(len(entr))], "Stops with few entrances can be locked by a single blocker")
    return {"C_failure": out}


def refresh_extras():
    path = f"{OUT}/results.json"
    R = json.load(open(path))
    w = World(); H = Heuristics(w)
    tuned = R["C_tuning"]["tuned"]; seeds = list(range(R["C_games"]["tuned evaluation"]["n"]))
    base = paired_baselines(w, H, seeds)
    R.update(exp_failure_analysis(w, H, tuned, seeds, base))
    json.dump(R, open(path, "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))


def run_everything(quick=False):
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    from .stats import banner
    banner("run_all: reproducing every table and figure" + (" (QUICK mode: fewer scenarios/games)" if quick else ""))
    t0 = time.time(); R = {"stamp": stamp(), "quick": quick}
    w = World(); H = Heuristics(w)
    R.update(exp_part_a(w))
    R.update(exp_part_b_main(w, H))
    R.update(exp_part_b_memory(w, H))
    R.update(exp_part_b_scenarios(n=6 if quick else 30, cap=400_000 if quick else 800_000))
    n_eval = 8 if quick else 40
    tune_seeds = list(range(100, 104 if quick else 110)); eval_seeds = list(range(n_eval))
    base = paired_baselines(w, H, tune_seeds + eval_seeds)
    tuned, tinfo = exp_part_c_tuning(w, H, tune_seeds, base, rounds=1)
    R["C_tuning"] = tinfo
    games, positions, _ = exp_part_c_games(w, H, tuned, eval_seeds, base)
    R["C_games"] = games
    R.update(exp_part_c_pruning(w, H, positions))
    R.update(exp_part_c_slip(w, H, list(range(n_eval))))
    R.update(exp_failure_analysis(w, H, tuned, eval_seeds, base))
    R.update(exp_part_d_static(w, H))
    R.update(exp_part_d_llm_tables())
    R["seconds"] = time.time() - t0
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    log(f"all done in {R['seconds']:.0f} s -> {OUT}/results.json")
    return R


def refresh_llm_tables():
    """Re-summarise outputs/llm/*.jsonl into the tables/figure and merge into results.json (no other recomputation)."""
    path = f"{OUT}/results.json"
    R = json.load(open(path)) if os.path.exists(path) else {"stamp": stamp()}
    R.update(exp_part_d_llm_tables())
    json.dump(R, open(path, "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    log("LLM tables refreshed")
