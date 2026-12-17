"""Task 1 - the rival agent as a 7 x 7 window game (Minimax -> Alpha-Beta), own evaluation function, slip 0.28.

The game engine (delivery/game.py) is the one written for the open-ended lab; here it is used with a *7 x 7 window*
(Chebyshev radius 3 around the agent): the game search starts only when the rival is inside the window, otherwise
the agent follows its A* plan.  The agent replans (A*) after every slip and after every game move.
Outcome of a game (same slip stream with and without the rival, common random numbers):
    win  : cost <= 1.10 x no-rival cost      draw : <= 1.35 x      loss : more, or not delivered
"""
from __future__ import annotations
import json, math, os, time
import numpy as np
import matplotlib.pyplot as plt

from members import stamp, COURSE
from delivery.world import World
from delivery.heuristics import Heuristics
from delivery.game import Game, SimEnv, DEFAULT_WEIGHTS
from delivery.stats import mean_ci, wilson, savefig, write_table, PALETTE

OUT = "outputs"
WIN, DRAW = 1.10, 1.35
WINDOW = 3                       # 7 x 7 window = radius 3


def log(m): print(m, flush=True)


def classify(rho):
    if rho is None or not math.isfinite(rho): return "loss"
    return "win" if rho <= WIN else ("draw" if rho <= DRAW else "loss")


def make_env(w, H, weights, depth=4, rival_on=True, window=WINDOW, slip=None, cycle=(3, 2)):
    G = Game(w, H, weights=weights, rival_cycle=cycle)
    return SimEnv(w, H, G, agent_depth=depth, rival_on=rival_on, slip=slip, window=window, cheb=True)


def baselines(w, H, seeds, slip=None):
    env = make_env(w, H, dict(DEFAULT_WEIGHTS), rival_on=False, slip=slip)
    return {k: env.play(k)["cost"] for k in seeds}


def play_set(w, H, weights, seeds, base, depth=4, window=WINDOW, cycle=(3, 2), collect=None, slip=None):
    env = make_env(w, H, weights, depth=depth, window=window, cycle=cycle, slip=slip)
    out = []
    for k in seeds:
        r = env.play(k, collect_positions=collect)
        r["rho"] = (r["cost"] / base[k]) if r["delivered"] else float("inf")
        r["outcome"] = classify(r["rho"]); out.append(r)
    return out


def score(games, pen=3.0):
    return float(np.mean([min(g["rho"], pen) if math.isfinite(g["rho"]) else pen for g in games]))


def summarize(games):
    n = len(games); out = {"n": n}
    for k in ("win", "draw", "loss"):
        c = sum(1 for g in games if g["outcome"] == k); p, lo, hi = wilson(c, n)
        out[k] = {"count": c, "p": p, "lo": lo, "hi": hi}
    rho = [g["rho"] for g in games if math.isfinite(g["rho"])]
    out["rho"] = mean_ci(rho); out["undelivered"] = n - len(rho)
    out["slips"] = mean_ci([g["slips"] for g in games])
    out["replans_slip"] = mean_ci([g["replans_slip"] for g in games])
    out["replans_rival"] = mean_ci([g["replans_rival"] for g in games])
    out["game_moves"] = mean_ci([g["game_moves"] for g in games])
    out["turns"] = mean_ci([g["turns"] for g in games])
    return out


def tune(w, H, seeds, base, rounds=1):
    log("[T1] tuning the evaluation weights (coordinate descent)")
    grid = {"lead": [0.0, 0.5, 1.5], "front": [0.0, 4.0, 10.0], "lane": [0.0, 3.0, 8.0], "mobility": [0.0, 1.0, 3.0], "trail": [0.0, 6.0, 14.0]}
    cur = dict(DEFAULT_WEIGHTS); best = score(play_set(w, H, cur, seeds, base)); hist = [("start", dict(cur), best)]
    for rd in range(rounds):
        for feat, vals in grid.items():
            for v in vals:
                if v == cur[feat]: continue
                cand = dict(cur); cand[feat] = v
                s = score(play_set(w, H, cand, seeds, base)); hist.append((f"{feat}={v}", dict(cand), s))
                if s < best - 1e-9: best, cur = s, cand
            log(f"   feature {feat}: best score {best:.3f}  {cur}")
    rows = [[i, h[0], f"{h[2]:.3f}", json.dumps({k: v for k, v in h[1].items() if k != 'aware'})] for i, h in enumerate(hist)]
    write_table(f"{OUT}/tables/T1_tuning.csv", ["step", "change tried", "mean cost ratio (lower is better)", "weights"], rows,
                f"Weight search on tuning seeds {seeds[0]}..{seeds[-1]} (disjoint from the evaluation games)")
    return cur, {"tuned": cur, "start_score": hist[0][2], "best_score": best, "n_candidates": len(hist), "tune_seeds": [seeds[0], seeds[-1]]}


def pruning(w, H, tuned, positions, max_depth=5):
    log("[T1] Minimax vs Alpha-Beta node counts")
    G = Game(w, H, weights=dict(tuned)); sample = positions[::max(1, len(positions) // 60)][:60]
    res, rows = {}, []
    for depth in range(1, max_depth + 1):
        tot = {"minimax": 0, "ab_plain": 0, "ab_ordered": 0}
        for s in sample:
            c = G.count_nodes(s, depth)            # asserts that Minimax and Alpha-Beta return the same value
            for kk in tot: tot[kk] += c[kk]
        n = len(sample); mm, ap, ao = (tot[k] / n for k in ("minimax", "ab_plain", "ab_ordered"))
        res[depth] = {"minimax": mm, "ab_plain": ap, "ab_ordered": ao, "save_plain": 100 * (1 - ap / mm), "save_ordered": 100 * (1 - ao / mm)}
        rows.append([depth, f"{mm:.0f}", f"{ap:.0f}", f"{100*(1-ap/mm):.1f}%", f"{ao:.0f}", f"{100*(1-ao/mm):.1f}%"])
    write_table(f"{OUT}/tables/T1_pruning.csv", ["depth (plies)", "Minimax nodes", "Alpha-Beta (plain order)", "saved", "Alpha-Beta (own ordering)", "saved"], rows,
                f"Mean nodes per decision over {len(sample)} contested 7x7-window positions (agent to move); values identical")
    fig, ax = plt.subplots(figsize=(8.5, 5.2)); ds = sorted(res)
    ax.plot(ds, [res[d]["minimax"] for d in ds], "o-", lw=2.5, label="Minimax")
    ax.plot(ds, [res[d]["ab_plain"] for d in ds], "s-", lw=2.5, label="Alpha-Beta, plain order")
    ax.plot(ds, [res[d]["ab_ordered"] for d in ds], "^-", lw=2.5, label="Alpha-Beta, own ordering")
    ax.set_yscale("log"); ax.set_xlabel("search depth (plies)"); ax.set_ylabel("nodes per decision (log)"); ax.set_xticks(ds); ax.legend()
    savefig(fig, f"{OUT}/figures/T1_pruning.png", "Task 1: nodes per decision, Minimax vs Alpha-Beta")
    return {"n_positions": len(sample), **{str(k): v for k, v in res.items()}}


def run_rival(quick=False):
    os.makedirs(f"{OUT}/tables", exist_ok=True); os.makedirs(f"{OUT}/figures", exist_ok=True)
    t0 = time.time(); w = World(); H = Heuristics(w)
    n_eval = 8 if quick else 40
    tune_seeds = list(range(100, 104 if quick else 109)); eval_seeds = list(range(n_eval))
    base = baselines(w, H, tune_seeds + eval_seeds)
    tuned, tinfo = tune(w, H, tune_seeds, base)
    textbook = {"lead": 0.0, "mobility": 0.0, "front": 0.0, "lane": 0.0, "trail": 0.0, "aware": 0.0}
    configs = {"tuned evaluation (depth 4)": dict(weights=tuned, depth=4),
               "hand-set evaluation (depth 4)": dict(weights=dict(DEFAULT_WEIGHTS), depth=4),
               "textbook evaluation (progress only)": dict(weights=textbook, depth=4),
               "tuned, depth 2": dict(weights=tuned, depth=2),
               "tuned, 5x5 window": dict(weights=tuned, depth=4, window=2),
               "tuned, 3x3 window": dict(weights=tuned, depth=4, window=1),
               "no game search (A* only, ignores rival)": dict(weights=tuned, depth=4, window=-1)}
    res, rows, positions, allg = {}, [], [], {}
    for name, kw in configs.items():
        coll = positions if name.startswith("tuned evaluation") else None
        games = play_set(w, H, kw["weights"], eval_seeds, base, depth=kw["depth"], window=kw.get("window", WINDOW), collect=coll)
        s = summarize(games); res[name] = s; allg[name] = games
        rows.append([name, f"{s['win']['count']} ({100*s['win']['p']:.0f}% [{100*s['win']['lo']:.0f}, {100*s['win']['hi']:.0f}])",
                     f"{s['draw']['count']} ({100*s['draw']['p']:.0f}% [{100*s['draw']['lo']:.0f}, {100*s['draw']['hi']:.0f}])",
                     f"{s['loss']['count']} ({100*s['loss']['p']:.0f}% [{100*s['loss']['lo']:.0f}, {100*s['loss']['hi']:.0f}])",
                     f"{s['rho'][0]:.2f} ± {s['rho'][1]:.2f}", f"{s['replans_slip'][0]:.1f}", f"{s['replans_rival'][0]:.1f}", s["undelivered"]])
        log(f"   {name}: W/D/L = {s['win']['count']}/{s['draw']['count']}/{s['loss']['count']}  replans/game slip {s['replans_slip'][0]:.1f} rival {s['replans_rival'][0]:.1f}")
    write_table(f"{OUT}/tables/T1_games.csv", ["configuration", "wins (% [95% Wilson CI])", "draws", "losses", "cost ratio vs no rival (mean ± CI)",
                                              "replans/game after slip", "replans/game after rival move", "undelivered"], rows,
                f"{n_eval} games per configuration, 7x7 window, slip 0.28; win <= {WIN} x no-rival cost, draw <= {DRAW}")
    fig, ax = plt.subplots(figsize=(11.5, 5.8)); names = list(configs); x = np.arange(len(names)); wd = 0.27
    for i, (kk, col) in enumerate([("win", PALETTE[2]), ("draw", PALETTE[1]), ("loss", PALETTE[3])]):
        p = [100 * res[n][kk]["p"] for n in names]
        err = [[100 * (res[n][kk]["p"] - res[n][kk]["lo"]) for n in names], [100 * (res[n][kk]["hi"] - res[n][kk]["p"]) for n in names]]
        ax.bar(x + (i - 1) * wd, p, wd, yerr=err, capsize=3, color=col, label=kk)
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(").replace(", ", ",\n", 1) for n in names], fontsize=9)
    ax.set_ylabel("% of games (95% Wilson CI)"); ax.legend()
    savefig(fig, f"{OUT}/figures/T1_games.png", "Task 1: win / draw / loss against the blocker (7x7 window)")
    R = {"stamp": stamp(), "quick": quick, "tuning": tinfo, "games": res, "n_eval": n_eval}
    R["pruning"] = pruning(w, H, tuned, positions)
    R["seconds"] = time.time() - t0
    json.dump(R, open(f"{OUT}/rival_results.json", "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    log(f"[T1] done in {R['seconds']:.0f} s")
    return R
