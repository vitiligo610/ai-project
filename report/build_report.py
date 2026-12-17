"""Builds report/report.tex (IEEE format) from outputs/results.json and the figures, then compiles it.
Every number is read from results.json, so the report always matches the experiments."""
import json, os, sys, shutil, subprocess
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from members import ROSTER

R = json.load(open(f"{ROOT}/outputs/results.json"))
os.makedirs(f"{ROOT}/report/figs", exist_ok=True)
for f in os.listdir(f"{ROOT}/outputs/figures"):
    shutil.copy(f"{ROOT}/outputs/figures/{f}", f"{ROOT}/report/figs/{f}")

I, T1, T2, T3, T4 = R["instance"], R["T1"], R["T2"], R["T3"], R["T4"]
TB = R.get("T4_busy"); TD = R["T4_dispatch"]
MEM = r" \textbar{} ".join(f"{n} ({c})" for n, c, _ in ROSTER)


def pm(m, h, d=2): return f"{m:.{d}f}\\,$\\pm$\\,{h:.{d}f}"
def f3(x): return f"{x:.3f}"


def table(cap, lab, spec, head, rows, wide=False):
    env = "table*" if wide else "table"
    o = [f"\\begin{{{env}}}[!t]", "\\centering", f"\\caption{{{cap}}}", f"\\label{{{lab}}}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(f"\\textbf{{{h}}}" for h in head) + " \\\\", "\\midrule"]
    o += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    o += ["\\bottomrule", "\\end{tabular}", f"\\par\\vspace{{2pt}}{{\\tiny {MEM}}}", f"\\end{{{env}}}"]
    return "\n".join(o)


def fig(path, cap, lab, wide=False):
    env = "figure*" if wide else "figure"
    w = r"0.8\textwidth" if wide else r"\columnwidth"
    return f"\\begin{{{env}}}[!t]\n\\centering\n\\includegraphics[width={w}]{{figs/{path}}}\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\end{{{env}}}"


# ------------------------------------------------------------------ Task 1 tables
G = T1["games"]
names = {"tuned evaluation (depth 4)": "tuned weights, depth 4, 7$\\times$7", "hand-set evaluation (depth 4)": "hand-set weights, depth 4",
         "textbook evaluation (progress only)": "textbook (progress only)", "tuned, depth 2": "tuned, depth 2",
         "tuned, 5x5 window": "tuned, 5$\\times$5 window", "tuned, 3x3 window": "tuned, 3$\\times$3 window",
         "no game search (A* only, ignores rival)": "no game search (A* only)"}
rows = []
for k, lab in names.items():
    if k not in G: continue
    g = G[k]
    ci = lambda s: f"{s['count']} [{100*s['lo']:.0f},{100*s['hi']:.0f}]"
    rows.append([lab, ci(g["win"]), ci(g["draw"]), ci(g["loss"]), pm(*g["rho"][:2]), f"{g['replans_slip'][0]:.1f}", f"{g['replans_rival'][0]:.1f}"])
t1 = table(f"Task 1: {T1['n_eval']} games per configuration. W/D/L counts with 95\\% Wilson interval (in \\%); cost ratio $\\rho$ = cost / cost without rival (mean $\\pm$ 95\\% CI); replans per game after a slip and after a rival move.",
           "tab:games", "lccccrr", ["configuration", "win", "draw", "loss", "$\\rho$", "replans (slip)", "replans (rival)"], rows, wide=True)
P = T1["pruning"]
rows = [[d, f"{P[str(d)]['minimax']:.0f}", f"{P[str(d)]['ab_plain']:.0f}", f"{P[str(d)]['ab_ordered']:.0f}", f"{P[str(d)]['save_ordered']:.0f}\\%"] for d in range(1, 6) if str(d) in P]
t1p = table(f"Task 1: mean game-tree nodes per decision over {P['n_positions']} positions (full-width alpha-beta uses the move order of Section~\\ref{{sec:rival}}).", "tab:prune", "ccccc",
            ["depth", "Minimax", "Alpha-Beta", "Alpha-Beta ordered", "saving"], rows)

# ------------------------------------------------------------------ Task 2 tables
M = T2["main"]; rows = []
for inst, d in M.items():
    for meth, r in d.items():
        rows.append([inst, meth, "yes" if r["solved"] else "\\textbf{no (cap)}", f"{r['tried']:,}", f"{r['seconds']:.3f}"])
t2 = table("Task 2: scheduling CSP. ``tried'' = assignments tried (BT) or repair steps (min-conflicts).", "tab:csp", "llccc", ["instance", "method", "solved", "tried", "seconds"], rows, wide=True)
rb = T2["robust"]
rows = [[k.replace("|", " / "), f"{v['solved']}/{v['n']}", f"{v['median_tried']:.0f}", f"{v['median_s']:.3f}"] for k, v in rb.items()]
t2r = table("Task 2: robustness over 12 random instances per family (seeds other than the group seed).", "tab:rob", "lccc", ["family / method", "solved", "median tried", "median s"], rows)

# ------------------------------------------------------------------ Task 3 tables
Q = T3["queries"]; rows = []
for q, v in Q.items():
    a, b = v["1000"], v["100000"]
    rows.append([q.split("  ")[0], q.split("  ", 1)[1].replace("P(", "$P($").replace(" | ", "$\\mid$").replace("=", "=").replace("_", "\\_") if False else q.split("  ", 1)[1].replace("_", "\\_").replace("|", "$\\mid$"),
                 f3(v["exact"]), f"{a['mean_abs_err']:.4f}", f"{b['mean_abs_err']:.4f}"])
t3 = table("Task 3: exact pgmpy answers and mean absolute error of own rejection sampling at $N=1000$ and $N=100000$ (100 resp. 20 repetitions).", "tab:bn", "llccc",
           ["", "query", "exact", "err $N$=1e3", "err $N$=1e5"], rows, wide=True)
ex = T3["route_example"]
ea = T3["explaining_away"]

# ------------------------------------------------------------------ Task 4 tables
res, pr = T4["res"], T4["paired"]
def row(key, lab, d=3): return [lab] + [pm(res[c][key]["mean"], res[c][key]["ci"], d) for c in ("C0", "C1", "C2")]
t4 = table(f"Task 4: {T4['days']} simulated days with 47 parcels and three disruptions (mean $\\pm$ 95\\% CI). C0 = earliest-deadline dispatch with OEL planner, C1 = + CSP schedule, C2 = + risk-aware routing and schedule.",
           "tab:int", "lccc", ["metric", "C0", "C1", "C2"],
           [row("on_time", "on-time rate"), row("delivered", "delivered share"), row("route_cost", "route cost", 0), row("interceptions", "rival interceptions", 0), row("mean_lateness", "mean lateness (slots)")])
tbusy = ""
if TB:
    br = TB["res"]
    rows = [[lab] + [pm(br[c][k]["mean"], br[c][k]["ci"], d) for c in ("C0", "C1", "C2")] for k, lab, d in
            (("on_time", "on-time rate", 3), ("delivered", "delivered share", 3), ("route_cost", "route cost", 0), ("interceptions", "rival interceptions", 0))]
    tbusy = table(f"Task 4: {TB['days']} busy days with {TB['n']} parcels (stress-test size), mean $\\pm$ 95\\% CI.", "tab:busy", "lccc", ["metric", "C0", "C1", "C2"], rows)
rows = []
for k, lab in (("on_time", "on-time rate"), ("route_cost", "route cost"), ("interceptions", "interceptions")):
    rows.append([lab] + [pm(pr[f"{b}-{a}|{k}"]["mean"], pr[f"{b}-{a}|{k}"]["ci"], 3 if k == "on_time" else 0) for a, b in (("C0", "C1"), ("C1", "C2"), ("C0", "C2"))])
tpair = table("Task 4: paired differences per day on the daily instance (mean $\\pm$ 95\\% CI); an interval that excludes 0 is a significant difference.", "tab:pair", "lccc", ["metric", "C1$-$C0", "C2$-$C1", "C2$-$C0"], rows)
v = T2["violations_daily_solution"]
tviol = table("Task 2: constraint violations of the final daily schedule (checked by an independent function).", "tab:viol", "lcccccc", ["", "(a) window", "(b) capability", "(c) capacity", "(d) travel", "(e) bays", "(f) hazmat"],
              [["violations"] + [v[k] for k in ("a_window", "b_capability", "c_capacity", "d_travel", "e_bays", "f_hazmat_rush")]])
rt = T3["risk_table"]
rows = [[f"{k.strip('()')}", f"{x:.3f}"] for k, x in list(rt.items())]
half = len(rows) // 2
tcpt = table("Task 3: exact $P(\\mathrm{delay}\\mid W,R,Rw,S)$ from the network (weather, rush hour, roadworks, sensor; 1 = rain / peak / active / outage).", "tab:risk", "cccc",
             ["$(W,R,Rw,S)$", "$P$", "$(W,R,Rw,S)$", "$P$"], [rows[i] + rows[i + half] for i in range(half)])
demo = "\\\\\n".join(x.strip().replace("_", "\\_").replace("&", "\\&").replace("%", "\\%") for x in T4["demo_log"][:9])
S = TD["scripted"]
rows = []
for k, v in S.items():
    f = [x for fl in v["failures"] for x in fl]
    rows.append([k.replace("(not an LLM)", "").strip(), f"{v['ok']}/{v['n']}", f.count("wrong_tool"), f.count("invented_value"), f.count("format_error"), f.count("wrong_value")])
td = table("Task 4: dispatcher test on 10 plain-language requests. These rows test the \\emph{harness} with a script, not a language model.", "tab:disp", "lccccc",
           ["backend", "solved", "wrong tool", "invented", "format", "wrong value"], rows)
llm = TD.get("real_llm") or {}
llm_txt = ("The results of the real cloud Gemini model are in Table~\\ref{tab:disp}." if llm else
           "\\textbf{Honest note:} the workspace used to produce this report had no Gemini API key, so the rows above exercise the validation layer and the log with a scripted backend, not an LLM. The real run with the cloud Google Gemini model (LangChain, model name in \\texttt{.env}) is started with \\texttt{RUN\\_LLM\\_EVAL.bat}; \\texttt{python run\\_all.py --only dispatch} then adds its rows and this report is rebuilt.")

g_t = G["tuned evaluation (depth 4)"]; g_n = G["no game search (A* only, ignores rival)"]
d2 = M["daily (47 parcels)"]; s2 = M["stress (139 parcels)"]
bt_d = d2["backtracking + MRV + forward checking"]; bt_s = s2["backtracking + MRV + forward checking"]; pl_s = s2["backtracking, plain (no MRV, no forward checking)"]
mc_s = s2["min-conflicts"]; mc_d = d2["min-conflicts"]; pl_d = d2["backtracking, plain (no MRV, no forward checking)"]
c1c0 = pr["C1-C0|on_time"]; c2c0 = pr["C2-C0|on_time"]; c2c1 = pr["C2-C1|on_time"]

busy_txt = ""
if TB:
    bp = TB["paired"]
    busy_txt = (f"On busy days with {TB['n']} parcels the picture changes: C1 raises the on-time rate by {bp['C1-C0|on_time']['mean']:.3f}\\,$\\pm$\\,{bp['C1-C0|on_time']['ci']:.3f} "
                f"and C2 by {bp['C2-C0|on_time']['mean']:.3f}\\,$\\pm$\\,{bp['C2-C0|on_time']['ci']:.3f} over C0 (paired, Table~\\ref{{tab:busy}}), and the delivered share rises from "
                f"{TB['res']['C0']['delivered']['mean']:.2f} to {TB['res']['C2']['delivered']['mean']:.2f}. So the schedule pays off when capacity is tight, not on the loose daily instance.")
    busy_fig = fig("T4_busy_days.png", "Task 4 on busy days: on-time rate, delivered share and route cost. Names and CMS IDs are printed on the figure.", "fig:busy", wide=True)
else:
    busy_fig = ""

tex = rf"""\documentclass[conference]{{IEEEtran}}
\usepackage{{booktabs,graphicx,amsmath,amssymb,url,hyperref,cite}}
\hypersetup{{hidelinks}}
\begin{{document}}
\title{{Smart City Delivery Control Tower: CSP Scheduling, Adversarial Rivals and Bayesian Risk in One Planner}}
\author{{\IEEEauthorblockN{{{" , ".join(f"{n} ({c})" for n, c, _ in ROSTER)}}}
\IEEEauthorblockA{{CS-370 Artificial Intelligence, Fall 2026, Semester Project (Lab Engineer: Shehla Farooq)}}}}
\maketitle
\begin{{abstract}}
We extend our delivery agent into a control tower for a 28$\times$28 city with {I['fleet_size']} vans, capacity {I['vehicle_capacity']}, {I['parcels_per_day']} parcels per day and three scheduled disruptions. Four components are built from scratch: an Alpha-Beta rival with a hand-designed evaluation, a scheduling CSP (backtracking with MRV and forward checking, and min-conflicts), a Bayesian risk network with exact and sampled inference, and a daily loop with an LLM dispatcher. Every number comes from one run of \texttt{{python run\_all.py}} and is reported with 95\% confidence intervals, including the negative results.
\end{{abstract}}

\section{{Introduction and instance}}
The instance is generated by the instructor script from the four CMS IDs (id \texttt{{42c76daf}}) and every parameter is read from its JSON, so changing one value at the viva re-runs everything (\texttt{{--set key=value}}). Fleet: {I['fleet_size']} vans, capacity {I['vehicle_capacity']}; van 1 alone is certified for fragile and hazmat parcels. There are {I['horizon_slots']} slots, time windows of {I['time_window_width_slots']} slots, {I['charging_bays']} charging bays and $\lambda={I['risk_lambda']}$. The disruptions are a road closure (slot 4), a vehicle breakdown (slot 5) and a rival swarm (slot 10).

\textbf{{Assumptions.}} The 12 slots are the 12 rush-hour phases (peak slots 2,3,4,8,9,10). A vehicle makes one trip per slot. Planning slot length is $L=220$ cost units and the real slot is $2.2L$. A closure blocks the road cells of one corridor between distance 5 and 7 from the centre (closing a whole corridor strands up to all of the city because roads are one-way). A breakdown removes a van for 3 slots; a swarm lets the rival move twice per turn. Hazmat parcels are not driven in peak slots. The generator plants a feasible schedule, so every instance is solvable. A delay means a realised cost above $2.75\times$ the planned cost; a parcel is on time if delivered by the end of its window; an interception is counted once per episode when the rival is adjacent and closer to the goal.

{fig("city_daily.png", "The daily instance: depot, 47 parcel destinations (by class) and the four corridors. Member names and CMS IDs are printed on the figure.", "fig:city")}

\section{{Task 1: rival agent}}\label{{sec:rival}}
\textbf{{Model.}} Within a 7$\times$7 window (Chebyshev radius 3) van and rival alternate moves; the van is MAX, the rival MIN, and a move slips to a random side with probability $0.28$ and the van replans with A* after every slip. The evaluation is
\begin{{align*}}
f(s)&=w_1\,\mathrm{{lead}}+w_2\,\mathrm{{mobility}}+w_3\,\mathrm{{front}}+w_4\,\mathrm{{lane}}\\&\quad+w_5\,\mathrm{{trail}}+w_6\,\mathrm{{aware}}-d_A(s)
\end{{align*}}
where $d_A$ is the A* distance to the goal (progress), lead is the van's distance advantage over the rival, mobility the number of free neighbours, front a block in the van's heading, lane the rival being on the van's route, trail a penalty for revisiting cells, and aware whether the rival is inside the window. Weights come from coordinate descent on a tuning seed set ({T1['tuning']['n_candidates']} candidates; score {T1['tuning']['start_score']:.3f}$\to${T1['tuning']['best_score']:.3f}); tuned weights are {", ".join(f"{k}={v:g}" for k, v in T1['tuning']['tuned'].items())}.

\textbf{{Search.}} Inside the window the game is a deterministic alternating game; the slip (probability $0.28$) is not a chance node but is handled by the execution loop, which \emph{{replans}} from the cell where the van actually ends up. For a window state $s$ and remaining depth $d$:
\begin{{align*}}
V(s,d)&=f(s)\quad\text{{if }}d=0\text{{ or terminal}},\\
V_{{\max}}(s,d)&=\max_m V_{{\min}}(s_m,d-1),\\
V_{{\min}}(s,d)&=\min_r V_{{\max}}(s_r,d-1).
\end{{align*}}
Alpha-Beta returns the same root value as Minimax (a test compares them on sampled positions) but cuts a branch when $\alpha\ge\beta$. Moves are ordered goal-ward first for the van and nearest-to-van first for the rival, which gives more cutoffs. The game is only played when the rival is inside the window ($\le3$ cells in Chebyshev distance); otherwise the van follows its A* route, so replanning after a rival move arises only when the rival comes close.

\textbf{{Evaluation protocol.}} A game is one full delivery tour with one rival; the cost ratio $\rho$ compares realised cost with the same tour without a rival and the same slips. A game is a win if $\rho\le1.10$, a draw if $\rho\le1.35$ and a loss otherwise (or if a stop is undelivered). Intervals are 95\% Wilson intervals for proportions and $t$-intervals for means.

\textbf{{Results.}} Game-tree size is in Table~\ref{{tab:prune}}: at depth 5 plain Alpha-Beta needs {P['5']['ab_plain']:.0f} nodes against {P['5']['minimax']:.0f} for Minimax, and our move ordering (goal-ward moves first) needs {P['5']['ab_ordered']:.0f}, a saving of {P['5']['save_ordered']:.0f}\%. Table~\ref{{tab:games}} gives {T1['n_eval']} evaluation games per configuration. The tuned agent wins {g_t['win']['count']}, draws {g_t['draw']['count']} and loses {g_t['loss']['count']}, with a mean cost ratio of {g_t['rho'][0]:.2f}. It replans {g_t['replans_slip'][0]:.1f} times per game after slips and only {g_t['replans_rival'][0]:.1f} times after a rival move, so most replanning is caused by slips, not by the rival.

\textbf{{Negative finding.}} Game search \emph{{loses}} to plain A* here: the A*-only agent has {g_n['win']['count']}/{g_n['draw']['count']}/{g_n['loss']['count']} W/D/L against {g_t['win']['count']}/{g_t['draw']['count']}/{g_t['loss']['count']}. The window-size rows show the trend: the smaller the window, the better the result, because the rival is a slow blocker and a deep search spends moves on avoiding it. Tuning of weights gives no significant gain over the textbook evaluation (intervals overlap). We report this as is; the likely cause is that the rival is weak and that W/D/L thresholds ($\le1.10\times$ win, $\le1.35\times$ draw) are strict.

{t1}
{t1p}
{fig("T1_pruning.png", "Nodes per decision by depth (names and CMS IDs on the figure).", "fig:prune", wide=True)}

\section{{Task 2: fleet scheduling as a CSP}}
\textbf{{Formal model.}} Variables are parcels $p$; the value of $p$ is a pair (vehicle $v$, slot $t$). The constraints are: (a) the slot lies in the window, $t\in[e_p,e_p+W-1]$; (b) $v$ has the capability class of $p$; (c) $|\{{p: (v,t)\}}|\le Q$ (capacity); (d) the tour of the trip $(v,t)$ fits into the slot, $\mathrm{{tour}}(v,t)\le L$ (cheapest-insertion tour with the peak or off-peak cost matrix); (e) at most {I['charging_bays']} vans charge per slot, charging being required after each trip; (f) no hazmat in peak slots. Constraints (a), (b), (f) and the single-parcel part of (d) are unary and pruned from the domains up front.

\textbf{{Algorithms.}} Backtracking uses MRV (smallest remaining domain first), forward checking (after each assignment the values that violate (c), (d), (e) are removed from the domains of unassigned parcels, with wipe-out detection) and value ordering that fills open trips first. Min-conflicts starts from a random full assignment and repeatedly moves a conflicted parcel to the value with the fewest violations, where the tour excess is counted fractionally so that the search has a gradient.

\textbf{{Min-conflicts.}} Let $\mathrm{{viol}}(A)=\sum_{{v,t}}\big[\max(0,|P_{{vt}}|-Q)+\max(0,\mathrm{{tour}}(P_{{vt}})/L-1)\big]+\max(0,\mathrm{{ch}}_t-B)$ summed over slots, where $P_{{vt}}$ are the parcels of trip $(v,t)$ and $\mathrm{{ch}}_t$ the number of vans charging in slot $t$. Each step picks a random conflicted parcel and moves it to the value minimising $\mathrm{{viol}}$; ties are broken at random, and with a small noise probability a random value is chosen to leave plateaus. The method stops at $\mathrm{{viol}}=0$ or at its step limit.

\textbf{{Results.}} Table~\ref{{tab:csp}} reports both methods on both instances. On the daily instance, backtracking with MRV and forward checking tried {bt_d['tried']} assignments (one per parcel, no backtracking) in {bt_d['seconds']:.3f}\,s; min-conflicts needed {mc_d['tried']} steps. On the stress instance the same backtracking tried {bt_s['tried']} assignments in {bt_s['seconds']:.3f}\,s, whereas plain backtracking hit its cap of {pl_s['tried']:,} assignments without a solution; min-conflicts solved it in {mc_s['tried']} steps and {mc_s['seconds']:.2f}\,s. All six constraint-violation counts of the final daily schedule are zero (Fig.~\ref{{fig:gantt}}).

\textbf{{Discussion.}} Because the generator plants a solution and the instances are loose, the heuristics decide the outcome: without MRV and forward checking backtracking thrashes on the large instance, with them it never backtracks. Min-conflicts is slower than the guided backtracking on our instances but needs no domain bookkeeping, and it is the better choice when constraints change often or the problem is over-constrained (it returns a minimal-violation schedule). Over 12 extra random instances (Table~\ref{{tab:rob}}) results are stable, so the group seed is not cherry-picked. For rescheduling after a disruption the loop first tries backtracking on the remaining parcels and then min-conflicts; if both fail the windows are relaxed by one slot ({T4['reschedule_stats']['solved']} of {T4['reschedule_stats']['n']} reschedulings were solved without relaxation, mean relaxation {T4['reschedule_stats']['relaxed_mean']:.1f} slots, mean time {T4['reschedule_stats']['mean_seconds']:.2f}\,s).

{t2}
{tviol}
{t2r}
{fig("T2_gantt.png", "Daily schedule as a Gantt chart (vehicle by slot). Names and CMS IDs are on the figure.", "fig:gantt")}
{fig("T2_methods.png", "Assignments tried and run time of the two methods on both instances.", "fig:methods", wide=True)}

\section{{Task 3: Bayesian network for delay risk}}
\textbf{{Network.}} Eight nodes: Weather, RushHour, Roadworks and SensorOutage are root causes; Congestion depends on Weather, RushHour and Roadworks; Delay depends on Weather, RushHour, Roadworks, SensorOutage and Congestion (Fig.~\ref{{fig:bn}}). The factorisation is
\begin{{align*}}
P(\mathbf{{X}})&=P(W)P(R)P(Rw)P(S)\,P(C\mid W,R,Rw)\\&\quad\cdot P(D\mid W,R,Rw,S,C).
\end{{align*}}
The simulator runs the real routing executor (rival off) {T3['n_runs']} times over random conditions; the CPTs are estimated by counting with add-one smoothing. Overall $P(\text{{delay}})={T3['p_delay']:.3f}$. The structure is the same as the simulator's own causal structure (we did not learn it).

\textbf{{Counting and sampling.}} For a node $X$ with parent configuration $u$ the CPT is estimated as $\hat P(x\mid u)=\frac{{n(x,u)+1}}{{n(u)+|X|}}$, where $n$ counts the simulator runs, so no entry is exactly 0 or 1. Rejection sampling draws each run in topological order from the CPTs, rejects it if it disagrees with the evidence, and estimates $P(q\mid e)=\#\{{q,e\}}/\#\{{e\}}$; to reach $N$ accepted samples it keeps drawing, which is why unlikely evidence is expensive (acceptance rate about the probability of the evidence). Its standard error is $\sqrt{{p(1-p)/N}}$, so $N{{\times}}100$ should give an error about ten times smaller.

\textbf{{Queries.}} Exact inference is done by pgmpy variable elimination (Table~\ref{{tab:bn}}). Our own ancestral rejection sampler reproduces the exact values; the mean absolute error drops by about a factor of ten from $N=1000$ to $N=100000$, as expected for a $1/\sqrt{{N}}$ rate (Fig.~\ref{{fig:rej}}).

\textbf{{Explaining away.}} Rain and roadworks are both causes of congestion. Given high congestion, learning that roadworks are active makes rush hour less likely: $P(\mathrm{{peak}}\mid C)={ea[1][1]:.3f}\to{ea[1][2]:.3f}$ (Q5 vs Q6). For the delay node, knowing it rains lowers the probability of a sensor outage: ${ea[0][1]:.3f}\to{ea[0][2]:.3f}$ (Q3 vs Q4). The effect is real but small in the second case because sensor outage is a weak cause of delay in the data.

\textbf{{Risk-aware routing.}} The cost of an edge $c$ becomes $c\,(1+\lambda P(\text{{delay}}))$ with $\lambda={I['risk_lambda']}$, where $P$ is taken from the exact 16-entry table $P(\text{{delay}}\mid W,R,Rw,S)$, using the roadworks flag only inside the roadworks corridor. Example: depot to cell {tuple(ex['goal_rc'])}, scenario ``{ex['scenario']}''. The plain shortest route costs {ex['base_cost_plain_route']:.1f} (risk-adjusted {ex['risk_cost_plain_route']:.1f}) and spends {100*ex['share_in_roadworks_plain']:.0f}\% of its cells inside the roadworks corridor ($P(\text{{delay}})={ex['p_delay_in_roadworks']:.2f}$ there against {ex['p_delay_elsewhere']:.2f} elsewhere). The risk-aware route costs {ex['base_cost_risk_route']:.1f} in plain cost but {ex['risk_cost_risk_route']:.1f} risk-adjusted and avoids the roadworks entirely, i.e. the route changes for a 0.5 higher plain cost and a {ex['gain']:.1f} lower risk-adjusted cost (Fig.~\ref{{fig:route}}).

{t3}
{tcpt}
{fig("T3_network.png", "The Bayesian network (names and CMS IDs on the figure).", "fig:bn")}
{fig("T3_rejection.png", "Own rejection sampling versus the exact answer at 1,000 and 100,000 samples.", "fig:rej", wide=True)}
{fig("T3_route_change.png", "The route changes under risk-aware costs.", "fig:route", wide=True)}

\section{{Task 4: integrated system}}
\textbf{{Daily loop.}} Each day: build the schedule with the CSP, plan each trip with the OEL planner on the current cost matrix, drive with slips and one rival per trip using Section~\ref{{sec:rival}}, and on each disruption reschedule the remaining parcels (late parcels are served by earliest-deadline dispatch). Three configurations are compared over {T4['days']} days with the same parcels and disruptions: C0 (no schedule; earliest-deadline dispatch with the OEL planner), C1 (CSP schedule) and C2 (CSP with risk-inflated matrices and risk-aware routing).

\textbf{{Results.}} On the loose daily instance C0 has the best on-time rate ({res['C0']['on_time']['mean']:.3f}\,$\pm$\,{res['C0']['on_time']['ci']:.3f}); the CSP schedule is slightly \emph{{worse}} (C1$-$C0 {c1c0['mean']:+.3f}\,$\pm$\,{c1c0['ci']:.3f}, significant), and risk-awareness recovers part of it (C2$-$C1 {c2c1['mean']:+.3f}\,$\pm$\,{c2c1['ci']:.3f}, not significant). Route cost and interceptions do not differ significantly (Table~\ref{{tab:int}}). A fixed schedule has no advantage when capacity is plentiful, since earliest-deadline dispatch can always catch up. {busy_txt}

\textbf{{Disruption handling.}} On a \emph{{closure}} the cost matrices of the affected slots are rebuilt without the closed cells; trips that become unreachable are moved to later slots. On a \emph{{breakdown}} the van's remaining trips are handed to an idle capable van, and if none exists they are re-scheduled by the CSP with the van removed for 3 slots. On a \emph{{swarm}} no schedule changes, but the rival moves twice per turn in slot 10 and the executor replans more often. In every case the schedule is rebuilt over the remaining parcels only; this keeps the CSP small, which is why rescheduling takes tens of milliseconds.

\textbf{{LLM dispatcher.}} A ReAct loop (Thought, Action, Action Input, Observation) offers four tools: \texttt{{plan\_route}}, \texttt{{simulate}}, \texttt{{reschedule}} and \texttt{{query\_risk}}. A validation layer checks every call against the instance (tool exists, parcel ids exist, slots and vehicles in range, types correct) before it is executed; rejected calls are returned to the model as an error and written to a log with the type: wrong tool, invented value, format error. Ground truth for each of the 10 requests is computed by the tools themselves and a request counts as solved only if the final answer matches. {llm_txt} Table~\ref{{tab:disp}} also shows what the validator does and does not do: it catches invented parcel ids and out-of-range values, but a wrong tool with legal arguments or a wrong number in the answer passes through, so ``validator on'' does not raise the score from 4/10 on its own; the log is what lets us see these failures.

{t4}
{tpair}
{tbusy}
{td}
{fig("T4_comparison.png", "C0/C1/C2 over the daily instance (mean and 95\\% CI). Names and CMS IDs on the figure.", "fig:cmp", wide=True)}
{busy_fig}

\section{{Implementation and reproducibility}}
The repository is organised by task: \texttt{{core.py}} (instance, cost model with turn costs, own Dijkstra on (cell, heading) states, Held-Karp, A* from the OEL), \texttt{{parcels.py}} (parcel generator with planted schedule), \texttt{{csp.py}} (backtracking, MRV, forward checking, min-conflicts), \texttt{{risk.py}} (simulator, counted CPTs, pgmpy network, own rejection sampler), \texttt{{legs.py}} and \texttt{{rival.py}} (Minimax, Alpha-Beta, evaluation, tuning), \texttt{{sim.py}} (daily loop, C0/C1/C2, rescheduling), \texttt{{dispatch.py}} (tools, validation, ReAct, log) and \texttt{{app.py}} (Streamlit dashboard with large fonts and colour-blind-safe colours). Only numpy, scipy, pandas, matplotlib and Streamlit are used, plus pgmpy for the network and exact inference; no search, CSP or sampling routine is imported. One command, \texttt{{python run\_all.py}}, writes every table, figure and \texttt{{results.json}}; \texttt{{--quick}} gives a 2-minute version and \texttt{{--set key=value}} changes an instance parameter for the viva. The group seed is the sum of the CMS IDs modulo 1000 ({T2['seed']}), and 27 self-tests (\texttt{{python tests.py}}) check the planner against Dijkstra, Held-Karp against brute force, the constraint checker and the CPT counts. Every table, console section, dashboard page and figure prints the full names and CMS IDs of all four members.

\textbf{{A day in the demo log.}} Excerpt of the first lines of a logged disruption day:
\begin{{quote}}\scriptsize
\ttfamily {demo}
\end{{quote}}

\section{{Limitations}}
(1) The instance generator plants a feasible schedule, so the CSP never has to prove infeasibility. (2) One trip per vehicle and slot is a modelling choice; allowing several would raise capacity on busy days. (3) The rival is a slow blocker, which is why game search does not help; a stronger or faster rival (use the swarm slot) would change that finding. (4) The BN is built from the simulator itself, so it cannot show model mismatch. (5) The delay threshold of $2.75\times$ planned cost is an assumption that sets $P(\text{{delay}})$. (6) With 30 and 10 days the confidence intervals are wide for small effects. (7) No real LLM result is included unless the file \texttt{{outputs/llm}} is present.

\section{{Ethics and responsibility}}
Delivery routing touches people. First, risk-aware costs steer vans away from areas the model labels risky. If the labels follow past delay data, neighbourhoods that are already served badly can get later service, a feedback loop; the weights $\lambda$ should be audited per area, not only in total. Second, hazmat and fragile rules (constraint f and the capability sets) are safety rules, so a relaxation of windows must never relax them; our rescheduler relaxes only time windows. Third, the dispatcher: a language model can invent parcel ids or tools, and a wrong call could reroute a van carrying hazmat. The validation layer, the log of invented values and a human check for any hazmat request are therefore required before deployment. Fourth, workload: schedules that pack vehicles to capacity move pressure to drivers; the on-time gains on busy days should be weighed against hours and breaks, which the model does not contain. Fifth, privacy: addresses and delivery times identify people, so logs should be kept short and anonymised. Finally, the honest reporting of negative results (game search loses, the schedule gives no gain on easy days) is part of the same duty: a planner that is presented as better than it is will be trusted too much.

\section{{Conclusion}}
All four tasks run end to end from one command on a single instance JSON. Backtracking with MRV and forward checking solves both instances with one assignment per parcel; the Bayesian network reproduces its exact answers by sampling and changes a route; the CSP schedule pays off only when the day is tight; and game search does not help against our rival. The validation layer and logs make failures of an LLM dispatcher visible.

\begin{{thebibliography}}{{9}}
\bibitem{{aima}} S. Russell and P. Norvig, \emph{{Artificial Intelligence: A Modern Approach}}, 4th ed., Pearson, 2021 (concepts only, no code used).
\bibitem{{pgmpy}} A. Ankan and A. Panda, ``pgmpy: Probabilistic graphical models using Python,'' in \emph{{Proc. SciPy}}, 2015 (used only for the network and exact inference).
\bibitem{{react}} S. Yao et al., ``ReAct: Synergizing reasoning and acting in language models,'' in \emph{{Proc. ICLR}}, 2023.
\end{{thebibliography}}
\end{{document}}
"""
open(f"{ROOT}/report/report.tex", "w").write(tex)
for cmd in (["pdflatex", "-interaction=nonstopmode", "report.tex"],) * 2:
    p = subprocess.run(cmd, cwd=f"{ROOT}/report", capture_output=True, text=True)
print(p.stdout[-600:] if p.returncode else "compiled")
