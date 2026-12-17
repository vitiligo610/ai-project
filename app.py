"""Streamlit dashboard of the Smart City Delivery Control Tower.

    streamlit run app.py

Pages: Overview | Schedule (CSP) | Delivery risk (Bayesian network) | Rival game | One simulated day | Dispatcher | Saved results.
Every page shows the full names and CMS IDs of the members at the top and bottom (members.stamp()).
Large fonts and a colour-blind-safe palette on purpose.
"""
import json, os, sys, time, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from members import stamp, COURSE
from delivery.stats import PALETTE
from tower.core import City, CostModel, plan
from tower import parcels as P
from tower.csp import ScheduleCSP
from tower import risk as R
from tower.sim import DayRun
from tower import dispatch as D
from tower.experiments import fig_city, OUT, SEED

TMP = os.path.join(OUT, ".tmp"); os.makedirs(TMP, exist_ok=True)       # never /tmp: on Windows that is the C: drive
st.set_page_config(page_title="Control Tower", layout="wide")
st.markdown("""<style>
html, body, [class*="css"] { font-size: 19px; }
h1 { font-size: 2.1rem !important; } h2 { font-size: 1.6rem !important; } h3 { font-size: 1.3rem !important; }
.stamp { background:#0b3d62; color:#fff; padding:10px 16px; border-radius:8px; font-size:17px; margin-bottom:12px; }
</style>""", unsafe_allow_html=True)


def stamp_bar():
    st.markdown(f"<div class='stamp'><b>{COURSE}</b> &nbsp;|&nbsp; {stamp()}</div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the city ...")
def get_city(): return City()


@st.cache_resource(show_spinner="Loading the risk model (exact inference with pgmpy) ...")
def get_risk():
    city = get_city(); path = f"{OUT}/cpts.json"
    if os.path.exists(path): cpts = R.load_cpts(path)
    else: cpts = R.estimate_cpts(R.DeliverySimulator(city, seed=SEED).generate(1200))
    return cpts, R.RiskModel(city, cpts)


@st.cache_resource(show_spinner="Building the parcels of the day ...")
def get_parcels(day, n): return P.make_parcels(get_city(), n, seed=1000 + day)


def show(fig):
    st.pyplot(fig); plt.close(fig)


city = get_city()
page = st.sidebar.radio("Page", ["Overview", "Schedule (CSP)", "Delivery risk (BN)", "Rival game", "One simulated day", "Dispatcher", "Saved results"])
st.sidebar.markdown(f"**{stamp()}**")
stamp_bar()

if page == "Overview":
    st.title("Smart City Delivery Control Tower")
    c1, c2 = st.columns([3, 2])
    with c1:
        ps = get_parcels(0, city.ext["parcels_per_day"])
        fig_city(city, ps, f"{TMP}/city.png", title="Depot, 47 parcels of day 0, corridors")
        st.image(f"{TMP}/city.png")
    with c2:
        st.subheader("Instance (from the instructor's script)")
        st.json({k: v for k, v in city.ext.items() if k != "vehicle_capabilities"} | {"vehicle_capabilities": city.caps})
        st.write("Disruptions:", city.events)

elif page == "Schedule (CSP)":
    st.title("Task 2: fleet scheduling as a CSP")
    n = st.radio("Instance", [city.ext["parcels_per_day"], city.ext["stress_test_parcels"]], horizontal=True, format_func=lambda x: f"{x} parcels")
    method = st.radio("Method", ["backtracking + MRV + forward checking", "min-conflicts"], horizontal=True)
    if st.button("Solve"):
        cm = CostModel(city); ps = P.make_parcels(city, n, seed=SEED, cm=cm); pts = [city.depot] + [p.cell for p in ps.parcels]
        csp = ScheduleCSP(city, ps, cm.matrix(pts, 0), cm.matrix(pts, 2), L=P.SLOT_LEN)
        r = csp.backtrack(time_limit=30) if method.startswith("back") else csp.min_conflicts(time_limit=30, max_steps=300000, seed=SEED)
        ok = r.solved and csp.is_solution(r.assignment)
        st.success(f"solved: {ok} | assignments tried: {r.tried} | {r.seconds:.2f} s") if ok else st.error(f"not solved within the limit ({r.tried} tried, {r.seconds:.1f} s)")
        if ok:
            st.write("Constraint violations of the solution:", csp.violations(r.assignment))
            rows = [{"parcel": p.pid + 1, "class": p.kind, "window": f"{p.e}-{p.e + p.wid - 1}", "vehicle": r.assignment[p.pid][0], "slot": r.assignment[p.pid][1]} for p in ps.parcels]
            st.dataframe(pd.DataFrame(rows), height=420)
            fig, ax = plt.subplots(figsize=(12, 3.8)); trips = {}
            for pid, (v, s) in r.assignment.items(): trips.setdefault((v, s), []).append(pid)
            for (v, s), g in trips.items():
                ax.barh(v, 0.9, left=s, color=PALETTE[2] if len(g) < city.cap else PALETTE[5], ec="k"); ax.text(s + .45, v, len(g), ha="center", va="center", fontsize=14, weight="bold")
            ax.set_yticks(range(city.fleet)); ax.set_xticks(np.arange(city.H) + .45); ax.set_xticklabels(range(city.H)); ax.set_xlabel("slot"); ax.invert_yaxis(); ax.set_ylabel("vehicle")
            fig.text(0.5, 0.0, stamp(), ha="center", fontsize=8); show(fig)

elif page == "Delivery risk (BN)":
    st.title("Task 3: delivery risk")
    cpts, rm = get_risk()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Evidence")
        ev = {}
        for key, var in (("Weather", "Weather"), ("RushHour", "RushHour"), ("Roadworks", "Roadworks"), ("SensorOutage", "SensorOutage"), ("Congestion", "Congestion")):
            v = st.selectbox(var, ["(unknown)"] + R.STATES[var], key=key)
            if v != "(unknown)": ev[var] = R.STATES[var].index(v)
        query = st.selectbox("Query variable", ["Delay", "Weather", "RushHour", "Roadworks", "SensorOutage", "Congestion"])
        n = st.select_slider("Samples for rejection sampling", [1000, 10000, 100000], value=1000)
        if query in ev: st.warning("the query variable is also evidence")
        else:
            state = R.STATES[query][1]
            e = R.exact(rm.ve, query, state, ev); est, acc = R.rejection_sampling(cpts, query, state, ev, n, np.random.default_rng(1))
            st.metric(f"exact P({query} = {state} | evidence)  (pgmpy)", f"{e:.4f}")
            st.metric(f"rejection sampling, N = {n} (accepted {acc})", f"{est:.4f}", delta=f"{est - e:+.4f} vs exact")
    with c2:
        st.subheader("Risk-aware cost  c' = c (1 + lambda P(delay))")
        lam = st.slider("lambda", 0.0, 2.0, float(city.lam), 0.1)
        w = st.radio("Weather", ["clear", "rain"], horizontal=True); ru = st.radio("Rush hour", ["off", "peak"], horizontal=True)
        rw = st.multiselect("Roadworks in corridors", [0, 1, 2, 3], default=[1])
        so = st.radio("Sensor outage", ["ok", "outage"], horizontal=True)
        pb = [rm.p_delay(R.STATES["Weather"].index(w), R.STATES["RushHour"].index(ru), r, R.STATES["SensorOutage"].index(so)) for r in (0, 1)]
        st.write(f"P(delay) without roadworks: **{pb[0]:.3f}** -> multiplier {1 + lam * pb[0]:.2f};  with roadworks: **{pb[1]:.3f}** -> multiplier {1 + lam * pb[1]:.2f}")
        if st.button("Compare plain and risk-aware route to a random parcel"):
            mult = np.ones(city.N) * (1 + lam * pb[0])
            for k in rw: mult[city.corr == k] = 1 + lam * pb[1]
            cm0, cm1 = CostModel(city), CostModel(city, risk=mult); slot = 2 if ru == "peak" else 0
            ps = get_parcels(0, 47); g = ps.parcels[random.randrange(len(ps))].cell
            a = plan(city.depot, [g], city, cm0, slot=slot); b = plan(city.depot, [g], city, cm1, slot=slot)
            fig_city(city, None, f"{TMP}/route.png", routes=[("plain A*", a.cells, PALETTE[3]), ("risk-aware A*", b.cells, PALETTE[0])], title=f"route to {city.rc(g)}: plain {a.cost:.0f} | risk-aware {b.cost:.0f} (risk cost)")
            st.image(f"{TMP}/route.png"); st.write("same route" if a.cells == b.cells else "the route changed")

elif page == "Rival game":
    st.title("Task 1: the rival (7 x 7 window game)")
    st.write("Minimax and Alpha-Beta return identical values; Alpha-Beta visits fewer nodes. Saved results (40 games per configuration):")
    for f, cap in (("T1_games.md", "Win / draw / loss"), ("T1_pruning.md", "Nodes per decision")):
        p = f"{OUT}/tables/{f}"
        if os.path.exists(p): st.subheader(cap); st.markdown(open(p).read())
    for f in ("T1_games.png", "T1_pruning.png"):
        if os.path.exists(f"{OUT}/figures/{f}"): st.image(f"{OUT}/figures/{f}")
    st.subheader("Play a few games now")
    k = st.number_input("number of games", 1, 6, 2)
    if st.button("Run"):
        from tower.rival import make_env, baselines
        from delivery.world import World
        from delivery.heuristics import Heuristics
        w = World(); H = Heuristics(w); base = baselines(w, H, list(range(int(k))))
        env = make_env(w, H, {"lead": 0.5, "mobility": 1.0, "front": 4.0, "lane": 3.0, "trail": 6.0, "aware": 1.0})
        rows = []
        for i in range(int(k)):
            g = env.play(i); rows.append({"game": i, "delivered": g["delivered"], "cost": round(g["cost"], 1), "no-rival cost": base[i], "slips": g["slips"], "replans after slip": g["replans_slip"], "replans after rival": g["replans_rival"], "game moves": g["game_moves"]})
        st.dataframe(pd.DataFrame(rows))

elif page == "One simulated day":
    st.title("Task 4: one simulated day")
    cpts, rm = get_risk()
    day = st.number_input("day (seed)", 0, 99, 0); cfg = st.radio("configuration", ["C0", "C1", "C2"], horizontal=True, format_func=lambda c: {"C0": "C0: OEL planner only", "C1": "C1: + CSP schedule", "C2": "C2: + risk-aware costs"}[c])
    if st.button("Simulate the day"):
        with st.spinner("simulating ..."):
            t0 = time.time(); run = DayRun(city, rm, int(day), cfg); r = run.run()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("on-time rate", f"{r['on_time']:.2f}"); c2.metric("route cost", f"{r['route_cost']:.0f}"); c3.metric("rival interceptions", r["interceptions"]); c4.metric("reschedules", r["reschedules"])
        st.write(f"weather: {'rain' if run.ctx.weather else 'clear'}, roadworks in corridors {sorted(run.ctx.roadworks) or 'none'}, sensor outage: {bool(run.ctx.sensor)} ({time.time() - t0:.1f} s)")
        st.subheader("Disruptions and reschedules"); st.code("\n".join(run.log))

elif page == "Dispatcher":
    st.title("Task 4: LLM dispatcher (plan_route, simulate, reschedule, query_risk)")
    cpts, rm = get_risk()
    env = D.TowerEnv(city, rm, 0)
    st.write("Example requests:"); reqs = D.build_requests(env)
    choice = st.selectbox("pick one", [r["text"] for r in reqs]); text = st.text_input("or type your own", choice)
    be = st.radio("backend", ["scripted (not an LLM, tests the harness)", "Google Gemini (cloud LLM via LangChain)"])
    validate = st.checkbox("validation layer ON", True)
    D.load_env()
    model = st.text_input("Gemini model (GEMINI_MODEL in .env)", os.environ.get("GEMINI_MODEL") or D.DEFAULT_GEMINI_MODEL)
    try:
        D.gemini_api_key(); st.caption("cloud LLM: Google Gemini \u00b7 API key loaded from .env")
    except RuntimeError as e:
        st.warning(str(e))
    if st.button("Run request"):
        backend = D.ScriptedBackend(env) if be.startswith("scripted") else D.GeminiBackend(model=model)
        try:
            rec = D.run_react(backend, D.TowerEnv(city, rm, 0), text, validate=validate)
            for role, msg in rec["trace"]: st.markdown(f"**{role}**"); st.code(msg)
            st.success(rec["final"] or "no final answer"); st.write("events (wrong tools / invented values / format errors):", rec["events"])
        except StopIteration: st.error("the scripted backend only knows the 10 example requests")
        except Exception as e: st.error(f"{e.__class__.__name__}: {e}")

else:
    st.title("Saved results of the last run_all.py")
    tabs = sorted(f for f in os.listdir(f"{OUT}/tables")) if os.path.isdir(f"{OUT}/tables") else []
    for f in [t for t in tabs if t.endswith(".md")]:
        with st.expander(f): st.markdown(open(f"{OUT}/tables/{f}").read())
    figs = sorted(os.listdir(f"{OUT}/figures")) if os.path.isdir(f"{OUT}/figures") else []
    for f in figs: st.image(f"{OUT}/figures/{f}", caption=f)

st.markdown(f"<div class='stamp'>{stamp()}</div>", unsafe_allow_html=True)
