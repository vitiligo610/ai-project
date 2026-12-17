# Smart City Delivery Control Tower - CS-370 Artificial Intelligence, Semester Project (Fall 2026)

Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)
Lab Engineer: Mam Shehla Farooq

One command reproduces every table, plot and number of the report:

```
python run_all.py            # full run (about 15-20 min on a laptop CPU)
python run_all.py --quick    # smoke test (about 2-3 min)
streamlit run app.py         # dashboard (7 pages); START_UI.bat on Windows
python tests.py              # 40 self-checks
```

Windows (everything stays on the D: drive): double-click `SETUP.bat` once, then `RUN_ALL.bat` and `START_UI.bat`.

## What is where

| Task | Code | Outputs |
|---|---|---|
| Instance (instructor script, all parameters read from it) | `oel_instance.py`, `tower/core.py` | `outputs/results.json` |
| Foundation: `plan(start, goals)` (A*, own heuristic, one-way streets, rush hour, Drift rule) and `cost(a, b)` | `tower/core.py`, `delivery/` | |
| 1. Rival agent: 7x7 window game, Minimax -> Alpha-Beta, 6-feature evaluation, tuned weights, slip 0.28 | `tower/rival.py`, `delivery/game.py`, `tower/legs.py` | `outputs/tables/T1_*`, `figures/T1_*` |
| 2. Fleet scheduling CSP: backtracking + MRV + forward checking, min-conflicts | `tower/csp.py`, `tower/parcels.py` | `outputs/tables/T2_*`, `figures/T2_*` |
| 3. Delivery risk: simulator (3000 runs), CPTs by counting, pgmpy exact inference, own rejection sampling, risk-aware cost | `tower/risk.py` | `outputs/tables/T3_*`, `outputs/cpts.json` |
| 4. Integrated loop (CSP -> risk-aware routing -> slips + rival -> reschedule on disruptions), LLM dispatcher with 4 tools, C0/C1/C2 comparison | `tower/sim.py`, `tower/dispatch.py` | `outputs/tables/T4_*`, `outputs/logs/dispatcher_log.jsonl` |
| Dashboard | `app.py` | |
| Report (IEEE, LaTeX) | `report/` (`build_report.py`) | |

Every table (`.csv`/`.md`), every figure, every log and every dashboard page shows the full name and CMS ID of each member (`members.stamp()`).

## Rules of the handout that the code follows
* Written from scratch: BFS/UCS/A* (`delivery/search.py`), Minimax and Alpha-Beta (`delivery/game.py`, `tower/legs.py`), backtracking, MRV, forward checking, min-conflicts (`tower/csp.py`), rejection sampling (`tower/risk.py`), Held-Karp tour order and own Dijkstra (`tower/core.py`). No networkx path functions, simpleai, AIMA code, python-constraint or OR-Tools.
* Libraries used: numpy, scipy, pandas, matplotlib, Streamlit, and **pgmpy only to build the Bayesian network and for exact inference**.
* Nothing is hard-coded: change any instance parameter at the viva without editing code, e.g.
  `python run_all.py --set fleet_size=4 --set risk_lambda=1.2 --set vehicle_capacity=6`.

## The LLM dispatcher
The dispatcher talks to a **cloud** model: Google **Gemini**, called through LangChain (`langchain_google_genai.ChatGoogleGenerativeAI`). Nothing runs locally. The key and the model name live in `.env` at the project root:

```
GOOGLE_API_KEY=<your key from https://aistudio.google.com/apikey>
GEMINI_MODEL=gemini-2.5-flash
```

So the shipped tables contain two kinds of rows: (i) rows labelled *scripted (not an LLM)* that test the harness, the validator and the log, and (ii) rows labelled *REAL LLM* once you have filled in `.env` and run `RUN_LLM_EVAL.bat` (`python run_llm_eval.py --repeats 2`, about 5 minutes on the free tier). Re-run `python run_all.py --only dispatch` afterwards and rebuild the report (`python report/build_report.py`).

## Assumptions we had to make (all stated in the report)
* 12 slots = the 12 rush-hour phases of the OEL cost model; peak slots 2,3,4,8,9,10.
* One trip per (vehicle, slot); capacity 7 is per trip (47 parcels exceed 3 x 7 per day).
* Slot length L = 220 cost units (planning), 484 real units (= 2.2 x L, expected slip detour factor).
* `road_closure target k` closes the road cells of corridor k whose centre distance is in [5, 7) (closing a whole corridor cuts off 30-100 % of the city because streets are one-way); `vehicle_breakdown` keeps the vehicle out for 3 slots; `rival_swarm target 2` = the rival makes 2 moves per turn in that slot.
