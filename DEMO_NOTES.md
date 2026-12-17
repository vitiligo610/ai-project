# Demo notes: Smart City Delivery Control Tower

Group: Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)
CS-370 Artificial Intelligence, Fall 2026. About 10 minutes in total.

## Before the demo (laptop, D: drive only)
1. `SETUP.bat` (once): creates the virtual environment and installs numpy, scipy, pandas, matplotlib, streamlit, pgmpy, LangChain.
2. Copy `.env.example` to `.env` and paste your `GOOGLE_API_KEY` (cloud Gemini); set `GEMINI_MODEL` if you want another model.
2. `RUN_ALL.bat` (about 15 to 20 minutes) or, for a quick check, `python run_all.py --quick` (about 2 minutes). Run it before the viva so that `outputs/` is filled.
3. `START_UI.bat` opens the dashboard at http://localhost:8501.

## Script (who says what)
| Min | Page / command | What to show and say |
|---|---|---|
| 0:00 | Dashboard, *Overview* page | Instance id 42c76daf, fleet 3, capacity 7, 47 parcels, 12 slots. Every number is read from the JSON. Point at the name stamp. |
| 1:00 | *Rival game* page | 7x7 window, Alpha-Beta, 6 features, W/D/L with 95% CIs. Say the honest result: A*-only beats game search against this slow rival, and smaller windows do better. |
| 3:00 | *Schedule (CSP)* page | Gantt of the 47-parcel schedule, 0 violations for (a) to (f). Backtracking+MRV+FC: 47 assignments. Plain backtracking fails on 139 parcels (cap). Min-conflicts solves it. |
| 5:00 | *Delivery risk (BN)* page | The 8-node network, exact queries, explaining away (rush hour given congestion, then roadworks), rejection sampling at 1,000 vs 100,000, route that changes. |
| 7:00 | *One simulated day* page: normal day, then a day with disruptions | Closure in slot 4, breakdown in slot 5, swarm in slot 10; show the reschedule log and the times. |
| 9:00 | *Dispatcher* page | 10 requests, the log of wrong tools and invented values. Say plainly which rows are scripted and which are a real model. |

## Viva parameter change (instructor changes one value)
Everything reads the instance, so run one command, for example:
```
python run_all.py --quick --set fleet_size=4
python run_all.py --quick --set vehicle_capacity=5
python run_all.py --quick --set risk_lambda=1.0
python run_all.py --quick --set charging_bays=1
```
and look at the printed tables. Copy `outputs/` first if you want to keep the original results, because a viva run overwrites them. Expected: with fewer bays or a smaller capacity the CSP takes more assignments, min-conflicts needs more steps; with a larger lambda the risk-aware route detours more.

## Questions to be ready for
- Why does game search lose? The rival is a slow blocker; deep search spends moves avoiding it. See the window rows.
- Why is C1 not better than C0 on the daily instance? Loose capacity; earliest-deadline dispatch catches up. On busy days (139 parcels) the schedule pays off.
- What is explaining away? Two causes of one observed effect compete: once one cause is confirmed, the other becomes less likely.
- Which libraries are used? numpy, scipy, pandas, matplotlib, Streamlit; pgmpy only for the network and exact inference. All search, CSP and sampling code is written from scratch.
- What is not a real LLM result? The scripted dispatcher rows. Real rows come from `RUN_LLM_EVAL.bat`, which calls the cloud Google Gemini model (`GEMINI_MODEL` in `.env`).
