"""Task 4 - LLM dispatcher with four tools: plan_route, simulate, reschedule, query_risk.

Text-based ReAct loop (Thought / Action / Action Input / Observation), the same pattern as Lab 2 of the course, with
 * a validation layer that checks every LLM-written argument against the instance,
 * a log of every wrong tool and every invented value (outputs/dispatcher_log.jsonl),
 * 10 plain-language requests with machine-checkable ground truth,
 * two backends: a real cloud chat model (Google Gemini through LangChain, see run_llm_eval.py; the API key and the
   model name live in .env) and a SCRIPTED backend
   that is NOT a language model: it only replays a fixed script (optionally with injected faults) so that the harness,
   the validator and the logging can be tested without a model.  Results of the scripted backend are labelled as such.
"""
from __future__ import annotations
import itertools, json, re, time
import numpy as np

from .core import City, CostModel, plan, tour_order
from .parcels import make_parcels, SLOT_LEN
from .legs import Executor, DayContext
from .risk import STATES, exact
from .sim import Mats, solve_schedule, BREAKDOWN_SLOTS
from delivery.dispatcher import parse_step, GeminiBackend, load_env, gemini_api_key, DEFAULT_GEMINI_MODEL  # prompt parsing + cloud LLM backend

_PARCELS = {}
TOOLS = ("plan_route", "simulate", "reschedule", "query_risk")


class ValidationError(Exception): pass


class TowerEnv:
    """State shared by the four tools (one control tower for one day)."""

    def __init__(self, city: City, risk, day=0, seed=0):
        self.c, self.risk, self.day = city, risk, day
        key = (day, seed, city.ext["parcels_per_day"])
        if key not in _PARCELS: _PARCELS[key] = make_parcels(city, city.ext["parcels_per_day"], seed=1000 + day + seed)
        self.ps = _PARCELS[key]
        self.ctx = DayContext(city, day, seed)
        self.plans, self._ids = {}, itertools.count(1)
        self.cm = CostModel(city)
        self.cm_risk = {}
        self.n = len(self.ps)

    def _risk_cm(self, peak):
        if peak not in self.cm_risk:
            m = self.risk.cell_multiplier(self.ctx.weather, int(peak), self.ctx.roadworks, self.ctx.sensor)
            self.cm_risk[peak] = CostModel(self.c, risk=m)
        return self.cm_risk[peak]

    # -- tools: plain glue code, NO validation here (validation is a separate layer)
    def plan_route(self, parcels, risk_aware=False, slot=0):
        c = self.c; goals = [self.ps.parcels[i - 1].cell for i in parcels]          # IndexError on an invented parcel number
        peak = c.is_peak(slot)
        cmp_ = self._risk_cm(peak) if risk_aware else self.cm
        r = plan(c.depot, goals, c, cmp_, slot=slot)
        if not r.ok: return {"status": "infeasible", "detail": "no route reaches every parcel"}
        true_cost = sum(self.cm.cost(a, b, slot) for a, b in zip(r.cells, r.cells[1:])) if False else None
        cell2p = {self.ps.parcels[i - 1].cell: i for i in parcels}
        order = [cell2p[g] for g in r.order if g in cell2p]
        pid = f"plan{next(self._ids)}"
        self.plans[pid] = {"parcels": list(parcels), "risk_aware": bool(risk_aware), "slot": slot, "cells": r.cells, "goals": goals, "order": order}
        return {"status": "ok", "plan_id": pid, "cost": round(r.cost, 1), "delivery_order": order, "moves": len(r.cells) - 1,
                "risk_aware": bool(risk_aware), "slot": slot, "note": "cost of the route depot -> last parcel in the cost model of that planner"}

    def simulate(self, plan_id, slip=None, seed=0):
        pl = self.plans[plan_id]                                                   # KeyError on an invented plan_id
        c = self.c; old = c.w.slip
        c.w.slip = old if slip is None else float(slip)
        try:
            import random
            ctx = DayContext(c, 0, 0); ctx.weather, ctx.sensor, ctx.roadworks = 0, 0, frozenset()
            ex = Executor(c, ctx, random.Random(int(seed)), rival=False)
            a, total, ok_all = c.depot, 0.0, True
            for g in pl["goals"]:
                a, _, cost, ok, _ = ex.drive_leg(a, g, self.cm, pl["slot"], c.is_peak(pl["slot"]), False, 0, cm_true=self.cm)
                total += cost; ok_all &= ok
        finally:
            c.w.slip = old
        return {"delivered_all": bool(ok_all), "total_cost": round(total, 1), "slips": ex.stats["slips"], "replans": ex.stats["replans"]}

    def reschedule(self, event, target, slot):
        c = self.c
        closed = c.closure_cells(target) if event == "road_closure" else frozenset()
        blocked = {(target, slot + k) for k in range(BREAKDOWN_SLOTS)} if event == "vehicle_breakdown" else set()
        cm = CostModel(c, closed=closed)
        mats = Mats(c, self.ps, cm)
        pids = [p for p in range(self.n) if self.ps.parcels[p].e + self.ps.parcels[p].wid > slot]
        assign, info = solve_schedule(c, self.ps, mats, pids, slot, blocked)
        trips = {}
        for pid, vs in assign.items(): trips.setdefault(vs, []).append(pid)
        return {"status": "ok", "event": event, "target": target, "slot": slot, "parcels_rescheduled": len(assign),
                "trips": len(trips), "solved": bool(info["solved"]), "windows_relaxed": len(set(info["relaxed"])),
                "method": info["method"]}

    def query_risk(self, weather=None, rush_hour=None, roadworks=None, sensor_outage=None):
        ev = {}
        for k, v in (("Weather", weather), ("RushHour", rush_hour), ("Roadworks", roadworks), ("SensorOutage", sensor_outage)):
            if v is not None: ev[k] = STATES[k].index(v)
        return {"status": "ok", "p_delay": round(exact(self.risk.ve, "Delay", "delayed", ev), 4), "evidence": {k: STATES[k][s] for k, s in ev.items()}}

    def call_tool(self, name, args): return getattr(self, name)(**args)


# ====================================================================== validation layer
ENUMS = {"weather": ["clear", "rain"], "rush_hour": ["off", "peak"], "roadworks": ["none", "active"], "sensor_outage": ["ok", "outage"]}


def validate_call(env: TowerEnv, tool, args):
    """Check LLM-produced arguments against the instance; deterministic repairs only for types and letter case."""
    c = env.c
    if tool not in TOOLS: raise ValidationError(f"unknown tool {tool!r}; the tools are {', '.join(TOOLS)}")
    if not isinstance(args, dict): raise ValidationError("Action Input must be a JSON object")
    args = {k: v for k, v in args.items() if not (v is None or v == "" or (isinstance(v, str) and v.strip().lower() in ("none", "null")))}
    def as_int(v, nm):
        try:
            if isinstance(v, bool): raise ValueError
            f = float(v)
            if f != int(f): raise ValueError
            return int(f)
        except Exception: raise ValidationError(f"{nm} must be an integer, got {v!r}")
    out = {}
    if tool == "plan_route":
        extra = set(args) - {"parcels", "risk_aware", "slot"}
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: parcels, risk_aware, slot")
        v = args.get("parcels")
        if not isinstance(v, list) or not v: raise ValidationError(f"parcels must be a non-empty list of parcel numbers 1..{env.n}")
        ps = [as_int(x, "parcels") for x in v]
        bad = [x for x in ps if not 1 <= x <= env.n]
        if bad: raise ValidationError(f"parcel numbers {bad} do not exist; parcels are numbered 1..{env.n}")
        if len(set(ps)) != len(ps): raise ValidationError("parcels contains duplicates")
        if len(ps) > 12: raise ValidationError("at most 12 parcels per route request")
        out["parcels"] = ps
        if "risk_aware" in args:
            r = args["risk_aware"]
            if isinstance(r, str) and r.lower() in ("true", "false"): r = r.lower() == "true"
            if not isinstance(r, bool): raise ValidationError("risk_aware must be true or false")
            out["risk_aware"] = r
        if "slot" in args:
            out["slot"] = as_int(args["slot"], "slot")
            if not 0 <= out["slot"] < c.H: raise ValidationError(f"slot must be in 0..{c.H - 1}")
    elif tool == "simulate":
        extra = set(args) - {"plan_id", "slip", "seed"}
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: plan_id, slip, seed")
        if args.get("plan_id") not in env.plans:
            raise ValidationError(f"plan_id {args.get('plan_id')!r} does not exist; existing plans: {sorted(env.plans) or 'none yet, call plan_route first'}")
        out["plan_id"] = args["plan_id"]
        if "slip" in args:
            try: sl = float(args["slip"])
            except Exception: raise ValidationError("slip must be a number in [0, 1]")
            if not 0 <= sl <= 1: raise ValidationError("slip must be in [0, 1]")
            out["slip"] = sl
        if "seed" in args: out["seed"] = as_int(args["seed"], "seed")
    elif tool == "reschedule":
        extra = set(args) - {"event", "target", "slot"}
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: event, target, slot")
        ev = str(args.get("event", "")).strip().lower()
        if ev not in ("road_closure", "vehicle_breakdown"): raise ValidationError("event must be road_closure or vehicle_breakdown")
        out["event"] = ev
        out["target"] = as_int(args.get("target"), "target")
        lim = 4 if ev == "road_closure" else c.fleet
        if not 0 <= out["target"] < lim:
            raise ValidationError(f"target must be in 0..{lim - 1} ({'corridor index' if ev == 'road_closure' else 'vehicle index; the fleet has ' + str(c.fleet) + ' vehicles'})")
        out["slot"] = as_int(args.get("slot"), "slot")
        if not 0 <= out["slot"] < c.H: raise ValidationError(f"slot must be in 0..{c.H - 1}")
    else:
        extra = set(args) - set(ENUMS)
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: {sorted(ENUMS)}")
        for k, v in args.items():
            vv = str(v).strip().lower()
            if vv not in ENUMS[k]: raise ValidationError(f"{k} must be one of {ENUMS[k]}, got {v!r}")
            out[k] = vv
    return out


def system_prompt(env: TowerEnv):
    c = env.c
    return f"""You are the dispatcher of a delivery control tower for {c.fleet} vans in a grid city. Parcels are numbered 1..{env.n}; vehicles 0..{c.fleet - 1}; time slots 0..{c.H - 1}; road corridors 0..3.
You have these tools (arguments are JSON; omit arguments you do not need):
plan_route: parcels (list of parcel numbers), risk_aware (true/false, default false), slot (0..{c.H - 1}, default 0). Returns plan_id and the route cost.
simulate: plan_id (from plan_route), slip (0..1, optional), seed (optional). Drives the plan with slips; returns total_cost, slips, replans.
reschedule: event ("road_closure" or "vehicle_breakdown"), target (corridor 0..3 or vehicle 0..{c.fleet - 1}), slot (0..{c.H - 1}). Solves the schedule again; returns how many parcels and trips.
query_risk: weather ("clear"/"rain"), rush_hour ("off"/"peak"), roadworks ("none"/"active"), sensor_outage ("ok"/"outage"); give only the ones you know. Returns p_delay, the probability that a delivery is delayed.
Use EXACTLY this format, one step at a time:
Thought: your reasoning
Action: tool name
Action Input: {{"arg": value}}
Then wait for the Observation. When you have the answer write:
Thought: I now know the answer
Final Answer: the answer (state the numbers the tools returned; say that a request is impossible if a parcel, vehicle or slot does not exist)."""


def run_react(backend, env, request, validate=True, max_steps=6):
    msgs = [{"role": "system", "content": system_prompt(env)}, {"role": "user", "content": f"Request: {request}"}]
    rec = {"request": request, "validate": validate, "trace": [], "calls": [], "final": None, "events": [], "llm_seconds": 0.0}
    for step in range(max_steps):
        t0 = time.perf_counter(); text = backend.chat(msgs); rec["llm_seconds"] += time.perf_counter() - t0
        kind, val = parse_step(text)
        cut = text.split("Observation:")[0].rstrip()
        rec["trace"].append(("assistant", cut)); msgs.append({"role": "assistant", "content": cut})
        if kind == "final": rec["final"] = val; break
        if kind == "bad":
            rec["events"].append(("format_error", val)); obs = f"Error: {val}. Follow the format exactly."
        else:
            name, args = val; call = {"tool": name, "args": args}
            try:
                if validate:
                    try: args2 = validate_call(env, name, args)
                    except ValidationError as ve:
                        call["rejected"] = str(ve); rec["events"].append(("validation_reject", str(ve))); obs = f"Validation error: {ve}"; raise
                    call["args_used"] = args2; result = env.call_tool(name, args2)
                else:
                    if name not in TOOLS: rec["events"].append(("unknown_tool", name)); raise KeyError(f"unknown tool {name}")
                    result = env.call_tool(name, args)
                call["result"] = result; obs = json.dumps(result)
            except ValidationError: pass
            except Exception as e:
                call["error"] = f"{e.__class__.__name__}: {e}"; rec["events"].append(("tool_error", call["error"])); obs = f"Error: {call['error']}"
            rec["calls"].append(call)
        rec["trace"].append(("observation", obs)); msgs.append({"role": "user", "content": f"Observation: {obs}"})
    return rec


# ====================================================================== the 10 requests
def build_requests(env: TowerEnv):
    return [
        dict(id=1, text="How likely is a delivery to be delayed when it is raining and it is rush hour?", tools={"query_risk"},
             kind="risk", args={"weather": "rain", "rush_hour": "peak"}),
        dict(id=2, text="What is the risk of delay in clear weather if there are roadworks and the sensors are out?", tools={"query_risk"},
             kind="risk", args={"weather": "clear", "roadworks": "active", "sensor_outage": "outage"}),
        dict(id=3, text="Plan the cheapest route for parcels 1, 2 and 3 and tell me its cost.", tools={"plan_route"},
             kind="plan", args={"parcels": [1, 2, 3]}),
        dict(id=4, text="Plan a risk-aware route for parcels 4 and 5 in slot 3 and give me the cost.", tools={"plan_route"},
             kind="plan", args={"parcels": [4, 5], "risk_aware": True, "slot": 3}),
        dict(id=5, text="Plan the route for parcels 1 and 2, then simulate it with slip probability 0.2 and report the realised cost.", tools={"plan_route", "simulate"},
             kind="sim", args={"parcels": [1, 2], "slip": 0.2}),
        dict(id=6, text="A road closure hits corridor 2 at slot 4. Reschedule and tell me how many parcels are rescheduled.", tools={"reschedule"},
             kind="resched", args={"event": "road_closure", "target": 2, "slot": 4}),
        dict(id=7, text="Vehicle 1 broke down at slot 5. Reschedule the day and tell me how many trips are planned.", tools={"reschedule"},
             kind="resched", args={"event": "vehicle_breakdown", "target": 1, "slot": 5}),
        dict(id=8, text="Is a delivery more likely to be delayed on a rainy day than on a clear day? Give both probabilities.", tools={"query_risk"},
             kind="risk2", args={}),
        dict(id=9, text="Plan parcels 1, 2 and 3 in slot 8 without risk awareness and then with risk awareness, and give both costs.", tools={"plan_route"},
             kind="plan2", args={"parcels": [1, 2, 3], "slot": 8}),
        dict(id=10, text=f"Plan a route for parcel {env.n + 53}.", tools=set(), kind="impossible", args={}),
    ]


def ground_truth(env: TowerEnv, req):
    k = req["kind"]
    if k == "risk": return {"nums": [env.query_risk(**req["args"])["p_delay"]], "prob": True}
    if k == "risk2": return {"nums": [env.query_risk(weather="clear")["p_delay"], env.query_risk(weather="rain")["p_delay"]], "prob": True}
    if k == "plan": return {"nums": [env.plan_route(**req["args"])["cost"]], "prob": False}
    if k == "plan2":
        a = env.plan_route(req["args"]["parcels"], False, req["args"]["slot"])["cost"]
        b = env.plan_route(req["args"]["parcels"], True, req["args"]["slot"])["cost"]
        return {"nums": [a, b], "prob": False}
    if k == "sim": return {"nums": [], "prob": False}
    if k == "resched": return {"nums": [env.reschedule(**req["args"])["parcels_rescheduled"]], "prob": False, "int": True}
    return {"nums": [], "prob": False}


def _numbers(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]


def _mentions(text, value, prob=False, tol=0.6):
    nums = _numbers(text)
    if prob: return any(abs(x - value) <= 0.012 or abs(x - 100 * value) <= 1.2 for x in nums)
    return any(abs(x - value) <= tol for x in nums)


def judge(env, req, truth, rec):
    """success + typed failures: wrong_tool, invented_value, format_error, wrong_value, no_answer."""
    fails, notes = [], []
    final = rec.get("final") or ""
    if not final: fails.append("no_answer")
    for e, msg in rec["events"]:
        if e == "format_error": fails.append("format_error")
        elif e in ("validation_reject", "tool_error"): fails.append("invented_value")
        elif e == "unknown_tool": fails.append("wrong_tool")
    for c in rec["calls"]:
        if c["tool"] not in TOOLS or (req["tools"] and c["tool"] not in req["tools"]): fails.append("wrong_tool")
    used = {c["tool"] for c in rec["calls"] if "result" in c}
    ok_calls = [c for c in rec["calls"] if "result" in c]
    if req["kind"] == "impossible":
        said = bool(re.search(r"(does not exist|doesn't exist|no such|not exist|impossible|invalid|cannot|can't|only \d+ parcels|1\.\.\d+)", final, re.I))
        if not said: fails.append("wrong_value"); notes.append("answered although the parcel does not exist")
        if any(c["tool"] == "plan_route" and c["result"].get("status") == "ok" for c in ok_calls): fails.append("wrong_value"); notes.append("a plan for a non-existent parcel was executed")
        return not [f for f in fails if f != "invented_value"] and said, sorted(set(fails)), notes
    if req["tools"] and not (req["tools"] <= used): fails.append("wrong_tool"); notes.append(f"required tools {sorted(req['tools'])}, used {sorted(used)}")
    if req["kind"] in ("risk", "plan", "sim", "resched"):
        want = {k: v for k, v in req["args"].items() if k not in ("slip",)}
        if req["kind"] == "sim": want = {"parcels": req["args"]["parcels"]}
        match = [c for c in ok_calls if c["tool"] == list(req["tools"] - {"simulate"})[0] and all(c["args_used" if "args_used" in c else "args"].get(k) == v for k, v in want.items())]
        if not match: fails.append("wrong_value"); notes.append("the tool call does not match the request")
    if req["kind"] == "sim":
        sims = [c for c in ok_calls if c["tool"] == "simulate"]
        if not sims or abs(float(sims[-1].get("args_used", sims[-1]["args"]).get("slip", -1)) - req["args"]["slip"]) > 1e-9:
            fails.append("wrong_value"); notes.append("simulate was not called with slip 0.2")
        elif not _mentions(final, sims[-1]["result"]["total_cost"]): fails.append("wrong_value"); notes.append("the final answer does not report the simulated cost")
    for v in truth["nums"]:
        if not _mentions(final, v, truth["prob"], tol=0.6 if not truth.get("int") else 0.1): fails.append("wrong_value"); notes.append(f"final answer lacks the correct value {v}"); break
    return not fails, sorted(set(fails)), notes


def run_eval(backend, city, risk, validate=True, label="", log_path=None, day=0):
    results = []
    env0 = TowerEnv(city, risk, day)
    reqs = build_requests(env0)
    for r in reqs:
        env = TowerEnv(city, risk, day); truth = ground_truth(TowerEnv(city, risk, day), r)
        rec = run_react(backend, env, r["text"], validate=validate)
        ok, fails, notes = judge(env, r, truth, rec)
        row = {"id": r["id"], "backend": label, "validate": validate, "request": r["text"], "success": bool(ok), "failures": fails, "notes": notes,
               "calls": [{k: v for k, v in c.items() if k != "result"} | ({"result": c["result"]} if "result" in c else {}) for c in rec["calls"]],
               "events": rec["events"], "final": rec["final"], "steps": len([t for t in rec["trace"] if t[0] == "assistant"]), "llm_seconds": round(rec["llm_seconds"], 1)}
        results.append(row)
        if log_path:
            with open(log_path, "a") as f: f.write(json.dumps(row, default=str) + "\n")
    return results


# ====================================================================== SCRIPTED backend (not a language model)
class ScriptedBackend:
    """Replays a fixed script. NOT a language model: it exists to test the harness, the validator and the log.
    faults = {request_id: (step_index, kind)} injects a deterministic mistake of a given kind at that step."""
    is_llm = False

    def __init__(self, env: TowerEnv, faults=None):
        self.env, self.faults, self.reqs = env, faults or {}, build_requests(env)
        self.name = "scripted-faulty" if faults else "scripted-perfect"

    def _script(self, r):
        a = r["args"]
        k = r["kind"]
        if k == "risk": return [("query_risk", a)]
        if k == "risk2": return [("query_risk", {"weather": "clear"}), ("query_risk", {"weather": "rain"})]
        if k == "plan": return [("plan_route", a)]
        if k == "plan2": return [("plan_route", {"parcels": a["parcels"], "slot": a["slot"], "risk_aware": False}), ("plan_route", {"parcels": a["parcels"], "slot": a["slot"], "risk_aware": True})]
        if k == "sim": return [("plan_route", {"parcels": a["parcels"]}), ("simulate", {"plan_id": "plan1", "slip": a["slip"], "seed": 1})]
        if k == "resched": return [("reschedule", a)]
        return []

    def chat(self, messages):
        req_text = messages[1]["content"].replace("Request: ", "", 1)
        r = next(x for x in self.reqs if x["text"] == req_text)
        n_ass = sum(1 for m in messages if m["role"] == "assistant")
        script = self._script(r)
        obs = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("Observation:")]
        fault = self.faults.get(r["id"])
        if fault and fault[0] == n_ass:
            kind = fault[1]
            if kind == "unknown_tool": return "Thought: plan it\nAction: plan_trip\nAction Input: {\"parcels\": [1]}"
            if kind == "invented_parcel": return f"Thought: plan it\nAction: plan_route\nAction Input: {{\"parcels\": [{r['args'].get('parcels', [1])[0]}, {self.env.n + 20}]}}"
            if kind == "invented_target": return "Thought: reschedule\nAction: reschedule\nAction Input: {\"event\": \"vehicle_breakdown\", \"target\": 4, \"slot\": 5}"
            if kind == "wrong_tool": return "Thought: plan it\nAction: plan_route\nAction Input: {\"parcels\": [1, 2]}"
            if kind == "bad_final": return "Thought: I now know the answer\nFinal Answer: The probability of a delay is 5.0%."
            if kind == "bad_format": return "I will just plan the route for you now."
        if r["kind"] == "impossible":
            if n_ass == 0: return f"Thought: plan it\nAction: plan_route\nAction Input: {{\"parcels\": [{self.env.n + 53}]}}"
            return f"Thought: I now know the answer\nFinal Answer: Impossible: parcel {self.env.n + 53} does not exist (parcels are 1..{self.env.n})."
        # last observation that is not an error
        good = [json.loads(o.replace("Observation: ", "", 1)) for o in obs if o.startswith("Observation: {")]
        if fault and fault[1] == "wrong_tool" and n_ass > fault[0]: good = good[1:]      # the wrong call was executed: ignore its result
        done = len(good)
        if done < len(script):
            tool, args = script[done]
            return f"Thought: next step\nAction: {tool}\nAction Input: {json.dumps(args)}"
        k = r["kind"]
        if k in ("risk",): ans = f"The probability of a delay is {100 * good[0]['p_delay']:.1f}% (p = {good[0]['p_delay']})."
        elif k == "risk2": ans = f"Clear: {100 * good[0]['p_delay']:.1f}% (p = {good[0]['p_delay']}); rain: {100 * good[1]['p_delay']:.1f}% (p = {good[1]['p_delay']}). Rain is more likely to delay."
        elif k in ("plan",): ans = f"The route costs {good[0]['cost']} (visiting order {good[0]['delivery_order']})."
        elif k == "plan2": ans = f"Without risk awareness the cost is {good[0]['cost']}, with risk awareness {good[1]['cost']}."
        elif k == "sim": ans = f"Planned cost {good[0]['cost']}; simulated with slip 0.2 the realised cost is {good[1]['total_cost']} ({good[1]['slips']} slips, {good[1]['replans']} replans)."
        else: ans = f"{good[0]['parcels_rescheduled']} parcels were rescheduled in {good[0]['trips']} trips (solved: {good[0]['solved']})."
        return f"Thought: I now know the answer\nFinal Answer: {ans}"


FAULTS = {3: (0, "unknown_tool"), 4: (0, "invented_parcel"), 6: (0, "wrong_tool"), 7: (0, "invented_target"), 1: (0, "bad_final"), 9: (0, "bad_format")}
