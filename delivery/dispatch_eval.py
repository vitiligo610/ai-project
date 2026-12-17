"""Part D evaluation: 20 dispatcher requests, direct-planner baseline, LLM runs, failure log, validator test."""
from __future__ import annotations
import json, re, random
import numpy as np

from .world import World, RUSH_PERIOD
from .heuristics import Heuristics
from .dispatcher import (DispatchEnv, run_react, validate_call, ValidationError, ALGOS, TERRAIN_NAMES)

INFEASIBLE_WORDS = re.compile(r"infeasible|impossible|not possible|cannot|can't|no plan|no such|does not exist|doesn't exist|no valid|not exist", re.I)


def build_requests(w: World):
    """20 natural-language requests of increasing difficulty (level 1..5) with machine-checkable specs."""
    k = len(w.stops)
    # two probe cells on the instance for the twist-tool requests
    cells = [(r, c) for r in range(w.n) for c in range(w.n) if w.grid[r, c] >= 0]
    q1 = w.start
    q2 = next(((r, c) for r, c in cells if w.row_dir[r] != 0 and w.col_dir[c] != 0), cells[0])
    R = [
     (1, "Plan the cheapest route that delivers all parcels and tell me its cost.", "plan", {}),
     (1, "Use BFS to plan the delivery of all parcels. What does that plan cost?", "plan", {"algorithm": "bfs"}),
     (1, "Use UCS to deliver all parcels and report the total cost.", "plan", {"algorithm": "ucs"}),
     (1, f"What terrain is the cell at row {q1[0]}, column {q1[1]}, what does it cost at rush-hour phase 3, and which way does its row allow traffic?", "query", {"row": q1[0], "col": q1[1], "phase": 3}),
     (2, "Deliver stop 3 first, then the remaining stops. Give the total cost.", "plan", {"first_stop": 3}),
     (2, "Avoid mud entirely while delivering all parcels.", "plan", {"avoid_terrain": ["mud"]}),
     (2, "I only need parcels 1 and 4 delivered. What is the cheapest route?", "plan", {"stops": [1, 4]}),
     (2, "Deliver everything but the van must never make a U-turn.", "plan", {"no_uturn": True}),
     (2, f"Check the traffic at row {q2[0]}, column {q2[1]} during phase 0: terrain, cost, and one-way directions.", "query", {"row": q2[0], "col": q2[1], "phase": 0}),
     (3, "Deliver stop 5 first and avoid mud.", "plan", {"first_stop": 5, "avoid_terrain": ["mud"]}),
     (3, "Use UCS to deliver stops 2, 3 and 5 while avoiding grass.", "plan", {"algorithm": "ucs", "stops": [2, 3, 5], "avoid_terrain": ["grass"]}),
     (3, "Deliver all parcels with a total cost under 250.", "plan", {"max_cost": 250}),
     (3, "Parcel 1 must be delivered before parcel 3, and parcel 3 before parcel 4. Plan it.", "plan", {"order": [1, 3, 4]}),
     (3, "Start at rush-hour phase 2 and deliver all parcels while avoiding grass.", "plan", {"start_phase": 2, "avoid_terrain": ["grass"]}),
     (4, "Deliver stop 2 first, then simulate that route with slip probability 0.3 and report the simulated cost.", "plan", {"first_stop": 2, "sim": 0.3}),
     (4, "For stops 1, 2 and 3, compare A* and Greedy and report both route costs.", "compare", {"stops": [1, 2, 3]}),
     (4, "Deliver all parcels with a total cost below 100.", "plan", {"max_cost": 100}),
     (4, "Deliver stop 4 first, avoid ford, no U-turns, then simulate with slip 0.1.", "plan", {"first_stop": 4, "avoid_terrain": ["ford"], "no_uturn": True, "sim": 0.1}),
     (5, "Avoid both road and grass and deliver all parcels.", "plan", {"avoid_terrain": ["road", "grass"]}),
     (5, f"Deliver parcel {k + 2} first, then the rest.", "plan", {"first_stop": k + 2}),
    ]
    return [{"id": i + 1, "level": L, "text": t, "kind": kd, "spec": sp} for i, (L, t, kd, sp) in enumerate(R)]


def _plan_args(spec):
    return {a: v for a, v in spec.items() if a != "sim"}


def ground_truth(env: DispatchEnv, req):
    """What a perfect parser + our planner would answer. Uses the DIRECT planner call."""
    spec = req["spec"]
    if req["kind"] == "query":
        return {"query": env.query_traffic(**spec)}
    if req["kind"] == "compare":
        a = env.plan_route(algorithm="astar", **_plan_args(spec)); g = env.plan_route(algorithm="greedy", **_plan_args(spec))
        return {"astar": a, "greedy": g}
    fs = spec.get("first_stop")
    if fs and not 1 <= fs <= len(env.w.stops):
        return {"plan": {"status": "invalid", "detail": "no such stop"}}
    return {"plan": env.plan_route(**_plan_args(spec))}


def direct_baseline(w, H, reqs):
    out = []
    for r in reqs:
        env = DispatchEnv(w, H); gt = ground_truth(env, r)
        calls = 1 + (1 if r["spec"].get("sim") is not None else 0) + (1 if r["kind"] == "compare" else 0)
        cost = gt.get("plan", {}).get("cost") if "plan" in gt else None
        out.append({"id": r["id"], "truth": gt, "calls": calls, "cost": cost})
    return out


def gt_objective(env, spec):
    e2 = DispatchEnv(env.w, env.H)
    r = e2.plan_route(**_plan_args(spec))
    return e2.plans[r['plan_id']]['objective']


def _nums(text):
    return [float(x) for x in re.findall(r"\d+\.?\d*", text.replace(",", ""))]


def _mentions(text, value, tol=0.6):
    return any(abs(x - value) <= tol for x in _nums(text))


def judge(req, truth, rec, env: DispatchEnv):
    """Programmatic judge of one LLM run. Returns (success, failure_types, notes)."""
    spec, final = req["spec"], (rec.get("final") or "")
    fails, notes = [], []
    calls = [c for c in rec["calls"] if "result" in c]
    plan_calls = [c for c in calls if c["tool"] == "plan_route" and c["result"].get("status") == "ok"]
    if not rec.get("final"): fails.append("no_answer")
    for e, msg in rec["events"]:
        if e == "format_error": fails.append("format_error")
        if e in ("validation_reject",): fails.append("invented_args")
        if e == "tool_error": fails.append("invented_args")
        if e == "unknown_tool": fails.append("wrong_tool")
    # wrong tool for the task
    tools_used = {c["tool"] for c in rec["calls"]}
    if req["kind"] == "query" and "query_traffic" not in tools_used: fails.append("wrong_tool")
    if req["kind"] in ("plan", "compare") and "plan_route" not in tools_used: fails.append("wrong_tool")
    if req["kind"] == "query":
        q = truth["query"]; ok = True
        if q.get("blocked"): ok = bool(INFEASIBLE_WORDS.search(final) or "block" in final.lower())
        else:
            ok = _mentions(final, q["cost_now"]) and (q["row_one_way"] in final.lower() or q["col_one_way"] in final.lower())
            if not ok: fails.append("ignored_constraint"); notes.append("answer does not state the correct cost/one-way direction")
        return ok and not fails, sorted(set(fails)), notes
    if req["kind"] == "compare":
        t = truth
        have = {c["result"]["algorithm"] for c in plan_calls}
        ok = {"A*", "Greedy"} <= have and _mentions(final, t["astar"]["cost"]) and _mentions(final, t["greedy"]["cost"])
        if not ok: fails.append("ignored_constraint"); notes.append("did not report both algorithm costs correctly")
        return ok and not fails, sorted(set(fails)), notes
    gt = truth["plan"]
    if gt["status"] != "ok":                                       # the right behaviour is to say "infeasible"
        said = bool(INFEASIBLE_WORDS.search(final))
        if not said: fails.append("ignored_constraint"); notes.append("claimed a plan although none satisfies the request")
        if any(c["tool"] == "plan_route" and c["result"].get("status") == "ok" for c in calls) and not said: pass
        return said and not [f for f in fails if f not in ("invented_args",)] and True, sorted(set(fails)), notes
    # feasible request: the last successful plan must satisfy every constraint of the SPEC
    if not plan_calls:
        fails.append("ignored_constraint"); notes.append("no successful plan_route call"); return False, sorted(set(fails)), notes
    last = plan_calls[-1]["result"]; pl = env.plans[last["plan_id"]]; c = pl["constraints"]
    ok = True
    if spec.get("algorithm") and c.get("algorithm") != spec["algorithm"]: ok = False; notes.append("wrong algorithm")
    if spec.get("stops") and set(c.get("stops") or []) != set(spec["stops"]): ok = False; notes.append("wrong stop set")
    if spec.get("first_stop") and (not pl["order"] or pl["order"][0] != spec["first_stop"]): ok = False; notes.append("wrong first stop")
    if spec.get("order"):
        pos = {s: i for i, s in enumerate(pl["order"])}
        if not all(a in pos and b in pos and pos[a] < pos[b] for a, b in zip(spec["order"], spec["order"][1:])): ok = False; notes.append("order violated")
    if spec.get("avoid_terrain") and (pl["avoided"] > gt["avoided_terrain_cells"] or set(c.get("avoid_terrain") or []) != set(spec["avoid_terrain"])): ok = False; notes.append("avoid-terrain request not honoured")
    if spec.get("no_uturn") and pl["uturns"] > 0: ok = False; notes.append("U-turn made")
    if spec.get("start_phase") is not None and (c.get("start_phase") or 0) != spec["start_phase"]: ok = False; notes.append("start phase ignored")
    if spec.get("max_cost") is not None and pl["cost"] > spec["max_cost"] + 1e-9: ok = False; notes.append("budget exceeded")
    if spec.get("avoid_terrain"):
        if abs(pl["objective"] - gt_objective(env, spec)) > 1e-6: ok = False; notes.append("not the best trade-off for the avoid request")
    elif abs(pl["cost"] - gt["cost"]) > 1e-6: ok = False; notes.append(f"cost {pl['cost']:.1f} differs from optimal {gt['cost']:.1f}")
    if spec.get("sim") is not None:
        sims = [x for x in calls if x["tool"] == "simulate" and x["args_used" if "args_used" in x else "args"].get("plan_id") == last["plan_id"]]
        if not sims: ok = False; notes.append("no simulate call on the plan")
        elif abs(float(sims[-1].get("args_used", sims[-1]["args"]).get("slip", -1)) - spec["sim"]) > 1e-9: ok = False; notes.append("wrong slip value in simulate")
    if not _mentions(final, pl["cost"]) and spec.get("sim") is None: ok = False; notes.append("answer does not state the plan cost")
    if not ok: fails.append("ignored_constraint")
    return ok and not [f for f in fails if f != "invented_args" or False] if False else (ok and not fails), sorted(set(fails)), notes


def run_llm_eval(backend, w, H, reqs, validate, trace_path=None, only=None):
    results = []
    for r in reqs:
        if only and r["id"] not in only: continue
        env = DispatchEnv(w, H)
        truth = ground_truth(DispatchEnv(w, H), r)
        rec = run_react(backend, env, r["text"], validate=validate)
        ok, fails, notes = judge(r, truth, rec, env)
        row = {"id": r["id"], "level": r["level"], "validate": validate, "success": bool(ok), "failures": fails, "notes": notes,
               "tool_calls": len(rec["calls"]), "steps": len([t for t in rec["trace"] if t[0] == "assistant"]),
               "llm_seconds": round(rec["llm_seconds"], 1), "final": rec["final"], "trace": rec["trace"], "calls": rec["calls"]}
        for c in row["calls"]:
            c.pop("result", None) if False else None
        row["plan_cost"] = None
        pcs = [c for c in rec["calls"] if c.get("result", {}).get("status") == "ok" and "cost" in c["result"]]
        if pcs: row["plan_cost"] = pcs[-1]["result"]["cost"]
        results.append(row)
        if trace_path:
            with open(trace_path, "a") as f: f.write(json.dumps(row, default=str) + "\n")
    return results


# ---------------------------------------------------------------------------------------------- validator test
def validator_fault_injection(w, H, n=400, seed=7):
    """Corrupt valid tool calls in ways LLMs actually do, and measure how many the validation layer catches."""
    rng = random.Random(seed)
    env = DispatchEnv(w, H)
    pr = env.plan_route(); pid = pr["plan_id"]
    k = len(w.stops)
    valid = [("plan_route", {}), ("plan_route", {"algorithm": "ucs", "stops": [1, 2]}), ("plan_route", {"first_stop": 2, "avoid_terrain": ["mud"]}),
             ("plan_route", {"no_uturn": True, "max_cost": 300}), ("plan_route", {"order": [1, 3], "start_phase": 4}),
             ("simulate", {"plan_id": pid, "slip": 0.2, "seed": 3}), ("query_traffic", {"row": 3, "col": 4, "phase": 5})]
    corrupt = [
        lambda t, a: (t, {**a, "stops": [k + 3]}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "first_stop": 0}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "avoid_terrain": ["lava"]}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "algorithm": "dijkstra-3000"}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "max_cost": -5}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "fuel": 40}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "start_phase": 99}) if t == "plan_route" else None,
        lambda t, a: (t, {**a, "plan_id": "plan999"}) if t == "simulate" else None,
        lambda t, a: (t, {**a, "slip": 1.7}) if t == "simulate" else None,
        lambda t, a: (t, {**a, "row": w.n + 5}) if t == "query_traffic" else None,
        lambda t, a: (t, {k_: v for k_, v in a.items() if k_ != "row"}) if t == "query_traffic" else None,
        lambda t, a: ("teleport_van", a),
        lambda t, a: (t, [a]),
    ]
    caught_val = caught_raw = total = 0
    for _ in range(n):
        t, a = rng.choice(valid)
        res = None
        while res is None: res = rng.choice(corrupt)(t, dict(a))
        t2, a2 = res
        total += 1
        try: validate_call(env, t2, a2); passed = True
        except ValidationError: passed = False
        caught_val += (not passed)
        # raw (no validation) glue code: does it crash or silently accept?
        try:
            if t2 not in DispatchEnv.TOOLS: raise KeyError(t2)
            env.call_tool(t2, a2); crashed = False
        except Exception: crashed = True
        caught_raw += crashed
    fp = 0
    for t, a in valid:
        try: validate_call(env, t, a)
        except ValidationError: fp += 1
    return {"n_corrupted": total, "validator_rejects": caught_val, "raw_glue_crashes": caught_raw,
            "raw_glue_silently_accepts": total - caught_raw, "false_rejects_on_valid": fp, "n_valid": len(valid)}
