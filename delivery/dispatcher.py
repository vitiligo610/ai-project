"""Part D: LLM dispatcher (Lab 2) built on the Part B planners.

A text-based ReAct loop (Thought / Action / Observation) over three tools:

    plan_route(...)    calls our own planners (A*, UCS, BFS, Greedy) under dispatcher constraints
    simulate(...)      steps the stochastic world (slip + replanning) along a plan
    query_traffic(...) twist tool: rush-hour cost multiplier and one-way direction of a cell

The LLM is a cloud model: Google Gemini, called through LangChain (langchain_google_genai.ChatGoogleGenerativeAI).
The API key and the model name are read from the .env file at the project root (GOOGLE_API_KEY, GEMINI_MODEL).
A validation layer checks every LLM-generated argument against the instance before execution.
The ReAct loop itself is written here in ~100 lines (the same pattern as Lab 2); only the model call goes to LangChain.
"""
from __future__ import annotations
import json, os, re, time, itertools
import numpy as np

import oel_instance as oi
from .world import World, RUSH_PERIOD, RUSH_PEAK, RUSH_MULT, DIR_NAME, turn_cost, STAY_COST
from .search import DeliveryProblem, astar, ucs, bfs, greedy
from .heuristics import Heuristics

ALGOS = {"astar": "A*", "ucs": "UCS", "bfs": "BFS", "greedy": "Greedy"}
TERRAIN_NAMES = oi.TERRAINS
ARG_SPEC = {"algorithm", "stops", "first_stop", "order", "avoid_terrain", "max_cost", "no_uturn", "start_phase"}


class DispatchEnv:
    """State shared by the tools: the world, heuristics and the plans created so far."""

    def __init__(self, w: World, H: Heuristics):
        self.w, self.H = w, H
        self.plans = {}
        self._ids = itertools.count(1)
        self.calls = []

    # ---------------------------------------------------------------- shared planning core
    def build_problem(self, c, start_state=None):
        w = self.w; k = len(w.stops)
        stops = c.get("stops") or list(range(1, k + 1))
        goal = 0
        for i in stops: goal |= 1 << (i - 1)                       # IndexError-free here; validation checks range
        prereq = {}
        first = c.get("first_stop")
        if first:
            for j in range(1, k + 1):
                if j != first: prereq[w.stop_ids[j - 1]] = prereq.get(w.stop_ids[j - 1], 0) | (1 << (first - 1))
        order = c.get("order")
        if order and len(order) >= 2:
            for a, b in zip(order, order[1:]):
                prereq[w.stop_ids[b - 1]] = prereq.get(w.stop_ids[b - 1], 0) | (1 << (a - 1))
        return DeliveryProblem(w, goal_mask=goal, start_state=start_state or w.initial_state(t=c.get("start_phase") or 0),
                               forbid_terrain=frozenset(c.get("avoid_terrain") or []), no_uturn=bool(c.get("no_uturn")),
                               prereq=prereq)

    def solve(self, c, start_state=None, cap=250000):
        p = self.build_problem(c, start_state)
        algo = c.get("algorithm") or "astar"
        if algo == "astar": res = astar(p, self.H.h_own, max_expansions=cap)
        elif algo == "ucs": res = ucs(p, max_expansions=cap)
        elif algo == "greedy": res = greedy(p, self.H.h_own, max_expansions=cap)
        else: res = bfs(p, max_expansions=cap)
        return p, res

    def describe_plan(self, res):
        w = self.w
        order, prev = [], 0
        uturns = 0; terr = {t: 0 for t in TERRAIN_NAMES}
        for s_prev, s in zip(res.states, res.states[1:]):
            newbits = s[1] & ~s_prev[1]
            for i in range(len(w.stops)):
                if (newbits >> i) & 1: order.append(i + 1)
            if s_prev[3] != 4 and (s_prev[3] + 2) % 4 == s[3]: uturns += 1
            r, c = w.rc(s[0]); terr[TERRAIN_NAMES[int(w.grid[r, c])]] += 1
        return order, uturns, terr

    # ---------------------------------------------------------------- tools (plain glue code: NO validation here)
    def plan_route(self, **a):
        c = dict(a)
        algo = c.get("algorithm") or "astar"
        if algo not in ALGOS: return {"error": f"unknown algorithm {algo!r}"}
        p, res = self.solve(c)
        if not res.ok:
            return {"status": "infeasible", "detail": "no plan satisfies the constraints"}
        order, uturns, terr = self.describe_plan(res)
        true_cost = sum(self.w.move_cost(a[2], a[3], d_, b[0]) for a, d_, b in zip(res.states, res.actions, res.states[1:]))
        avoided = sum(terr[t] for t in (c.get("avoid_terrain") or []))
        pid = f"plan{next(self._ids)}"
        self.plans[pid] = {"constraints": c, "actions": res.actions, "states": res.states, "cost": true_cost,
                           "objective": res.cost, "order": order, "uturns": uturns, "terrain": terr, "avoided": avoided}
        if c.get("max_cost") is not None and true_cost > float(c["max_cost"]) + 1e-9:
            return {"status": "infeasible", "detail": f"cheapest plan costs {true_cost:.1f} > max_cost {c['max_cost']}", "cheapest_cost": round(true_cost, 1)}
        return {"status": "ok", "plan_id": pid, "algorithm": ALGOS[algo], "cost": round(true_cost, 1), "moves": res.steps,
                "delivery_order": order, "uturns": uturns, "cells_by_terrain": terr, "avoided_terrain_cells": avoided,
                "nodes_expanded": res.expanded}

    def simulate(self, plan_id, slip=None, seed=0):
        pl = self.plans[plan_id]                                   # KeyError if the LLM invented a plan_id
        w = self.w; slip = w.slip if slip is None else float(slip)
        rng = np.random.default_rng(int(seed))
        st = w.initial_state(t=pl["constraints"].get("start_phase") or 0)
        acts, sts, i = pl["actions"], pl["states"], 0
        cost = 0.0; slips = replans = turns = 0
        goal = self.build_problem(pl["constraints"]).goal_mask
        while (st[1] & goal) != goal and turns < 400:
            if i >= len(acts) or sts[i] != st:
                _, res = self.solve(pl["constraints"], start_state=st, cap=120000)
                if not res.ok: break
                acts, sts, i = res.actions, res.states, 0
                replans += 1
            d = acts[i]; ncid = next(nc for dd, nc in w.moves[st[0]] if dd == d)
            if rng.random() < slip:
                perp = [(d + 1) % 4, (d + 3) % 4]; dd = perp[int(rng.integers(0, 2))]
                r, c = w.rc(st[0]); from .world import DIRS
                nr, nc_ = r + DIRS[dd][0], c + DIRS[dd][1]
                slips += 1
                if 0 <= nr < w.n and 0 <= nc_ < w.n and w.grid[nr, nc_] >= 0:
                    st, cc = w.step_state(st, dd, nr * w.n + nc_)
                else:
                    st, cc = (st[0], st[1], (st[2] + 1) % RUSH_PERIOD, st[3]), STAY_COST
            else:
                nxt, cc = w.step_state(st, d, ncid)
                if i + 1 < len(sts) and sts[i + 1] == nxt: i += 1
                st = nxt
            cost += cc; turns += 1
        return {"delivered_all": bool((st[1] & goal) == goal), "total_cost": round(cost, 1), "slips": slips,
                "replans": replans, "moves": turns}

    def query_traffic(self, row, col, phase=0):
        w = self.w
        code = int(w.grid[row, col])                               # IndexError for out-of-range cells
        if code < 0: return {"cell": [row, col], "blocked": True}
        name = TERRAIN_NAMES[code]
        base = w.terrain_cost[name]
        peak = int(phase) % RUSH_PERIOD in RUSH_PEAK
        mult = RUSH_MULT[name] if peak else 1.0
        rd, cd = int(w.row_dir[row]), int(w.col_dir[col])
        return {"cell": [row, col], "terrain": name, "base_cost": base, "rush_peak": peak,
                "cost_now": base * mult, "row_one_way": {1: "east", -1: "west", 0: "two-way"}[rd],
                "col_one_way": {1: "south", -1: "north", 0: "two-way"}[cd]}

    TOOLS = {"plan_route": "plan_route", "simulate": "simulate", "query_traffic": "query_traffic"}

    def call_tool(self, name, args):
        fn = getattr(self, name)
        return fn(**args)


# ====================================================================== validation layer
class ValidationError(Exception): pass

SYNONYMS = {"a*": "astar", "a-star": "astar", "a_star": "astar", "astar": "astar", "uniform cost": "ucs", "ucs": "ucs",
            "breadth first": "bfs", "bfs": "bfs", "greedy": "greedy", "greedy best first": "greedy"}


def validate_call(env: DispatchEnv, tool, args):
    """Check LLM-produced arguments against the instance. Returns cleaned args or raises ValidationError.

    Deterministic repairs (type coercion, algorithm aliases, terrain case) are applied; anything else invalid
    is rejected with a precise message so the LLM can correct itself in the next step.
    """
    w = env.w; k = len(w.stops)
    if tool not in DispatchEnv.TOOLS: raise ValidationError(f"unknown tool {tool!r}; use plan_route, simulate or query_traffic")
    if not isinstance(args, dict): raise ValidationError("Action Input must be a JSON object")
    out = {}
    # deterministic clean-up: empty list / "" / null / "none" mean "argument not given"
    args = {k_: v for k_, v in args.items() if not (v is None or v == [] or v == "" or (isinstance(v, str) and v.strip().lower() in ("none", "null")))}
    def as_int(v, nm):
        try:
            if isinstance(v, bool): raise ValueError
            f = float(v)
            if f != int(f): raise ValueError
            return int(f)
        except Exception: raise ValidationError(f"{nm} must be an integer, got {v!r}")
    if tool == "plan_route":
        extra = set(args) - ARG_SPEC
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: {sorted(ARG_SPEC)}")
        if args.get("algorithm") is not None:
            a = SYNONYMS.get(str(args["algorithm"]).strip().lower())
            if a is None: raise ValidationError(f"algorithm must be one of {sorted(ALGOS)}")
            out["algorithm"] = a
        def stop_list(v, nm):
            if not isinstance(v, list) or not v: raise ValidationError(f"{nm} must be a non-empty list of stop numbers 1..{k}")
            vals = [as_int(x, nm) for x in v]
            bad = [x for x in vals if not 1 <= x <= k]
            if bad: raise ValidationError(f"{nm} contains invalid stop numbers {bad}; this instance has stops 1..{k}")
            if len(set(vals)) != len(vals): raise ValidationError(f"{nm} contains duplicates")
            return vals
        if args.get("stops") is not None: out["stops"] = stop_list(args["stops"], "stops")
        if args.get("order") is not None: out["order"] = stop_list(args["order"], "order")
        if args.get("first_stop") is not None:
            f = as_int(args["first_stop"], "first_stop")
            if not 1 <= f <= k: raise ValidationError(f"first_stop must be in 1..{k}")
            if out.get("stops") and f not in out["stops"]: raise ValidationError("first_stop must be one of the requested stops")
            out["first_stop"] = f
        if args.get("avoid_terrain") is not None:
            v = args["avoid_terrain"]
            if isinstance(v, str): v = [v]
            if not isinstance(v, list): raise ValidationError("avoid_terrain must be a list of terrain names")
            names = [str(x).strip().lower() for x in v]
            bad = [x for x in names if x not in TERRAIN_NAMES]
            if bad: raise ValidationError(f"unknown terrain {bad}; valid terrains: {TERRAIN_NAMES}")
            out["avoid_terrain"] = names
        if args.get("max_cost") is not None:
            try: mc = float(args["max_cost"])
            except Exception: raise ValidationError("max_cost must be a number")
            if not mc > 0: raise ValidationError("max_cost must be positive")
            out["max_cost"] = mc
        if args.get("no_uturn") is not None:
            v = args["no_uturn"]
            if isinstance(v, str) and v.lower() in ("true", "false"): v = v.lower() == "true"
            if not isinstance(v, bool): raise ValidationError("no_uturn must be true or false")
            out["no_uturn"] = v
        if args.get("start_phase") is not None:
            sp = as_int(args["start_phase"], "start_phase")
            if not 0 <= sp < RUSH_PERIOD: raise ValidationError(f"start_phase must be in 0..{RUSH_PERIOD - 1}")
            out["start_phase"] = sp
    elif tool == "simulate":
        extra = set(args) - {"plan_id", "slip", "seed"}
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: plan_id, slip, seed")
        pid = args.get("plan_id")
        if pid not in env.plans: raise ValidationError(f"plan_id {pid!r} does not exist; existing plans: {sorted(env.plans) or 'none yet, call plan_route first'}")
        out["plan_id"] = pid
        if args.get("slip") is not None:
            try: sl = float(args["slip"])
            except Exception: raise ValidationError("slip must be a number in [0, 1]")
            if not 0.0 <= sl <= 1.0: raise ValidationError("slip must be in [0, 1]")
            out["slip"] = sl
        if args.get("seed") is not None: out["seed"] = as_int(args["seed"], "seed")
    else:
        extra = set(args) - {"row", "col", "phase"}
        if extra: raise ValidationError(f"unknown arguments {sorted(extra)}; allowed: row, col, phase")
        for nm in ("row", "col"):
            if args.get(nm) is None: raise ValidationError(f"{nm} is required")
            out[nm] = as_int(args[nm], nm)
            if not 0 <= out[nm] < w.n: raise ValidationError(f"{nm} must be in 0..{w.n - 1}")
        if args.get("phase") is not None:
            out["phase"] = as_int(args["phase"], "phase")
            if not 0 <= out["phase"] < RUSH_PERIOD: raise ValidationError(f"phase must be in 0..{RUSH_PERIOD - 1}")
    return out


# ====================================================================== ReAct agent
def system_prompt(w: World):
    k = len(w.stops)
    return f"""You are a delivery dispatcher for a van in a grid city. There are {k} parcel stops numbered 1..{k}.
Terrain types: {', '.join(TERRAIN_NAMES)}. Rush-hour phases are numbered 0..{RUSH_PERIOD - 1}. Cells are (row, col) with 0 <= row,col < {w.n}.
You can use these tools (arguments are JSON; omit arguments you do not need):
plan_route: algorithm ("astar","ucs","bfs","greedy"; default astar), stops (list of stop numbers to deliver; default all), first_stop (int, deliver this stop first), order (list of stop numbers that must be delivered in this order), avoid_terrain (list of terrain names), max_cost (number), no_uturn (true/false), start_phase (int).
  Returns status "ok" with plan_id and cost, or status "infeasible".
simulate: plan_id (from plan_route), slip (probability 0..1, optional), seed (optional). Returns delivered_all, total_cost, slips, replans.
query_traffic: row, col, phase. Returns terrain, base_cost, cost_now (rush-hour cost at that phase) and one-way directions of that row/column.
Use EXACTLY this format, one step at a time:
Thought: your reasoning
Action: tool name
Action Input: {{"arg": value}}
Then wait for the Observation. When you have the answer write:
Thought: I now know the answer
Final Answer: the answer for the dispatcher (state costs, and say "infeasible" if no plan exists)."""


ACTION_RE = re.compile(r"Action:\s*([A-Za-z_]+)\s*\n?\s*Action Input:\s*(\{.*?\})\s*(?:\n|$)", re.S)


def parse_step(text):
    if "Final Answer:" in text and "Action Input:" not in text.split("Final Answer:")[0]:
        return "final", text.split("Final Answer:", 1)[1].strip()
    m = ACTION_RE.search(text)
    if not m:
        m2 = re.search(r"Action:\s*([A-Za-z_]+)", text)
        return ("bad", f"could not parse an Action Input JSON object (saw action {m2.group(1)!r})" if m2 else "no Action or Final Answer found")
    try:
        return "action", (m.group(1), json.loads(m.group(2)))
    except Exception as e:
        return "bad", f"Action Input is not valid JSON ({e.__class__.__name__})"


def run_react(backend, env: DispatchEnv, request, validate=True, max_steps=6, log=None):
    """One dispatcher request. Returns a record with the trace and every tool call made."""
    msgs = [{"role": "system", "content": system_prompt(env.w)}, {"role": "user", "content": f"Request: {request}"}]
    rec = {"request": request, "validate": validate, "trace": [], "calls": [], "final": None, "events": [], "llm_seconds": 0.0}
    for step in range(max_steps):
        t0 = time.perf_counter()
        text = backend.chat(msgs)
        rec["llm_seconds"] += time.perf_counter() - t0
        kind, val = parse_step(text)
        # keep only the first step the model wrote (it may hallucinate its own Observation)
        cut = text.split("Observation:")[0].rstrip()
        rec["trace"].append(("assistant", cut))
        msgs.append({"role": "assistant", "content": cut})
        if kind == "final":
            rec["final"] = val; break
        if kind == "bad":
            rec["events"].append(("format_error", val)); obs = f"Error: {val}. Follow the format exactly."
        else:
            name, args = val
            call = {"tool": name, "args": args}
            try:
                if validate:
                    try: args2 = validate_call(env, name, args)
                    except ValidationError as ve:
                        call["rejected"] = str(ve); rec["events"].append(("validation_reject", str(ve)))
                        obs = f"Validation error: {ve}"
                        raise
                    call["args_used"] = args2
                    result = env.call_tool(name, args2)
                else:
                    if name not in DispatchEnv.TOOLS:
                        rec["events"].append(("unknown_tool", name)); raise KeyError(f"unknown tool {name}")
                    result = env.call_tool(name, args)
                call["result"] = result
                obs = json.dumps(result)
            except ValidationError:
                pass
            except Exception as e:                                  # glue code crashed on invented / malformed arguments
                call["error"] = f"{e.__class__.__name__}: {e}"
                rec["events"].append(("tool_error", call["error"]))
                obs = f"Error: {call['error']}"
            rec["calls"].append(call)
        rec["trace"].append(("observation", obs))
        msgs.append({"role": "user", "content": f"Observation: {obs}"})
    return rec


# ====================================================================== backend: cloud LLM (Google Gemini via LangChain)
ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
PLACEHOLDER_KEYS = {"", "your-google-gemini-api-key-here", "your_api_key_here", "changeme"}


def load_env(path=None):
    """Load KEY=VALUE pairs from the .env file into os.environ (already-set variables win).

    Uses python-dotenv when it is installed; the tiny parser below is the fallback so the project keeps
    working without it. Returns the dict that was read.
    """
    path = path or ENV_PATH
    if not os.path.exists(path):
        return {}
    try:
        from dotenv import load_dotenv          # optional dependency
        load_dotenv(path, override=False)
        vals = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    vals[k.strip()] = os.environ.get(k.strip(), v.strip().strip('"').strip("'"))
        return vals
    except ImportError:
        pass
    vals = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line: continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            vals[k] = v
            os.environ.setdefault(k, v)
    return vals


def gemini_api_key(explicit=None):
    """The Gemini API key: argument > .env / environment (GOOGLE_API_KEY or GEMINI_API_KEY)."""
    load_env()
    for cand in (explicit, os.environ.get("GOOGLE_API_KEY"), os.environ.get("GEMINI_API_KEY")):
        if cand and str(cand).strip().lower() not in PLACEHOLDER_KEYS: return str(cand).strip()
    raise RuntimeError("no Gemini API key found: put GOOGLE_API_KEY=<your key> in the .env file of the project "
                       f"({ENV_PATH}) or in the environment")


class GeminiBackend:
    """Cloud LLM backend: Google Gemini through LangChain (langchain_google_genai.ChatGoogleGenerativeAI).

    Model name and API key come from .env (GEMINI_MODEL, GOOGLE_API_KEY); both can be overridden per call.
    chat(messages) keeps the plain {role, content} interface the ReAct loop expects.
    """
    is_llm = True

    def __init__(self, model=None, api_key=None, max_tokens=None, temperature=None, stop=None):
        load_env()
        self.api_key = gemini_api_key(api_key)
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.max_tokens = int(max_tokens or os.environ.get("GEMINI_MAX_TOKENS") or 1024)
        self.temperature = float(temperature if temperature is not None else os.environ.get("GEMINI_TEMPERATURE") or 0)
        self.stop = stop or ["Observation:"]
        self.name = self.model
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as e:                     # pragma: no cover - dependency check
            raise ImportError("the Gemini backend needs LangChain: pip install langchain-google-genai") from e
        self.llm = self._make(ChatGoogleGenerativeAI)

    def _make(self, cls):
        kw = dict(model=self.model, google_api_key=self.api_key, temperature=self.temperature,
                  max_output_tokens=self.max_tokens, stop=self.stop)
        budget = os.environ.get("GEMINI_THINKING_BUDGET")
        if budget is None:
            try: return cls(**kw, thinking_budget=0)   # 2.5 models: keep hidden reasoning out of the ReAct answer
            except Exception: return cls(**kw)
        try: return cls(**kw, thinking_budget=int(budget))
        except Exception: return cls(**kw)

    def chat(self, messages):
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        conv = []
        for m in messages:
            role, content = m.get("role"), m.get("content") or ""
            conv.append(SystemMessage(content=content) if role == "system" else
                        AIMessage(content=content) if role == "assistant" else
                        HumanMessage(content=content))
        text = self.llm.invoke(conv).content
        if isinstance(text, list):                   # some providers return content blocks
            text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
        return (text or "").split("Observation:")[0].rstrip()
