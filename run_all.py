"""Smart City Delivery Control Tower - one command reproduces every table, figure and number of the report.

    python run_all.py            # full run, about 15-20 minutes on a laptop CPU
    python run_all.py --quick    # smoke test (about 3 minutes), same code path, fewer runs
    python run_all.py --only csp risk rival integrated busy dispatch      # a subset (results are merged into outputs/results.json)

Every viva parameter can be changed without touching code:   python run_all.py --set fleet_size=4 --set risk_lambda=1.2
Every table, plot and console block carries the full names and CMS IDs of all members (members.stamp()).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from members import stamp, COURSE
from delivery.stats import banner
from tower.core import City, parse_overrides
from tower import experiments as E
from tower.rival import run_rival


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=["csp", "risk", "rival", "integrated", "busy", "dispatch"])
    ap.add_argument("--set", action="append", default=[], help="override one instance parameter, e.g. --set fleet_size=4")
    a = ap.parse_args()
    E.dirs(); banner(f"{COURSE} semester project: Smart City Delivery Control Tower" + ("  (QUICK mode)" if a.quick else ""))
    city = City(parse_overrides(a.set))
    print(json.dumps(city.describe(), indent=1, default=str)[:1500]); print(f"disruptions: {city.events}")
    path = f"{E.OUT}/results.json"
    R = json.load(open(path)) if os.path.exists(path) else {}
    R.update({"stamp": stamp(), "instance": {k: v for k, v in city.ext.items()}, "overrides": a.set, "quick": a.quick})
    t0 = time.time(); rm = None
    E.exp_extra_visuals(city)
    if "csp" in a.only: R["T2"] = E.exp_csp(city, a.quick)
    if any(k in a.only for k in ("risk", "integrated", "busy", "dispatch")):
        R["T3"], rm, cpts = E.exp_risk(city, a.quick)
    if "rival" in a.only: R["T1"] = run_rival(quick=a.quick)
    if "integrated" in a.only: R["T4"] = E.exp_integrated(city, rm, a.quick)
    if "busy" in a.only: R["T4_busy"] = E.exp_stress_days(city, rm, a.quick)
    if "dispatch" in a.only: R["T4_dispatch"] = E.exp_dispatch(city, rm, a.quick)
    R["seconds"] = R.get("seconds", 0) + time.time() - t0
    json.dump(R, open(path, "w"), indent=1, default=lambda o: float(o) if hasattr(o, "__float__") else str(o))
    print(f"\nall done in {time.time()-t0:.0f} s -> {path}")
    banner("finished")


if __name__ == "__main__":
    main()
