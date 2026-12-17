"""Run the 10 dispatcher requests with a REAL language model (Google Gemini, cloud, through LangChain) and log
every wrong tool / invented value.  The numbers of the report come from this script.

The API key and the model name are read from the .env file at the project root:

    GOOGLE_API_KEY=<your key>        # https://aistudio.google.com/apikey
    GEMINI_MODEL=gemini-2.5-flash

    python run_llm_eval.py                          # model from .env, validator ON and OFF
    python run_llm_eval.py --model gemini-2.5-pro   # override the model on the command line
    python run_llm_eval.py --repeats 3

Traces go to outputs/llm/<model>.jsonl and outputs/logs/dispatcher_log.jsonl; then run  python run_all.py --only dispatch
(or just  python make_summary.py) to refresh the tables.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from members import stamp
from delivery.stats import banner
from tower.core import City
from tower import risk as R, dispatch as D
from tower.experiments import OUT, SEED, dirs


def main():
    D.load_env()                                   # .env first, so the defaults below see it
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("GEMINI_MODEL") or D.DEFAULT_GEMINI_MODEL,
                    help="Gemini model name (default: GEMINI_MODEL from .env)")
    ap.add_argument("--key", default=None, help="Gemini API key (default: GOOGLE_API_KEY from .env)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("GEMINI_MAX_TOKENS") or 1024))
    a = ap.parse_args()
    try:
        be = D.GeminiBackend(model=a.model, api_key=a.key, max_tokens=a.max_tokens)
    except (RuntimeError, ImportError) as e:
        print(f"\n[error] {e}")
        print("        Fix: copy .env.example to .env, paste your GOOGLE_API_KEY (https://aistudio.google.com/apikey),")
        print("        keep GEMINI_MODEL as the model you want, then install the deps: pip install -r requirements.txt")
        return 1
    banner(f"dispatcher evaluation with the cloud Gemini model {be.model}")
    dirs(); os.makedirs(f"{OUT}/llm", exist_ok=True)
    city = City(); path = f"{OUT}/cpts.json"
    cpts = R.load_cpts(path) if os.path.exists(path) else R.estimate_cpts(R.DeliverySimulator(city, seed=SEED).generate(1500))
    rm = R.RiskModel(city, cpts)
    name = be.model.replace(":", "_").replace("/", "_")
    out = f"{OUT}/llm/{name}.jsonl"
    open(out, "w").write(json.dumps({"stamp": stamp(), "model": be.model, "provider": "google-gemini"}) + "\n")
    for validate in (True, False):
        for rep in range(a.repeats):
            t0 = time.time()
            res = D.run_eval(be, city, rm, validate=validate, label=f"{be.model} validate={validate} rep={rep}", log_path=f"{OUT}/logs/dispatcher_log.jsonl")
            with open(out, "a") as f:
                for r in res: f.write(json.dumps({**r, "rep": rep}, default=str) + "\n")
            ok = sum(r["success"] for r in res)
            print(f"validator {'ON ' if validate else 'OFF'} rep {rep}: {ok}/10 solved in {time.time()-t0:.0f} s", flush=True)
            for r in res: print(f"   request {r['id']:>2}: {'ok ' if r['success'] else 'FAIL'} {r['failures']} {r['notes']}", flush=True)
    print(f"\ntraces: {out}\nnow run:  python run_all.py --only dispatch   (refreshes outputs/tables/T4_dispatcher.csv)")
    banner("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
