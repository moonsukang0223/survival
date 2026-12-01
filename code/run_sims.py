"""
run_sims.py -- main simulation (Section 5, Table 1) and tolerance study (Section S8, Table S1).
Usage: python3 run_sims.py main|tol
"""
import os, sys, json, pickle, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from joblib import Parallel, delayed
import simrun

tr = json.load(open("results/truth.json"))


def safe(f, *a, **k):
    try:
        return f(*a, **k)
    except Exception as e:                 # record failures instead of aborting the study
        return {"error": repr(e)}


if sys.argv[1] == "main":
    R = 300
    for sc in range(1, 6):
        t0 = time.time()
        res = Parallel(n_jobs=2)(delayed(safe)(simrun.one_rep, sc, 300, 1200, tr[str(sc)]["cC"], 10_000 * sc + r)
                                 for r in range(R))
        pickle.dump(res, open(f"results/main_s{sc}.pkl", "wb"))
        print("scenario", sc, "done in", round(time.time() - t0), "s", flush=True)
else:
    R = 500
    for setting, sc in (("A", 2), ("B", 1)):
        for d in (100, 400):
            t0 = time.time()
            res = Parallel(n_jobs=2)(delayed(safe)(simrun.one_rep, sc, 300, d, 0.15, 777_000 + 1000 * d + r + (0 if setting == "A" else 500_000),
                                                   c_deltas=(0.5, 1.0), kinds=("hell",))
                                     for r in range(R))
            pickle.dump(res, open(f"results/tol_{setting}_d{d}.pkl", "wb"))
            print("tolerance", setting, d, "done in", round(time.time() - t0), "s", flush=True)
