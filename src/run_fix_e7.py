"""Rerun e7 with per-gridpoint scenario names."""
import os, time
from dataclasses import replace
from multiprocessing import Pool
import pandas as pd
from mecanum_sim_v9 import Params, Scenario, run_trial
from run_campaign import SEEDS, METRIC_COLS, OUT

def job(args):
    mass, Ji, ks, m, s = args
    sc = Scenario(f"e7_m{mass}_j{Ji}_k{ks}", mass=mass)
    p = replace(Params(), Ji=Ji, ks=ks)
    r = run_trial(m, sc, s, p=p)
    r["tag"] = "e7"; r["scenario"] = sc.name
    return {k: r.get(k, "") for k in METRIC_COLS}

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(mass, Ji, ks, m, s)
            for mass in (12.0, 18.0, 24.0)
            for Ji in (0.008, 0.018, 0.03)
            for ks in (25.0, 38.0, 60.0)
            for m in ("C3", "C2-S") for s in SEEDS[:10]]
    with Pool(12) as pool:
        rows = pool.map(job, jobs)
    new = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    old = old[old.tag != "e7"]
    pd.concat([old, new], ignore_index=True).to_csv(os.path.join(OUT, "campaign_results.csv"), index=False)
    print(f"reran {len(rows)} e7 trials in {time.time()-t0:.0f}s")
