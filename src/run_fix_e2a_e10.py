"""Rerun e2a + e10 with distinguishable scenario names; replace rows in CSV."""
import csv, os, time
from multiprocessing import Pool
import pandas as pd
from mecanum_sim_v9 import Params, Scenario, TrajectoryCfg, run_trial
from run_campaign import SEEDS, MAIN_METHODS, METRIC_COLS, OUT

def job(args):
    tag, m, scen, s = args
    r = run_trial(m, scen, s)
    r["tag"] = tag
    r["scenario"] = scen.name
    return {k: r.get(k, "") for k in METRIC_COLS}

if __name__ == "__main__":
    t0 = time.time()
    jobs = []
    for mu in (0.35, 0.20, 0.12, 0.08):
        sc = Scenario(f"e2a_mu{mu}", mu=mu)
        jobs += [("e2a", m, sc, s) for m in ("C3", "C2-S") for s in SEEDS]
    for rz in (0.65, 1.0, 1.3, 1.6, 2.0, 2.5):
        sc = Scenario(f"e10_rz{rz}", traj=TrajectoryCfg(mix7=(0.55, 0.35, rz)))
        jobs += [("e10", m, sc, s) for m in ("C3", "C2-S") for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(job, jobs)
    new = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    old = old[~old.tag.isin(["e2a", "e10"])]
    out = pd.concat([old, new], ignore_index=True)
    out.to_csv(os.path.join(OUT, "campaign_results.csv"), index=False)
    print(f"reran {len(rows)} trials in {time.time()-t0:.0f}s; total rows {len(out)}")
