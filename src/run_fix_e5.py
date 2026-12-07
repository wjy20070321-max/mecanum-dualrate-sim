"""Rerun e5 with per-scenario physical/communication parameters preserved."""
import os, time
from dataclasses import replace
from multiprocessing import Pool
import pandas as pd
from mecanum_sim_v9 import TrajectoryCfg, run_trial, SCENARIOS
from run_campaign import SEEDS, MAIN_METHODS, METRIC_COLS, OUT, E5_SCALE

def job(args):
    m, base_name, s = args
    sc = replace(dict(SCENARIOS)[base_name], name=base_name + "_feasible",
                 traj=TrajectoryCfg(vel_scale=E5_SCALE))
    r = run_trial(m, sc, s)
    r["tag"] = "e5"; r["scenario"] = sc.name
    return {k: r.get(k, "") for k in METRIC_COLS}

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(m, b, s) for b in SCENARIOS for m in MAIN_METHODS for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(job, jobs)
    new = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    old = old[old.tag != "e5"]
    pd.concat([old, new], ignore_index=True).to_csv(
        os.path.join(OUT, "campaign_results.csv"), index=False)
    print(f"reran {len(rows)} e5 trials in {time.time()-t0:.0f}s")
