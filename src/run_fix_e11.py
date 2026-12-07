"""Rerun e11 with correct per-scenario delay/loss parameters."""
import os, time
from multiprocessing import Pool
import pandas as pd
from mecanum_sim_v9 import Scenario, run_trial, SCENARIOS
from run_campaign import SEEDS, MAIN_METHODS, METRIC_COLS, OUT

def job(args):
    m, sc, s = args
    r = run_trial(m, sc, s)
    r["tag"] = "e11"; r["scenario"] = sc.name
    return {k: r.get(k, "") for k in METRIC_COLS}

if __name__ == "__main__":
    t0 = time.time()
    jobs = []
    for sname in ("normal", "high_jitter", "packet_loss_5pct"):
        base = dict(SCENARIOS)[sname]
        sc = Scenario(sname + "_rbus", delay_max=base.delay_max, loss_p=base.loss_p,
                      realistic_bus=True)
        jobs += [(m, sc, s) for m in MAIN_METHODS for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(job, jobs)
    new = pd.DataFrame(rows)
    old = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    old = old[old.tag != "e11"]
    pd.concat([old, new], ignore_index=True).to_csv(os.path.join(OUT, "campaign_results.csv"), index=False)
    print(f"reran {len(rows)} e11 trials in {time.time()-t0:.0f}s")

