"""Exploration-set residual-gain and threshold sweep ."""
import os, time
from dataclasses import replace
from multiprocessing import Pool
import pandas as pd
from mecanum_sim_v9 import Params, Scenario, run_trial
from run_campaign import OUT

EXPL_SEEDS = list(range(201, 209))   # exploration seeds, disjoint from held-out
GAINS = [0.0, 2.25, 4.5, 6.75, 9.0]
THRESH = [(0.015, 0.080), (0.010, 0.060), (0.020, 0.100)]

def job(args):
    kr, rl, rh, s = args
    p = replace(Params(), Kr=kr, r_l=rl, r_h=rh)
    r = run_trial("C3", Scenario("exploration"), s, p=p)
    return dict(Kr=kr, r_l=rl, r_h=rh, seed=s, pos_err=r["pos_err"],
                sync_rmse=r["sync_rmse"], track_rmse=r["track_rmse"])

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(kr, rl, rh, s) for kr in GAINS for (rl, rh) in THRESH for s in EXPL_SEEDS]
    with Pool(12) as pool:
        rows = pool.map(job, jobs)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "gain_sweep.csv"), index=False)
    print(f"gain sweep done: {len(rows)} trials in {time.time()-t0:.0f}s")
