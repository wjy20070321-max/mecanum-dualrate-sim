"""run_e1_e0.py — E1 step-size audit (with dt recorded) + E0 determinism re-run."""
import csv, json, os, time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from mecanum_sim_v9 import Params, Scenario, run_trial, SCENARIOS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
SEEDS = list(range(101, 121))
COLS = ["method", "scenario", "seed", "dt_ms", "pos_err", "head_err", "sync_rmse",
        "track_rmse", "limit_rate"]


def job_e1(args):
    m, dt, s = args
    r = run_trial(m, SCENARIOS["normal"], s, dt_override=dt)
    return dict(method=m, scenario="normal", seed=s, dt_ms=dt * 1e3,
                pos_err=r["pos_err"], head_err=r["head_err"], sync_rmse=r["sync_rmse"],
                track_rmse=r["track_rmse"], limit_rate=r["limit_rate"])


def job_e0(args):
    """Determinism re-run: fresh process, same (method, scenario, seed)."""
    import mecanum_sim_v9 as M
    tag, method, sname, seed = args
    scen = dict(M.SCENARIOS)[sname]
    r = M.run_trial(method, scen, seed)
    return dict(tag=tag, method=method, scenario=sname, seed=seed,
                pos_err=r["pos_err"], head_err=r["head_err"], sync_rmse=r["sync_rmse"],
                track_rmse=r["track_rmse"], limit_rate=r["limit_rate"],
                slip_int=r["slip_int"], queue_mean=r["queue_mean"])


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(m, dt, s) for dt in (1e-3, 0.5e-3, 0.25e-3) for m in ("C3", "C2-S") for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(job_e1, jobs)
    with open(os.path.join(OUT, "e1_steps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print(f"E1 done {len(rows)} trials {time.time()-t0:.0f}s")

    # E0: re-run 84-trial subset in separate processes, compare to main CSV
    import pandas as pd
    main_df = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    main_df = main_df[main_df.tag == "main"]
    sub = main_df[(main_df.method.isin(["C3", "C2-S", "C0", "C3-N"]))
                  & (main_df.scenario.isin(["normal", "high_jitter", "packet_loss_5pct"]))]
    e0_jobs = [("main", r.method, r.scenario, int(r.seed)) for r in sub.itertuples()]
    with Pool(12) as pool:
        rows0 = pool.map(job_e0, e0_jobs)
    e0 = pd.DataFrame(rows0)
    merged = sub.merge(e0, on=["method", "scenario", "seed"], suffixes=("_orig", "_rerun"))
    diffs = {}
    for k in ["pos_err", "head_err", "sync_rmse", "track_rmse", "limit_rate", "slip_int", "queue_mean"]:
        d = (merged[f"{k}_orig"] - merged[f"{k}_rerun"]).abs()
        diffs[k] = float(d.max())
    print("E0 max |diff| per metric:", diffs)
    with open(os.path.join(OUT, "e0_rerun_check.json"), "w") as f:
        json.dump(dict(n_trials=len(e0_jobs), max_abs_diff=diffs), f, indent=1)
