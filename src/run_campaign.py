"""
run_campaign.py — Round-2 (v9) experimental campaign.

Experiments (CSV outputs in ./outputs):
  main       7 methods x 6 scenarios x 20 held-out seeds        (840 trials)
  pid        independent per-wheel PID baseline, normal          (20)
  e1         step-size audit dt in {1, 0.5, 0.25} ms, C3/C2-S    (120)
  e2a        friction sweep mu in {0.35,0.20,0.12,0.08}, C3/C2-S (160)
  e2b        aggressive mixed segment (0.90,0.60,1.10), all 7    (140)
  e3         byte-budget variants: C2-S@28ms, C3 with Tv=20ms    (40)
  e5         feasible trajectory vel_scale=0.567, all 7 x 6 scen (840)
  e7         27-point mass x Ji x ks grid, C3/C2-S, 10 seeds     (540)
  e9         C3 single-mechanism ablations x {normal, high_jitter,
             feasible} x 20 seeds                                (240)
  e10        maneuver-aggressiveness sweep (mixed-segment yaw
             demand), C3/C2-S, 20 seeds                          (240)
  e11        realistic-bus mode, 3 scenarios x 7 methods x 20    (420)
  a2         refined common-mode injection +0.5 rpm / 100 ms,
             all 7 methods x 20 seeds                            (140)
  e0check    determinism re-run of a 84-trial subset (separate
             process, row-by-row comparison)

All trials are deterministic in (method, scenario, seed, config).
"""

from __future__ import annotations

import csv
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool, current_process

import numpy as np

import mecanum_sim_v9 as M
from mecanum_sim_v9 import (Params, Scenario, TrajectoryCfg, run_trial,
                            SCENARIOS)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)

SEEDS = list(range(101, 121))          # held-out seeds (20)
MAIN_METHODS = ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N"]
ABLATIONS = ["C3-nores", "C3-noext", "C3-nogate", "C3-nogain"]
METRIC_COLS = ["method", "scenario", "seed", "pos_err", "head_err", "sync_rmse",
               "track_rmse", "limit_rate", "slip_int", "ctrl_effort", "ibus_mean",
               "age_vel_mean", "age_pos_mean", "stale_ratio", "queue_mean",
               "busy_ratio", "tag"]

E5_SCALE = 0.567                    # peak wheel demand ~120 rpm
E2B_MIX = (0.90, 0.60, 1.10)        # aggressive mixed segment
E10_RZ = [0.65, 1.0, 1.3, 1.6, 2.0, 2.5]


def _scen(name, **kw):
    return Scenario(name=name, **kw)


def _job_list():
    jobs = []  # (tag, method, scenario, seed, params, dt, record_traj)

    # ---- main campaign ----
    for m in MAIN_METHODS:
        for sname, sc in SCENARIOS.items():
            for s in SEEDS:
                jobs.append(("main", m, sc, s, Params(), None, m == "C3" and sname == "normal" and s == SEEDS[0]))

    # ---- PID baseline (appendix) ----
    for s in SEEDS:
        jobs.append(("pid", "PID", SCENARIOS["normal"], s, Params(), None, False))

    # ---- E1 step-size audit ----
    for dt in (1e-3, 0.5e-3, 0.25e-3):
        for m in ("C3", "C2-S"):
            for s in SEEDS:
                jobs.append(("e1", m, SCENARIOS["normal"], s, Params(), dt, False))

    # ---- E2a friction sweep ----
    for mu in (0.35, 0.20, 0.12, 0.08):
        sc = _scen(f"e2a_mu{mu}", mu=mu)
        for m in ("C3", "C2-S"):
            for s in SEEDS:
                jobs.append(("e2a", m, sc, s, Params(), None, False))

    # ---- E2b aggressive mixed segment ----
    sc_ag = _scen("e2b", traj=TrajectoryCfg(mix7=E2B_MIX))
    for m in MAIN_METHODS:
        for s in SEEDS:
            jobs.append(("e2b", m, sc_ag, s, Params(), None, False))

    # ---- E3 byte-budget variants ----
    sc_n = SCENARIOS["normal"]; sc_j = SCENARIOS["high_jitter"]
    for s in SEEDS:
        # C2-S polling relaxed to 28 ms (byte-aligned with dual-rate)
        jobs.append(("e3", "C2-S", sc_n, s, replace(Params(), Tf=28e-3), None, False))
        # dual-rate velocity polling relaxed to 20 ms (47% of C2-S budget)
        jobs.append(("e3", "C3", sc_n, s, replace(Params(), Tv=20e-3), None, False))
        jobs.append(("e3", "C3", sc_j, s, replace(Params(), Tv=20e-3), None, False))

    # ---- E5 feasible trajectory (all methods, all scenarios) ----
    for m in MAIN_METHODS:
        for sname, sc0 in SCENARIOS.items():
            sc = _scen(sname, traj=TrajectoryCfg(vel_scale=E5_SCALE))
            for s in SEEDS:
                jobs.append(("e5", m, sc, s, Params(), None, False))

    # ---- E7 plant-parameter grid ----
    for mass in (12.0, 18.0, 24.0):
        for Ji in (0.008, 0.018, 0.03):
            for ks in (25.0, 38.0, 60.0):
                sc = _scen("e7", mass=mass)
                p = replace(Params(), Ji=Ji, ks=ks)
                for m in ("C3", "C2-S"):
                    for s in SEEDS[:10]:
                        jobs.append(("e7", m, sc, s, p, None, False))

    # ---- E9 single-mechanism ablations ----
    for m in ABLATIONS:
        for sc in (SCENARIOS["normal"], SCENARIOS["high_jitter"],
                   _scen("e5_feasible", traj=TrajectoryCfg(vel_scale=E5_SCALE))):
            for s in SEEDS:
                jobs.append(("e9", m, sc, s, Params(), None, False))

    # ---- E10 maneuver-aggressiveness (yaw-dominance) sweep ----
    for rz in E10_RZ:
        sc = _scen(f"e10_rz{rz}", traj=TrajectoryCfg(mix7=(0.55, 0.35, rz)))
        for m in ("C3", "C2-S"):
            for s in SEEDS:
                jobs.append(("e10", m, sc, s, Params(), None, False))

    # ---- E11 realistic-bus mode ----
    for sname in ("normal", "high_jitter", "packet_loss_5pct"):
        sc = _scen(sname, realistic_bus=True)
        for m in MAIN_METHODS:
            for s in SEEDS:
                jobs.append(("e11", m, sc, s, Params(), None, False))

    # ---- A.2 refined common-mode injection ----
    sc_inj = _scen("a2_inj", inject=(0.5, 5.0, 5.1))
    for m in MAIN_METHODS:
        for s in SEEDS:
            jobs.append(("a2", m, sc_inj, s, Params(), None, False))

    return jobs


_COLS = None


def _run_job(job):
    tag, method, scen, seed, params, dt, record = job
    r = run_trial(method, scen, seed, p=params, dt_override=dt, record_traj=record)
    r["tag"] = tag
    r["scenario"] = scen.name if tag != "main" and tag != "e5" else (
        scen.name if tag == "main" else (scen.name + "_feasible" if tag == "e5" else scen.name))
    return {k: r.get(k, "") for k in METRIC_COLS}


def _init():
    np.random.seed(None)


def main():
    t0 = time.time()
    jobs = _job_list()
    print(f"total trials: {len(jobs)}")
    rows = []
    traj_data = {}
    # run sequentially if -s, else pool
    nproc = int(os.environ.get("NPROC", "0"))
    results = []
    if nproc <= 1:
        for i, job in enumerate(jobs):
            results.append(_run_job(job))
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} elapsed {time.time()-t0:.0f}s", flush=True)
    else:
        with Pool(nproc) as pool:
            for i, r in enumerate(pool.imap_unordered(_run_job, jobs, chunksize=8)):
                results.append(r)
                if i % 500 == 0:
                    print(f"{i}/{len(jobs)} elapsed {time.time()-t0:.0f}s", flush=True)

    # trajectories (rerun the few recorded trials in-process)
    sc = SCENARIOS["normal"]
    for m in ("C0", "C2-S", "C3"):
        r = run_trial(m, sc, SEEDS[0], record_traj=True)
        traj_data[m] = r["traj"]
    np.save(os.path.join(OUT, "trajectories_normal.npy"),
            np.array([traj_data[m] for m in ("C0", "C2-S", "C3")]))

    with open(os.path.join(OUT, "campaign_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_COLS)
        w.writeheader()
        w.writerows(results)
    print(f"done: {len(results)} rows in {time.time()-t0:.0f}s -> campaign_results.csv")


if __name__ == "__main__":
    main()
