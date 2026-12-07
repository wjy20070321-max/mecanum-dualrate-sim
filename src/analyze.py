"""
analyze.py — Round-2 (v9) statistical analysis. Produces analysis_summary.md,
table CSVs, and a JSON of every summary number.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
RNG = np.random.default_rng(2026)

MAIN_METHODS = ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N"]
SCEN_ORDER = ["normal", "low_friction", "high_mass", "high_jitter",
              "packet_loss_5pct", "blackout_300ms"]
CORE = ["pos_err", "head_err", "sync_rmse", "track_rmse"]
NUMERIC = ["pos_err", "head_err", "sync_rmse", "track_rmse", "limit_rate",
           "slip_int", "ctrl_effort", "ibus_mean", "age_vel_mean", "age_pos_mean",
           "stale_ratio", "queue_mean", "busy_ratio"]


def load():
    df = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
    ddd = pd.read_csv(os.path.join(OUT, "diff_drive_results.csv"))
    return df, ddd


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    hw = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), hw


def paired(a, b):
    """paired a-b: mean, 95% t half-width, sign-flip p (50k MC), n."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    m, hw = tci(d)
    # sign-flip Monte Carlo
    signs = RNG.choice([-1.0, 1.0], size=(50000, n))
    stats_mc = np.abs((signs * d).mean(axis=1))
    p = float((np.sum(stats_mc >= abs(m)) + 1) / 50001)
    return dict(mean=float(m), hw=float(hw), lo=m - hw, hi=m + hw, p=p, n=n)


def fdr_bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    ranked = p[order] * n / (np.arange(1, n + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    n = len(p)
    out = np.empty(n)
    cur = 0.0
    for i, idx in enumerate(order):
        val = p[idx] * (n - i)
        cur = max(cur, val)
        out[idx] = min(cur, 1.0)
    return out


def main():
    df, ddd = load()
    S = {}

    main_df = df[df.tag == "main"]
    agg = {}
    for (m, sc), g in main_df.groupby(["method", "scenario"]):
        agg[(m, sc)] = g.sort_values("seed").reset_index(drop=True)

    # ---------- normal scenario summary ----------
    t6 = {}
    for m in MAIN_METHODS:
        g = agg[(m, "normal")]
        row = {}
        for k in ["pos_err", "head_err", "sync_rmse", "track_rmse", "limit_rate"]:
            m0, hw = tci(g[k])
            row[k] = dict(mean=m0, hw=hw, sd=float(g[k].std(ddof=1)))
        t6[m] = row
    S["table6"] = t6

    # ---------- Table 7 (C3 - C2-S paired across scenarios) ----------
    t7 = {}
    for sc in SCEN_ORDER:
        a = agg[("C3", sc)]; b = agg[("C2-S", sc)]
        t7[sc] = {k: paired(a[k], b[k]) for k in CORE}
    S["table7"] = t7

    # Holm within the six predefined scenario x pos_err family + per-metric families
    S["holm_pos_family"] = {sc: t7[sc]["pos_err"]["p"] for sc in SCEN_ORDER}

    # ---------- Table A.M1: full-table multiple comparison ----------
    # all numeric metrics x 6 scenarios, C3 vs C2-S (13 x 6 = 78 paired tests)
    rows = []
    for sc in SCEN_ORDER:
        a = agg[("C3", sc)]; b = agg[("C2-S", sc)]
        for k in NUMERIC:
            r = paired(a[k], b[k])
            rows.append(dict(scenario=sc, metric=k, diff=r["mean"], lo=r["lo"],
                             hi=r["hi"], p=r["p"]))
    am1 = pd.DataFrame(rows)
    am1["p_bonf"] = np.clip(am1.p * len(am1), 0, 1)
    am1["p_holm"] = holm(am1.p.values)
    am1["p_bh"] = fdr_bh(am1.p.values)
    am1["sig_raw"] = am1.p < 0.05
    am1["sig_bonf"] = am1.p_bonf < 0.05
    am1["sig_bh"] = am1.p_bh < 0.05
    am1.to_csv(os.path.join(OUT, "table_am1_full_correction.csv"), index=False)
    S["am1"] = dict(
        n_tests=int(len(am1)),
        n_sig_raw=int(am1.sig_raw.sum()),
        n_sig_bonf=int(am1.sig_bonf.sum()),
        n_sig_bh=int(am1.sig_bh.sum()),
        core_pos_survives=bool(am1[(am1.metric == "pos_err")].sig_bonf.all()),
        core_sync_survives=bool(am1[(am1.metric == "sync_rmse")].sig_bonf.all()),
        core_track_survives=bool(am1[(am1.metric == "track_rmse")].sig_bonf.all()),
        by_metric={k: dict(raw=int(g.sig_raw.sum()), bonf=int(g.sig_bonf.sum()),
                           bh=int(g.sig_bh.sum()))
                   for k, g in am1.groupby("metric")},
    )

    # ---------- E4 bootstrap ----------
    boot = {}
    for sc in SCEN_ORDER:
        a = agg[("C3", sc)]; b = agg[("C2-S", sc)]
        for k in CORE:
            d = (a[k] - b[k]).values
            n = len(d)
            idx = RNG.integers(0, n, size=(10000, n))
            means = d[idx].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            boot[f"{sc}|{k}"] = dict(mean=float(d.mean()), lo=float(lo), hi=float(hi),
                                     excl_zero=bool(lo * hi > 0))
    S["e4_bootstrap"] = boot
    S["e4_summary"] = dict(groups=len(boot),
                           consistent=int(sum(v["excl_zero"] for v in boot.values())))

    # ---------- E1 step-size ----------
    e1 = pd.read_csv(os.path.join(OUT, "e1_steps.csv"))
    e1_out = {}
    for m in ("C3", "C2-S"):
        g = e1[e1.method == m].sort_values("seed")
        base = g[g.dt_ms == 0.25].set_index("seed")
        e1_out[m] = {}
        for dt in (1.0, 0.5):
            rel = {}
            for k in CORE:
                slow = g[g.dt_ms == dt].set_index("seed").sort_index()[k]
                ref = base.sort_index()[k]
                rel[k] = float(((slow - ref).abs() / ref.abs()).max())
            e1_out[m][dt] = rel
    S["e1"] = e1_out
    # paired-difference deviation at dt=1 ms vs 0.25 ms reference
    e1_pair = {}
    for dt in (1.0, 0.5):
        c3 = e1[(e1.method == "C3") & (e1.dt_ms == dt)].set_index("seed").sort_index()
        c2 = e1[(e1.method == "C2-S") & (e1.dt_ms == dt)].set_index("seed").sort_index()
        e1_pair[dt] = {k: float((c3[k] - c2[k]).mean()) for k in CORE}
    c3r = e1[(e1.method == "C3") & (e1.dt_ms == 0.25)].set_index("seed").sort_index()
    c2r = e1[(e1.method == "C2-S") & (e1.dt_ms == 0.25)].set_index("seed").sort_index()
    e1_pair[0.25] = {k: float((c3r[k] - c2r[k]).mean()) for k in CORE}
    S["e1_paired_diff"] = e1_pair

    # ---------- E2a friction sweep ----------
    e2a = df[df.tag == "e2a"]
    e2a_out = {}
    for mu, g in e2a.groupby("scenario"):  # scenario names e2a_mu<val>
        a = g[g.method == "C3"].sort_values("seed")
        b = g[g.method == "C2-S"].sort_values("seed")
        e2a_out[float(mu.split("mu")[1])] = dict(dpos=paired(a.pos_err, b.pos_err),
                           slip_c3=float(a.slip_int.mean()), slip_c2s=float(b.slip_int.mean()))
    S["e2a"] = e2a_out

    # ---------- E2b aggressive ----------
    e2b = df[df.tag == "e2b"]
    a = e2b[e2b.method == "C3"].sort_values("seed")
    b = e2b[e2b.method == "C2-S"].sort_values("seed")
    S["e2b"] = {k: paired(a[k], b[k]) for k in CORE}
    S["e2b_pos_by_method"] = {m: float(e2b[e2b.method == m].pos_err.mean())
                              for m in MAIN_METHODS}

    # ---------- E3 byte budget ----------
    e3 = df[df.tag == "e3"]
    main_n = main_df[main_df.scenario == "normal"]
    b_frozen = main_n[main_n.method == "C2-S"].sort_values("seed")
    b_slow = e3[(e3.method == "C2-S") & (e3.scenario == "normal")].sort_values("seed")
    c3_frozen = main_n[main_n.method == "C3"].sort_values("seed")
    c3_slow_n = e3[(e3.method == "C3") & (e3.scenario == "normal")].sort_values("seed")
    c3_slow_j = e3[(e3.method == "C3") & (e3.scenario == "high_jitter")].sort_values("seed")
    c3_frozen_j = main_df[(main_df.method == "C3") & (main_df.scenario == "high_jitter")].sort_values("seed")
    gap_frozen = paired(c3_frozen.pos_err, b_frozen.pos_err)["mean"]
    gap_slow = paired(c3_frozen.pos_err, b_slow.pos_err)["mean"]
    S["e3"] = dict(
        c2s_frozen=float(b_frozen.pos_err.mean()), c2s_28ms=float(b_slow.pos_err.mean()),
        c2s_relax_effect=paired(b_slow.pos_err, b_frozen.pos_err)["mean"],
        gap_frozen=gap_frozen, gap_byte_aligned=gap_slow,
        gap_shrink_frac=float(1 - gap_slow / gap_frozen),
        c3_tv20_normal=paired(c3_slow_n.pos_err, c3_frozen.pos_err)["mean"],
        c3_tv20_highjitter=paired(c3_slow_j.pos_err, c3_frozen_j.pos_err)["mean"],
    )

    # ---------- E5 feasible ----------
    e5 = df[df.tag == "e5"]
    t6b = {}
    for m in MAIN_METHODS:
        g = e5[(e5.method == m) & (e5.scenario == "normal_feasible")]
        t6b[m] = {k: dict(mean=float(g[k].mean()), hw=tci(g[k])[1]) for k in CORE}
    S["table6b"] = t6b
    e5_out = {}
    for sc in SCEN_ORDER:
        a = e5[(e5.method == "C3") & (e5.scenario == sc + "_feasible")].sort_values("seed")
        b = e5[(e5.method == "C2-S") & (e5.scenario == sc + "_feasible")].sort_values("seed")
        e5_out[sc] = dict(dpos=paired(a.pos_err, b.pos_err),
                          dsync=paired(a.sync_rmse, b.sync_rmse),
                          limit=float(a.limit_rate.mean()))
    S["e5"] = e5_out

    # ---------- E7 grid ----------
    e7 = df[df.tag == "e7"]
    grid = {}
    for (sc), g in e7.groupby("scenario"):
        a = g[g.method == "C3"].sort_values("seed")
        b = g[g.method == "C2-S"].sort_values("seed")
        grid[sc] = paired(a.pos_err, b.pos_err)["mean"]
    grid = {k: grid[k] for k in sorted(grid, key=lambda s: (float(s.split("_m")[1].split("_")[0]),
                                                            float(s.split("_j")[1].split("_")[0]),
                                                            float(s.split("_k")[1])))}
    S["e7"] = dict(values=grid,
                   n=int(len(grid)),
                   n_negative=int(sum(v < 0 for v in grid.values())),
                   vmin=float(min(grid.values())), vmax=float(max(grid.values())))

    # ---------- E9 ablations ----------
    e9 = df[df.tag == "e9"]
    base_c3 = {}; base_c2s = {}
    for sc in ("normal", "high_jitter"):
        base_c3[sc] = main_df[(main_df.method == "C3") & (main_df.scenario == sc)].sort_values("seed")
        base_c2s[sc] = main_df[(main_df.method == "C2-S") & (main_df.scenario == sc)].sort_values("seed")
    feas = _scen_fix(e5, "normal")  # feasible-normal
    base_c3["e5_feasible"] = e5[(e5.method == "C3") & (e5.scenario == "normal_feasible")].sort_values("seed")
    base_c2s["e5_feasible"] = e5[(e5.method == "C2-S") & (e5.scenario == "normal_feasible")].sort_values("seed")
    e9_out = {}
    for m in ("C3-nores", "C3-noext", "C3-nogate", "C3-nogain"):
        e9_out[m] = {}
        for sc in ("normal", "high_jitter", "e5_feasible"):
            g = e9[(e9.method == m) & (e9.scenario == sc)].sort_values("seed")
            e9_out[m][sc] = dict(
                pos=float(g.pos_err.mean()), sync=float(g.sync_rmse.mean()),
                vs_c2s={k: paired(g[k], base_c2s[sc][k]) for k in ("pos_err", "sync_rmse")},
                vs_c3={k: paired(g[k], base_c3[sc][k]) for k in ("pos_err", "sync_rmse")},
            )
    S["e9"] = e9_out

    # ---------- E10 aggressiveness sweep ----------
    e10 = df[df.tag == "e10"]
    levels = sorted(e10.scenario.unique())
    e10_out = []
    for sc in levels:
        a = e10[(e10.method == "C3") & (e10.scenario == sc)].sort_values("seed")
        b = e10[(e10.method == "C2-S") & (e10.scenario == sc)].sort_values("seed")
        e10_out.append(dict(level=float(sc.split("rz")[1]), dpos=paired(a.pos_err, b.pos_err),
                            dsync=paired(a.sync_rmse, b.sync_rmse),
                            pos_c3=float(a.pos_err.mean()), pos_c2s=float(b.pos_err.mean())))
    S["e10"] = e10_out

    # ---------- E11 realistic bus ----------
    e11 = df[df.tag == "e11"]
    e11_out = {}
    for sc in ("normal_rbus", "high_jitter_rbus", "packet_loss_5pct_rbus"):
        row = {}
        for m in MAIN_METHODS:
            g = e11[(e11.method == m) & (e11.scenario == sc)]
            row[m] = dict(pos=float(g.pos_err.mean()), sync=float(g.sync_rmse.mean()),
                          queue=float(g.queue_mean.mean()), busy=float(g.busy_ratio.mean()))
        a = e11[(e11.method == "C3") & (e11.scenario == sc)].sort_values("seed")
        b = e11[(e11.method == "C2-S") & (e11.scenario == sc)].sort_values("seed")
        row["C3-C2S"] = {k: paired(a[k], b[k]) for k in ("pos_err", "sync_rmse")}
        # frozen-model counterpart
        base = sc.replace("_rbus", "")
        af = main_df[(main_df.method == "C3") & (main_df.scenario == base)].sort_values("seed")
        bf = main_df[(main_df.method == "C2-S") & (main_df.scenario == base)].sort_values("seed")
        row["frozen_gap_pos"] = paired(af.pos_err, bf.pos_err)["mean"]
        row["frozen_gap_sync"] = paired(af.sync_rmse, bf.sync_rmse)["mean"]
        row["frozen_busy"] = dict(
            dual=float(main_df[(main_df.method == "C3") & (main_df.scenario == base)].busy_ratio.mean()),
            c2s=float(main_df[(main_df.method == "C2-S") & (main_df.scenario == base)].busy_ratio.mean()),
            dual_q=float(main_df[(main_df.method == "C3") & (main_df.scenario == base)].queue_mean.mean()),
            c2s_q=float(main_df[(main_df.method == "C2-S") & (main_df.scenario == base)].queue_mean.mean()))
        e11_out[sc] = row
    S["e11"] = e11_out

    # ---------- A.2 refined injection ----------
    a2 = df[df.tag == "a2"]
    a2_out = {}
    for m in MAIN_METHODS:
        g = a2[(a2.method == m)].sort_values("seed")
        b = main_df[(main_df.method == m) & (main_df.scenario == "normal")].sort_values("seed")
        pr = paired(g.pos_err, b.pos_err)
        a2_out[m] = dict(base=float(b.pos_err.mean()), inj=float(g.pos_err.mean()),
                         delta=pr["mean"], delta_pct=float(pr["mean"] / b.pos_err.mean() * 100))
    S["a2"] = a2_out

    # ---------- E6 per-channel age ----------
    e6 = {}
    for m in ("C3", "C2-S"):
        for sc in ("normal", "high_jitter"):
            g = main_df[(main_df.method == m) & (main_df.scenario == sc)]
            e6[f"{m}|{sc}"] = dict(age_vel=float(g.age_vel_mean.mean()),
                                   age_pos=float(g.age_pos_mean.mean()))
    S["e6"] = e6

    # ---------- A.3 differential drive ----------
    a3 = {}
    for m, g in ddd.groupby("method"):
        a3[m] = dict(pos=float(g.pos_err.mean()), pos_sd=float(g.pos_err.std(ddof=1)),
                     sync=float(g.sync_rmse.mean()))
    a3["C3-C2S"] = paired(ddd[ddd.method == "C3"].sort_values("seed").pos_err,
                          ddd[ddd.method == "C2-S"].sort_values("seed").pos_err)
    S["a3"] = a3

    with open(os.path.join(OUT, "analysis_summary.json"), "w", encoding="utf-8") as f:
        json.dump(S, f, indent=1, default=float)
    print(json.dumps({k: (v if not isinstance(v, dict) else list(v)[:6]) for k, v in S.items()},
                     indent=1, default=str)[:3000])
    print("saved analysis_summary.json")


def _scen_fix(e5, name):
    return e5[(e5.scenario == name)]


if __name__ == "__main__":
    main()
