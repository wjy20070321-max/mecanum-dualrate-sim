"""make_figures.py — v9 publication figures (Figs 2-14)."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
S = json.load(open(os.path.join(OUT, "analysis_summary.json")))
df = pd.read_csv(os.path.join(OUT, "campaign_results.csv"))
main_df = df[df.tag == "main"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.dpi": 300, "savefig.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
})
C_DUAL = "#1f77b4"; C_C3 = "#d62728"; C_C2S = "#7f7f7f"; C_C0 = "#2ca02c"

def paired_stat(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    hw = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return d.mean(), hw


METHODS = ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N"]
MCOL = {"C0": C_C0, "C1": "#9467bd", "C2": "#1f77b4", "C2-S": C_C2S,
        "C2-A": "#8c564b", "C3": C_C3, "C3-N": "#e377c2"}



def g(method, scenario, tag="main"):
    m = df[(df.tag == tag) & (df.method == method) & (df.scenario == scenario)]
    return m.sort_values("seed")


def ci(x):
    x = np.asarray(x, float); n = len(x)
    return x.mean(), stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)


# ---------- Fig 2: multi-objective trade-off (normal) ----------
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for m in METHODS:
    d = g(m, "normal")
    px, phw = ci(d.pos_err); sy, shw = ci(d.sync_rmse)
    ax.errorbar(px, sy, xerr=phw, yerr=shw, fmt="o", color=MCOL[m],
                label=m, ms=5, capsize=2, lw=1)
ax.set_xlabel("Terminal common-task position error (m)")
ax.set_ylabel("Normalized synchronization RMSE")
ax.legend(ncol=2, loc="upper left", framealpha=0.9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_tradeoff.png")); plt.close(fig)

# ---------- Fig 3: paired C3-baseline diffs (normal) ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0))
base = g("C3", "normal")
labels, means, hws = [], [], []
for m in ["C0", "C1", "C2", "C2-S", "C2-A", "C3-N"]:
    d = g(m, "normal")
    pr = paired_stat(base.pos_err.values, d.pos_err.values)
    labels.append(m); means.append(pr[0]); hws.append(pr[1])
ax.bar(labels, means, yerr=hws, capsize=3, color="#1f77b4", alpha=0.85)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("Paired position difference\nC3$-$baseline (m)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_paired_diffs.png")); plt.close(fig)

# ---------- Fig 4: position errors across scenarios ----------
SC = ["normal", "low_friction", "high_mass", "high_jitter", "packet_loss_5pct", "blackout_300ms"]
SCL = ["normal", "low_fric.\u2020", "high_mass", "high_jitter", "loss_5%", "blackout"]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
W = 0.11
for i, m in enumerate(METHODS):
    xs, ys, es = [], [], []
    for j, sc in enumerate(SC):
        mu, hw = ci(g(m, sc).pos_err)
        xs.append(j + (i - 3) * W); ys.append(mu); es.append(hw)
    ax.errorbar(xs, ys, yerr=es, fmt="o", ms=3.5, capsize=1.5, lw=1, color=MCOL[m], label=m)
ax.set_xticks(range(6)); ax.set_xticklabels(SCL)
ax.set_ylabel("Terminal position error (m)")
ax.legend(ncol=4, loc="lower left", fontsize=7)
ax.text(0.99, 0.02, "\u2020 consistency-control scenario", transform=ax.transAxes,
        ha="right", fontsize=7, style="italic")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_scenarios.png")); plt.close(fig)

# ---------- Fig 5: trajectories ----------
T = np.load(os.path.join(OUT, "trajectories_normal.npy"), allow_pickle=True)
nu, p_req = None, None
from mecanum_sim_v9 import Params, TrajectoryCfg, make_traj_tables
_, p_req = make_traj_tables(Params(), TrajectoryCfg(), 1e-3)
fig, ax = plt.subplots(figsize=(4.2, 3.8))
ax.plot(p_req[:13001, 0], p_req[:13001, 1], "k--", lw=1.2, label="task request")
for i, (m, c) in enumerate([("C0", C_C0), ("C2-S", C_C2S), ("C3", C_C3)]):
    tr = T[i]
    ax.plot(tr[:, 1], tr[:, 2], color=c, lw=1.1, label=m)
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
ax.legend(); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_trajectories.png")); plt.close(fig)

# ---------- Fig 6: communication metrics ----------
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.7))
x = np.arange(6)
for k, (metric, lab) in enumerate([("queue_mean", "Mean queueing delay (ms)"),
                                   ("busy_ratio", "Bus-busy ratio"),
                                   ("age_vel_mean", "Velocity-channel age (ms)")]):
    ax = axs[k]
    for i, m in enumerate(["C3", "C2-S"]):
        ys = [g(m, sc)[metric].mean() for sc in SC]
        ax.bar(x + (i - 0.5) * 0.38, ys, 0.38, label=m, color=[C_C3, C_C2S][i], alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(SCL, rotation=45, ha="right", fontsize=6.5)
    ax.set_ylabel(lab)
axs[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_comm.png")); plt.close(fig)

# ---------- Fig 7: gain sensitivity ----------
gs = pd.read_csv(os.path.join(OUT, "gain_sweep.csv"))
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
for k, (metric, lab) in enumerate([("pos_err", "Position error (m)"),
                                   ("sync_rmse", "Synchronization RMSE")]):
    ax = axs[k]
    gr = gs.groupby("Kr")
    mu = gr[metric].mean(); hw = gr[metric].apply(lambda v: ci(v)[1])
    ax.errorbar(mu.index, mu.values, yerr=hw.values, fmt="o-", color=C_C3, capsize=2, lw=1)
    ax.set_xlabel("Residual gain $K_r$"); ax.set_ylabel(lab)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_gain.png")); plt.close(fig)

# ---------- Fig 8: Pareto incl. ablation variants ----------
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for m in METHODS:
    d = g(m, "normal")
    ax.errorbar(d.pos_err.mean(), d.sync_rmse.mean(),
                xerr=ci(d.pos_err)[1], yerr=ci(d.sync_rmse)[1],
                fmt="o", color=MCOL[m], ms=5, capsize=2)
ABL = {"C3-nores": "s", "C3-noext": "^", "C3-nogate": "v", "C3-nogain": "D"}
for m, mk in ABL.items():
    d = g(m, "normal", tag="e9")
    ax.errorbar(d.pos_err.mean(), d.sync_rmse.mean(),
                xerr=ci(d.pos_err)[1], yerr=ci(d.sync_rmse)[1],
                fmt=mk, color="#ff7f0e", ms=5, capsize=2, label=m)
ax.annotate("", xy=(1.839, 0.1856), xytext=(1.793, 0.1895),
            arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
ax.set_xlabel("Terminal position error (m)"); ax.set_ylabel("Synchronization RMSE")
ax.legend(fontsize=7, ncol=2, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig8_pareto.png")); plt.close(fig)

# ---------- Fig 9: E1 + E2a ----------
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
ax = axs[0]
dts = [1.0, 0.5, 0.25]
dev = [abs(S["e1_paired_diff"][str(d)]["pos_err"] - S["e1_paired_diff"]["0.25"]["pos_err"])
       for d in ["1.0", "0.5"]]
dev = [S["e1_paired_diff"]["0.25"]["pos_err"] - S["e1_paired_diff"][str(d)]["pos_err"] for d in dts]
devs = [abs(v) for v in dev]
ax.semilogy(dts, devs, "o-", color=C_C3)
for d, v in zip(dts, devs):
    if v <= 0:
        continue
    mant = v * 1e5
    ax.annotate("%.1f×10⁻⁵" % mant, (d, v),
                textcoords="offset points", xytext=(6, 4), fontsize=7)
ax.set_xlabel("Integration step $\\Delta t$ (ms)")
ax.set_ylabel("|Paired C3$-$C2-S $\\Delta$pos deviation\nfrom $\\Delta t$=0.25 ms reference| (m)")
ax = axs[1]
mus = sorted(S["e2a"].keys())
dp = [S["e2a"][str(mu)]["dpos"]["mean"] for mu in mus]
lo = [S["e2a"][str(mu)]["dpos"]["lo"] for mu in mus]
hi = [S["e2a"][str(mu)]["dpos"]["hi"] for mu in mus]
ax.fill_between(mus, lo, hi, alpha=0.3, color=C_C3)
ax.plot(mus, dp, "o-", color=C_C3)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Friction coefficient $\\mu$"); ax.set_ylabel("C3$-$C2-S $\\Delta$pos (m)")
ax.set_ylim(-0.06, 0.01)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig9_e1_e2a.png")); plt.close(fig)

# ---------- Fig 10: E2b sign reversal ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0))
metrics = ["pos_err", "head_err", "sync_rmse", "track_rmse"]
lab = ["Pos. (m)", "Head. (rad)", "Sync", "Track (rpm)"]
xn = np.arange(4)
nm = [S["table7"]["normal"][k]["mean"] for k in metrics]
nh = [S["table7"]["normal"][k]["hw"] for k in metrics]
ag = [S["e2b"][k]["mean"] for k in metrics]
ah = [S["e2b"][k]["hw"] for k in metrics]
ax.bar(xn - 0.19, nm, 0.38, yerr=nh, capsize=2, label="nominal mix", color=C_C2S, alpha=0.9)
ax.bar(xn + 0.19, ag, 0.38, yerr=ah, capsize=2, label="aggressive mix", color=C_C3, alpha=0.9)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(xn); ax.set_xticklabels(lab)
ax.set_ylabel("Paired C3$-$C2-S difference")
ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig10_e2b.png")); plt.close(fig)

# ---------- Fig 11: E7 grid heatmap ----------
gr = S["e7"]["values"]
masses = [12.0, 18.0, 24.0]; Ji = [0.008, 0.018, 0.03]; ks = [25.0, 38.0, 60.0]
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.5), sharey=True)
vmin, vmax = S["e7"]["vmin"] * 1e3, S["e7"]["vmax"] * 1e3
for mi, mass in enumerate(masses):
    M = np.zeros((3, 3))
    for i, j in enumerate(Ji):
        for k, kk in enumerate(ks):
            M[i, k] = gr[f"e7_m{mass}_j{j}_k{kk}"] * 1e3
    ax = axs[mi]
    im = ax.imshow(M, cmap="Blues", vmin=vmin, vmax=0, aspect="auto")
    for i in range(3):
        for k in range(3):
            ax.text(k, i, f"{M[i,k]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(3)); ax.set_xticklabels(ks)
    ax.set_xlabel("$k_s$ (N s/m)")
    ax.set_title(f"m = {mass} kg", fontsize=8.5)
axs[0].set_yticks(range(3)); axs[0].set_yticklabels(Ji)
axs[0].set_ylabel("$J_i$ (kg m$^2$)")
fig.colorbar(im, ax=axs, label="C3$-$C2-S $\\Delta$pos (mm)", shrink=0.9)
fig.savefig(os.path.join(OUT, "fig11_e7_grid.png"), bbox_inches="tight"); plt.close(fig)

# ---------- Fig 12: E9 ablations ----------
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
abls = ["C3-nores", "C3-noext", "C3-nogate", "C3-nogain"]
scn = [("normal", "normal"), ("high_jitter", "high-jitter"), ("e5_feasible", "feasible")]
x = np.arange(3); W = 0.2
for ai, abl in enumerate(abls):
    dp = [S["e9"][abl][sc]["vs_c3"]["pos_err"]["mean"] for sc, _ in scn]
    dh = [S["e9"][abl][sc]["vs_c3"]["pos_err"]["hw"] for sc, _ in scn]
    axs[0].bar(x + (ai - 1.5) * W, dp, W, yerr=dh, capsize=1.5, label=abl, alpha=0.9)
    ds = [S["e9"][abl][sc]["vs_c3"]["sync_rmse"]["mean"] for sc, _ in scn]
    dsh = [S["e9"][abl][sc]["vs_c3"]["sync_rmse"]["hw"] for sc, _ in scn]
    axs[1].bar(x + (ai - 1.5) * W, ds, W, yerr=dsh, capsize=1.5, alpha=0.9)
for ax, lab in zip(axs, ["Paired $\\Delta$pos vs. C3 (m)",
                          "Paired $\\Delta$sync vs. C3"]):
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in scn])
    ax.set_ylabel(lab); ax.axhline(0, color="k", lw=0.8)
axs[0].legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig12_ablation.png")); plt.close(fig)

# ---------- Fig 13: E10 sweep ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0))
lv = [e["level"] for e in S["e10"]]
dp = [e["dpos"]["mean"] for e in S["e10"]]
lo = [e["dpos"]["lo"] for e in S["e10"]]
hi = [e["dpos"]["hi"] for e in S["e10"]]
ds = [e["dsync"]["mean"] for e in S["e10"]]
ax.fill_between(lv, lo, hi, alpha=0.3, color=C_C3)
ax.plot(lv, dp, "o-", color=C_C3, label="paired $\\Delta$pos (m)")
ax.axhline(0, color="k", lw=0.8)
ax2 = ax.twinx()
ax2.plot(lv, ds, "s--", color=C_C2S, label="paired $\\Delta$sync")
ax2.axhline(0, color="k", lw=0.5, alpha=0.5)
ax.set_xlabel("Mixed-segment yaw-rate demand $r_z$ (rad/s)")
ax.set_ylabel("C3$-$C2-S paired $\\Delta$pos (m)", color=C_C3)
ax2.set_ylabel("C3$-$C2-S paired $\\Delta$sync", color=C_C2S)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig13_e10_sweep.png")); plt.close(fig)

# ---------- Fig 14: E11 realistic bus ----------
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
ax = axs[0]
scn = ["normal", "high_jitter", "packet_loss_5pct"]
lab = ["normal", "high-jitter", "loss 5%"]
x = np.arange(3); wd = 0.2
fr_d = [S["e11"][s + "_rbus"]["frozen_busy"]["dual"] for s in scn]
fr_q = [S["e11"][s + "_rbus"]["frozen_busy"]["c2s"] for s in scn]
ax.bar(x - 1.5 * wd, fr_d, wd, label="dual-rate / frozen", color="#aec7e8")
ax.bar(x - 0.5 * wd, [S["e11"][s + "_rbus"]["C3"]["busy"] for s in scn], wd,
       label="dual-rate / realistic", color=C_DUAL)
ax.bar(x + 0.5 * wd, fr_q, wd, label="C2-S / frozen", color="#c7c7c7")
ax.bar(x + 1.5 * wd, [S["e11"][s + "_rbus"]["C2-S"]["busy"] for s in scn], wd,
       label="C2-S / realistic", color=C_C2S)
ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_ylabel("Bus-busy ratio")
ax.set_ylim(0, 1.55)
ax.legend(fontsize=6, ncol=2, loc="upper center", framealpha=0.95)
ax = axs[1]
gp_fr = [S["e11"][s + "_rbus"]["frozen_gap_pos"] for s in scn]
gp_rb = [S["e11"][s + "_rbus"]["C3-C2S"]["pos_err"]["mean"] for s in scn]
ax.bar(x - 0.19, gp_fr, 0.38, label="frozen bus model", color="#aec7e8")
ax.bar(x + 0.19, gp_rb, 0.38, label="realistic bus model", color=C_DUAL)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(lab)
ax.set_ylabel("C3$-$C2-S paired $\\Delta$pos (m)")
ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig14_e11_bus.png")); plt.close(fig)

print("figures done")

