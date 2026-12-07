"""
diff_drive_sim.py — Reduced-order reproducibility probe on a two-wheel
differential-drive platform (Appendix A.3).

Simplified kinematic model: v = (wr + wl) R / 2, wz = (wr - wl) R / (2 L),
L = 0.25 m, R = 0.05 m, with wheel-inertia dynamics, per-wheel heterogeneity
and common-proportional-scaling speed limiting. NO communication bus, NO
encoder quantization, NO friction clipping (declared scope of the probe).

Same seven controller packages adapted to two wheels + independent PID,
same paired-statistics protocol. Reference: circle of radius 1.0 m, 10 s
period, 15 s duration (3 laps, evaluated at 13 s like the Mecanum task).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RPM = 60.0 / (2.0 * math.pi)


@dataclass(frozen=True)
class DDParams:
    dt: float = 1e-3
    Tc: float = 10e-3
    T: float = 15.0
    T_eval: float = 13.0
    R: float = 0.05
    L: float = 0.25
    m: float = 6.0
    Iz: float = 0.12
    Ji: float = 0.006
    b: float = 0.0015
    Komega: float = 0.05
    tau_max: float = 1.2
    omega_max: float = 120.0        # rpm
    active_thresh: float = 4.0
    Kc: float = 0.16
    Kd_min: float = 0.05
    Kd_max: float = 0.28
    esyn_norm: float = 0.20
    Kr: float = 4.5
    r_l: float = 0.015
    r_h: float = 0.080
    w_sync: float = 0.65
    w_pos: float = 0.35
    pid_kp: float = 0.15
    pid_ki: float = 0.5
    pid_kd: float = 0.005


def ref_traj(p: DDParams, dt: float):
    """Circle radius 1.0 m, period 16 s: v = 2*pi/16, wz = 2*pi/16 (feasible regime)."""
    n = int(round(p.T / dt)) + 1
    t = np.arange(n) * dt
    v = np.where(t <= 1.0, 2 * math.pi / 16 * np.clip(t, 0, 1), 2 * math.pi / 16)
    wz = 2 * math.pi / 16
    psi_req = np.cumsum(np.where(t <= 1.0, wz * np.clip(t, 0, 1) / np.maximum(t, 1e-9) * t, wz * t))
    # simple: body-frame request; world-frame reference via unicycle integration
    x = np.zeros(n); y = np.zeros(n); psi = np.zeros(n)
    for k in range(1, n):
        psi[k] = psi[k - 1] + wz * dt * (t[k] <= 1.0 and t[k - 1] / 1.0 or 1.0)
        x[k] = x[k - 1] + v[k] * math.cos(psi[k]) * dt
        y[k] = y[k - 1] + v[k] * math.sin(psi[k]) * dt
    return v, wz, x, y, psi


def run_dd_trial(method: str, seed: int, p: DDParams = DDParams()):
    dt = p.dt
    n_steps = int(round(p.T / dt))
    ctrl_every = int(round(p.Tc / dt))
    rng = np.random.default_rng(seed)

    f_in = np.clip(rng.normal(1, 0.08, 2), 0.8, 1.2)
    f_trq = np.clip(rng.normal(1, 0.04, 2), 0.9, 1.1)
    Ji = p.Ji * f_in

    v_ref, wz_ref, x_ref, y_ref, psi_ref = ref_traj(p, dt)

    omega = np.zeros(2)      # rad/s
    tau = np.zeros(2)
    v = 0.0
    wz = 0.0
    x = y = psi = 0.0
    theta = np.zeros(2)      # wheel angle (rev, true)
    theta_nom = np.zeros(2)  # nominal reference wheel angle (rev)

    def wheel_ref(tt):
        k = min(int(round(tt / dt)), n_steps)
        vx, w = v_ref[k], wz_ref
        wr = (vx + p.L * w) / p.R * RPM   # right wheel rpm
        wl = (vx - p.L * w) / p.R * RPM   # left wheel rpm
        return np.array([wl, wr])         # [left, right]

    sync_sq = track_sq = n_act = 0
    pos_err = 0.0
    w_star = np.zeros(2)
    pid_eint = np.zeros(2); pid_eprev = np.zeros(2)

    for k in range(n_steps + 1):
        t = k * dt
        if k % ctrl_every == 0:
            wnom = wheel_ref(t)
            snom = min(1.0, p.omega_max / max(np.abs(wnom).max(), 1e-9))
            wnom = snom * wnom
            A = [w for w in range(2) if abs(wnom[w]) >= p.active_thresh]
            # noiseless feedback (reduced-order probe: no comms/quantization)
            rho_bar = float(np.mean([omega[w] * RPM / wnom[w] for w in A])) if A else 1.0
            z = np.zeros(2)
            for w in range(2):
                esyn = (rho_bar - omega[w] * RPM / wnom[w]) if w in A else 0.0
                if method == "C0":
                    c = 0.0
                elif method == "C1":
                    c = math.copysign(1.0, wnom[w]) * p.Kc * abs(wnom[w]) * esyn
                elif method in ("C2", "C2-S", "C2-A"):
                    Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * min(abs(esyn) / p.esyn_norm, 1.0)
                    c = math.copysign(1.0, wnom[w]) * Ki * abs(wnom[w]) * esyn
                elif method == "PID":
                    e = wnom[w] - omega[w] * RPM
                    pid_eint[w] += e * p.Tc
                    dedt = (e - pid_eprev[w]) / p.Tc
                    pid_eprev[w] = e
                    c = p.pid_kp * e + p.pid_ki * pid_eint[w] + p.pid_kd * dedt
                else:  # C3, C3-N
                    epos = theta_nom[w] - theta[w] / (2 * math.pi)
                    q = min(max((abs(epos) - p.r_l) / (p.r_h - p.r_l), 0), 1)
                    g = min(p.w_sync * abs(esyn) / p.esyn_norm + p.w_pos * q, 1.0)
                    Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * min(abs(esyn) / p.esyn_norm, 1.0)
                    c = g * (math.copysign(1.0, wnom[w]) * Ki * abs(wnom[w]) * esyn + p.Kr * epos)
                z[w] = wnom[w] + c
            if method == "C3-N":
                z = np.clip(z, -p.omega_max, p.omega_max)
            else:
                z *= min(1.0, p.omega_max / max(np.abs(z).max(), 1e-9))
            w_star = z * 2 * math.pi / 60.0
            theta_nom += wnom / 60.0 * p.Tc
            if t <= p.T_eval + 1e-9:
                for w in A:
                    sync_sq += (rho_bar - omega[w] * RPM / wnom[w]) ** 2
                    track_sq += (wnom[w] - omega[w] * RPM) ** 2
                    n_act += 1

        tau_cmd = np.clip(p.Komega * f_trq * (w_star - omega), -p.tau_max, p.tau_max)
        tau += (tau_cmd - tau) / 0.018 * dt
        tau = np.clip(tau, -p.tau_max, p.tau_max)
        # differential drive: per-wheel longitudinal traction
        Fw = 6.0 * (p.R * omega - v)         # per-wheel force (N), shape (2,)
        omega += dt * (tau - p.b * omega - p.R * Fw) / Ji
        v += dt * (Fw.sum() / p.m)
        # kinematic yaw from differential wheel speed (reduced-order probe)
        wz = (p.R * (omega[1] - omega[0]) / (2 * p.L))
        psi += wz * dt
        x += float(v) * math.cos(psi) * dt
        y += float(v) * math.sin(psi) * dt
        theta += dt * omega
        if k == int(round(p.T_eval / dt)):
            pos_err = math.hypot(x - x_ref[k], y - y_ref[k])

    return dict(method=method, seed=seed, pos_err=pos_err,
                sync_rmse=math.sqrt(sync_sq / n_act) if n_act else 0.0,
                track_rmse=math.sqrt(track_sq / n_act) if n_act else 0.0)


if __name__ == "__main__":
    out = []
    for m in ["C0", "C1", "C2", "C2-S", "C2-A", "C3", "C3-N", "PID"]:
        for s in range(101, 121):
            out.append(run_dd_trial(m, s))
    import csv, os
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    with open(os.path.join(outdir, "diff_drive_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "seed", "pos_err", "sync_rmse", "track_rmse"])
        w.writeheader(); w.writerows(out)
    print("diff-drive done:", len(out), "trials")
