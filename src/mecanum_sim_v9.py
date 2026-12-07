"""
mecanum_sim_v9.py — Faithful re-implementation of the frozen mecanum dual-rate
synchronization simulation model, built strictly from the published specification
(the documented model specification: frozen parameters, factor matrix, and main loop).

Optional extensions (all behind explicit flags/options):
  - C3 single-mechanism ablation variants: C3-nores / C3-noext / C3-nogate / C3-nogain
  - realistic-bus mode (additional delay and lost frames occupy bus time)
  - trajectory family parameterized by peak linear acceleration (acceleration sweep)
  - refined common-mode encoder-offset injection (+0.5 rpm / 100 ms)
  - optional independent per-wheel PID baseline (appendix only)

Units: SI internally (rad/s, m, N, N*m); controller math in rpm where the
specification does (165 rpm limit, 0.1 rpm quantization, Kr rpm/rev).

All stochastic streams are keyed by trial seed; plant heterogeneity and noise
are shared across methods under the same seed (paired design).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RPM = 60.0 / (2.0 * math.pi)      # rad/s -> rpm
RPM2RAD = 1.0 / RPM

# ----------------------------------------------------------------------
# Frozen parameters
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Params:
    dt: float = 1e-3              # integration step (s)
    Tc: float = 10e-3             # control period (s)
    T: float = 15.0               # task duration (s)
    T_eval: float = 13.0          # primary endpoint instant (s)

    Rw: float = 0.050             # wheel radius (m)
    l: float = 0.320              # half-length + half-width (m)
    m: float = 18.0               # mass (kg)
    Iz: float = 1.10              # yaw inertia (kg m^2)
    Ji: float = 0.018             # wheel inertia (kg m^2)
    b: float = 0.0025             # wheel viscous friction (N m s/rad)
    Komega: float = 0.090         # drive gain (N m per rad/s)
    tau_max: float = 1.80         # drive torque limit (N m)
    dx: float = 5.0               # x damping (N s/m)
    dy: float = 7.0               # y damping (N s/m)
    dpsi: float = 0.35            # yaw damping (N m s)
    Ttau: float = 0.018           # drive time constant (s)
    kt: float = 0.12              # torque constant (N m/A)
    ks: float = 38.0              # slip stiffness (N s/m)
    mu: float = 0.65              # friction coefficient

    omega_nom_max: float = 165.0  # nominal speed limit (rpm)

    # sensors (declared simulation settings)
    q_vel: float = 0.1            # velocity quantization (rpm)
    sigma_vel: float = 0.05       # velocity noise (rpm)
    Nenc: float = 4096.0          # counts/rev
    sigma_enc: float = 0.5        # position noise (counts)

    # bus proxy (declared simulation settings)
    Vnom: float = 12.0
    Vmin: float = 10.4
    Rs: float = 0.085             # ohm
    baud_bps: float = 115200.0    # byte rate 14400 B/s
    turnaround: float = 0.6e-3    # fixed turnaround (s)
    delay_max: float = 5.0e-3     # normal additional-delay upper limit (s)
    dtev: float = 0.25e-3         # event granularity (s)

    # frame periods
    Tv: float = 10e-3             # velocity frame period (s)
    Tp: float = 30e-3             # position frame period (s)
    Tf: float = 20e-3             # full-state frame period (C2-S)
    frame_vel: int = 9            # bytes
    frame_pos: int = 11
    frame_full: int = 35

    Tstale: float = 25e-3         # velocity stale threshold; position uses 2x

    # heterogeneity
    f_in_sd: float = 0.08; f_in_lo: float = 0.80; f_in_hi: float = 1.20
    f_trq_sd: float = 0.04; f_trq_lo: float = 0.90; f_trq_hi: float = 1.10
    f_fric_sd: float = 0.06; f_fric_lo: float = 0.85; f_fric_hi: float = 1.15

    # disturbance: 0.38 N m on front-right wheel (wheel 2, 1-based), 9.0-10.5 s
    tauL: float = 0.38
    tauL_w: int = 1               # 0-based index of front-right wheel
    tauL_t0: float = 9.0
    tauL_t1: float = 10.5

    # frozen control gains
    Kc: float = 0.16
    Kd_min: float = 0.05
    Kd_max: float = 0.28
    esyn_norm: float = 0.20
    Kr: float = 4.5               # rpm/rev
    r_l: float = 0.015            # rev
    r_h: float = 0.080            # rev
    w_sync: float = 0.65
    w_pos: float = 0.35

    extrap_acc_clip: float = 900.0   # rpm/s
    active_thresh: float = 4.0       # rpm

    # PID baseline (appendix only)
    pid_kp: float = 0.15
    pid_ki: float = 0.50
    pid_kd: float = 0.005


H_MAT = np.array([[1.0, -1.0, -1.0],
                  [1.0,  1.0,  1.0],
                  [1.0,  1.0, -1.0],
                  [1.0, -1.0,  1.0]])

# ----------------------------------------------------------------------
# Trajectory family, parameterized by peak linear acceleration
# ----------------------------------------------------------------------

SEGMENTS = [
    (0.0,  1.0,  0.00, 0.00, 0.00),
    (1.0,  3.0,  0.45, 0.00, 0.00),
    (3.0,  5.0,  0.00, 0.35, 0.00),
    (5.0,  7.0,  0.00, 0.00, 0.90),
    (7.0,  13.0, 0.55, 0.35, 0.65),
    (13.0, 15.0, 0.00, 0.00, 0.00),
]


@dataclass(frozen=True)
class TrajectoryCfg:
    accel_target: float = 0.60    # unused with step transitions (kept for API compat)
    vel_scale: float = 1.0        # scales segment velocity amplitudes (E5)
    mix7: tuple | None = None     # overrides the 7-13 s mixed segment (vx, vy, rz)


def _traj_ramps(cfg: TrajectoryCfg):
    """Segment transitions are step changes of the velocity request (no ramps):
    the declared segment velocities switch instantaneously at segment
    boundaries and the closed-loop drive dynamics realizes the acceleration.
    cfg.accel_target is retained for API compatibility but unused."""
    return []

def make_traj_tables(p: Params, cfg: TrajectoryCfg, dt: float):
    """nu_req on a dt grid; p_req = pure-kinematic integration of the request."""
    n = int(round(p.T / dt)) + 1
    nu = np.zeros((n, 3))
    segs = list(SEGMENTS)
    if cfg.mix7 is not None:
        segs[4] = (7.0, 13.0, *cfg.mix7)
    for (t0, t1, vx, vy, rz) in segs:
        i0, i1 = int(round(t0 / dt)), min(int(round(t1 / dt)) + 1, n)
        vx, vy, rz = vx * cfg.vel_scale, vy * cfg.vel_scale, rz * cfg.vel_scale
        nu[i0:i1, 0] = vx
        nu[i0:i1, 1] = vy
        nu[i0:i1, 2] = rz
    for (t0, t1, v_from, v_to) in _traj_ramps(cfg):
        i0, i1 = int(round(t0 / dt)), min(int(round(t1 / dt)) + 1, n)
        if i1 <= i0:
            continue
        s = np.linspace(0.0, 1.0, i1 - i0)
        s = 0.5 * (1.0 - np.cos(math.pi * s))
        nu[i0:i1] = (1 - s)[:, None] * v_from[None, :] + s[:, None] * v_to[None, :]
    psi_req = np.cumsum(nu[:, 2]) * dt
    c, s = np.cos(psi_req), np.sin(psi_req)
    x = np.cumsum(nu[:, 0] * c - nu[:, 1] * s) * dt
    y = np.cumsum(nu[:, 0] * s + nu[:, 1] * c) * dt
    p_req = np.stack([x, y, psi_req], axis=1)
    return nu, p_req


def peak_accel(nu: np.ndarray, dt: float) -> float:
    lin = np.hypot(np.gradient(nu[:, 0], dt), np.gradient(nu[:, 1], dt))
    return float(lin.max())


# ----------------------------------------------------------------------
# Communication bus
# ----------------------------------------------------------------------

class Bus:
    """Serialized two-wheel bus with FIFO service; realistic mode optional."""

    def __init__(self, p: Params, realistic: bool):
        self.p = p
        self.realistic = realistic
        self.busy_until = 0.0
        self.queue_delays = []
        self.busy_time = 0.0
        self.buffer = 25e-3     # finite buffer backlog limit (realistic mode)
        self.dropped = 0

    def submit(self, t: float, nbytes: int, lost: bool, delay: float):
        """Returns arrival time, or None if the frame never arrives."""
        p = self.p
        service = nbytes / p.baud_bps + p.turnaround
        start = max(t, self.busy_until)
        self.queue_delays.append(start - t)
        if self.realistic:
            if start - t > self.buffer:   # finite buffer: frame dropped
                self.dropped += 1
                return None
            if lost:
                # lost frame occupies one service slot (retransmission proxy)
                self.busy_until = start + service
                self.busy_time += service
                return None
            completion = start + service + delay   # delay occupies the bus
            self.busy_until = completion
            self.busy_time += service + delay
            return completion
        self.busy_time += service
        completion = start + service
        self.busy_until = completion
        if lost:
            return None
        return completion + delay                  # delay after service, off-bus


# ----------------------------------------------------------------------
# Scenarios and methods
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Scenario:
    name: str = "normal"
    mu: float | None = None
    mass: float | None = None
    Iz: float | None = None
    delay_max: float | None = None
    loss_p: float = 0.0
    blackout: tuple | None = None
    realistic_bus: bool = False
    traj: TrajectoryCfg = field(default_factory=TrajectoryCfg)
    inject: tuple | None = None      # (amp_rpm, t0, t1) common-mode encoder offset


SCENARIOS = {
    "normal":            Scenario("normal"),
    "low_friction":      Scenario("low_friction", mu=0.35),
    "high_mass":         Scenario("high_mass", mass=24.0, Iz=1.5),
    "high_jitter":       Scenario("high_jitter", delay_max=15e-3),
    "packet_loss_5pct":  Scenario("packet_loss_5pct", loss_p=0.05),
    "blackout_300ms":    Scenario("blackout_300ms", blackout=(9.4, 9.7)),
}

TIMESTAMP_METHODS = ("C2", "C2-S", "C3", "C3-N")
C3_FAMILY = ("C3", "C3-N", "C3-nores", "C3-noext", "C3-nogate", "C3-nogain")


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _trunc_norm(rng, sd, lo, hi, n=4):
    x = rng.normal(1.0, sd, n)
    for _ in range(50):
        m = (x < lo) | (x > hi)
        if not m.any():
            break
        x[m] = rng.normal(1.0, sd, int(m.sum()))
    return np.clip(x, lo, hi)


def run_trial(method: str, scen: Scenario, seed: int, p: Params = Params(),
              record_traj: bool = False, dt_override: float | None = None,
              debug: list | None = None):
    dt = dt_override if dt_override is not None else p.dt
    mu = p.mu if scen.mu is None else scen.mu
    mass = p.m if scen.mass is None else scen.mass
    Iz = p.Iz if scen.Iz is None else scen.Iz
    delay_max = p.delay_max if scen.delay_max is None else scen.delay_max
    realistic = scen.realistic_bus

    nu, p_req = make_traj_tables(p, scen.traj, dt)
    n_steps = int(round(p.T / dt))
    n_ctrl = int(round(p.T / p.Tc))
    ctrl_every = int(round(p.Tc / dt))

    rng_plant = np.random.default_rng(seed)
    rng_meas = np.random.default_rng(seed + 10_000)
    rng_comm = np.random.default_rng(seed + 20_000)

    f_in = _trunc_norm(rng_plant, p.f_in_sd, p.f_in_lo, p.f_in_hi)
    f_trq = _trunc_norm(rng_plant, p.f_trq_sd, p.f_trq_lo, p.f_trq_hi)
    f_fric = _trunc_norm(rng_plant, p.f_fric_sd, p.f_fric_lo, p.f_fric_hi)

    Ji = p.Ji * f_in
    N = mass * 9.81 / 4.0
    mu_i = mu * f_fric

    omega = np.zeros(4)      # wheel speed (rad/s)
    tau = np.zeros(4)        # drive torque (N m)
    vnu = np.zeros(3)        # body velocity
    pose = np.zeros(3)       # world pose
    theta = np.zeros(4)      # wheel angle (rad, true)
    theta_nom = np.zeros(4)  # nominal reference wheel angle (rev)

    vel_s = [None] * 4       # latest arrived velocity sample (t, rpm)
    pos_s = [None] * 4       # latest arrived position sample (t, rev, vel_rpm)
    busA = Bus(p, realistic)
    busB = Bus(p, realistic)
    buses = (busA, busB)
    pending = []
    prev_vel = [(None, 0.0)] * 4

    sync_sq, track_sq, n_act = 0.0, 0.0, 0
    orig_err_sum, orig_err_n = 0.0, 0
    limit_cnt = 0
    slip_int = 0.0
    effort = 0.0
    ibus_sum = 0.0
    age_vel, age_pos = [], []
    stale_cnt = 0
    traj_rec = []
    pos_err = head_err = float("nan")

    # timestamp/processing configuration per method (with ablations)
    if method in ("C0", "C1", "C2-A"):
        cap, extrap, gate = math.inf, False, False
    elif method == "C3-noext":
        cap, extrap, gate = p.Tstale, False, True
    elif method == "C3-nogate":
        cap, extrap, gate = math.inf, True, False
    else:
        cap, extrap, gate = p.Tstale, True, True

    w_star = np.zeros(4)          # ZOH command (rad/s)
    omega_meas = np.zeros(4)      # drive-local encoder (rad/s), updated per control step
    pid_eint = np.zeros(4)
    pid_eprev = np.zeros(4)

    dual_rate = method != "C2-S"  # C2-S is the full-state single-rate package

    def sample_and_send(t):
        if scen.inject is not None:
            amp, t0, t1 = scen.inject
            off = amp if (t0 <= t < t1) else 0.0
        else:
            off = 0.0
        vel_meas = np.round(omega * RPM / p.q_vel) * p.q_vel \
            + rng_meas.normal(0.0, p.sigma_vel, 4) + off
        pos_meas = np.round(theta / (2 * math.pi) * p.Nenc
                            + rng_meas.normal(0.0, p.sigma_enc, 4)) / p.Nenc
        in_bo = scen.blackout is not None and scen.blackout[0] <= t < scen.blackout[1]

        def send(w, nbytes, kind, payload):
            lost = rng_comm.random() < scen.loss_p
            d = rng_comm.integers(0, int(delay_max / p.dtev) + 1) * p.dtev
            arr = buses[w // 2].submit(t, nbytes, lost or in_bo, float(d))
            if arr is not None:
                pending.append((arr, w, kind, payload))

        # half-period offset sampling instants; frame events on the 1 ms grid
        tv_phase = abs(t - 0.5 * p.Tv - round((t - 0.5 * p.Tv) / p.Tv) * p.Tv)
        tp_phase = abs(t - 0.5 * p.Tp - round((t - 0.5 * p.Tp) / p.Tp) * p.Tp)
        tf_phase = abs(t - 0.5 * p.Tf - round((t - 0.5 * p.Tf) / p.Tf) * p.Tf)
        if dual_rate and tv_phase < dt / 2:
            for w in range(4):
                send(w, p.frame_vel, "vel", (t, vel_meas[w]))
        if dual_rate and tp_phase < dt / 2:
            for w in range(4):
                send(w, p.frame_pos, "pos", (t, pos_meas[w], vel_meas[w]))
        if (not dual_rate) and tf_phase < dt / 2:
            for w in range(4):
                send(w, p.frame_full, "full", (t, vel_meas[w], pos_meas[w]))

    def collect(t):
        if not pending:
            return
        arrived = [pk for pk in pending if pk[0] <= t + 1e-12]
        for _, w, kind, payload in arrived:
            ts = payload[0]
            if kind in ("vel", "full"):
                prev_vel[w] = (vel_s[w][0] if vel_s[w] else ts - p.Tv,
                               vel_s[w][1] if vel_s[w] else payload[1])
                vel_s[w] = (ts, payload[1])
            if kind in ("pos", "full"):
                pos_s[w] = payload
        if arrived:
            pending[:] = [pk for pk in pending if pk[0] > t + 1e-12]

    def feedback(w, t):
        """(v_hat_rpm, v_ok, v_age, th_hat_rev, p_ok, p_age)."""
        vs = vel_s[w]
        if vs is None:
            v_hat, v_ok, v_age = 0.0, False, float("inf")
        else:
            v_age = t - vs[0]
            v_ok = v_age <= cap
            v_hat = vs[1]
            if extrap and v_ok:
                pt, pv = prev_vel[w]
                if vs[0] - pt > 1e-9:
                    a = (vs[1] - pv) / (vs[0] - pt)
                    a = _clip(a, -p.extrap_acc_clip, p.extrap_acc_clip)
                    v_hat = vs[1] + a * v_age
        ps = pos_s[w]
        if ps is None:
            th_hat, p_ok, p_age = 0.0, False, float("inf")
        else:
            p_age = t - ps[0]
            p_ok = p_age <= 2 * cap
            th_hat = ps[1]
            if extrap and p_ok:
                th_hat = ps[1] + (ps[2] / 60.0) * p_age   # rpm -> rev/s * s
        return v_hat, v_ok, v_age, th_hat, p_ok, p_age

    h = H_MAT.copy()
    h[:, 2] *= p.l

    for k in range(n_steps + 1):
        t = k * dt

        if dual_rate:
            if tv_phase_happens(t, p, dt) or tp_phase_happens(t, p, dt):
                sample_and_send(t)
        else:
            if tf_phase_happens(t, p, dt):
                sample_and_send(t)
        collect(t)

        if k % ctrl_every == 0:
            i_tc = min(int(round(t / dt)), n_steps)
            vreq = nu[i_tc]

            ibus = float(np.abs(tau).sum()) / p.kt
            vbus = max(p.Vmin, p.Vnom - p.Rs * ibus)
            L = p.omega_nom_max * (vbus / p.Vnom)   # rpm

            wreq = (h @ vreq) / p.Rw * RPM          # rpm
            snom = min(1.0, L / max(np.abs(wreq).max(), 1e-9))
            wnom = snom * wreq

            A = [w for w in range(4) if abs(wnom[w]) >= p.active_thresh]
            fb = [feedback(w, t) for w in range(4)]

            if method == "PID":
                for w in range(4):
                    v_hat = fb[w][0]
                    e = wnom[w] - v_hat
                    pid_eint[w] += e * p.Tc
                    dedt = (e - pid_eprev[w]) / p.Tc
                    pid_eprev[w] = e
                    z_w = wnom[w] + p.pid_kp * e + p.pid_ki * pid_eint[w] + p.pid_kd * dedt
                    w_star[w] = z_w * RPM2RAD
                limit_active = (snom < 1.0 - 1e-12) or (np.abs(w_star).max() > L * RPM2RAD + 1e-9)
                s2 = min(1.0, L / max(np.abs(w_star).max() / RPM2RAD, 1e-9))
                w_star *= s2
                limit_cnt += int(limit_active)
                effort += float(np.abs(w_star).mean())
                if t <= p.T_eval + 1e-9 and A:
                    rho_bar = float(np.mean([fb[w][0] / wnom[w] for w in A]))
                    for w in A:
                        sync_sq += (rho_bar - fb[w][0] / wnom[w]) ** 2
                        track_sq += (wnom[w] - omega[w] * RPM) ** 2
                        n_act += 1
            else:
                if A:
                    rho_bar = float(np.mean([fb[w][0] / wnom[w] for w in A]))
                else:
                    rho_bar = 1.0

                z = np.zeros(4)
                for w in range(4):
                    v_hat, v_ok, v_age, th_hat, p_ok, p_age = fb[w]
                    esyn = (rho_bar - v_hat / wnom[w]) if w in A else 0.0
                    if method == "C0":
                        c = 0.0
                    elif method == "C1":
                        c = math.copysign(1.0, wnom[w]) * p.Kc * abs(wnom[w]) * esyn
                    elif method in ("C2", "C2-S", "C2-A"):
                        Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * _clip(abs(esyn) / p.esyn_norm, 0, 1)
                        c = math.copysign(1.0, wnom[w]) * Ki * abs(wnom[w]) * esyn
                    else:  # C3 family
                        epos = theta_nom[w] - th_hat
                        q = _clip((abs(epos) - p.r_l) / (p.r_h - p.r_l), 0, 1)
                        if method == "C3-nores":
                            g = _clip(abs(esyn) / p.esyn_norm, 0, 1)
                            Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * _clip(abs(esyn) / p.esyn_norm, 0, 1)
                            c = g * math.copysign(1.0, wnom[w]) * Ki * abs(wnom[w]) * esyn
                        elif method == "C3-nogain":
                            g = _clip(p.w_sync * abs(esyn) / p.esyn_norm + p.w_pos * q, 0, 1)
                            c = g * (math.copysign(1.0, wnom[w]) * p.Kc * abs(wnom[w]) * esyn
                                     + p.Kr * epos)
                        else:  # C3, C3-N, C3-noext, C3-nogate
                            g = _clip(p.w_sync * abs(esyn) / p.esyn_norm + p.w_pos * q, 0, 1)
                            Ki = p.Kd_min + (p.Kd_max - p.Kd_min) * _clip(abs(esyn) / p.esyn_norm, 0, 1)
                            c = g * (math.copysign(1.0, wnom[w]) * Ki * abs(wnom[w]) * esyn
                                     + p.Kr * epos)
                        if gate and not (v_ok and p_ok):
                            c = 0.0
                    z[w] = wnom[w] + c

                if method == "C3-N":
                    limit_active = (snom < 1.0 - 1e-12) or (np.abs(z).max() > L + 1e-9)
                    z = np.clip(z, -L, L)
                else:
                    limit_active = (snom < 1.0 - 1e-12) or (np.abs(z).max() > L + 1e-9)
                    z *= min(1.0, L / max(np.abs(z).max(), 1e-9))
                limit_cnt += int(limit_active)
                w_star = z * RPM2RAD
                effort += float(np.abs(w_star).mean())

                if t <= p.T_eval + 1e-9 and A:
                    for w in A:
                        orig_err_sum += abs(wreq[w] - omega[w] * RPM)
                        orig_err_n += 1
                        sync_sq += (rho_bar - fb[w][0] / wnom[w]) ** 2
                        track_sq += (wnom[w] - omega[w] * RPM) ** 2
                        n_act += 1
                    if debug is not None:
                        debug.append((t, rho_bar, snom, L,
                                      *[fb[w][0] / wnom[w] if w in A else 0.0 for w in range(4)],
                                      *[omega[w] * RPM for w in range(4)],
                                      *[wnom[w] for w in range(4)]))
                    if method in TIMESTAMP_METHODS or method in C3_FAMILY:
                        for w in range(4):
                            _, v_ok, v_age, _, _, p_age = fb[w]
                            age_vel.append(min(v_age, 4 * p.Tstale))
                            age_pos.append(min(p_age, 8 * p.Tstale))
                            if v_age > p.Tstale:
                                stale_cnt += 1

            theta_nom += wnom / 60.0 * p.Tc     # rev
            # drive-local encoder sample (quantized + noise + injection), held ZOH
            if scen.inject is not None:
                amp, t0, t1 = scen.inject
                off = amp if (t0 <= t < t1) else 0.0
            else:
                off = 0.0
            omega_meas = (np.round(omega * RPM / p.q_vel) * p.q_vel
                          + rng_meas.normal(0.0, p.sigma_vel, 4) + off) * RPM2RAD

        # ---- continuous dynamics (explicit Euler) ----
        ibus = float(np.abs(tau).sum()) / p.kt

        tau_cmd = np.clip(p.Komega * f_trq * (w_star - omega_meas), -p.tau_max, p.tau_max)
        tau += (tau_cmd - tau) / p.Ttau * dt
        tau = np.clip(tau, -p.tau_max, p.tau_max)

        tauL = np.zeros(4)
        if p.tauL_t0 <= t < p.tauL_t1:
            tauL[p.tauL_w] = p.tauL if omega[p.tauL_w] >= 0 else -p.tauL

        wheel_lin = h @ vnu
        vslip = p.Rw * omega - wheel_lin
        F = np.clip(p.ks * vslip, -mu_i * N, mu_i * N)
        body = h.T @ F
        dvx = (body[0] + mass * vnu[1] * vnu[2] - p.dx * vnu[0]) / mass
        dvy = (body[1] - mass * vnu[0] * vnu[2] - p.dy * vnu[1]) / mass
        drz = (body[2] - p.dpsi * vnu[2]) / Iz
        vnu = vnu + dt * np.array([dvx, dvy, drz])

        omega = omega + dt * (tau - p.b * omega - p.Rw * F - tauL) / Ji
        theta = theta + dt * omega
        pose[0] += dt * (vnu[0] * math.cos(pose[2]) - vnu[1] * math.sin(pose[2]))
        pose[1] += dt * (vnu[0] * math.sin(pose[2]) + vnu[1] * math.cos(pose[2]))
        pose[2] += dt * vnu[2]
        slip_int += dt * float(np.abs(vslip).sum())
        ibus_sum += ibus * dt

        if record_traj and k % 10 == 0:
            traj_rec.append((t, *pose.copy(), *vnu.copy()))

        if k == int(round(p.T_eval / dt)):
            i_eval = k
            pos_err = float(math.hypot(pose[0] - p_req[i_eval, 0],
                                       pose[1] - p_req[i_eval, 1]))
            head_err = float(abs(pose[2] - p_req[i_eval, 2]))

    sync_rmse = math.sqrt(sync_sq / n_act) if n_act else 0.0
    track_rmse = math.sqrt(track_sq / n_act) if n_act else 0.0
    res = dict(
        method=method, scenario=scen.name, seed=seed,
        pos_err=pos_err, head_err=head_err,
        sync_rmse=sync_rmse, track_rmse=track_rmse,
        orig_task_err=orig_err_sum / max(orig_err_n, 1),
        limit_rate=limit_cnt / n_ctrl,
        slip_int=slip_int, ctrl_effort=effort / n_ctrl,
        ibus_mean=ibus_sum / p.T,
        age_vel_mean=float(np.mean(age_vel)) * 1e3 if age_vel else float("nan"),
        age_pos_mean=float(np.mean(age_pos)) * 1e3 if age_pos else float("nan"),
        stale_ratio=stale_cnt / max(len(age_vel), 1),
        queue_mean=float(np.mean(buses[0].queue_delays + buses[1].queue_delays)) * 1e3,
        busy_ratio=float((buses[0].busy_time + buses[1].busy_time) / (2 * p.T)),
    )
    if record_traj:
        res["traj"] = np.array(traj_rec)
    return res


def tv_phase_happens(t, p, dt):
    return abs(t - 0.5 * p.Tv - round((t - 0.5 * p.Tv) / p.Tv) * p.Tv) < dt / 2


def tp_phase_happens(t, p, dt):
    return abs(t - 0.5 * p.Tp - round((t - 0.5 * p.Tp) / p.Tp) * p.Tp) < dt / 2


def tf_phase_happens(t, p, dt):
    return abs(t - 0.5 * p.Tf - round((t - 0.5 * p.Tf) / p.Tf) * p.Tf) < dt / 2
