"""Propellant-optimal, pose-replanned docking with a spinning/tumbling Endurance.

Planner structure follows Starek, Schmerling, Maher, Barbee & Pavone, "Fast,
Safe, and Propellant-Efficient Spacecraft Planning under Clohessy-Wiltshire-Hill
Dynamics" (arXiv:1601.00042):

  * Dynamics: CWH equations in the Endurance-centred LVLH frame (paper Eq. 2-5).
  * Cost: L1 norm of the control (paper Sec. II.A). Because the Ranger's
    thrusters are FIXED, axis-aligned pairs, the minimum-effort allocation LP
    (paper Eq. 7) reduces exactly to the L1 norm of the body-frame command, so
    we use p = 1 in the body frame. That is true propellant, not a proxy, and
    it turns every subproblem into a linear program (scipy HiGHS).
  * Global plan: FMT* (paper Alg. 1) over 6-D state samples connected by the
    2-impulse CWH steering solution with a 1-D duration search (Eq. 14), with
    collision checks against a spherical keep-out zone (KOZ) around the
    Endurance and edge-endpoint Delta-v merging (Sec. V, technique 1).
  * Smoothing: Eq. 17 with burn times fixed, then Alg. 2's bisection on alpha
    toward the unconstrained optimum while staying collision-free.
  * Execution: receding-horizon re-solve at a fixed sampling rate. Each re-plan
    reads the Endurance pose, predicts its torque-free motion over the horizon,
    and solves a finite-thrust fuel-optimal LP: |a_axis| <= a_max = 0.1 m/s^2
    per body axis, the KOZ convexified to half-spaces about the previous plan
    (the previous plan stays feasible, so the homotopy found by FMT* is kept),
    an approach-corridor cone for the final approach, and a terminal state that
    meets the moving docking port.

Mission phases: TRANSFER (random rest start -> staging point on the
Endurance's angular-momentum axis), SPINUP (hold station while matching the
Endurance's spin by yawing about the Ranger's vertical axis), FINAL (corridor
approach to the port, Ranger flat with its dorsal collar toward the hub), DOCKED.

The Endurance's pose and angular velocity are assumed known to the Ranger
(no sensing). Attitude is controlled separately (ideal torques), as in the
paper, which also leaves attitude to its own controller.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation as Rot

from docking_control import SceneInfo, _free

B6 = np.vstack([np.zeros((3, 3)), np.eye(3)])


# ============================================================================
# CWH dynamics and frames
# ============================================================================
def cwh_A(n: float) -> np.ndarray:
    """Paper Eq. (3): x radial, y in-track, z cross-track."""
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    A[3, 0], A[3, 4] = 3 * n * n, 2 * n
    A[4, 3] = -2 * n
    A[5, 2] = -n * n
    return A


class CWH:
    def __init__(self, n: float):
        self.n = n
        self.A = cwh_A(n)
        self._stm, self._zoh = {}, {}

    def stm(self, T: float) -> np.ndarray:
        key = round(T, 6)
        if key not in self._stm:
            self._stm[key] = expm(self.A * T)
        return self._stm[key]

    def zoh(self, dt: float):
        """Exact discretization for piecewise-constant acceleration."""
        key = round(dt, 6)
        if key not in self._zoh:
            M = np.zeros((9, 9))
            M[:6, :6], M[:6, 6:] = self.A, B6
            E = expm(M * dt)
            self._zoh[key] = (E[:6, :6], E[:6, 6:])
        return self._zoh[key]


class Frame:
    """World (mjorbit's ECI-parallel, chief-centred frame) <-> LVLH.

    MuJoCo backend: no orbit -> n = 0 and LVLH = world, CWH = double integrator.
    """

    def __init__(self, R_eci=None, V_eci=None):
        if R_eci is None:
            self.n, self.C = 0.0, np.eye(3)
            return
        R, V = np.asarray(R_eci, float), np.asarray(V_eci, float)
        h = np.cross(R, V)
        x = R / np.linalg.norm(R)
        z = h / np.linalg.norm(h)
        self.C = np.vstack([x, np.cross(z, x), z])          # rows: LVLH axes in world
        self.n = float(np.linalg.norm(h) / np.dot(R, R))    # rad/s (km units cancel)

    def C_at(self, tau: float) -> np.ndarray:
        """world -> LVLH rotation tau seconds from now (LVLH turns at +n about z)."""
        c, s = np.cos(self.n * tau), np.sin(self.n * tau)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ self.C

    def to_lvlh(self, p_w, v_w, tau=0.0):
        C = self.C_at(tau)
        r = C @ p_w
        return np.r_[r, C @ v_w - np.cross([0, 0, self.n], r)]

    def to_world(self, x_l, tau=0.0):
        C = self.C_at(tau)
        r, v = x_l[:3], x_l[3:]
        return C.T @ r, C.T @ (v + np.cross([0, 0, self.n], r))


# ============================================================================
# Torque-free prediction of the target
# ============================================================================
def propagate_attitude(R0, w0_body, I, T, dt=0.25):
    """Euler's equations + rotation kinematics (RK4). Returns times, R list, w_body list."""
    Iinv = np.linalg.inv(I)
    n = max(1, int(np.ceil(T / dt)))
    dt = T / n
    q = Rot.from_matrix(R0)
    w = np.array(w0_body, float)
    ts, Rs, ws = [0.0], [R0], [w.copy()]

    def wdot(w):
        return Iinv @ (-np.cross(w, I @ w))

    for i in range(n):
        k1 = wdot(w)
        k2 = wdot(w + 0.5 * dt * k1)
        k3 = wdot(w + 0.5 * dt * k2)
        k4 = wdot(w + dt * k3)
        w_new = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q = q * Rot.from_rotvec(0.5 * dt * (w + w_new))     # body-frame increment
        w = w_new
        ts.append((i + 1) * dt)
        Rs.append(q.as_matrix())
        ws.append(w.copy())
    return np.array(ts), Rs, ws


class TargetPrediction:
    """Endurance motion relative to its own CoM (world axes), from the current pose."""

    def __init__(self, info: SceneInfo, RE, wEb, horizon):
        E, Rg = info.endurance, info.ranger
        self.ts, Rs, ws = propagate_attitude(RE, wEb, E.inertia, max(horizon, 1.0))
        self.Rs, self.ws = Rs, ws
        self.r_port_b = E.port_pos - E.com
        self.port_R_E, self.port_R_R = E.port_R, Rg.port_R
        self.r_rport_b = Rg.port_pos - Rg.com
        H = RE @ (E.inertia @ wEb)
        self.H_dir = H / max(np.linalg.norm(H), 1e-12)

    def at(self, tau):
        i = int(np.clip(np.searchsorted(self.ts, tau), 0, len(self.ts) - 1))
        R, wb = self.Rs[i], self.ws[i]
        w = R @ wb
        P = R @ self.r_port_b                       # port position rel. Endurance CoM
        vP = np.cross(w, P)
        R_pE = R @ self.port_R_E
        R_R = R_pE @ self.port_R_R.T                # Ranger attitude when synced
        o = R_R @ self.r_rport_b                    # Ranger port offset from its CoM
        return dict(P=P, vP=vP, w=w, n_port=R_pE[:, 2], o=o, R_R=R_R)


# ============================================================================
# Paper Alg. 1: FMT* with 2-impulse CWH steering
# ============================================================================
@dataclass
class FMTResult:
    ok: bool
    samples: np.ndarray = None
    path: list = field(default_factory=list)      # sample indices
    burn_times: np.ndarray = None                 # relative to plan start
    burns: np.ndarray = None                      # (N,3) LVLH Delta-v, edges merged
    T_total: float = 0.0
    cost: float = np.inf


def fmt_star(cwh: CWH, x_init, x_goal, koz_R, rng, n_samples=300, k_nn=20,
             T_grid=np.arange(10.0, 161.0, 10.0), dv_max=1.0, v_sample=0.4, w_time=0.002,
             r_max=None):
    """Asymptotically-optimal batch planner (paper Alg. 1), k-nearest variant.

    Edge cost = ||dv1||_2 + ||dv2||_2 (paper Eq. 15) + w_time * T (a mild duration
    penalty standing in for the paper's plan-duration bound).
    """
    r_max = r_max or 1.25 * max(np.linalg.norm(x_init[:3]), np.linalg.norm(x_goal[:3])) + 20
    S = []
    while len(S) < n_samples:
        p = rng.uniform(-r_max, r_max, 3)
        if koz_R + 3 < np.linalg.norm(p) < r_max:
            v = rng.normal(size=3)
            v *= v_sample * rng.uniform() ** (1 / 3) / np.linalg.norm(v)
            S.append(np.r_[p, v])
    X = np.vstack([x_init, np.array(S), x_goal])
    N = len(X)

    Jbest = np.full((N, N), np.inf)
    Tbest = np.zeros((N, N))
    DV = np.zeros((N, N, 6))
    for T in T_grid:
        Phi = cwh.stm(T)
        Pinv = np.linalg.inv(np.hstack([Phi @ B6, B6]))
        D = X[None, :, :] - (X @ Phi.T)[:, None, :]          # [i, j] = x_j - Phi x_i
        dV = D @ Pinv.T
        J = np.linalg.norm(dV[..., :3], axis=-1) + np.linalg.norm(dV[..., 3:], axis=-1) + w_time * T
        J[np.abs(dV).max(-1) > dv_max] = np.inf
        better = J < Jbest
        Jbest[better], Tbest[better] = J[better], T
        DV[better] = dV[better]
    np.fill_diagonal(Jbest, np.inf)

    taus = np.linspace(0, 1, 13)[1:-1]

    def collision_free(i, j):
        T = Tbest[i, j]
        x0 = X[i] + B6 @ DV[i, j, :3]
        for s in taus:
            p = (cwh.stm(T * s) @ x0)[:3]
            r = np.linalg.norm(p)
            if r < koz_R or r > 1.6 * r_max:
                return False
        return True

    nn_out = np.argsort(Jbest, axis=1)[:, :k_nn]
    nn_in = np.argsort(Jbest, axis=0)[:k_nn, :].T
    cost = np.full(N, np.inf)
    cost[0] = 0
    parent = -np.ones(N, int)
    V_open, V_unvisited = {0}, set(range(1, N))
    z, goal = 0, N - 1
    while z != goal:
        new_open = set()
        for x in nn_out[z]:
            if x not in V_unvisited or not np.isfinite(Jbest[z, x]):
                continue
            Y = [y for y in nn_in[x] if y in V_open and np.isfinite(Jbest[y, x])]
            if not Y:
                continue
            y = min(Y, key=lambda y: cost[y] + Jbest[y, x])
            if collision_free(y, x):
                cost[x], parent[x] = cost[y] + Jbest[y, x], y
                new_open.add(x)
                V_unvisited.discard(x)
        V_open.discard(z)
        V_open |= new_open
        if not V_open:
            return FMTResult(False, samples=X)
        z = min(V_open, key=lambda i: cost[i])

    path = [goal]
    while path[-1] != 0:
        path.append(parent[path[-1]])
    path = path[::-1]
    # impulses at node times, merging incoming dv2 with outgoing dv1 (paper Sec. V)
    times, burns, t = [0.0], [DV[path[0], path[1], :3].copy()], 0.0
    for a, b, c in zip(path[:-1], path[1:], path[2:] + [None]):
        t += Tbest[a, b]
        dv = DV[a, b, 3:].copy()
        if c is not None:
            dv += DV[b, c, :3]
        times.append(t)
        burns.append(dv)
    return FMTResult(True, X, path, np.array(times), np.array(burns), t, cost[goal])


def impulsive_positions(cwh: CWH, x0, burn_times, burns, query):
    """Positions (LVLH) of an impulsive trajectory at query times."""
    out = []
    for tq in query:
        x, t = x0.copy(), 0.0
        for tb, dv in zip(burn_times, burns):
            if tb > tq:
                break
            x = cwh.stm(tb - t) @ x
            x[3:] += dv
            t = tb
        out.append((cwh.stm(tq - t) @ x)[:3])
    return np.array(out)


# ============================================================================
# Paper Eq. 17 (as an LP for fixed thrusters) + Alg. 2 smoothing
# ============================================================================
def smooth(cwh: CWH, x_init, x_goal, fmt: FMTResult, G, dv_max, koz_R, tol=1e-3):
    """G: 3x3 map from body-axis Delta-v to LVLH Delta-v (fixed thrusters)."""
    tf, taus, M = fmt.T_total, fmt.burn_times, len(fmt.burn_times)
    Phiv = np.hstack([cwh.stm(tf - tb) @ B6 @ G for tb in taus])     # 6 x 3M
    rhs = x_goal - cwh.stm(tf) @ x_init
    # variables: dv_body = p - m, p, m >= 0 ; min sum(p + m)
    c = np.ones(6 * M)
    A_eq = np.hstack([Phiv, -Phiv])
    res = linprog(c, A_eq=A_eq, b_eq=rhs, bounds=[(0, dv_max)] * (6 * M), method="highs")
    if res.status != 0:
        return fmt.burns, 0.0
    dvb = res.x[:3 * M] - res.x[3 * M:]
    burns_dag = (G @ dvb.reshape(M, 3).T).T
    query = np.linspace(0, tf, 400)

    def safe(burns):
        r = np.linalg.norm(impulsive_positions(cwh, x_init, taus, burns, query), axis=1)
        return np.all(r >= koz_R)

    best, alpha, lo, hi = fmt.burns, 1.0, 0.0, 1.0
    while True:
        cand = (1 - alpha) * fmt.burns + alpha * burns_dag
        if safe(cand):
            lo, best = alpha, cand
        else:
            hi = alpha
        if hi - lo < tol or lo == 1.0:
            break
        alpha = 0.5 * (lo + hi)
    return best, lo


# ============================================================================
# Receding-horizon finite-thrust fuel-optimal LP
# ============================================================================
@dataclass
class LPProblem:
    x0: np.ndarray            # LVLH state now
    dts: np.ndarray           # knot durations
    G: list                   # per-knot 3x3: command frame -> LVLH acceleration
    x_goal: np.ndarray        # LVLH terminal state
    a_max: float
    koz_normals: list = None  # per-knot unit vectors (LVLH) or None
    koz_R: float = 0.0
    corridor: list = None     # per-knot (P, n, e1, e2, o) in LVLH
    tan_cone: float = 0.0
    r0: float = 0.5
    lateral_l1: tuple = ()    # two command axes normal to the spin axis: |u_i|+|u_j| <= a_max (holds at any spin angle)
    w_term: float = 1e3
    w_con: float = 1e3


def solve_lp(cwh: CWH, pb: LPProblem):
    N = len(pb.dts)
    # condensed prediction: x_k = Fx[k] x0 + Fu[k] u   (u stacked, 3N)
    Fx, Fu = [np.eye(6)], [np.zeros((6, 3 * N))]
    for k in range(N):
        Ad, Bd = cwh.zoh(pb.dts[k])
        Fx.append(Ad @ Fx[-1])
        nxt = Ad @ Fu[-1]
        nxt[:, 3 * k:3 * k + 3] += Bd @ pb.G[k]
        Fu.append(nxt)
    nu = 3 * N
    n_con = 0
    rows, rhs = [], []

    def add(row_u, b):  # row_u . u <= b (+ slack)
        rows.append(row_u)
        rhs.append(b)

    if pb.koz_normals is not None:
        for k in range(1, N + 1):
            nk = pb.koz_normals[k - 1]
            # -n.(p_k) <= -R
            add(-nk @ Fu[k][:3], -pb.koz_R + nk @ (Fx[k][:3] @ pb.x0))
    if pb.corridor is not None:
        for k in range(1, N + 1):
            P, n, e1, e2, o = pb.corridor[k - 1]
            pu, p0 = Fu[k][:3], Fx[k][:3] @ pb.x0 + o - P        # q_k - P = pu u + p0
            for e in (e1, -e1, e2, -e2):                          # e.d - tan*n.d <= r0
                row = (e - pb.tan_cone * n)
                add(row @ pu, pb.r0 - row @ p0)
            add(-n @ pu, n @ p0)                                  # stay on the approach side
    n_con = len(rows)

    # variables: [u+ (nu), u- (nu), s_term+ (6), s_term- (6), s_con (n_con)]
    nv = 2 * nu + 12 + n_con
    c = np.zeros(nv)
    dt_rep = np.repeat(pb.dts, 3)
    c[:nu], c[nu:2 * nu] = dt_rep, dt_rep
    c[2 * nu:2 * nu + 12] = pb.w_term
    c[2 * nu + 12:] = pb.w_con

    A_eq = np.zeros((6, nv))
    A_eq[:, :nu], A_eq[:, nu:2 * nu] = Fu[N], -Fu[N]
    A_eq[:, 2 * nu:2 * nu + 6], A_eq[:, 2 * nu + 6:2 * nu + 12] = -np.eye(6), np.eye(6)
    b_eq = pb.x_goal - Fx[N] @ pb.x0

    A_ub, b_ub = [], []
    for i, (r, b) in enumerate(zip(rows, rhs)):
        row = np.zeros(nv)
        row[:nu], row[nu:2 * nu] = r, -r
        row[2 * nu + 12 + i] = -1.0
        A_ub.append(row)
        b_ub.append(b)
    if pb.lateral_l1:
        for k in range(N):
            row = np.zeros(nv)
            for ax in pb.lateral_l1:
                row[3 * k + ax] = row[nu + 3 * k + ax] = 1.0
            A_ub.append(row)
            b_ub.append(pb.a_max)
    bounds = [(0, pb.a_max)] * (2 * nu) + [(0, None)] * (12 + n_con)
    res = linprog(c, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                  A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    u = (res.x[:nu] - res.x[nu:2 * nu]).reshape(N, 3)
    xs = np.array([Fx[k] @ pb.x0 + Fu[k] @ (res.x[:nu] - res.x[nu:2 * nu]) for k in range(N + 1)])
    return dict(u=u, xs=xs, fuel=float(c[:2 * nu] @ res.x[:2 * nu]),
                term_slack=float(res.x[2 * nu:2 * nu + 12].sum()),
                con_slack=float(res.x[2 * nu + 12:].sum()))


# ============================================================================
# Mission controller
# ============================================================================
class OptimalDockingController:
    TRANSFER, SPINUP, FINAL, DOCKED = "TRANSFER", "SPINUP", "FINAL", "DOCKED"

    def __init__(self, info: SceneInfo, a_max=0.1, replan_hz=1.0, dt_plan=2.0, koz_R=50.0,
                 stage_dist=55.0, T_final=150.0, max_knots=120, n_samples=300, seed=0,
                 corridor_deg=10.0, v_close=0.04, att_wn=1.5, verbose=True, hold_docked=False):
        self.info = info
        self.a_max = min(a_max, float(np.min(info.f_max)) / info.ranger.mass)
        self.T_replan = 1.0 / replan_hz
        self.dt_plan, self.koz_R, self.stage_dist = dt_plan, koz_R, stage_dist
        self.T_final, self.max_knots = T_final, max_knots
        self.n_samples, self.rng = n_samples, np.random.default_rng(seed)
        self.tan_cone, self.v_close = np.tan(np.deg2rad(corridor_deg)), v_close
        self.kp, self.kd = att_wn ** 2, 2 * att_wn
        self.verbose, self.hold_docked, self.dock_offset = verbose, hold_docked, 0.1
        self.phase, self.t_next, self.plan = None, -1.0, None
        self.ref = None           # (abs times, world positions rel. Endurance CoM) for KOZ linearization
        self.log = dict(t=[], phase=[], p_rel=[], u_body=[], sep=[], solve_ms=[], fuel=0.0)
        self.fmt = None

    # -------------------------------------------------------------- helpers
    def _states(self, qpos, qvel):
        E, Rg = self.info.endurance, self.info.ranger
        pE, RE, vE, wE, wEb = _free(qpos, qvel, 0)
        pR, RR, vR, wR, wRb = _free(qpos, qvel, 1)
        cE, cR = pE + RE @ E.com, pR + RR @ Rg.com
        vcE, vcR = vE + np.cross(wE, RE @ E.com), vR + np.cross(wR, RR @ Rg.com)
        PE = pE + RE @ E.port_pos
        PR = pR + RR @ Rg.port_pos
        vPE = vE + np.cross(wE, RE @ E.port_pos)
        vPR = vR + np.cross(wR, RR @ Rg.port_pos)
        RpE, RpR = RE @ E.port_R, RR @ Rg.port_R
        return dict(RE=RE, wEb=wEb, wE=wE, RR=RR, wR=wR, wRb=wRb,
                    p=cR - cE, v=vcR - vcE, sep=np.linalg.norm(PR - PE),
                    v_rel=np.linalg.norm(vPR - vPE), w_rel=np.linalg.norm(wR - wE),
                    att_err=Rot.from_matrix(RpE.T @ RpR).magnitude(), RpE=RpE)

    def latched(self, s):
        return s["sep"] < 0.2 and s["att_err"] < np.deg2rad(5) and s["v_rel"] < 0.1 and s["w_rel"] < 0.05

    def _knots(self, T_go):
        N = int(np.clip(np.ceil(T_go / self.dt_plan), 2, self.max_knots))
        return np.full(N, max(T_go, 2 * 0.5) / N)

    def _ref_normals(self, t, frame, dts):
        taus = np.cumsum(dts)
        normals = []
        for tau in taus:
            if self.ref is None:
                p = self.S
            else:
                ts, ps = self.ref
                i = np.clip(np.searchsorted(ts, t + tau), 0, len(ts) - 1)
                p = ps[i]
            pl = frame.C_at(tau) @ p
            normals.append(pl / max(np.linalg.norm(pl), 1e-9))
        return normals

    def _store_ref(self, t, frame, dts, xs):
        ts = t + np.r_[0, np.cumsum(dts)]
        ps = [frame.C_at(tau).T @ x[:3] for tau, x in zip(ts - t, xs)]
        self.ref = (ts, ps)

    # ------------------------------------------------------------ planning
    def _plan_global(self, s, frame, t):
        """Paper Alg. 1 + Alg. 2 from the current state to the staging point."""
        cwh = CWH(frame.n)
        x0 = frame.to_lvlh(s["p"], s["v"])
        T_guess = 300.0
        xg = frame.to_lvlh(self.S, np.zeros(3), T_guess)
        t0 = time.perf_counter()
        fmt = fmt_star(cwh, x0, xg, self.koz_R, self.rng, n_samples=self.n_samples,
                       dv_max=1.0)
        if not fmt.ok:
            fmt = fmt_star(cwh, x0, xg, self.koz_R, self.rng, n_samples=2 * self.n_samples, dv_max=1.0)
        G = frame.C @ s["RR"]                      # body axes -> LVLH (attitude held)
        alpha = 0.0
        if fmt.ok:
            burns, alpha = smooth(cwh, x0, xg, fmt, G, 1.0, self.koz_R)
            fmt.burns_smooth = burns
            ts = np.linspace(0, fmt.T_total, 200)
            pl = impulsive_positions(cwh, x0, fmt.burn_times, burns, ts)
            self.ref = (t + ts, [frame.C_at(tau).T @ p for tau, p in zip(ts, pl)])
            self.T_arrive = t + max(fmt.T_total, 2.2 * np.sqrt(np.linalg.norm(self.S - s["p"]) / self.a_max))
        else:
            self.T_arrive = t + 400.0
        self.fmt, self.fmt_x0 = fmt, x0
        if self.verbose:
            print(f"[plan] FMT* {'ok' if fmt.ok else 'FAILED'}: {len(fmt.path)} waypoints, "
                  f"impulsive cost {fmt.cost:.2f}, T={fmt.T_total:.0f} s, smoothing alpha={alpha:.2f}, "
                  f"{(time.perf_counter() - t0) * 1e3:.0f} ms; arrival at t={self.T_arrive:.0f} s")

    def _replan(self, s, frame, t, pred):
        cwh = CWH(frame.n)
        x0 = frame.to_lvlh(s["p"], s["v"])
        R_cmd = s["RR"]                                 # command frame = body frame now
        if self.phase in (self.TRANSFER, self.SPINUP):
            T_go = self.T_arrive - t if self.phase == self.TRANSFER else 0.0
            if T_go < 20.0:                             # arrived / holding: moving 20 s horizon
                T_go = 20.0
            dts = self._knots(T_go)
            tau_N = dts.sum()
            pb = LPProblem(x0, dts, [frame.C_at(tau) @ R_cmd for tau in np.r_[0, np.cumsum(dts)[:-1]]],
                           frame.to_lvlh(self.S, np.zeros(3), tau_N), self.a_max,
                           koz_normals=self._ref_normals(t, frame, dts), koz_R=self.koz_R)
        else:  # FINAL: meet the moving port
            T_go = max(self.T_arrive - t, 4.0)
            dts = self._knots(T_go)
            taus = np.cumsum(dts)
            corridor = []
            for tau in taus:
                g = pred.at(tau)
                C = frame.C_at(tau)
                n = C @ self.n_axis
                e1 = np.cross(n, [1.0, 0, 0])
                if np.linalg.norm(e1) < 0.1:
                    e1 = np.cross(n, [0, 1.0, 0])
                e1 /= np.linalg.norm(e1)
                corridor.append((C @ g["P"], n, e1, np.cross(n, e1), C @ g["o"]))
            g = pred.at(taus[-1])
            q_star = g["P"] + self.dock_offset * self.n_axis
            p_star = q_star - g["o"]
            v_star = g["vP"] - self.v_close * self.n_axis - np.cross(g["w"], g["o"])
            pb = LPProblem(x0, dts, [frame.C_at(tau) @ R_cmd for tau in np.r_[0, taus[:-1]]],
                           frame.to_lvlh(p_star, v_star, taus[-1]), self.a_max,
                           corridor=corridor, tan_cone=self.tan_cone, r0=0.5,
                           lateral_l1=tuple(int(i) for i in np.argsort(np.abs(R_cmd.T @ self.n_axis))[:2]))
        t0 = time.perf_counter()
        sol = solve_lp(cwh, pb)
        self.log["solve_ms"].append((time.perf_counter() - t0) * 1e3)
        if sol is None:
            return
        # keep the whole planned sequence; it is played out until the next re-plan
        self.plan = (t, np.r_[0, np.cumsum(dts)], R_cmd, sol["u"])
        self._store_ref(t, frame, dts, sol["xs"])
        self.last_sol = sol

    # --------------------------------------------------------------- step
    def __call__(self, qpos, qvel, t, orbit=None):
        qpos, qvel = np.asarray(qpos), np.asarray(qvel)
        frame = Frame(*orbit) if orbit is not None else Frame()
        s = self._states(qpos, qvel)
        Rg = self.info.ranger
        I = Rg.inertia

        if self.phase is None:   # first call: staging point + global plan
            H = s["RE"] @ (self.info.endurance.inertia @ s["wEb"])
            Hd = H / np.linalg.norm(H)
            self.n_axis = Hd * np.sign(Hd @ s["RpE"][:, 2])         # outward along the approach axis
            self.S = self.stage_dist * self.n_axis
            self.R_hold = s["RpE"] @ Rg.port_R.T                     # nose along the axis, no spin
            self.phase = self.TRANSFER
            self._plan_global(s, frame, t)

        # ---- phase transitions
        if self.phase == self.TRANSFER and t > self.T_arrive - 1 and \
                np.linalg.norm(s["p"] - self.S) < 2.0 and np.linalg.norm(s["v"]) < 0.05:
            self.phase = self.SPINUP
            self.ref = None
            if self.verbose:
                print(f"[t={t:6.1f}] at staging point -> SPINUP")
        if self.phase == self.SPINUP and s["w_rel"] < 0.02 and s["att_err"] < np.deg2rad(2):
            self.phase, self.T_arrive, self.ref = self.FINAL, t + self.T_final, None
            self.t_next = -1
            if self.verbose:
                print(f"[t={t:6.1f}] spin matched -> FINAL approach (arrive t={self.T_arrive:.0f} s)")
        if self.phase == self.FINAL and self.latched(s):
            self.phase = self.DOCKED
            if self.hold_docked:   # no weld (viewer): keep station at the port, co-rotating
                self.dock_offset, self.v_close, self.T_arrive = 0.0, 0.0, t
            if self.verbose:
                print(f"[t={t:6.1f}] latch criteria met -> DOCKED")

        # ---- translation: re-plan at the sampling rate
        if self.phase == self.DOCKED and not self.hold_docked:
            self.plan = None
        elif t >= self.t_next:
            pred = None
            if self.phase in (self.FINAL, self.DOCKED):   # predict the tumbling target from its current pose
                pred = TargetPrediction(self.info, s["RE"], s["wEb"], max(self.T_arrive - t, 4.0) + 5)
            self._replan(s, frame, t, pred)
            self.t_next = t + self.T_replan
        cmd_w = np.zeros(3)
        if self.plan is not None:   # piecewise-constant planned accel, held in inertial axes
            t_p, edges, R_cmd, U = self.plan
            k = min(int(np.searchsorted(edges, t - t_p, side="right")) - 1, len(U) - 1)
            cmd_w = R_cmd @ U[max(k, 0)]
        F_body = np.clip(s["RR"].T @ (Rg.mass * cmd_w), -Rg.mass * self.a_max, Rg.mass * self.a_max)

        # ---- attitude: hold during transfer, match the target's spin afterwards
        RR, wRb = s["RR"], s["wRb"]
        if self.phase == self.TRANSFER:
            R_des, w_des, wdot = self.R_hold, np.zeros(3), np.zeros(3)
        else:
            E = self.info.endurance
            R_des = s["RpE"] @ Rg.port_R.T
            w_des = s["wE"]
            wdot = s["RE"] @ np.linalg.solve(E.inertia, -np.cross(s["wEb"], E.inertia @ s["wEb"]))
        e = Rot.from_matrix(RR.T @ R_des).as_rotvec()
        w_des_b = RR.T @ w_des
        tau = I @ (self.kp * e + self.kd * (w_des_b - wRb) + RR.T @ wdot - np.cross(wRb, w_des_b)) \
            + np.cross(wRb, I @ wRb)
        tau = np.clip(tau, -self.info.t_max, self.info.t_max)

        u = np.r_[F_body, tau]
        L = self.log
        L["t"].append(t)
        L["phase"].append(self.phase)
        L["p_rel"].append(s["p"].copy())
        L["u_body"].append(F_body / Rg.mass)
        L["sep"].append(s["sep"])
        return u, s
