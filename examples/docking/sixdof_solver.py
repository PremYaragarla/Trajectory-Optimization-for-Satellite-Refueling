"""6-DOF docking planner: CasADi + IPOPT, direct multiple shooting, RK4.

Same transcription as Bhundiya, Soval & Albee, "More than a Manipulator"
(arXiv 2607.12130): the optimal control problem is written in CasADi (exact
first and second derivatives by automatic differentiation), the dynamics are
enforced between nodes with a fixed-step RK4 map x_{k+1} = Phi_RK4(x_k, u_k, dt),
the attitude is a unit quaternion in the state, and the resulting sparse NLP
is solved with IPOPT.

Unlike straight_dock_solver.DockingSolver (translation only, world-frame
thrust), this plans translation AND attitude together:

State   x = [r (3), v (3), q (4), w (3)]
            r, v  chaser port relative to the target port, world frame (m, m/s)
            q     chaser attitude, body -> world, MuJoCo order (w, x, y, z)
            w     chaser angular rate, body frame (rad/s)
Control u = [F (3), tau (3)]
            F     thrust along the chaser BODY axes (N), |F_i| <= thrust_max
            tau   reaction-wheel torque, body axes (N m), |tau_i| <= torque_max

Dynamics:
    r'   = v
    v'   = n^2 (3 rhat rhat^T - I) r + R(q) F / m      (Clohessy-Wiltshire)
    q'   = 1/2 q (x) [0, w]
    w'   = J^-1 (tau - w x J w)

Cost: fuel  sum dt |F|_1 / m  (exact L1 via F = F+ - F-)
      + w_tau sum dt |tau|^2              (quadratic effort on the wheels)
      + w_att sum dt |vec(q_des^-1 q_k)|^2 (quaternion attitude error)
      the last two as in the paper's quadratic control-effort / state-error cost.
Constraints: thrust / torque boxes, optional approach cone and keep-out sphere
on r, and the terminal state: r_N, v_N given (dock or hold point), attitude
error vec(q_des^-1 (x) q_N) = 0 and w_N = 0.
"""

from __future__ import annotations

import time

import casadi as ca
import numpy as np

from straight_dock_solver import radial_directions


def quat_mul_ca(a, b):
    """Hamilton product, (w, x, y, z) order, CasADi symbols."""
    aw, av = a[0], a[1:4]
    bw, bv = b[0], b[1:4]
    return ca.vertcat(aw * bw - ca.dot(av, bv), aw * bv + bw * av + ca.cross(av, bv))


def quat_to_mat_ca(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
        ca.horzcat(2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        ca.horzcat(2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)),
    )


def quat_to_mat(q):
    return np.array(ca.DM(quat_to_mat_ca(ca.DM(q))))


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if q0 @ q1 < 0:
        q1 = -q1
    ang = np.arccos(np.clip(q0 @ q1, -1.0, 1.0))
    if ang < 1e-9:
        return np.tile(q0, (len(s), 1))
    s = np.asarray(s)[:, None]
    return (np.sin((1 - s) * ang) * q0 + np.sin(s * ang) * q1) / np.sin(ang)


class SixDofSolver:
    def __init__(self, mass, inertia, thrust_max, torque_max, dock_axis, N=40,
                 cone_deg=10.0, cone_r0=0.1, dock_speed=0.05, keep_out=None, w_att=0.0,
                 w_tau=1e-5):
        """dock_axis: unit vector out of the target port (world frame).
        w_att: weight on the attitude error from q_des at every node (keeps the
        port pointed at the target while approaching); 0 = terminal only."""
        self.N, self.m, self.dock_speed = N, mass, dock_speed
        self.dock_axis = np.asarray(dock_axis, float)
        Jd = np.asarray(inertia, float)
        J, Jinv = ca.DM(Jd), ca.DM(np.linalg.inv(Jd))
        a = ca.DM(self.dock_axis)

        opti = ca.Opti()
        X = opti.variable(13, N + 1)
        Fp = opti.variable(3, N)  # F = Fp - Fm, both >= 0
        Fm = opti.variable(3, N)
        Tau = opti.variable(3, N)
        x0 = opti.parameter(13)
        rvf = opti.parameter(6)  # terminal r, v
        q_des = opti.parameter(4)  # terminal attitude
        dt = opti.parameter()
        G = [opti.parameter(3, 3) for _ in range(N)]

        def f(x, F, tau, Gk):
            r, v, q, w = x[0:3], x[3:6], x[6:10], x[10:13]
            return ca.vertcat(
                v,
                Gk @ r + quat_to_mat_ca(q) @ F / mass,
                0.5 * quat_mul_ca(q, ca.vertcat(0, w)),
                Jinv @ (tau - ca.cross(w, J @ w)),
            )

        # One RK4 step as an SX function (fast to evaluate and differentiate),
        # called once per shooting interval.
        xs, Fs, ts, Gs, hs = (ca.SX.sym(n, *d) for n, d in
                              (("x", (13,)), ("F", (3,)), ("tau", (3,)), ("G", (3, 3)), ("h", (1,))))
        k1 = f(xs, Fs, ts, Gs)
        k2 = f(xs + hs / 2 * k1, Fs, ts, Gs)
        k3 = f(xs + hs / 2 * k2, Fs, ts, Gs)
        k4 = f(xs + hs * k3, Fs, ts, Gs)
        rk4 = ca.Function("rk4", [xs, Fs, ts, Gs, hs], [xs + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])

        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            Fk = Fp[:, k] - Fm[:, k]
            opti.subject_to(X[:, k + 1] == rk4(X[:, k], Fk, Tau[:, k], G[k], dt))
        opti.subject_to(opti.bounded(0, ca.vec(Fp), thrust_max))
        opti.subject_to(opti.bounded(0, ca.vec(Fm), thrust_max))
        opti.subject_to(opti.bounded(-torque_max, ca.vec(Tau), torque_max))
        for k in range(1, N + 1):
            r = X[0:3, k]
            if cone_deg is not None:
                s = ca.dot(a, r)
                lat = r - s * a
                tan_c = float(np.tan(np.radians(cone_deg)))
                opti.subject_to(ca.sumsqr(lat) <= (tan_c * s + cone_r0) ** 2)
                opti.subject_to(s >= 0)
            if keep_out is not None:
                opti.subject_to(ca.sumsqr(r) >= keep_out**2)
        q_des_conj = ca.vertcat(q_des[0], -q_des[1:4])
        # Attitude error along the path, |vec(q_des^-1 (x) q_k)|^2 (the paper's
        # quaternion-error cost). A cost, not a hard tolerance: with a hard
        # |error| <= tol constraint IPOPT did not converge from a non-zero start.
        att_err = sum(ca.sumsqr(quat_mul_ca(q_des_conj, X[6:10, k])[1:4]) for k in range(1, N + 1))
        qN = X[6:10, N]
        opti.subject_to(X[0:6, N] == rvf)
        opti.subject_to(quat_mul_ca(q_des_conj, qN)[1:4] == 0)  # attitude error
        opti.subject_to(X[10:13, N] == 0)

        fuel = dt * ca.sum1(ca.vec(Fp + Fm)) / mass  # delta-v, m/s
        opti.minimize(fuel + w_tau * dt * ca.sumsqr(Tau) + w_att * dt * att_err)
        opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": False,
                              "ipopt.tol": 1e-8, "ipopt.mu_strategy": "adaptive",
                              "ipopt.max_iter": 500})
        self.opti, self.X, self.Fp, self.Fm, self.Tau = opti, X, Fp, Fm, Tau
        self.x0, self.rvf, self.q_des, self.dt, self.G, self.fuel = x0, rvf, q_des, dt, G, fuel

    def solve(self, x0, q_des, T, r_eci_km, v_eci_km_s, guess=None, shift=0.0, rvf=None):
        """Plan from the 13-state x0 over T s, ending at rvf = [r, v] (default:
        docked, closing at dock_speed) with attitude q_des at rest.

        Returns a dict with node times t (N+1), translation x (N+1, 6),
        attitude q (N+1, 4) and w (N+1, 3), body thrust F (N, 3), world thrust
        u (N, 3) = R(q_k) F_k (what straight_dock_sim.track feeds forward),
        torque tau (N, 3) and solver stats."""
        N, o = self.N, self.opti
        x0 = np.asarray(x0, float)
        q_des = np.asarray(q_des, float)
        if q_des @ x0[6:10] < 0:  # q and -q are the same attitude: take the short way
            q_des = -q_des
        dt = T / N
        t = dt * np.arange(N + 1)
        n, rhat = radial_directions(r_eci_km, v_eci_km_s, t[:-1] + dt / 2)
        for k in range(N):
            o.set_value(self.G[k], n**2 * (3 * np.outer(rhat[k], rhat[k]) - np.eye(3)))
        if rvf is None:
            rvf = np.r_[np.zeros(3), -self.dock_speed * self.dock_axis]
        o.set_value(self.x0, x0)
        o.set_value(self.rvf, rvf)
        o.set_value(self.q_des, q_des)
        o.set_value(self.dt, dt)

        if guess is None:  # straight line, slerp attitude
            s = np.linspace(0, 1, N + 1)
            xg = np.zeros((N + 1, 13))
            xg[:, 0:3] = (1 - s[:, None]) * x0[0:3] + s[:, None] * rvf[0:3]
            xg[:, 3:6] = (rvf[0:3] - x0[0:3]) / T
            xg[:, 6:10] = slerp(x0[6:10], q_des, s)
            Fg, tg_ = np.zeros((N, 3)), np.zeros((N, 3))
        else:  # previous plan, shifted to the new start time
            tg = guess["t"] - shift
            xs = np.hstack([guess["x"], guess["q"], guess["w"]])
            xg = np.stack([np.interp(t, tg, xs[:, i]) for i in range(13)], axis=1)
            xg[:, 6:10] /= np.linalg.norm(xg[:, 6:10], axis=1, keepdims=True)
            tc, tm = 0.5 * (tg[:-1] + tg[1:]), t[:-1] + dt / 2
            Fg = np.stack([np.interp(tm, tc, guess["F"][:, i]) for i in range(3)], 1)
            tg_ = np.stack([np.interp(tm, tc, guess["tau"][:, i]) for i in range(3)], 1)
        xg[0] = x0
        o.set_initial(self.X, xg.T)
        o.set_initial(self.Fp, np.maximum(Fg, 0).T)
        o.set_initial(self.Fm, np.maximum(-Fg, 0).T)
        o.set_initial(self.Tau, tg_.T)

        tic = time.perf_counter()
        try:
            sol, ok = o.solve(), True
            get = sol.value
        except RuntimeError:
            ok, get = False, o.debug.value
        stats = o.stats()
        X = np.asarray(get(self.X)).T
        F = np.asarray(get(self.Fp - self.Fm)).T
        u = np.array([quat_to_mat(X[k, 6:10] / np.linalg.norm(X[k, 6:10])) @ F[k] for k in range(N)])
        return dict(
            t=t, x=X[:, 0:6], q=X[:, 6:10], w=X[:, 10:13], F=F, u=u,
            tau=np.asarray(get(self.Tau)).T,
            fuel=float(get(self.fuel)),
            success=ok,
            status=stats["return_status"],
            iterations=stats["iter_count"],
            solve_time=time.perf_counter() - tic,
        )
