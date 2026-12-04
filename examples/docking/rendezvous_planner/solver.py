"""Minimum-fuel trajectory to the hold point: CasADi + IPOPT, direct multiple shooting.

Based on John Nitsos's DockingSolver (../straight_dock_solver.py), with the
safe-corridor constraints built in.

State   x = [r, v]: chaser port relative to the target port, world axes, m, m/s.
Control u: thrust, N, world axes, piecewise constant per interval.
Dynamics (Clohessy-Wiltshire in non-rotating axes, RK4 per interval):
    r'' = n^2 (3 rhat rhat^T - I) r + u / m,   rhat(t) = reference radial direction
Cost    fuel = dt * sum |u_i| / m (delta-v, m/s), exact via u = Up - Um, Up, Um >= 0,
        + SLACK_WEIGHT * total corridor slack.
Limits  |u_i| <= THRUST_MAX / sqrt(3) per world axis (<= THRUST_MAX per body
        axis for any attitude); x_N = xf.
Obstacles (either or both):
    keep_out: |r_k| >= keep_out (a sphere at the port; the baseline)
    n_planes > 0: corridor planes  Pn[k] r >= Pb[k] - slack  for nodes k and k+1,
        and a trust box |r_k - Ref_k| <= TRUST_RADIUS / sqrt(3) per axis.
"""

import time

import casadi as ca
import numpy as np
from config import MASS, N_NODES, SLACK_WEIGHT, THRUST_MAX, TRUST_RADIUS

from mjorbit.constants import GM_EARTH


def radial_directions(r_eci_km, v_eci_km_s, times):
    """Mean motion and unit radial vectors of a circular orbit at `times` (s from now)."""
    r_eci_km, v_eci_km_s = np.asarray(r_eci_km, float), np.asarray(v_eci_km_s, float)
    n = np.sqrt(GM_EARTH / np.linalg.norm(r_eci_km) ** 3)
    e_r = r_eci_km / np.linalg.norm(r_eci_km)
    e_t = v_eci_km_s - (v_eci_km_s @ e_r) * e_r
    e_t /= np.linalg.norm(e_t)
    times = np.asarray(times, float)[:, None]
    return n, np.cos(n * times) * e_r + np.sin(n * times) * e_t


class TrajectorySolver:
    def __init__(self, n_planes=0, keep_out=None, N=N_NODES):
        self.N, self.n_planes = N, n_planes
        fmax = THRUST_MAX / np.sqrt(3)
        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Up, Um = opti.variable(3, N), opti.variable(3, N)
        U = Up - Um
        x0, xf, dt = opti.parameter(6), opti.parameter(6), opti.parameter()
        G = [opti.parameter(3, 3) for _ in range(N)]  # gravity gradient per interval

        def f(x, u, Gk):
            return ca.vertcat(x[3:6], Gk @ x[0:3] + u / MASS)

        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            k1 = f(xk, uk, G[k])
            k2 = f(xk + dt / 2 * k1, uk, G[k])
            k3 = f(xk + dt / 2 * k2, uk, G[k])
            k4 = f(xk + dt * k3, uk, G[k])
            opti.subject_to(X[:, k + 1] == xk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        opti.subject_to(opti.bounded(0, ca.vec(Up), fmax))
        opti.subject_to(opti.bounded(0, ca.vec(Um), fmax))
        if keep_out is not None:
            for k in range(1, N + 1):
                opti.subject_to(ca.sumsqr(X[0:3, k]) >= keep_out**2)
        opti.subject_to(X[:, N] == xf)
        self.fuel = dt * ca.sum1(ca.vec(Up + Um)) / MASS
        cost = self.fuel

        if n_planes:
            J = n_planes
            self.Pn = [opti.parameter(J, 3) for _ in range(N + 1)]  # node k's normals
            self.Pb = [opti.parameter(J) for _ in range(N + 1)]  # and offsets
            self.Ref = opti.parameter(3, N + 1)  # positions the corridor was built around
            self.S = opti.variable(2, N)
            opti.subject_to(ca.vec(self.S) >= 0)
            box = TRUST_RADIUS / np.sqrt(3)
            for k in range(N):  # X_0 = x0 is fixed, so its planes are not imposed
                r_next = X[0:3, k + 1]
                # node k+1 inside its own planes and node k's: segment k is inside
                # node k's convex region
                opti.subject_to(self.Pn[k + 1] @ r_next >= self.Pb[k + 1] - self.S[0, k])
                opti.subject_to(self.Pn[k] @ r_next >= self.Pb[k] - self.S[1, k])
                opti.subject_to(opti.bounded(-box, r_next - self.Ref[:, k + 1], box))
            cost = cost + SLACK_WEIGHT * ca.sum1(ca.vec(self.S))

        opti.minimize(cost)
        opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": False,
                              "ipopt.tol": 1e-8, "ipopt.mu_strategy": "adaptive"})
        self.opti, self.X, self.Up, self.Um = opti, X, Up, Um
        self.x0, self.xf, self.dt, self.G = x0, xf, dt, G

    def solve(self, x0, xf, T, r_eci_km, v_eci_km_s, planes=None, guess=None):
        """Plan from x0 to xf over T s. planes = (normals (N+1, J, 3),
        offsets (N+1, J), reference positions (N+1, 3)) when n_planes > 0.
        guess = dict(t, x, u) warm start (None: straight line, zero thrust).
        Returns dict(t, x, u, fuel, success, status, iterations, solve_time, max_slack)."""
        N, o = self.N, self.opti
        dt = T / N
        t = dt * np.arange(N + 1)
        n, rhat = radial_directions(r_eci_km, v_eci_km_s, t[:-1] + dt / 2)
        for k in range(N):
            o.set_value(self.G[k], n**2 * (3 * np.outer(rhat[k], rhat[k]) - np.eye(3)))
        o.set_value(self.x0, x0)
        o.set_value(self.xf, xf)
        o.set_value(self.dt, dt)

        if self.n_planes:
            normals, offsets, ref = planes
            pad = self.n_planes - normals.shape[1]  # unused slots: 0 . r >= -1e9
            for k in range(N + 1):
                o.set_value(self.Pn[k], np.vstack([normals[k], np.zeros((pad, 3))]))
                o.set_value(self.Pb[k], np.r_[offsets[k], np.full(pad, -1e9)])
            o.set_value(self.Ref, np.asarray(ref, float).T)
            o.set_initial(self.S, 0.0)

        if guess is None:
            s = np.linspace(0, 1, N + 1)[:, None]
            xg = np.hstack([(1 - s) * x0[0:3] + s * xf[0:3],
                            np.tile((xf[0:3] - x0[0:3]) / T, (N + 1, 1))])
            ug = np.zeros((N, 3))
        else:  # resample onto this grid
            xg = np.stack([np.interp(t, guess["t"], guess["x"][:, i]) for i in range(6)], 1)
            tc = 0.5 * (guess["t"][:-1] + guess["t"][1:])
            ug = np.stack([np.interp(t[:-1] + dt / 2, tc, guess["u"][:, i])
                           for i in range(3)], 1)
        xg[0] = x0
        o.set_initial(self.X, xg.T)
        o.set_initial(self.Up, np.maximum(ug, 0).T)
        o.set_initial(self.Um, np.maximum(-ug, 0).T)

        tic = time.perf_counter()
        try:
            get, ok = o.solve().value, True
        except RuntimeError:
            get, ok = o.debug.value, False
        stats = o.stats()
        return dict(
            t=t, x=np.asarray(get(self.X)).T, u=np.asarray(get(self.Up - self.Um)).T,
            fuel=float(get(self.fuel)), success=ok, status=stats["return_status"],
            iterations=stats["iter_count"], solve_time=time.perf_counter() - tic,
            max_slack=float(np.max(get(self.S))) if self.n_planes else 0.0,
        )
