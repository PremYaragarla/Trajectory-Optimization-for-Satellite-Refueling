"""Minimum-fuel trajectory with CasADi + IPOPT (direct multiple shooting).

  state     x = [p, v] of the chaser port, mjorbit world frame (m, m/s)
  control   u = u+ - u- (N), 0 <= u+, u- <= U_MAX per axis. U_MAX = 400/sqrt(3) N,
            so the thrust fits the +-400 N body-axis thrusters at any attitude
  dynamics  p'' = G(t) p + u / m,  G = n^2 (3 r r^T - I)   (CW, exact r(t)),
            RK4 over N intervals of dt = T / N, u and G constant per interval
  cost      fuel = sum dt |u+ + u-|_1 / m   (delta-v, m/s)
  s.t.      x_0 = measured state,  x_N = goal state,  and on every node one of
    "keepout" (approach):  |p_k + c - c_t| >= R            (keep-out spheres)
    "tube"    (final):     |lateral offset from the docking axis| <= rho,
                           and in front of the port (s >= 0)
"""

from __future__ import annotations

import time

import casadi as ca
import numpy as np

from mjorbit.constants import GM_EARTH

N = 40  # shooting intervals


def gravity_gradient(r_eci, v_eci, times):
    """G(t) = n^2 (3 r r^T - I) of the circular reference orbit at `times`
    (s after r_eci, v_eci): one 3x3 matrix per time."""
    r_eci, v_eci = np.asarray(r_eci, float), np.asarray(v_eci, float)
    n = np.sqrt(GM_EARTH / np.linalg.norm(r_eci) ** 3)
    e_r = r_eci / np.linalg.norm(r_eci)
    e_t = v_eci - (v_eci @ e_r) * e_r
    e_t /= np.linalg.norm(e_t)
    r = np.cos(n * np.asarray(times))[:, None] * e_r + np.sin(n * np.asarray(times))[:, None] * e_t
    return [n**2 * (3 * np.outer(ri, ri) - np.eye(3)) for ri in r]


class Solver:
    def __init__(self, mass, u_max, mode):
        """mode: "keepout" or "tube" (see the module docstring)."""
        self.m, self.mode, self.u_max = mass, mode, u_max
        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Up, Um = opti.variable(3, N), opti.variable(3, N)
        U = Up - Um
        P = dict(x0=opti.parameter(6), xf=opti.parameter(6), dt=opti.parameter(),
                 a=opti.parameter(3), b=opti.parameter(3), r=opti.parameter())
        G = [opti.parameter(3, 3) for _ in range(N)]

        def f(x, u, Gk):
            return ca.vertcat(x[3:6], Gk @ x[0:3] + u / mass)

        dt = P["dt"]
        for k in range(N):  # RK4 step = next node
            x, u = X[:, k], U[:, k]
            k1 = f(x, u, G[k])
            k2 = f(x + dt / 2 * k1, u, G[k])
            k3 = f(x + dt / 2 * k2, u, G[k])
            k4 = f(x + dt * k3, u, G[k])
            opti.subject_to(X[:, k + 1] == x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        opti.subject_to(X[:, 0] == P["x0"])
        opti.subject_to(X[:, N] == P["xf"])
        opti.subject_to(opti.bounded(0, ca.vec(Up), u_max))
        opti.subject_to(opti.bounded(0, ca.vec(Um), u_max))
        for k in range(1, N):
            p = X[0:3, k]
            if mode == "keepout":  # a = chaser sphere offset c, b = target centre c_t, r = R
                d = p + P["a"] - P["b"]
                opti.subject_to(ca.dot(d, d) >= P["r"] ** 2)
            else:  # a = port, b = docking axis, r = tube radius rho
                s = ca.dot(P["b"], p - P["a"])
                lat = p - P["a"] - s * P["b"]
                opti.subject_to(ca.dot(lat, lat) <= P["r"] ** 2)
                opti.subject_to(s >= 0)
        self.fuel = ca.sum1(ca.sum2(Up + Um)) * dt / mass
        opti.minimize(self.fuel)
        opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
                              "ipopt.max_iter": 500, "ipopt.tol": 1e-6})
        self.opti, self.X, self.Up, self.Um, self.U, self.P, self.G = opti, X, Up, Um, U, P, G

    def solve(self, x0, xf, T, G, a, b, r, guess):
        """Plan T s from x0 to xf. G: N gravity-gradient matrices (one per interval).
        a, b, r: constraint data (see __init__). guess = (x (N+1, 6), u (N, 3))."""
        o, P = self.opti, self.P
        for Gk, val in zip(self.G, G):
            o.set_value(Gk, val)
        for key, val in (("x0", x0), ("xf", xf), ("dt", T / N), ("a", a), ("b", b), ("r", r)):
            o.set_value(P[key], val)
        xg, ug = guess
        ug = np.clip(ug, -self.u_max, self.u_max)
        o.set_initial(self.X, xg.T)
        o.set_initial(self.Up, np.maximum(ug, 0).T)
        o.set_initial(self.Um, np.maximum(-ug, 0).T)
        tic = time.perf_counter()
        try:
            sol, ok = o.solve(), True
            get = sol.value
        except RuntimeError:  # not converged: keep the last iterate
            ok, get = False, o.debug.value
        return dict(t=np.linspace(0, T, N + 1), x=np.asarray(get(self.X)).T, u=np.asarray(get(self.U)).T,
                    G=G, fuel=float(get(self.fuel)), success=ok, iterations=o.stats()["iter_count"],
                    solve_time=time.perf_counter() - tic)
