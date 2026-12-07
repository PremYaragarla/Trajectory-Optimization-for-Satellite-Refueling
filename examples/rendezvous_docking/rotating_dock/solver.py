"""Minimum-fuel trajectory with CasADi + IPOPT (direct multiple shooting).

Copy of final_docking's soyuz_roll_ipopt.py, planned in the target port frame F
(target_frame.py) instead of the world frame:

  state     x = [r, v], chaser port relative to the target port in F (m, m/s)
  control   u = u+ - u- (N, F axes), 0 <= u+, u- <= U_MAX per axis. U_MAX =
            400/sqrt(3) N, so the thrust fits the +-400 N body thrusters at any attitude
  dynamics  r'' = M_k (r + c) + W_k r' + u / m   (target_frame.py: CW gravity gradient
            seen in F + the frame's rotation), M, W and u constant per interval.
            Each interval is then linear, so its exact step x+ = Phi x + Gam u + g
            (frame.discretize, computed outside the NLP) is the constraint: exact
            at any spin rate, and much lighter than integrating inside IPOPT
            (final_docking: one RK4 step per interval)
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

N = 40  # shooting intervals


class Solver:
    def __init__(self, mass, u_max, mode):
        """mode: "keepout" or "tube" (see the module docstring)."""
        self.m, self.mode, self.u_max = mass, mode, u_max
        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Up, Um = opti.variable(3, N), opti.variable(3, N)
        U = Up - Um
        P = dict(
            x0=opti.parameter(6),
            xf=opti.parameter(6),
            dt=opti.parameter(),
            a=opti.parameter(3),
            b=opti.parameter(3),
            r=opti.parameter(),
        )
        Phi = [opti.parameter(6, 6) for _ in range(N)]
        Gam = [opti.parameter(6, 3) for _ in range(N)]
        g = [opti.parameter(6) for _ in range(N)]
        for k in range(N):  # exact step = next node
            opti.subject_to(X[:, k + 1] == Phi[k] @ X[:, k] + Gam[k] @ U[:, k] + g[k])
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
        self.fuel = ca.sum1(ca.sum2(Up + Um)) * P["dt"] / mass
        opti.minimize(self.fuel)
        opti.solver(
            "ipopt",
            {
                "print_time": False,
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "ipopt.max_iter": 500,
                "ipopt.tol": 1e-6,
            },
        )
        self.opti, self.X, self.Up, self.Um, self.U, self.P = opti, X, Up, Um, U, P
        self.Phi, self.Gam, self.g = Phi, Gam, g

    def solve(self, x0, xf, T, steps, a, b, r, guess):
        """Plan T s from x0 to xf. steps: N (Phi, Gam, g) exact interval steps
        (frame.discretize). a, b, r: constraint data (see __init__).
        guess = (x (N+1, 6), u (N, 3))."""
        o, P = self.opti, self.P
        for k, (Ph, Ga, gk) in enumerate(steps):
            o.set_value(self.Phi[k], Ph)
            o.set_value(self.Gam[k], Ga)
            o.set_value(self.g[k], gk)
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
        return dict(
            t=np.linspace(0, T, N + 1),
            x=np.asarray(get(self.X)).T,
            u=np.asarray(get(self.U)).T,
            fuel=float(get(self.fuel)),
            success=ok,
            iterations=o.stats()["iter_count"],
            solve_time=time.perf_counter() - tic,
        )
