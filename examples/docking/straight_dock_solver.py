"""Minimum-fuel straight-in docking: CasADi + IPOPT, direct multiple shooting.

The chaser docking port is flown to the target docking port, both spacecraft
not spinning. Only translation is optimised.

State   x = [r, v]: chaser port relative to the target port, mjorbit world
            frame (chief-centred, axes parallel to ECI), m and m/s.
Control u = [Fx, Fy, Fz]: chaser thrust in N. The chaser does not rotate and
            starts aligned with the world axes, so these are also its body-frame
            thruster commands.

Dynamics (Clohessy-Wiltshire written in the non-rotating world axes):
    r'' = n^2 (3 rhat rhat^T - I) r + u / m
where rhat(t) is the reference orbit's radial direction. Integrated with RK4
over each shooting interval.

Cost: fuel, sum_k dt * sum_i |u_ik| (per-axis thrusters), written exactly as
      u = u_plus - u_minus with u_plus, u_minus >= 0.
Constraints:
    |u_i| <= thrust_max                 (per-axis thruster limit)
    inside an approach cone about the target's docking axis (cone_deg=None: off)
    outside a keep-out sphere around the target port (keep_out=None: off)
    x_N = xf; by default r_N = 0, v_N = dock_speed toward the target (soft
    contact). Pass xf = [hold point, 0] to fly to a hold point instead.
"""

from __future__ import annotations

import time

import casadi as ca
import numpy as np

from mjorbit.constants import GM_EARTH


def radial_directions(r_eci_km, v_eci_km_s, times):
    """Unit radial vector of a circular reference orbit at `times` (s from now)."""
    r_eci_km = np.asarray(r_eci_km, float)
    v_eci_km_s = np.asarray(v_eci_km_s, float)
    n = np.sqrt(GM_EARTH / np.linalg.norm(r_eci_km) ** 3)
    e_r = r_eci_km / np.linalg.norm(r_eci_km)
    e_t = v_eci_km_s - (v_eci_km_s @ e_r) * e_r
    e_t /= np.linalg.norm(e_t)
    times = np.asarray(times, float)[:, None]
    return n, np.cos(n * times) * e_r + np.sin(n * times) * e_t


class DockingSolver:
    def __init__(self, mass, thrust_max, dock_axis, N=40, cone_deg=10.0, cone_r0=0.1,
                 dock_speed=0.05, keep_out=None):
        """dock_axis: unit vector out of the target port (world frame)."""
        self.N, self.m, self.Fmax, self.dock_speed = N, mass, thrust_max, dock_speed
        self.dock_axis = np.asarray(dock_axis, float)
        a = ca.DM(self.dock_axis)

        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Up = opti.variable(3, N)  # u = Up - Um, both >= 0
        Um = opti.variable(3, N)
        U = Up - Um
        x0 = opti.parameter(6)
        xf = opti.parameter(6)
        dt = opti.parameter()
        G = [opti.parameter(3, 3) for _ in range(N)]  # gravity gradient per interval

        def f(x, u, Gk):
            return ca.vertcat(x[3:6], Gk @ x[0:3] + u / mass)

        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            xk, uk = X[:, k], U[:, k]
            k1 = f(xk, uk, G[k])
            k2 = f(xk + dt / 2 * k1, uk, G[k])
            k3 = f(xk + dt / 2 * k2, uk, G[k])
            k4 = f(xk + dt * k3, uk, G[k])
            opti.subject_to(X[:, k + 1] == xk + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
        opti.subject_to(opti.bounded(0, ca.vec(Up), thrust_max))
        opti.subject_to(opti.bounded(0, ca.vec(Um), thrust_max))
        for k in range(1, N + 1):
            r = X[0:3, k]
            if cone_deg is not None:  # approach cone about the docking axis
                s = ca.dot(a, r)
                lat = r - s * a
                tan_c = float(np.tan(np.radians(cone_deg)))
                opti.subject_to(ca.sumsqr(lat) <= (tan_c * s + cone_r0) ** 2)
                opti.subject_to(s >= 0)
            if keep_out is not None:  # stay away from the target
                opti.subject_to(ca.sumsqr(r) >= keep_out**2)
        opti.subject_to(X[:, N] == xf)

        fuel = dt * ca.sum1(ca.vec(Up + Um)) / mass  # delta-v, m/s
        opti.minimize(fuel)
        opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": False,
                              "ipopt.tol": 1e-8, "ipopt.mu_strategy": "adaptive"})
        self.opti, self.X, self.Up, self.Um = opti, X, Up, Um
        self.x0, self.xf, self.dt, self.G, self.fuel = x0, xf, dt, G, fuel

    def solve(self, x0, T, r_eci_km, v_eci_km_s, guess=None, shift=0.0, xf=None):
        """Plan from state x0 over T seconds. Returns a dict with node times
        t (N+1, from now), states x (N+1, 6), thrust u (N, 3) and solver stats.
        `guess` is a previous result made `shift` seconds ago, re-sampled as the
        warm start. xf: end state (default: docked, closing at dock_speed)."""
        N, o = self.N, self.opti
        dt = T / N
        t = dt * np.arange(N + 1)
        n, rhat = radial_directions(r_eci_km, v_eci_km_s, t[:-1] + dt / 2)
        for k in range(N):
            o.set_value(self.G[k], n**2 * (3 * np.outer(rhat[k], rhat[k]) - np.eye(3)))
        if xf is None:
            xf = np.r_[np.zeros(3), -self.dock_speed * self.dock_axis]
        o.set_value(self.x0, x0)
        o.set_value(self.xf, xf)
        o.set_value(self.dt, dt)
        if guess is None:  # straight line at constant speed
            s = np.linspace(0, 1, N + 1)[:, None]
            xg = np.hstack([(1 - s) * x0[0:3] + s * xf[0:3],
                            np.tile((xf[0:3] - x0[0:3]) / T, (N + 1, 1))])
            ug = np.zeros((N, 3))
        else:  # previous plan, shifted to the new start time
            tg = guess["t"] - shift
            xg = np.stack([np.interp(t, tg, guess["x"][:, i]) for i in range(6)], axis=1)
            tc = 0.5 * (tg[:-1] + tg[1:])
            ug = np.stack([np.interp(t[:-1] + dt / 2, tc, guess["u"][:, i]) for i in range(3)], 1)
        xg[0] = x0
        o.set_initial(self.X, xg.T)
        o.set_initial(self.Up, np.maximum(ug, 0).T)
        o.set_initial(self.Um, np.maximum(-ug, 0).T)

        tic = time.perf_counter()
        try:
            sol, ok = o.solve(), True
            get = sol.value
        except RuntimeError:
            ok, get = False, o.debug.value
        stats = o.stats()
        return dict(
            t=t,
            x=np.asarray(get(self.X)).T,
            u=np.asarray(get(self.Up - self.Um)).T,
            fuel=float(get(self.fuel)),
            success=ok,
            status=stats["return_status"],
            iterations=stats["iter_count"],
            solve_time=time.perf_counter() - tic,
        )
