"""CasADi + IPOPT re-planner for the Interstellar docking sim.

Drop-in replacement for the LP in optimal_docking.py. CasadiDockingController
inherits OptimalDockingController and overrides only the receding-horizon
solve (_replan). Everything else is reused unchanged:

  * mission phases TRANSFER -> SPINUP -> FINAL -> DOCKED and their switching
  * the global plan: Starek et al. FMT* + smoothing (_plan_global), which also
    warm-starts the first CasADi solve
  * torque-free prediction of the Endurance (TargetPrediction)
  * ECI <-> LVLH frames and CWH dynamics (Frame, CWH)
  * attitude control, logging and the latch check (__call__)

The receding-horizon problem is the one from casadi_docking.py, with the
nonconvex constraints kept exact instead of linearized as in the LP:

  TRANSFER / SPINUP (far phase): (1) thrust limit, (2) 50 m keep-out sphere,
      (6) debris, (7) arrive at the staging point at rest
  FINAL (near phase): (1) thrust limit, (4) approach cone, (5) closing-speed
      limit, (6) debris, (7) meet the moving port at closing speed v_close

Differences from casadi_docking.py, all to match the simulation:
  * thrust is commanded in the Ranger's body frame at plan time (the Ranger's
    thrusters are fixed), so the fuel cost is true propellant
  * cone and closing speed act on the Ranger's PORT, which sits off its CoM
  * the terminal condition is soft (L1 penalty, weight w_term), as in the LP,
    so a short or disturbed horizon gives a best-effort plan, not a failure
  * debris are the scene's own debris bodies, read from qpos/qvel each re-plan
  * if a solve fails, the previous plan keeps playing (same as the LP)
"""

from __future__ import annotations

import time

import casadi as ca
import numpy as np

from docking_control import _free
from optimal_docking import CWH, OptimalDockingController


class CasadiDockingController(OptimalDockingController):

    def __init__(self, info, R_C=12.0, debris_R=3.2, margin=2.0, kappa=0.03, r0=0.5,
                 w_term=1e3, debris_window=30.0, **kwargs):
        super().__init__(info, **kwargs)
        self.rho_debris = debris_R + R_C + margin    # (6) clearance: debris + Ranger half-length + margin
        self.kappa = kappa                           # (5) closing-speed gain [1/s]
        self.r0 = r0                                 # (4) cone apex radius [m], as in the LP
        self.w_term = w_term                         # (7) soft terminal weight, as in the LP
        self.debris_window = debris_window           # only constrain debris that come this close to the guess

    def __call__(self, qpos, qvel, t, orbit=None):
        # keep the full state: _replan needs the debris, which the parent's state dict leaves out
        self._qpos, self._qvel = np.asarray(qpos), np.asarray(qvel)
        return super().__call__(qpos, qvel, t, orbit)

    # ---------------------------------------------------------------- helpers
    def _debris_lvlh(self, frame, cwh, taus):
        """(6) debris positions at every knot, LVLH, relative to the Endurance CoM (CWH propagation)."""
        E = self.info.endurance
        pE, RE, vE, wE, _ = _free(self._qpos, self._qvel, 0)
        cE, vcE = pE + RE @ E.com, vE + np.cross(wE, RE @ E.com)
        n_debris = (len(self._qpos) - 14) // 7
        out = np.zeros((n_debris, len(taus), 3))
        for j in range(n_debris):
            p, _, v, _, _ = _free(self._qpos, self._qvel, 2 + j)
            x = frame.to_lvlh(p - cE, v - vcE)
            out[j] = [(cwh.stm(tau) @ x)[:3] for tau in taus]
        return out

    def _guess(self, x0, x_goal, frame, t, taus):
        """Warm start: the previous plan or FMT* path if there is one, else a straight line."""
        if self.ref is not None:                      # world positions at absolute times
            ts, ps = self.ref
            ps = np.array(ps)
            P = np.array([frame.C_at(tau) @ np.array([np.interp(t + tau, ts, ps[:, i]) for i in range(3)])
                          for tau in taus])
        else:
            lam = (taus / taus[-1])[:, None]
            P = (1 - lam) * x0[:3] + lam * x_goal[:3]
        P[0] = x0[:3]
        X = np.hstack([P, np.gradient(P, taus, axis=0)])
        X[0], X[-1, 3:] = x0, x_goal[3:]
        return X

    # ---------------------------------------------------------------- the solve
    def _replan(self, s, frame, t, pred):
        cwh = CWH(frame.n)
        x0 = frame.to_lvlh(s["p"], s["v"])
        R_cmd = s["RR"]                                   # command frame = body frame now
        final = self.phase in (self.FINAL, self.DOCKED)
        if final:
            T_go = max(self.T_arrive - t, 4.0)
        else:
            T_go = max(self.T_arrive - t if self.phase == self.TRANSFER else 0.0, 20.0)
        dts = self._knots(T_go)
        taus = np.r_[0, np.cumsum(dts)]
        N = len(dts)
        G = [frame.C_at(tau) @ R_cmd for tau in taus[:-1]]   # command frame -> LVLH at each knot
        ABd = [cwh.zoh(dt) for dt in dts]

        # Goal and the moving port, all in LVLH at each knot
        port = None
        if final:
            nz = np.array([0.0, 0.0, frame.n])
            port = []
            for tau in taus:
                g, C = pred.at(tau), frame.C_at(tau)
                P, o = C @ g["P"], C @ g["o"]
                vP = C @ g["vP"] - np.cross(nz, P)                   # target port velocity
                vo = C @ np.cross(g["w"], g["o"]) - np.cross(nz, o)  # Ranger port velocity relative to its CoM
                port.append((P, o, C @ self.n_axis, vP, vo))
            g = pred.at(taus[-1])
            p_star = g["P"] + self.dock_offset * self.n_axis - g["o"]
            v_star = g["vP"] - self.v_close * self.n_axis - np.cross(g["w"], g["o"])
            x_goal = frame.to_lvlh(p_star, v_star, taus[-1])
        else:
            x_goal = frame.to_lvlh(self.S, np.zeros(3), taus[-1])

        X_init = self._guess(x0, x_goal, frame, t, taus)

        # Debris that come within debris_window of the guess get a constraint
        deb = self._debris_lvlh(frame, cwh, taus)
        near = [j for j in range(len(deb))
                if np.min(np.linalg.norm(deb[j] - X_init[:, :3], axis=1)) < self.rho_debris + self.debris_window]

        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        U = opti.variable(3, N)                           # body-frame acceleration
        T = opti.variable(3, N)                           # slack t_k for |u|
        Sl = opti.variable(6)                             # terminal slack

        # Cost: propellant (L1 of body-frame thrust) + soft terminal penalty
        opti.minimize(ca.mtimes(ca.sum1(T), ca.DM(dts)) + self.w_term * ca.sum1(Sl))

        # CWH dynamics, thrust rotated from the command frame into LVLH
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            Ad, Bd = ABd[k]
            opti.subject_to(X[:, k + 1] == Ad @ X[:, k] + (Bd @ G[k]) @ U[:, k])

        # (1) thrust limit: -t_k <= u_k <= t_k <= a_max per body axis
        opti.subject_to(ca.vec(U - T) <= 0)
        opti.subject_to(ca.vec(-U - T) <= 0)
        opti.subject_to(opti.bounded(0, ca.vec(T), self.a_max))
        if final:   # the Ranger yaws while spinning: |u_i| + |u_j| <= a_max on the two lateral axes (as in the LP)
            i, j = np.argsort(np.abs(R_cmd.T @ self.n_axis))[:2]
            opti.subject_to(T[int(i), :] + T[int(j), :] <= self.a_max)

        for k in range(1, N + 1):
            p, v = X[:3, k], X[3:, k]
            if not final:
                # (2) keep-out sphere, exact
                opti.subject_to(ca.sumsqr(p) >= self.koz_R ** 2)
            elif k < N:
                P, o, n, vP, vo = port[k]
                e = p + o - P                             # Ranger port relative to target port
                d = ca.dot(n, e)                          # range along the corridor axis
                e_perp = e - n * d
                # (4) approach cone with apex radius r0, squared so it is smooth
                opti.subject_to(d >= 0)
                opti.subject_to(ca.sumsqr(e_perp) <= (self.tan_cone * d + self.r0) ** 2)
                # (5) closing-speed limit: -n . e_dot <= v_close + kappa d
                opti.subject_to(-ca.dot(n, v + vo - vP) <= self.v_close + self.kappa * d)
            # (6) debris, exact
            for j in near:
                opti.subject_to(ca.sumsqr(p - deb[j, k]) >= self.rho_debris ** 2)

        # (7) terminal condition, soft
        opti.subject_to(X[:, N] - x_goal <= Sl)
        opti.subject_to(x_goal - X[:, N] <= Sl)

        opti.set_initial(X, X_init.T)
        opti.solver("ipopt", {"print_time": False, "error_on_fail": False},
                    {"print_level": 0, "sb": "yes", "max_iter": 1000, "tol": 1e-6})

        t0 = time.perf_counter()
        sol = opti.solve()
        self.log["solve_ms"].append((time.perf_counter() - t0) * 1e3)
        if not opti.stats()["success"]:
            if self.verbose:
                print(f"[t={t:6.1f}] CasADi solve failed ({opti.stats()['return_status']}); keeping previous plan")
            return                                        # keep flying the previous plan
        Us = np.asarray(sol.value(U)).reshape(3, N)
        Xs = np.asarray(sol.value(X)).reshape(6, N + 1)
        self.plan = (t, taus, R_cmd, Us.T)                # same format the parent plays out
        self._store_ref(t, frame, dts, Xs.T)              # warm start for the next solve
