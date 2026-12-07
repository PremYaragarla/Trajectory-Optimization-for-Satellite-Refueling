"""The target port frame F and the chaser's relative dynamics in it.

F is fixed to the target port (it turns with the target), so the target's
keep-out sphere, the meet point and the docking axis are constant in F for any
rotation. Positions are the chaser port relative to the target port, in F.
With w the target's angular velocity and rho = r + c the chaser port relative
to the target CoM (c: target port relative to its CoM, constant in F):

    r'' = G_F rho - w x (w x rho) - w' x rho - 2 w x r' + u / m
        = M rho + W r' + u / m,     M = G_F - [w]^2 - [w'],   W = -2 [w]

G_F: gravity gradient of the reference orbit (Clohessy-Wiltshire) seen in F;
u: thrust in F axes. With M, W, u held constant over an interval the motion is
linear, so discretize() gives its exact step. TargetFrame predicts w(t) from
the measured target state with the torque-free Euler equations (the
gravity-gradient torque on a 7 t Soyuz is ~1e-4 N m) and turns G with the
predicted attitude.
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from mjorbit.constants import GM_EARTH

STEP = 0.5  # s, attitude prediction step (RK4)


def skew(w):
    """Cross-product matrix: skew(w) @ v = w x v."""
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def discretize(M, W, c, h, mass):
    """Exact step of r'' = M (r + c) + W r' + u / m over h s with M, W, u constant:
    x+ = Phi x + Gam u + g. The state is augmented with u and 1 (both constant),
    so the whole step is one matrix exponential."""
    A = np.zeros((10, 10))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 0:3], A[3:6, 3:6] = M, W
    A[3:6, 6:9] = np.eye(3) / mass
    A[3:6, 9] = M @ c
    E = expm(A * h)
    return E[:6, :6], E[:6, 6:9], E[:6, 9]


class TargetFrame:
    """F as predicted from the target's state now: its attitude R_at(t) and the
    dynamics matrices M, W at times t (s from now)."""

    def __init__(self, sc, data, r_eci, v_eci):
        t = sc.target_id
        q = sc.m.body_quat[sc.m.body("target_port").id]
        self.R_bp = Rotation.from_quat(q, scalar_first=True).as_matrix()  # port in body axes
        self.J = sc.m.body_inertia[t].copy()  # principal = body axes (no iquat)
        w_b0 = np.array(data.qvel[sc.t_dof + 3 : sc.t_dof + 6])  # body axes
        _, (pt, _, Rt, _) = sc.ports(data.qpos, data.qvel)
        self.R_body0 = Rt @ self.R_bp.T  # world-from-target body now
        self.c = Rt.T @ (pt - target_com(sc, data))  # target port relative to its CoM, F
        # Reference orbit (circular): radial direction at t is cos(nt) e_r + sin(nt) e_t.
        r_eci, v_eci = np.asarray(r_eci, float), np.asarray(v_eci, float)
        self.n = np.sqrt(GM_EARTH / np.linalg.norm(r_eci) ** 3)
        self.e_r = r_eci / np.linalg.norm(r_eci)
        e_t = v_eci - (v_eci @ self.e_r) * self.e_r
        self.e_t = e_t / np.linalg.norm(e_t)
        # Predicted body rate w and attitude change Q (body now -> body at t), every STEP s.
        self._w, self._Q = [w_b0], [np.eye(3)]

    def _wdot(self, w):
        """Torque-free Euler equations, J w' = -w x J w (body = principal axes)."""
        return -np.cross(w, self.J * w) / self.J

    def _extend(self, t_end):
        """RK4 the body rate up to t_end; the attitude turns by the midpoint rate."""
        h = STEP
        while (len(self._w) - 1) * h < t_end:
            w = self._w[-1]
            k1 = self._wdot(w)
            k2 = self._wdot(w + h / 2 * k1)
            k3 = self._wdot(w + h / 2 * k2)
            k4 = self._wdot(w + h * k3)
            w1 = w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self._Q.append(self._Q[-1] @ Rotation.from_rotvec(0.5 * (w + w1) * h).as_matrix())
            self._w.append(w1)

    def _at(self, t):
        """Body rate (linear from the nearest step) and attitude change (nearest step) at t."""
        self._extend(t + STEP)
        i = int(round(t / STEP))
        s = t / STEP - i if i > 0 else 0.0
        return self._w[i] + s * (self._w[i + 1] - self._w[i]), self._Q[i]

    def R_at(self, t):
        """World-from-F t s from now (predicted)."""
        return self.R_body0 @ self._at(t)[1] @ self.R_bp

    def matrices(self, times):
        """M (n, 3, 3), W (n, 3, 3) at `times` (s from now)."""
        M, W = [], []
        for t in np.asarray(times, float):
            w_b, Q = self._at(t)
            R = self.R_body0 @ Q @ self.R_bp  # world-from-F
            w, wd = self.R_bp.T @ w_b, self.R_bp.T @ self._wdot(w_b)  # in F
            r = np.cos(self.n * t) * self.e_r + np.sin(self.n * t) * self.e_t
            rF = R.T @ r
            G = self.n**2 * (3 * np.outer(rF, rF) - np.eye(3))
            M.append(G - skew(w) @ skew(w) - skew(wd))
            W.append(-2.0 * skew(w))
        return np.array(M), np.array(W)


def target_com(sc, data):
    sc.d.qpos[:] = data.qpos
    mujoco.mj_kinematics(sc.m, sc.d)
    return sc.d.xipos[sc.target_id].copy()


def relative_state(sc, data):
    """x = [r, v]: the chaser port relative to the target port in F, with v the
    velocity seen in the turning frame; and the world port states (dict)."""
    (p, v, Rc, wc), (pt, vt, Rt, wt) = sc.ports(data.qpos, data.qvel)
    r = Rt.T @ (p - pt)
    vF = Rt.T @ (v - vt) - np.cross(Rt.T @ wt, r)
    return np.r_[r, vF], dict(Rt=Rt, Rc=Rc, wc=wc, wt=wt, p=p, v=v, pt=pt, vt=vt)
