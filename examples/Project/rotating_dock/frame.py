"""The target port frame F and the chaser's relative dynamics in it.

F is fixed to the target port (it turns with the target), so the target's
keep-out sphere, the meet point and the docking axis are constant in F for any
rotation. Positions are the chaser port relative to the target port, in F.
With w the target's angular velocity and rho = r + c the chaser port relative
to the target CoM (c: target port relative to its CoM, constant in F):

    r'' = G_F rho - w x (w x rho) - w' x rho - 2 w x r' + u / m
        = M rho + W r' + u / m,     M = G_F - [w]^2 - [w'],   W = -2 [w]

G_F: gravity gradient of the reference orbit (Clohessy-Wiltshire) seen in F;
u: thrust in F axes. TargetFrame predicts w(t) from the measured target state
with the torque-free Euler equations (the gravity-gradient torque on a
7 t Soyuz is ~1e-4 N m) and turns G with the predicted attitude.
"""

from __future__ import annotations

import mujoco
import numpy as np

from mjorbit.constants import GM_EARTH

STEP = 0.25  # s, attitude prediction step (RK4)


def skew(w):
    w = np.asarray(w, float)
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rotation(v):
    """Rotation matrix of the rotation vector v."""
    a = np.linalg.norm(v)
    if a < 1e-15:
        return np.eye(3)
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class TargetFrame:
    """F seen from now: world-from-F R(t), and M, W at times t (s from now)."""

    def __init__(self, sc, data, r_eci, v_eci):
        m = sc.m
        t = sc.target_id
        R_bp = np.zeros(9)  # target port in target body axes (constant)
        mujoco.mju_quat2Mat(R_bp, m.body_quat[m.body("target_port").id])
        self.R_bp = R_bp.reshape(3, 3)
        self.J = m.body_inertia[t].copy()  # principal = body axes (no iquat)
        self.w_b0 = np.asarray(data.qvel[sc.t_dof + 3 : sc.t_dof + 6], float).copy()
        (_, _, _, _), (pt, _, Rt, _) = sc.ports(data.qpos, data.qvel)
        self.R0 = Rt  # world-from-F now
        self.R_body0 = Rt @ self.R_bp.T
        self.c = Rt.T @ (pt - _com(sc, data))  # target port relative to its CoM, F
        r_eci, v_eci = np.asarray(r_eci, float), np.asarray(v_eci, float)
        self.n = np.sqrt(GM_EARTH / np.linalg.norm(r_eci) ** 3)
        self.e_r = r_eci / np.linalg.norm(r_eci)
        e_t = v_eci - (v_eci @ self.e_r) * self.e_r
        self.e_t = e_t / np.linalg.norm(e_t)
        self._t, self._w, self._Q = [0.0], [self.w_b0], [np.eye(3)]

    @property
    def rate(self):
        return float(np.linalg.norm(self.w_b0))

    def _wdot(self, w):
        return -np.cross(w, self.J * w) / self.J

    def _extend(self, t_end):
        while self._t[-1] < t_end:
            w, Q, h = self._w[-1], self._Q[-1], STEP
            k1 = self._wdot(w)
            k2 = self._wdot(w + h / 2 * k1)
            k3 = self._wdot(w + h / 2 * k2)
            k4 = self._wdot(w + h * k3)
            w1 = w + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            self._Q.append(Q @ rotation(0.5 * (w + w1) * h))  # body rate: right-multiply
            self._w.append(w1)
            self._t.append(self._t[-1] + h)

    def _at(self, t):
        self._extend(t + STEP)
        i = min(int(round(t / STEP)), len(self._t) - 1)
        s = (t - self._t[i]) / STEP if 0 < i < len(self._t) - 1 else 0.0
        w = self._w[i] + s * (self._w[min(i + 1, len(self._w) - 1)] - self._w[i])
        return w, self._Q[i]

    def R_at(self, t):
        """World-from-F t s from now (predicted)."""
        return self.R_body0 @ self._at(t)[1] @ self.R_bp

    def matrices(self, times):
        """M (n, 3, 3), W (n, 3, 3) at `times` (s from now)."""
        M, W = [], []
        for t in np.asarray(times, float):
            w_b, Q = self._at(t)
            R = self.R_body0 @ Q @ self.R_bp
            w, wd = self.R_bp.T @ w_b, self.R_bp.T @ self._wdot(w_b)  # in F
            r = np.cos(self.n * t) * self.e_r + np.sin(self.n * t) * self.e_t
            rF = R.T @ r
            G = self.n**2 * (3 * np.outer(rF, rF) - np.eye(3))
            Om = skew(w)
            M.append(G - Om @ Om - skew(wd))
            W.append(-2.0 * Om)
        return np.array(M), np.array(W)


def _com(sc, data):
    d = sc.d
    d.qpos[:] = data.qpos
    mujoco.mj_kinematics(sc.m, d)
    return d.xipos[sc.target_id].copy()


def relative_state(sc, data):
    """Chaser port relative to the target port in F: (x = [r, v], Rt, Rc, wc, wt, pt, vt).
    v is the velocity seen in the turning frame."""
    (p, v, Rc, wc), (pt, vt, Rt, wt) = sc.ports(data.qpos, data.qvel)
    r = Rt.T @ (p - pt)
    w_F = Rt.T @ wt
    vF = Rt.T @ (v - vt) - np.cross(w_F, r)
    return np.r_[r, vF], dict(Rt=Rt, Rc=Rc, wc=wc, wt=wt, p=p, v=v, pt=pt, vt=vt)
