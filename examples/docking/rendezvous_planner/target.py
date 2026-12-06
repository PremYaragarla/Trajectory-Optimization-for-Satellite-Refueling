"""The target's rotation, and the target frame F the planner works in.

F is fixed to the target (it turns with it) and coincides with the world axes
at t = 0. Positions are the chaser port relative to the target port, in F. The
target's collision geometry never moves in F, so the collision checker, the
corridor and the viewer use the target at its XML pose, as before; only the
dynamics change. With w the target's angular velocity (in F) and
rho = r + c the chaser port relative to the target CoM:

    r'' = G_F rho - w x (w x rho) - w' x rho - 2 w x r' + u / m
        = M rho + W r' + u / m,   M = G_F - [w]^2 - [w'],   W = -2 [w]

G_F is the gravity gradient (Clohessy-Wiltshire, reference orbit) turned into
F, and u is the thrust in F. The target CoM is assumed to stay on the
reference orbit, and its attitude to follow Euler's equations with the
gravity-gradient torque 3 n^2 rhat x (J rhat) (as mjorbit applies it).
"""

import mujoco
import numpy as np
from config import OBSTACLE_BODY, TARGET_SPIN_DEG_S
from solver import radial_directions

STEP = 0.5  # s, integration step of the attitude prediction


def skew(w):
    w = np.asarray(w, float)
    S = np.zeros(w.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    return S - np.swapaxes(S, -1, -2)


class TargetMotion:
    def __init__(self, checker, r_eci_km, v_eci_km_s, spin_deg_s=TARGET_SPIN_DEG_S):
        """spin_deg_s: the target's initial angular velocity, in its body frame;
        r_eci_km, v_eci_km_s: the reference orbit (gravity gradient)."""
        self.orbit = (r_eci_km, v_eci_km_s)
        m, d = checker.m, checker.d
        d.qpos[:] = checker.q_ref
        mujoco.mj_kinematics(m, d)
        b = m.body(OBSTACLE_BODY).id
        self.spin_body = np.deg2rad(spin_deg_s)
        self.Rp0 = d.ximat[b].reshape(3, 3).copy()  # world-from-principal at t = 0
        self.J = m.body_inertia[b].copy()  # principal inertia
        self.c = checker.target_port - d.xipos[b]  # target port relative to its CoM, F
        self.w_p0 = self.Rp0.T @ d.xmat[b].reshape(3, 3) @ self.spin_body
        self.w0 = self.Rp0 @ self.w_p0  # initial angular velocity in F (= world)
        self._t, self._w, self._Q = np.zeros(1), self.w_p0[None], np.eye(3)[None]

    def _wdot(self, w, t, Q):
        """Euler's equations in the principal frame, with gravity-gradient torque;
        Q = principal frame at t relative to t = 0."""
        n, rhat = radial_directions(*self.orbit, [t])
        r = (self.Rp0 @ Q).T @ rhat[0]  # radial direction, principal frame
        tau = 3 * n**2 * np.cross(r, self.J * r)
        return (tau - np.cross(w, self.J * w)) / self.J

    def _extend(self, t_end):
        t, w, Q = list(self._t), list(self._w), list(self._Q)
        while t[-1] < t_end:
            wk, h, tk, Qk = w[-1], STEP, t[-1], Q[-1]
            k1 = self._wdot(wk, tk, Qk)
            k2 = self._wdot(wk + h / 2 * k1, tk + h / 2, Qk)
            k3 = self._wdot(wk + h / 2 * k2, tk + h / 2, Qk)
            k4 = self._wdot(wk + h * k3, tk + h, Qk)
            w.append(wk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
            dR = np.zeros(9)  # rotation over the step, at the midpoint rate
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, *_axis_angle(0.5 * (wk + w[-1]) * h))
            mujoco.mju_quat2Mat(dR, q)
            Q.append(Q[-1] @ dR.reshape(3, 3))
            t.append(t[-1] + h)
        self._t, self._w, self._Q = np.array(t), np.array(w), np.array(Q)

    def predict(self, times):
        """Angular velocity w and acceleration w' (in F) and R_rel (world-from-F)
        at `times` (s from t = 0)."""
        times = np.asarray(times, float)
        self._extend(times.max() + STEP)
        w_p = np.stack([np.interp(times, self._t, self._w[:, i]) for i in range(3)], 1)
        Q = self._Q[np.clip(np.rint(times / STEP).astype(int), 0, len(self._Q) - 1)]
        R_rel = self.Rp0 @ Q @ self.Rp0.T
        wd_p = np.array([self._wdot(w, t, q) for w, t, q in zip(w_p, times, Q)])
        return w_p @ self.Rp0.T, wd_p @ self.Rp0.T, R_rel

    def matrices(self, times, r_eci_km, v_eci_km_s):
        """M (n, 3, 3) and W (n, 3, 3) of the dynamics above at `times`."""
        n, rhat = radial_directions(r_eci_km, v_eci_km_s, times)
        G = n**2 * (3 * rhat[:, :, None] * rhat[:, None, :] - np.eye(3))
        w, wd, R = self.predict(times)
        G_F = np.swapaxes(R, 1, 2) @ G @ R
        Om = skew(w)
        return G_F - Om @ Om - skew(wd), -2.0 * Om

    def rest_velocity(self, r):
        """Velocity in F of a point that is at rest in the world at t = 0."""
        return -np.cross(self.w0, np.asarray(r, float) + self.c)


def _axis_angle(v):
    a = np.linalg.norm(v)
    return (v / a if a > 0 else np.array([1.0, 0.0, 0.0])), a
