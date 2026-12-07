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

from mjorbit.constants import GM_EARTH

STEP = 0.5  # s, attitude prediction step (RK4)


def skew(w):
    w = np.asarray(w, float)
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def rotation(x, y, z):
    """Rotation matrix of the rotation vector (x, y, z) (Rodrigues; plain floats,
    called thousands of times per re-plan)."""
    a = (x * x + y * y + z * z) ** 0.5
    if a < 1e-15:
        return np.eye(3)
    x, y, z = x / a, y / a, z / a
    c, s = np.cos(a), np.sin(a)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def expm(A):
    """Matrix exponential (scaling and squaring, Taylor order 12) for the small
    matrices here; scipy's general expm is slower per call than this whole step."""
    nrm = np.abs(A).sum(axis=1).max()
    k = max(0, int(np.ceil(np.log2(nrm))) + 1) if nrm > 0.5 else 0
    X = A / 2**k
    E, term = np.eye(len(A)), np.eye(len(A))
    for i in range(1, 13):
        term = term @ X / i
        E = E + term
    for _ in range(k):
        E = E @ E
    return E


def discretize(M, W, c, h, mass):
    """Exact step of r'' = M (r + c) + W r' + u / m over h s with M, W, u constant:
    x+ = Phi x + Gam u + g (the interval is linear and time-invariant)."""
    A = np.zeros((10, 10))
    A[0:3, 3:6] = np.eye(3)
    A[3:6, 0:3], A[3:6, 3:6] = M, W
    A[3:6, 6:9] = np.eye(3) / mass
    A[3:6, 9] = M @ c
    E = expm(A * h)
    return E[:6, :6], E[:6, 6:9], E[:6, 9]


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
        """Torque-free Euler equations, J w' = -w x J w (body = principal axes)."""
        return -np.cross(w, self.J * w) / self.J

    def _extend(self, t_end):
        """RK4 on plain floats (np.cross on 3-vectors is ~20x slower and this
        runs thousands of steps per re-plan)."""
        J1, J2, J3 = (float(v) for v in self.J)
        a1, a2, a3 = (J2 - J3) / J1, (J3 - J1) / J2, (J1 - J2) / J3

        def f(x, y, z):
            return a1 * y * z, a2 * z * x, a3 * x * y

        h = STEP
        while self._t[-1] < t_end:
            x, y, z = (float(v) for v in self._w[-1])
            k1 = f(x, y, z)
            k2 = f(x + h / 2 * k1[0], y + h / 2 * k1[1], z + h / 2 * k1[2])
            k3 = f(x + h / 2 * k2[0], y + h / 2 * k2[1], z + h / 2 * k2[2])
            k4 = f(x + h * k3[0], y + h * k3[1], z + h * k3[2])
            x1 = x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y1 = y + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            z1 = z + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            # body rate: right-multiply the rotation over the step (midpoint rate)
            self._Q.append(self._Q[-1] @ rotation(0.5 * (x + x1) * h, 0.5 * (y + y1) * h,
                                                  0.5 * (z + z1) * h))
            self._w.append(np.array([x1, y1, z1]))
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
    vF = Rt.T @ (v - vt) - cross(w_F, r)
    return np.concatenate((r, vF)), dict(Rt=Rt, Rc=Rc, wc=wc, wt=wt, p=p, v=v, pt=pt, vt=vt)


def cross(a, b):
    """3-vector cross product (np.cross is ~10x slower; this runs every step)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])
