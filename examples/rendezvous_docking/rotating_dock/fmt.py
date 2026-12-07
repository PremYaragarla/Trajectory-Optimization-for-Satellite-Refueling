"""FMT* warm start: a quick, low-fuel, collision-free path to the meet point.

Copy of final_docking's soyuz_roll_fmt.py, planned in the target port frame F
(target_frame.py) instead of the world frame. Fast Marching Tree (Starek et al.,
arXiv 1601.00042, Alg. 1):

  state     x = [r, v], chaser port relative to the target port in F (m, m/s)
  dynamics  rho'' = M rho + W rho',  rho = r + c  (target_frame.py), with the target
            spin and the gravity gradient frozen at plan time (IPOPT then
            uses the time-varying model)
  samples   Halton points in a box of positions, kept if they are outside the
            keep-out spheres; velocities within v_max of *inertial rest*
            (v = -w x rho = W rho / 2 in F), not of rest in F: far off the spin
            axis a chaser at rest in space moves fast in F, and samples at rest
            in F would make every edge pay to co-rotate (or find no path)
  edges     two-impulse transfer in time T:  x_f = Phi(T)(x_0 + B dv1) + B dv2,
            cost |dv1| + |dv2| (delta-v, m/s), best T from DURATIONS;
            collision-checked every EDGE_DT s along the coasting arc
  result    the cheapest tree path start -> goal, as states every EDGE_DT s
            plus the impulses; IPOPT uses it as its initial guess.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc

DURATIONS = (30.0, 60.0, 90.0, 120.0, 180.0, 240.0)  # s
EDGE_DT = 5.0  # s
B = np.vstack([np.zeros((3, 3)), np.eye(3)])


class FMT:
    def __init__(self, M, W, c, free, n=400, j_max=0.3, v_max=0.2, seed=0):
        """M, W: target_frame.py's matrices at plan time; c: target port relative to its
        CoM (F). free(P) -> bool array, True if the positions P (k, 3) are outside
        the keep-out zones."""
        self.free, self.n, self.j_max, self.v_max, self.seed = free, n, j_max, v_max, seed
        self.c = np.r_[c, np.zeros(3)]  # x -> [rho, v]
        self.Wh = 0.5 * np.asarray(W)  # rho -> F velocity of inertial rest (-w x rho)
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [M, W]])
        k_max = int(max(DURATIONS) / EDGE_DT)
        self.Phi = [expm(A * EDGE_DT * k) for k in range(k_max + 1)]  # Phi at 0, 5, 10, ... s

    def phi(self, T):
        return self.Phi[int(round(T / EDGE_DT))]

    def steer(self, x0, xf, T):
        """Two impulses (dv1 at the start, dv2 at the end) taking x0 to xf in T s."""
        P = self.phi(T)
        x0, xf = x0 + self.c, xf + self.c
        dv = np.linalg.solve(np.hstack([P @ B, B]), xf - P @ x0)
        return dv[:3], dv[3:]

    def arc(self, x0, xf, T):
        """States every EDGE_DT s along the transfer (after dv1)."""
        x = x0 + self.c + B @ self.steer(x0, xf, T)[0]
        return np.array([self.Phi[k] @ x for k in range(int(round(T / EDGE_DT)) + 1)]) - self.c

    def costs(self, X):
        """Cost J[i, j] of the best transfer i -> j and its duration T[i, j]."""
        J, T = np.full((len(X), len(X)), np.inf), np.zeros((len(X), len(X)))
        X = X + self.c
        for d in DURATIONS:
            P = self.phi(d)
            dv = (X[None] - (X @ P.T)[:, None]) @ np.linalg.inv(np.hstack([P @ B, B])).T
            c = np.linalg.norm(dv[..., :3], axis=-1) + np.linalg.norm(dv[..., 3:], axis=-1)
            better = c < J
            J[better], T[better] = c[better], d
        np.fill_diagonal(J, np.inf)
        return J, T

    def samples(self, x_start, x_goal, centre, pad=40.0):
        lo = np.minimum(np.minimum(x_start[:3], x_goal[:3]), centre) - pad
        hi = np.maximum(np.maximum(x_start[:3], x_goal[:3]), centre) + pad
        h = qmc.Halton(d=6, seed=self.seed).random(4 * self.n)
        P = lo + h[:, :3] * (hi - lo)
        S = np.hstack([P, (P + self.c[:3]) @ self.Wh.T + self.v_max * (2 * h[:, 3:] - 1)])
        return S[self.free(S[:, :3])][: self.n]

    def plan(self, x_start, x_goal, centre):
        """FMT* from x_start to x_goal (6-vectors). centre: keep-out centre (sample box)."""
        tic = time.perf_counter()
        X = np.vstack([x_start, x_goal, self.samples(x_start, x_goal, centre)])
        J, T = self.costs(X)
        M, start, goal, j_max = len(X), 0, 1, self.j_max
        for _ in range(4):  # widen the neighbour radius if the tree gets stuck
            cost, parent = np.full(M, np.inf), np.full(M, -1)
            cost[start] = 0.0
            unvisited, open_ = np.ones(M, bool), np.zeros(M, bool)
            unvisited[start], open_[start] = False, True
            z, ok = start, False
            while True:
                if z == goal:
                    ok = True
                    break
                new = []
                for x in np.flatnonzero(unvisited & (J[z] < j_max)):
                    near = np.flatnonzero(open_ & (J[:, x] < j_max))
                    y = near[np.argmin(cost[near] + J[near, x])]
                    if self.free(self.arc(X[y], X[x], T[y, x])[:, :3]).all():
                        parent[x], cost[x] = y, cost[y] + J[y, x]
                        new.append(x)
                unvisited[new], open_[new], open_[z] = False, True, False
                if not open_.any():
                    break
                z = np.flatnonzero(open_)[np.argmin(cost[open_])]
            if ok:
                break
            j_max *= 1.5
        if not ok:
            raise RuntimeError("FMT* found no path; try another start")
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path = path[::-1]

        # Dense trajectory and impulses along the path.
        t, xs, impulses, t0 = [0.0], [X[start]], [], 0.0
        for a, b in zip(path[:-1], path[1:]):
            dv1, dv2 = self.steer(X[a], X[b], T[a, b])
            impulses += [(t0, dv1), (t0 + T[a, b], dv2)]
            arc = self.arc(X[a], X[b], T[a, b])
            t += list(t0 + EDGE_DT * np.arange(1, len(arc)))
            xs += list(arc[1:])
            t0 += T[a, b]
        xs[-1] = X[goal]  # arrive with the second impulse applied
        # fuel: the search cost (sum of impulse magnitudes); fuel_l1: the same impulses
        # per axis (|dvx|+|dvy|+|dvz|), comparable with the IPOPT and flown delta-v.
        fuel_l1 = float(sum(np.abs(dv).sum() for _, dv in impulses))
        return dict(t=np.array(t), x=np.array(xs), impulses=impulses, hops=len(path) - 1,
                    fuel=float(cost[goal]), fuel_l1=fuel_l1, duration=t0,
                    plan_time=time.perf_counter() - tic)
