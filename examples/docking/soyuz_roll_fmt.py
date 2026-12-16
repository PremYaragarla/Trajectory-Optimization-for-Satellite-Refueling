"""FMT* warm start: a quick, low-fuel, collision-free path to the meet point.

Fast Marching Tree (Starek et al., arXiv 1601.00042, Alg. 1) under
Clohessy-Wiltshire (CW) dynamics, in mjorbit's world frame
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
    def __init__(self, G, free, n=400, j_max=0.3, v_max=0.2, seed=0):
        self.free, self.n, self.j_max, self.v_max, self.seed = free, n, j_max, v_max, seed
        A = np.block([[np.zeros((3, 3)), np.eye(3)], [G, np.zeros((3, 3))]])
        k_max = int(max(DURATIONS) / EDGE_DT)
        self.Phi = [expm(A * EDGE_DT * k) for k in range(k_max + 1)]

    def phi(self, T):
        return self.Phi[int(round(T / EDGE_DT))]

    def steer(self, x0, xf, T):
        P = self.phi(T)
        dv = np.linalg.solve(np.hstack([P @ B, B]), xf - P @ x0)
        return dv[:3], dv[3:]

    def arc(self, x0, xf, T):
        x = x0 + B @ self.steer(x0, xf, T)[0]
        return np.array([self.Phi[k] @ x for k in range(int(round(T / EDGE_DT)) + 1)])

    def costs(self, X):
        """Cost J[i, j] of the best transfer i -> j and its duration T[i, j]."""
        J, T = np.full((len(X), len(X)), np.inf), np.zeros((len(X), len(X)))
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
        S = np.hstack([lo + h[:, :3] * (hi - lo), self.v_max * (2 * h[:, 3:] - 1)])
        return S[self.free(S[:, :3])][: self.n]

    def plan(self, x_start, x_goal, centre):
        tic = time.perf_counter()
        X = np.vstack([x_start, x_goal, self.samples(x_start, x_goal, centre)])
        J, T = self.costs(X)
        M, start, goal, j_max = len(X), 0, 1, self.j_max
        for _ in range(4):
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

        t, xs, impulses, t0 = [0.0], [X[start]], [], 0.0
        for a, b in zip(path[:-1], path[1:]):
            dv1, dv2 = self.steer(X[a], X[b], T[a, b])
            impulses += [(t0, dv1), (t0 + T[a, b], dv2)]
            arc = self.arc(X[a], X[b], T[a, b])
            t += list(t0 + EDGE_DT * np.arange(1, len(arc)))
            xs += list(arc[1:])
            t0 += T[a, b]
        xs[-1] = X[goal]
        return dict(t=np.array(t), x=np.array(xs), impulses=impulses, hops=len(path) - 1,
                    fuel=float(cost[goal]), duration=t0, plan_time=time.perf_counter() - tic)
