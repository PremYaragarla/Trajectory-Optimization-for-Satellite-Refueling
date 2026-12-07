"""FMT* warm start: a collision-free, low-fuel, flyable path to the hold point.

Fast Marching Tree under Clohessy-Wiltshire dynamics (Starek, Schmerling, Maher,
Barbee & Pavone, arXiv 1601.00042, Alg. 1), ported from John Nitsos's
fast_tree.py (fmt_ipopt_docking branch) onto this folder's CollisionChecker.

  state     x = [r, v], chaser port relative to the target port, in the target frame
            F (turns with the target; target_frame.py), m, m/s. The target's hulls do
            not move in F, so the collision checks are the same as for a still target.
  samples   Halton points over positions (box around start, goal and the
            obstacle) and velocities (|v_i| <= FMT_V_MAX), kept if is_free
  edges     two-impulse coast between two states in time T:
                x_f = Phi(T) (x_0 + B dv1) + B dv2,  cost |dv1| + |dv2| (m/s),
            minimised over FMT_DURATIONS. Phi is the rotating-frame model of
            target_frame.py (Coriolis, centrifugal, gravity gradient) with the spin and
            the gravity gradient frozen at t = 0; solver.py then uses the exact
            time-varying model. It is linear in rho = r + c (c: port relative to
            the target CoM), so the tree works in rho internally.
  search    neighbours = samples reachable with cost < j_max; edges are
            checked lazily, every FMT_EDGE_DT s along the coast arc.
"""

import time

import mujoco
import numpy as np
from config import (
    BOUNDS,
    FMT_DURATIONS,
    FMT_EDGE_DT,
    FMT_J_MAX,
    FMT_PAD,
    FMT_SAMPLES,
    FMT_V_MAX,
    MASS,
)
from scipy.linalg import expm
from scipy.stats import qmc

B = np.vstack([np.zeros((3, 3)), np.eye(3)])


class FastTree:
    def __init__(self, checker, motion, r_eci_km, v_eci_km_s, durations=FMT_DURATIONS,
                 box=None):
        """checker: is_free(r); motion: c and matrices() (target_frame.py). durations: the
        coast times tried per edge (s); box: (lo, hi) position sampling box, or None
        for the obstacle's extent + FMT_PAD (needs a CollisionChecker)."""
        self.checker, self.durations, self.box = checker, tuple(durations), box
        self.c = np.r_[motion.c, np.zeros(3)]  # state offset r -> rho
        M, W = motion.matrices([0.0], r_eci_km, v_eci_km_s)
        A = np.zeros((6, 6))
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 0:3], A[3:6, 3:6] = M[0], W[0]
        step = expm(A * FMT_EDGE_DT)
        self.Phi = [np.eye(6)]  # Phi(k * FMT_EDGE_DT)
        for _ in range(int(round(max(self.durations) / FMT_EDGE_DT))):
            self.Phi.append(step @ self.Phi[-1])

    def _phi(self, T):
        return self.Phi[int(round(T / FMT_EDGE_DT))]

    def costs_to(self, A, X):
        """Steering cost J[i, j] from state A[i] to state X[j] (two-impulse delta-v,
        m/s) and its best duration."""
        A, X = A + self.c, X + self.c
        J = np.full((len(A), len(X)), np.inf)
        Tbest = np.zeros_like(J)
        for T in self.durations:
            P = self._phi(T)
            Minv = np.linalg.inv(np.hstack([P @ B, B]))
            dV = (X[None, :, :] - (A @ P.T)[:, None, :]) @ Minv.T  # [dv1, dv2]
            c = np.linalg.norm(dV[..., 0:3], axis=-1) + np.linalg.norm(dV[..., 3:6], axis=-1)
            better = c < J
            J[better], Tbest[better] = c[better], T
        return J, Tbest

    def _costs(self, X):
        """Pairwise steering cost J[i, j] (i -> j) and its best duration."""
        J, Tbest = self.costs_to(X, X)
        np.fill_diagonal(J, np.inf)
        return J, Tbest

    def steer(self, x0, xf, T):
        P = self._phi(T)
        x0, xf = x0 + self.c, xf + self.c
        dv = np.linalg.solve(np.hstack([P @ B, B]), xf - P @ x0)
        return dv[0:3], dv[3:6]

    def edge_states(self, x0, xf, T):
        """States every FMT_EDGE_DT s along the coast arc (after dv1, before dv2)."""
        x = x0 + self.c + B @ self.steer(x0, xf, T)[0]
        n = int(round(T / FMT_EDGE_DT)) + 1
        return np.array([self.Phi[k] @ x for k in range(n)]) - self.c

    def _edge_free(self, x0, xf, T):
        return all(self.checker.is_free(s[0:3]) for s in self.edge_states(x0, xf, T)[1:])

    def _samples(self, start, goal, seed):
        c = self.checker
        if self.box is not None:
            lo, hi = self.box
        else:
            lo, hi = self._extent(start, goal)
        h = qmc.Halton(d=6, seed=seed).random(4 * FMT_SAMPLES)
        S = np.hstack([lo + h[:, 0:3] * (hi - lo), FMT_V_MAX * (2 * h[:, 3:6] - 1)])
        return np.array([s for s in S if c.is_free(s[0:3])][:FMT_SAMPLES])

    def _extent(self, start, goal):
        m, d, c = self.checker.m, self.checker.d, self.checker
        d.qpos[:] = c.q_ref
        mujoco.mj_kinematics(m, d)
        obst = np.flatnonzero(m.geom_contype == 1)
        ext = np.vstack([d.geom_xpos[obst] - m.geom_rbound[obst, None],
                         d.geom_xpos[obst] + m.geom_rbound[obst, None]]) - c.target_port
        pts = np.vstack([start, goal, ext])
        return (np.maximum(pts.min(0) - FMT_PAD, BOUNDS[:, 0]),
                np.minimum(pts.max(0) + FMT_PAD, BOUNDS[:, 1]))

    def plan(self, x_start, goal, seed=0):
        """FMT* from the state x_start (r, v in F) to goal (a position, at rest in F).
        Returns a dict with the nodes X, parents, the path (node indices), edges,
        fuel and duration."""
        tic = time.perf_counter()
        x_start, x_goal = np.asarray(x_start, float), np.r_[goal, np.zeros(3)]
        start = x_start[0:3]
        X = np.vstack([x_start, x_goal, self._samples(start, goal, seed)])
        J, T = self._costs(X)
        M, S, G = len(X), 0, 1
        j_max = FMT_J_MAX
        for _ in range(6):  # widen the threshold if the tree gets stuck
            cost, parent = np.full(M, np.inf), np.full(M, -1)
            cost[S] = 0.0
            unvisited, open_ = np.ones(M, bool), np.zeros(M, bool)
            unvisited[S], open_[S] = False, True
            z = S
            while z != G:
                new = []
                for x in np.flatnonzero(unvisited & (J[z] < j_max)):
                    cand = np.flatnonzero(open_ & (J[:, x] < j_max))
                    y = cand[np.argmin(cost[cand] + J[cand, x])]
                    if self._edge_free(X[y], X[x], T[y, x]):
                        parent[x], cost[x] = y, cost[y] + J[y, x]
                        new.append(x)
                unvisited[new], open_[new], open_[z] = False, True, False
                if not open_.any():
                    break
                z = np.flatnonzero(open_)[np.argmin(cost[open_])]
            if z == G:
                break
            j_max *= 1.5
        else:
            raise RuntimeError("FMT* found no path; raise FMT_SAMPLES or FMT_J_MAX")
        path = [G]
        while path[-1] != S:
            path.append(parent[path[-1]])
        path = path[::-1]
        edges = [dict(x0=X[a], xf=X[b], T=T[a, b], dv=self.steer(X[a], X[b], T[a, b]))
                 for a, b in zip(path[:-1], path[1:])]
        # fuel: the search cost (sum of impulse magnitudes); fuel_l1: the same impulses
        # per axis (|dvx|+|dvy|+|dvz|), comparable with the IPOPT and flown delta-v.
        fuel_l1 = float(sum(np.abs(np.asarray(e["dv"], float)).sum() for e in edges))
        return dict(X=X, J=J, T_edge=T, parent=parent, path=path, edges=edges, j_max=j_max,
                    fuel=float(cost[G]), fuel_l1=fuel_l1,
                    duration=float(sum(e["T"] for e in edges)),
                    plan_time=time.perf_counter() - tic)

    def cost_to_go(self, tree):
        """Fuel (m/s) from every node of `tree` to its goal (node 1): FMT* run
        backward from the goal over the same nodes and threshold, with the same
        lazy edge checks. Unreachable nodes get inf. Returns (cost, next node)."""
        X, J, T, j_max = tree["X"], tree["J"], tree["T_edge"], tree["j_max"]
        M, G = len(X), 1
        cost, nxt = np.full(M, np.inf), np.full(M, -1)
        cost[G] = 0.0
        unvisited, open_ = np.ones(M, bool), np.zeros(M, bool)
        unvisited[G], open_[G] = False, True
        z = G
        while True:
            new = []
            for x in np.flatnonzero(unvisited & (J[:, z] < j_max)):  # edges x -> z
                cand = np.flatnonzero(open_ & (J[x] < j_max))
                y = cand[np.argmin(cost[cand] + J[x, cand])]
                if self._edge_free(X[x], X[y], T[x, y]):
                    nxt[x], cost[x] = y, cost[y] + J[x, y]
                    new.append(x)
            unvisited[new], open_[new], open_[z] = False, True, False
            if not open_.any():
                return cost, nxt
            z = np.flatnonzero(open_)[np.argmin(cost[open_])]

    def trajectory(self, tree):
        """Dense path every FMT_EDGE_DT s: times t, states x (coast velocity), and
        the impulses as (time, dv) pairs."""
        t, xs, impulses, t0 = [0.0], [tree["edges"][0]["x0"]], [], 0.0
        for e in tree["edges"]:
            s = self.edge_states(e["x0"], e["xf"], e["T"])
            xs.extend(s[1:])
            t.extend(t0 + FMT_EDGE_DT * np.arange(1, len(s)))
            impulses += [(t0, e["dv"][0]), (t0 + e["T"], e["dv"][1])]
            t0 += e["T"]
        return np.array(t), np.array(xs), impulses


def warm_start(ft, tree, N):
    """(T, guess) on the solver's N-interval grid, the layout TrajectorySolver.solve
    takes: states from the coast arcs, each impulse spread over its interval."""
    t_d, x_d, impulses = ft.trajectory(tree)
    T = t_d[-1]
    t = np.linspace(0.0, T, N + 1)
    x = np.stack([np.interp(t, t_d, x_d[:, i]) for i in range(6)], 1)
    x[0], x[-1] = tree["X"][0], tree["X"][1]  # exact start state and goal (at rest in F)
    dt = T / N
    u = np.zeros((N, 3))
    for ti, dv in impulses:
        u[min(int(ti // dt), N - 1)] += MASS * dv / dt
    return T, dict(t=t, x=x, u=u)
