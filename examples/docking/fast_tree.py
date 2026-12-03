"""FMT* warm start: a quick, collision-free, low-fuel path to the docking axis.

Fast Marching Tree under Clohessy-Wiltshire dynamics, as in Starek, Schmerling,
Maher, Barbee & Pavone, "Fast, Safe, and Propellant-Efficient Spacecraft
Planning under Clohessy-Wiltshire-Hill Dynamics" (arXiv 1601.00042), Alg. 1:

  state     x = [p, v], chaser docking port, mjorbit world frame (m, m/s)
  samples   Halton sequence over a box of positions and velocities, kept if the
            hulls (make_collision_mesh.CollisionMesh) are clear by SAFETY m
  steering  two-impulse transfer between two states in time T (paper Eq. 14):
                x_f = Phi(T) (x_0 + B dv1) + B dv2
                [Phi(T) B, B] [dv1; dv2] = x_f - Phi(T) x_0
            cost J = |dv1| + |dv2|, minimised over a grid of durations T.
            Phi is the CW state transition matrix, with the gravity gradient
            frozen at plan time (the target here is inertially fixed, so the
            world frame is used; ipopt_solver.py uses the exact time-varying model).
  neighbours  samples reachable with J < j_max (cost threshold, paper's J-bar)
  edges     checked lazily for collision, every EDGE_DT s along the coast arc.

The goal is a hold point on the target's docking axis, at rest; the last
straight-in leg to the port is left to ipopt_solver.py.

    pixi run python examples/docking/fast_tree.py --plot     # plan only, top-view plot
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc

from straight_dock_solver import radial_directions

DURATIONS = (30.0, 60.0, 90.0, 120.0, 180.0, 240.0)  # s, steering durations tried
EDGE_DT = 5.0  # s between collision checks along an edge
B = np.vstack([np.zeros((3, 3)), np.eye(3)])


class FastTree:
    def __init__(self, cm, r_eci_km, v_eci_km_s, n=400, j_max=0.3, v_max=0.2,
                 safety=3.0, pad=30.0, seed=0):
        """cm: CollisionMesh. n samples, cost threshold j_max (m/s), sample
        speeds up to v_max (m/s), hull clearance safety (m), box padding (m)."""
        self.cm, self.n, self.j_max, self.v_max = cm, n, j_max, v_max
        self.safety, self.pad, self.seed = safety, pad, seed
        nn, rhat = radial_directions(r_eci_km, v_eci_km_s, [0.0])
        A = np.zeros((6, 6))
        A[0:3, 3:6] = np.eye(3)
        A[3:6, 0:3] = nn**2 * (3 * np.outer(rhat[0], rhat[0]) - np.eye(3))
        step = expm(A * EDGE_DT)
        kmax = int(max(DURATIONS) / EDGE_DT)
        self.Phi = [np.eye(6)]  # Phi(k * EDGE_DT)
        for _ in range(kmax):
            self.Phi.append(step @ self.Phi[-1])

    def _phi(self, T):
        return self.Phi[int(round(T / EDGE_DT))]

    def _costs(self, X):
        """Pairwise steering cost J[i, j] (i -> j), best duration and impulses."""
        M = len(X)
        J = np.full((M, M), np.inf)
        Tbest = np.zeros((M, M))
        for T in DURATIONS:
            P = self._phi(T)
            Minv = np.linalg.inv(np.hstack([P @ B, B]))
            res = X[None, :, :] - (X @ P.T)[:, None, :]  # x_j - Phi x_i
            dV = res @ Minv.T
            c = np.linalg.norm(dV[..., 0:3], axis=-1) + np.linalg.norm(dV[..., 3:6], axis=-1)
            better = c < J
            J[better], Tbest[better] = c[better], T
        np.fill_diagonal(J, np.inf)
        return J, Tbest

    def steer(self, x0, xf, T):
        P = self._phi(T)
        dv = np.linalg.solve(np.hstack([P @ B, B]), xf - P @ x0)
        return dv[0:3], dv[3:6]

    def edge_states(self, x0, xf, T):
        """States every EDGE_DT s along the steering arc (after dv1, before dv2)."""
        dv1, _ = self.steer(x0, xf, T)
        x = x0 + B @ dv1
        return np.array([self.Phi[k] @ x for k in range(int(round(T / EDGE_DT)) + 1)])

    def _edge_free(self, x0, xf, T):
        return not any(self.cm.hit(s[0:3], self.safety) for s in self.edge_states(x0, xf, T)[1:])

    def _samples(self, x_start, x_goal):
        tgt = self.cm.m.geom_contype[self.cm.coll] == 1
        ids = self.cm.coll[tgt]
        lo = np.min(np.vstack([x_start[0:3], x_goal[0:3],
                               self.cm.d.geom_xpos[ids] - self.cm.m.geom_rbound[ids, None]]), 0)
        hi = np.max(np.vstack([x_start[0:3], x_goal[0:3],
                               self.cm.d.geom_xpos[ids] + self.cm.m.geom_rbound[ids, None]]), 0)
        lo, hi = lo - self.pad, hi + self.pad
        h = qmc.Halton(d=6, seed=self.seed).random(4 * self.n)
        S = np.hstack([lo + h[:, 0:3] * (hi - lo), self.v_max * (2 * h[:, 3:6] - 1)])
        free = [s for s in S if not self.cm.hit(s[0:3], self.safety)]
        return np.array(free[: self.n])

    def plan(self, x_start, x_goal):
        """FMT* (paper Algorithm 1) from x_start to x_goal. Returns a dict with the
        nodes, parents, the path (node indices) and its edges (x0, xf, T, dv1, dv2)."""
        tic = time.perf_counter()
        X = np.vstack([x_start, x_goal, self._samples(x_start, x_goal)])
        J, T = self._costs(X)
        M, start, goal = len(X), 0, 1
        j_max = self.j_max
        for _attempt in range(4):  # widen the threshold if the tree gets stuck
            cost = np.full(M, np.inf)
            parent = np.full(M, -1)
            cost[start] = 0.0
            unvisited = np.ones(M, bool)
            unvisited[start] = False
            open_ = np.zeros(M, bool)
            open_[start] = True
            z, ok = start, False
            while True:
                if z == goal:
                    ok = True
                    break
                new = []
                for x in np.flatnonzero(unvisited & (J[z] < j_max)):
                    cand = np.flatnonzero(open_ & (J[:, x] < j_max))
                    y = cand[np.argmin(cost[cand] + J[cand, x])]
                    if self._edge_free(X[y], X[x], T[y, x]):
                        parent[x], cost[x] = y, cost[y] + J[y, x]
                        new.append(x)
                unvisited[new] = False
                open_[new] = True
                open_[z] = False
                if not open_.any():
                    break
                z = np.flatnonzero(open_)[np.argmin(cost[open_])]
            if ok:
                break
            j_max *= 1.5
        path = [goal] if ok else []
        while ok and path[-1] != start:
            path.append(parent[path[-1]])
        path = path[::-1]
        edges = []
        for a, b in zip(path[:-1], path[1:]):
            dv1, dv2 = self.steer(X[a], X[b], T[a, b])
            edges.append(dict(x0=X[a], xf=X[b], T=T[a, b], dv1=dv1, dv2=dv2))
        return dict(success=ok, X=X, parent=parent, path=path, edges=edges, j_max=j_max,
                    fuel=float(cost[goal]) if ok else np.inf,
                    duration=float(sum(e["T"] for e in edges)),
                    plan_time=time.perf_counter() - tic)

    def trajectory(self, tree):
        """Dense path every EDGE_DT s: times t, states x (N, 6) (coasting velocity)
        and the impulses as (time, dv) pairs."""
        t, xs, impulses, t0 = [0.0], [tree["edges"][0]["x0"]], [], 0.0
        for e in tree["edges"]:
            s = self.edge_states(e["x0"], e["xf"], e["T"])
            xs.extend(s[1:])
            t.extend(t0 + EDGE_DT * np.arange(1, len(s)))
            impulses += [(t0, e["dv1"]), (t0 + e["T"], e["dv2"])]
            t0 += e["T"]
        return np.array(t), np.array(xs), impulses


def main():
    from collision_avoidance import circular_orbit_eci
    from make_collision_mesh import SCENE, CollisionMesh, make_collision_xml
    from mjorbit.constants import R_EARTH

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs=3, default=(-20.0, -90.0, 5.0))
    ap.add_argument("--hold", type=float, default=20.0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    cm = CollisionMesh(make_collision_xml(SCENE))
    r, v = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    ft = FastTree(cm, r, v)
    x_goal = np.r_[cm.port + args.hold * cm.axis, np.zeros(3)]
    tree = ft.plan(np.r_[args.start, np.zeros(3)], x_goal)
    print(f"FMT*: success {tree['success']}, {len(tree['X'])} nodes, {len(tree['path']) - 1} edges, "
          f"fuel {tree['fuel']:.3f} m/s, duration {tree['duration']:.0f} s, "
          f"j_max {tree['j_max']:.2f} m/s, planned in {tree['plan_time']:.2f} s")
    if args.plot:
        import matplotlib.pyplot as plt
        _, xs, _ = ft.trajectory(tree)
        fig, ax = plt.subplots(figsize=(7, 7))
        draw_top_view(ax, cm, tree, xs)
        fig.savefig("fast_tree.png", dpi=120)
        print("wrote fast_tree.png")


def draw_top_view(ax, cm, tree, path_xs):
    """Top view (x-y): target hulls, tree, FMT* path, port and approach axis."""
    m, d = cm.m, cm.d
    cm._place(cm.port + 1e3 * cm.axis)  # move the chaser out of the way
    for g in cm.coll[m.geom_contype[cm.coll] == 1]:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        ax.plot(w[::7, 0], w[::7, 1], ".", ms=1, color="0.6")
    X, par = tree["X"], tree["parent"]
    for i in np.flatnonzero(par >= 0):
        ax.plot(*np.c_[X[par[i], 0:2], X[i, 0:2]], color="0.8", lw=0.5)
    ax.plot(path_xs[:, 0], path_xs[:, 1], color="tab:orange", lw=2, label="FMT* path")
    ax.plot(*X[0, 0:2], "go", label="start")
    ax.plot(*X[1, 0:2], "ko", label="hold point")
    ax.plot(*cm.port[0:2], "rs", label="target port")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(loc="lower right")


if __name__ == "__main__":
    main()
