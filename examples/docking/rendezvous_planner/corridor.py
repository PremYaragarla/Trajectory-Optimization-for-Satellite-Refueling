"""Safe corridor: separating planes between the chaser and each obstacle hull.

For segment k (node k -> k+1) and each obstacle hull j near it, an LP finds the
maximum-margin plane n.x = c with the hull on one side and the chaser, swept
along the segment, on the other. The chaser only translates (fixed attitude),
so moving its port to r moves every chaser vertex v to v + r, and "chaser at
least `clearance` beyond the plane" is one linear inequality on the port:

    n . r >= b = c + clearance - min_v n . v

Pruning: hulls a cheap bound puts out of reach this round get no plane. The
solver's trust region (nodes move <= TRUST_RADIUS per round) makes that safe.
"""

import mujoco
import numpy as np
from config import (
    CLEARANCE,
    OBSTACLE_BODY,
    PRUNE_DIST,
    ROBOT_BODY,
    TRUST_RADIUS,
)
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


class Corridor:
    def __init__(self, checker, clearance=CLEARANCE):
        m, d = checker.m, checker.d
        self.clearance = clearance
        root = m.body_rootid[m.geom_bodyid]
        coll = (m.geom_contype | m.geom_conaffinity) > 0

        def hull_vertices(g):  # world hull vertices, relative to the target port
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V = d.geom_xpos[g] + m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T
            return V[ConvexHull(V).vertices] - checker.target_port

        d.qpos[:] = checker.to_qpos(np.zeros(3))  # chaser port at r = 0
        mujoco.mj_kinematics(m, d)
        robot = np.flatnonzero(coll & (root == m.body(ROBOT_BODY).id))
        obstacle = np.flatnonzero(coll & (root == m.body(OBSTACLE_BODY).id))
        V = np.vstack([hull_vertices(g) for g in robot])
        self.chaser = V[ConvexHull(V).vertices]  # one convex shape (conservative)
        self.obstacles = [hull_vertices(g) for g in obstacle]
        # Bounding spheres for pruning.
        self.ch_center = self.chaser.mean(axis=0)
        self.ch_radius = np.linalg.norm(self.chaser - self.ch_center, axis=1).max()
        self.centers = np.array([o.mean(axis=0) for o in self.obstacles])
        self.radii = np.array([np.linalg.norm(o - c, axis=1).max()
                               for o, c in zip(self.obstacles, self.centers)])

    def lower_bound(self, a, b):
        """Per hull, a lower bound on its gap to the chaser swept from port a to b."""
        p0, seg = a + self.ch_center, b - a
        t = np.clip((self.centers - p0) @ seg / max(seg @ seg, 1e-12), 0.0, 1.0)
        closest = p0 + t[:, None] * seg
        return np.linalg.norm(self.centers - closest, axis=1) - self.radii - self.ch_radius

    @staticmethod
    def plane(obs, chs):
        """Max-margin plane: maximise s s.t. n.o <= c (obstacle), n.v >= c + s
        (chaser), |n_i| <= 1. Returns unit n, c, margin. If the two overlap the
        LP optimum is n = 0: returns n = 0, c = 0, margin = -inf, which as a
        corridor plane (0 . r >= clearance) is infeasible, so slack reports it."""
        A = np.vstack([np.hstack([obs, -np.ones((len(obs), 1)), np.zeros((len(obs), 1))]),
                       np.hstack([-chs, np.ones((len(chs), 2))])])
        res = linprog([0, 0, 0, 0, -1], A_ub=A, b_ub=np.zeros(len(A)), method="highs",
                      bounds=[(-1, 1)] * 3 + [(None, None)] * 2)
        n, c, s = res.x[0:3], res.x[3], res.x[4]
        scale = np.linalg.norm(n)
        if scale < 1e-9:  # overlapping: no separating plane
            return np.zeros(3), 0.0, -np.inf
        return n / scale, c / scale, s / scale

    def gap(self, r):
        """Lower bound on the chaser-obstacle distance with the port at r (exact LPs)."""
        r = np.asarray(r, float)
        lb = self.lower_bound(r, r)
        near = np.flatnonzero(lb < self.clearance + 5.0)
        if near.size == 0:
            return float(lb.min())
        return min(self.plane(self.obstacles[j], self.chaser + r)[2] for j in near)

    def build(self, nodes):
        """Planes around port positions nodes (K, 3). Returns normals (K, J, 3),
        offsets (K, J) (unused slots: 0 . r >= -1e9), and the closest plane margin."""
        nodes = np.asarray(nodes, float)
        K = len(nodes)
        skip_gap = TRUST_RADIUS + self.clearance
        planes, closest = [], np.inf
        for k in range(K):
            a, b = nodes[k], nodes[min(k + 1, K - 1)]
            chs = np.vstack([self.chaser + a, self.chaser + b])  # chaser swept a -> b
            seg = b - a
            planes.append([])
            for j in np.flatnonzero(self.lower_bound(a, b) < PRUNE_DIST):
                # Cheap exact test along the centre-to-segment direction: far enough
                # that no node can reach it this round -> no plane needed.
                p0 = a + self.ch_center
                t = np.clip((self.centers[j] - p0) @ seg / max(seg @ seg, 1e-12), 0.0, 1.0)
                n = p0 + t * seg - self.centers[j]
                n /= max(np.linalg.norm(n), 1e-12)
                if (chs @ n).min() - (self.obstacles[j] @ n).max() > skip_gap:
                    continue
                n, c, margin = self.plane(self.obstacles[j], chs)
                closest = min(closest, margin)
                planes[k].append((n, c + self.clearance - (self.chaser @ n).min()))
        J = max(1, max(len(p) for p in planes))
        normals, offsets = np.zeros((K, J, 3)), np.full((K, J), -1e9)
        for k, plist in enumerate(planes):
            for i, (n, b) in enumerate(plist):
                normals[k, i], offsets[k, i] = n, b
        return normals, offsets, closest
