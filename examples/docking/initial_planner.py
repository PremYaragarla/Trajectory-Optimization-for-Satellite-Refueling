"""SKELETON: global path planner whose output warm-starts the CasADi/IPOPT docking solver.

Pipeline (this file covers steps 1-3):
    1. RRT-Connect over the chaser docking-port position, checked against the
       exact MuJoCo collision hulls (same check as collision_avoidance.py).
    2. Shortcut the raw RRT path (remove zig-zags).
    3. Time-parameterize it into the `guess` dict DockingSolver.solve() accepts
       (examples/docking/straight_dock_solver.py on John's branches).
    4. (later) DockingSolver with keep-out spheres refines it; the mjorbit sim
       tracks the result and hulls_overlap verifies it.

Frame: everything here is the chaser port position RELATIVE to the target
port, in MuJoCo world axes (chief-centred, parallel to ECI), metres. That is
the same state DockingSolver uses (x = [r, v]), so the guess plugs straight in.

Every function body marked TODO is intentionally left for you to write.

    pixi run python examples/docking/initial_planner.py     # then open http://localhost:8080

The run always ends in the browser viewer (PlannerViz, bottom of the file),
which draws whatever stages are implemented so far: collision hulls, start,
hold point, sampling box, RRT trees, raw and shortcut paths, the timed guess,
keep-out spheres, and a chaser "ghost" you can slide along the path. Stages
that still raise NotImplementedError are skipped and reported in the terminal.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import casadi as ca
import mujoco
import numpy as np
from align_approach_sim import ATT_WN, TORQUE_MAX, J, attitude_error
from collision_avoidance import circular_orbit_eci, make_collision_model
from scipy.spatial import ConvexHull
from straight_dock_sim import track
from straight_dock_solver import DockingSolver

from mjorbit.constants import R_EARTH

# Scene: True = ISS collision from CoACD convex pieces (collision_avoidance_coacd.xml,
# made by make_coacd_iss.py); False = MuJoCo's one convex hull per ISS mesh (6 fat hulls).
USE_COACD = True
XML_PATH = Path(__file__).with_name(
    "collision_avoidance_coacd.xml" if USE_COACD else "collision_avoidance.xml")
OBSTACLE_BODY = "iss_main"  # top-level body treated as the obstacle
ROBOT_BODY = "soyuz"  # top-level body that moves (the chaser)
TARGET_SITE = "iss_dock_site"  # docking-port sites (frames in the XML)
ROBOT_SITE = "soyuz_dock_site"

# Planner settings (TODO: tune)
HOLD_DISTANCE = 30.0  # m, plan to a hold point this far out on the docking axis
BOUNDS = np.array([[-150.0, 150.0]] * 3)  # m, sampling box around the target port
STEP = 5.0  # m, max RRT extension per iteration
EDGE_RESOLUTION = 0.5  # m, spacing of collision checks along an edge
CLEARANCE = 2.0  # m, required gap to the hulls (margin for optimizer + tracking)
MAX_ITERS = 5000
SEED = 0

# Time-parameterization (TODO: tune; must respect the thrusters)
MASS = 7000.0  # kg, Soyuz <inertial> mass in the XML
V_MAX = 0.5  # m/s, cruise speed along the path
A_MAX = 0.5 * 400.0 / MASS  # m/s^2, half the thrust authority, leaves room to correct

# Optimizer (John's DockingSolver, used unchanged, set up like his align phase)
THRUST_MAX = 400.0  # N per body axis (XML); /sqrt(3) per world axis while turning
KEEP_OUT = 20.0  # m, the solver's only obstacle: a sphere around the target port
N_SOLVER = 40  # shooting intervals (also the number of guess intervals)

SCP_ROUNDS = 4  # corridor rebuilt around each solution, up to this many solves
CORRIDOR_BUFFER = 0.1  # m, extra clearance in the corridor planes
PRUNE_DIST = 25.0  # m, hulls farther than this (bounding-sphere bound) get no plane
TRUST_RADIUS = 10.0  # m, max move of a node per corridor round (keeps pruning safe)
assert PRUNE_DIST - TRUST_RADIUS > CLEARANCE + CORRIDOR_BUFFER

# Flying the plan (PlanTracker / fly_headless)
SIM_TIMESTEP = 0.01  # s, physics step (as in the viewer)
FLY_HOLD = 60.0  # s, keep holding the hold point after the plan ends
COLLISION_EVERY = 10  # steps between hull checks of the actual pose


class PathPlanner:
    """RRT-Connect in 3-D (chaser port position), exact-hull collision checks."""

    def __init__(self, xml_path=XML_PATH, clearance=CLEARANCE):
        # --- Collision model --------------------------------------------------
        # Plain MuJoCo copy of the scene: contacts on, NATIVECCD off, and
        # contype/conaffinity rewired so only obstacle <-> robot pairs collide.
        # Stored on self because is_free() needs them later; m and d below are
        # just short local names for the same two objects.
        self.m, self.d = make_collision_model(xml_path, OBSTACLE_BODY, ROBOT_BODY)
        m, d = self.m, self.d
        self.clearance = clearance

        # Clearance: give every collision geom a margin so MuJoCo also reports
        # pairs closer than `clearance` (contact.dist = the real gap, negative if
        # overlapping); is_free() then rejects any contact with dist < clearance.
        # After the rewiring, contype|conaffinity > 0 is exactly the obstacle
        # and robot collision geoms. A pair uses the larger of its two margins.
        coll = (m.geom_contype | m.geom_conaffinity) > 0
        m.geom_margin[coll] = clearance

        # For the viewer only: plan() can store its two RRT trees here as
        # [(points (n, 3), parents (n,)), (points, parents)], parent -1 = root.
        self.trees = None

        # --- Fixed geometry, read once at the initial (XML) pose ----------------
        mujoco.mj_kinematics(m, d)  # body/site positions and orientations from qpos
        self.q_ref = d.qpos.copy()  # target stays at this pose while planning

        # Target port: position, and the axis pointing out of it (-x of the site
        # frame; site_xmat is the world-from-site rotation, columns = site axes).
        tid = m.site(TARGET_SITE).id
        self.target_port = d.site_xpos[tid].copy()
        R_port = d.site_xmat[tid].reshape(3, 3).copy()
        self.dock_axis = -R_port[:, 0]

        # Chaser free joint: where its 7 qpos values (pos 3 + quat 4) start.
        self.robot_qadr = int(m.jnt_qposadr[m.body(ROBOT_BODY).jntadr[0]])

        # Chaser port in the chaser body frame: world offset rotated into the body.
        rid, bid = m.site(ROBOT_SITE).id, m.body(ROBOT_BODY).id
        R_body = d.xmat[bid].reshape(3, 3)
        self.port_offset = R_body.T @ (d.site_xpos[rid] - d.xpos[bid])

        # Planning attitude: the aligned (docking) attitude, i.e. the chaser
        # port frame equal to the target port frame. With R_site_in_body = the
        # chaser port's orientation relative to its body, the body must be at
        # R_port @ R_site_in_body^T. (Here both are identity-related, so this is
        # the ISS body attitude, but the formula works for any port orientation.)
        R_site_in_body = R_body.T @ d.site_xmat[rid].reshape(3, 3)
        self.robot_quat = np.zeros(4)
        mujoco.mju_mat2Quat(self.robot_quat, (R_port @ R_site_in_body.T).ravel())
        # Same attitude as a rotation matrix (world-from-body), computed once
        # because to_qpos() runs for every collision check.
        self.robot_R = np.zeros(9)
        mujoco.mju_quat2Mat(self.robot_R, self.robot_quat)
        self.robot_R = self.robot_R.reshape(3, 3)

        self.n_checks = 0  # is_free() calls, to see what the search costs

        print(f"[planner] dock axis {np.round(self.dock_axis, 3)}, "
              f"port offset {np.round(self.port_offset, 4)}")

    # --- Collision checking ----------------------------------------------------

    def to_qpos(self, r):
        """Full qpos with the chaser port at relative position r (m).

        The planner only knows where the chaser PORT should be; MuJoCo needs the
        chaser BODY origin. The port sits at body + R @ port_offset, so the body
        goes at port - R @ port_offset. Everything else (the ISS pose) comes from
        q_ref unchanged.
        """
        q = self.q_ref.copy()
        a = self.robot_qadr
        port_world = self.target_port + np.asarray(r, dtype=float)
        q[a : a + 3] = port_world - self.robot_R @ self.port_offset  # body position
        q[a + 3 : a + 7] = self.robot_quat  # body attitude (w, x, y, z)
        return q

    def is_free(self, r) -> bool:
        """True if the chaser hulls are >= clearance from the obstacle at r."""
        m, d = self.m, self.d
        self.n_checks += 1
        d.qpos[:] = self.to_qpos(r)
        mujoco.mj_kinematics(m, d)  # place every body/geom for this qpos
        mujoco.mj_collision(m, d)  # fills d.contact[:d.ncon] for pairs closer than the margin
        return not bool((d.contact.dist[: d.ncon] < self.clearance).any())

    def edge_free(self, a, b) -> bool:
        """True if every point every EDGE_RESOLUTION m along segment a->b is free.

        The check spacing must stay smaller than the thinnest obstacle piece, or
        a segment can step over it (tunnelling).
        """
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = int(np.ceil(np.linalg.norm(b - a) / EDGE_RESOLUTION)) + 1  # >= 2: both ends
        for p in np.linspace(a, b, n):
            if not self.is_free(p):
                return False  # stop at the first blocked point
        return True

    # --- Search ----------------------------------------------------------------

    def plan(self, start, goal, rng):
        """RRT-Connect from start to goal (relative positions, m). Returns (K, 3).
        TODO (standard RRT-Connect):
          * two trees (start, goal), each a list of points + parent indices;
            scipy.spatial.cKDTree or a brute-force argmin for nearest neighbour
          * loop up to MAX_ITERS: sample q uniformly in BOUNDS (bias ~5% to the
            other tree's root); EXTEND tree A toward q by <= STEP if edge_free;
            CONNECT tree B toward the new node repeatedly until blocked or reached
          * on connection: walk parents back in both trees and join the paths
          * swap A/B every iteration; raise if MAX_ITERS hit (no path found)
        Check is_free(start) and is_free(goal) first: if either fails, the
        problem is the endpoints, not the search.
        Store the trees in self.trees (format above) to see them in the viewer,
        including when the search fails.
        """
        trees = [
            {"pts": [np.asarray(start, float)], "par": [-1]},
            {"pts": [np.asarray(goal, float)], "par": [-1]},
        ]

        if not self.is_free(start):
            raise ValueError(f"start {start} is within clearance of the obstacle")
        if not self.is_free(goal):
            raise ValueError(f"goal {goal} is within clearance of the obstacle")

        def nearest(tree, q):
            P = np.asarray(tree["pts"], float)
            return int(np.argmin(np.sum((P - q) ** 2, axis=1)))

        def extend(tree, q):
            i = nearest(tree, q)
            p = tree["pts"][i]
            diff = q - p
            dist = np.linalg.norm(diff)
            new = q if dist <= STEP else p + diff * (STEP / dist)
            if not self.edge_free(p, new):
                return "trapped", None
            tree["pts"].append(new)
            tree["par"].append(i)
            return ("reached" if dist <= STEP else "advanced"), len(tree["pts"]) - 1

        def connect(tree, q):
            while True:  # keep stepping toward q until reached or blocked
                status, idx = extend(tree, q)
                if status != "advanced":
                    return status, idx

        def walk(tree, i):  # node i back up to the root
            out = []
            while i != -1:
                out.append(tree["pts"][i])
                i = tree["par"][i]
            return out

        a, b = trees
        for _ in range(MAX_ITERS):
            q = b["pts"][0] if rng.random() < 0.05 else rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])

            status, ia = extend(a, q)
            if status != "trapped":
                status_b, ib = connect(b, a["pts"][ia])
                if status_b == "reached":
                    half_a = walk(a, ia)[::-1]  # root_a ... meeting node
                    half_b = walk(b, ib)[1:]  # after meeting node ... root_b
                    path = np.array(half_a + half_b)
                    if not np.allclose(path[0], start):  # trees were swapped
                        path = path[::-1]
                    self.trees = [(np.asarray(t["pts"]), np.asarray(t["par"])) for t in trees]
                    return path
            a, b = b, a  # swap trees

        self.trees = [(np.asarray(t["pts"]), np.asarray(t["par"])) for t in trees]
        raise RuntimeError(
            f"RRT-Connect failed after {MAX_ITERS} iterations ({self.n_checks} checks)"
        )

    def shortcut(self, path, rng, iters=200):
        """Remove detours: pick two random path points, replace the stretch
        between them with a straight edge if edge_free. TODO."""
        path = np.asarray(path, float).copy()
        for _ in range(iters):
            if len(path) < 3:
                break
            i, j = sorted(rng.choice(len(path), size=2, replace=False))
            if j - i < 2:
                continue
            if self.edge_free(path[i], path[j]):
                path = np.vstack([path[: i + 1], path[j:]])
        return path

def time_parameterize(path, N):
    """Turn a geometric path (K, 3) into DockingSolver's warm start.

    Returns (T, guess) with guess = dict(t=(N+1,), x=(N+1, 6), u=(N, 3)) in the
    same layout DockingSolver.solve() returns, so it can be passed as `guess=`.

    TODO:
      * arc length s along the path; trapezoidal speed profile with V_MAX,
        A_MAX, starting and ending at rest; total time T from it
      * t = linspace(0, T, N + 1); position at each t by interpolating the path
        at s(t); velocity by finite differences (or v = speed * tangent)
      * u ~= MASS * dv/dt on each interval (ignoring the small CW gravity term
        is fine for a warm start; IPOPT corrects it)
    """
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    s_nodes = np.r_[0.0, np.cumsum(seg)]
    L = s_nodes[-1]

    t_acc = V_MAX / A_MAX
    d_acc = 0.5 * A_MAX * t_acc**2
    if L >= 2 * d_acc:
        v_peak = V_MAX
        T = 2 * t_acc + (L - 2*d_acc) / V_MAX
    else:
        v_peak = np.sqrt(A_MAX * L)
        t_acc = v_peak / A_MAX
        d_acc = 0.5 * L
        T = 2 * t_acc
    
    def s_of_t(t):
        if t < t_acc: 
            return 0.5 * A_MAX * t**2
        if t > T - t_acc: 
            return L - 0.5 * A_MAX * (T - t)**2
        return d_acc + v_peak * (t - t_acc)
    
    t = np.linspace(0.0, T, N + 1)
    s_t = np.array([s_of_t(tk) for tk in t])
    pos = np.stack([np.interp(s_t, s_nodes, path[:, i]) for i in range(3)], axis=1)

    vel = np.gradient(pos, t, axis=0)
    vel[0] = vel[-1] = 0.0
    dt = T / N
    u = MASS * np.diff(vel, axis=0) / dt
    x = np.hstack([pos, vel])  # DockingSolver state order: x = [r, v]
    return T, dict(t=t, x=x, u=u)

# --- Corridor: separating planes between the chaser and each obstacle hull ----


class Corridor:
    """Safe corridor around a trajectory, as linear constraints on the port.

    For every segment k (node k -> node k+1) and every obstacle hull j NEAR it,
    a small LP finds the plane that best separates hull j from the chaser swept
    along the segment (maximum margin). Because the chaser only translates while
    planning (fixed attitude), moving the port to r moves every chaser vertex
    by the same amount, so "chaser on its side of the plane with CLEARANCE to
    spare" is ONE linear inequality on the port position:

        n_kj . r  >=  b_kj

    The region satisfying all of node k's planes is convex. The solver puts
    node k AND node k+1 inside node k's planes, so the straight segment between
    them is inside too. Positions are relative to the ISS port with the ISS
    at its XML pose, the same frame (and units, m) the solver works in.

    Pruning (needed with many CoACD pieces): a hull only gets a plane for
    segment k if a cheap bounding-sphere bound says it may come within
    PRUNE_DIST of the chaser swept along that segment. The solver also limits
    each node to TRUST_RADIUS from the reference per round, so a node can never
    reach a skipped hull: it stays >= PRUNE_DIST - TRUST_RADIUS away from it.
    """

    def __init__(self, planner, clearance=CLEARANCE):
        m, d = planner.m, planner.d
        self.clearance = clearance
        root = m.body_rootid[m.geom_bodyid]
        coll = (m.geom_contype | m.geom_conaffinity) > 0
        obstacle = np.flatnonzero(coll & (root == m.body(OBSTACLE_BODY).id))
        robot = np.flatnonzero(coll & (root == m.body(ROBOT_BODY).id))

        def hull_vertices(g):
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V = d.geom_xpos[g] + m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T
            return V[ConvexHull(V).vertices] - planner.target_port  # relative coords

        # Chaser with its port at r = 0 (planning attitude); at r it is V + r.
        d.qpos[:] = planner.to_qpos(np.zeros(3))
        mujoco.mj_kinematics(m, d)
        V = np.vstack([hull_vertices(g) for g in robot])
        self.chaser = V[ConvexHull(V).vertices]  # one convex shape (conservative)
        self.obstacles = [hull_vertices(g) for g in obstacle]  # ISS at its XML pose
        # Bounding spheres, for pruning: chaser about a point offset from its port.
        self.ch_center = self.chaser.mean(axis=0)
        self.ch_radius = np.linalg.norm(self.chaser - self.ch_center, axis=1).max()
        self.centers = np.array([o.mean(axis=0) for o in self.obstacles])
        self.radii = np.array([np.linalg.norm(o - c, axis=1).max()
                               for o, c in zip(self.obstacles, self.centers)])

    def lower_bound(self, a, b):
        """Per hull, a lower bound on its gap to the chaser swept from port a to
        port b (bounding spheres; cheap, never larger than the true gap)."""
        p0, p1 = a + self.ch_center, b + self.ch_center
        seg = p1 - p0
        t = np.clip((self.centers - p0) @ seg / max(seg @ seg, 1e-12), 0.0, 1.0)
        closest = p0 + t[:, None] * seg
        return np.linalg.norm(self.centers - closest, axis=1) - self.radii - self.ch_radius

    def _plane(self, obs, chs):
        """Max-margin plane n.x = c with obstacle vertices obs on the low side and
        chaser vertices chs on the high side. Returns (unit n, c, margin);
        margin < 0 means they overlap."""
        from scipy.optimize import linprog

        # variables [n (3), c, s]: maximise s
        #   n.o - c      <= 0   for every obstacle vertex o
        #  -n.v + c + s  <= 0   for every chaser vertex v
        A = np.vstack([np.hstack([obs, -np.ones((len(obs), 1)), np.zeros((len(obs), 1))]),
                       np.hstack([-chs, np.ones((len(chs), 2))])])
        res = linprog([0, 0, 0, 0, -1], A_ub=A, b_ub=np.zeros(len(A)), method="highs",
                      bounds=[(-1, 1)] * 3 + [(None, None)] * 2)
        n, c, s = res.x[0:3], res.x[3], res.x[4]
        scale = np.linalg.norm(n)
        return n / scale, c / scale, s / scale

    def gap(self, r):
        """Chaser-to-ISS gap (m) with the port at r: the largest separating margin
        to the nearest hulls. A lower bound on the true distance, used to confirm
        points is_free flags (its clearance reading is only good to ~0.1 m)."""
        r = np.asarray(r, float)
        lb = self.lower_bound(r, r)
        near = np.flatnonzero(lb < self.clearance + 5.0)
        if near.size == 0:
            return float(lb.min())
        return min(self._plane(self.obstacles[j], self.chaser + r)[2] for j in near)

    def build(self, nodes, prune=None):
        """Planes around port positions nodes (K, 3), for the hulls that can be
        reached from each segment this round. Returns normals (K, J, 3),
        offsets (K, J), gaps (K, J) and the number of planes (LPs). J = the
        most planes any node needed; unused slots are padded with
        0 . r >= -1e9 (always true) and gap = inf."""
        prune = PRUNE_DIST if prune is None else prune
        nodes = np.asarray(nodes, float)
        K = len(nodes)
        skip_gap = TRUST_RADIUS + self.clearance  # farther than this: unreachable this round
        planes = []  # per node: list of (n, b, gap)
        n_lp = 0
        for k in range(K):
            a, b = nodes[k], nodes[min(k + 1, K - 1)]
            # chaser swept along segment k: both ends' vertices (convex hull = sweep)
            chs = np.vstack([self.chaser + a, self.chaser + b])
            seg = b - a
            planes.append([])
            for j in np.flatnonzero(self.lower_bound(a, b) < prune):
                # Cheap exact test: plane facing from the hull centre toward the
                # nearest point of the swept chaser centre. If even this plane
                # shows a gap > TRUST_RADIUS + clearance, the hull is out of reach
                # (nodes move <= TRUST_RADIUS per round) and needs no constraint.
                p0 = a + self.ch_center
                t = np.clip((self.centers[j] - p0) @ seg / max(seg @ seg, 1e-12), 0.0, 1.0)
                n = p0 + t * seg - self.centers[j]
                n /= max(np.linalg.norm(n), 1e-12)
                if (chs @ n).min() - (self.obstacles[j] @ n).max() > skip_gap:
                    continue
                n, c, gap = self._plane(self.obstacles[j], chs)  # close: best plane
                n_lp += 1
                # chaser at port r: min_v n.(v + r) >= c + clearance
                planes[k].append((n, c + self.clearance - (self.chaser @ n).min(), gap))
        J = max(1, max(len(p) for p in planes))
        normals = np.zeros((K, J, 3))
        offsets = np.full((K, J), -1e9)  # padding: 0 . r >= -1e9, always true
        gaps = np.full((K, J), np.inf)
        for k, plist in enumerate(planes):
            for i, (n, off, gap) in enumerate(plist):
                normals[k, i], offsets[k, i], gaps[k, i] = n, off, gap
        return normals, offsets, gaps, n_lp


class CorridorSolver(DockingSolver):
    """John's DockingSolver (unchanged: same dynamics, fuel cost, thrust limits,
    end state) plus the corridor's linear constraints and a trust region. The
    parent builds its problem in __init__; this adds the plane parameters and
    constraints to the same CasADi Opti object. Each plane gets a slack (heavily
    penalised; one per node) so a tight corridor reports "how far off" instead
    of failing.
    The trust region keeps every node within TRUST_RADIUS of the reference the
    corridor was built around (what makes pruning far hulls safe)."""

    SLACK_WEIGHT = 1.0e3  # cost per metre of slack (fuel is ~1 m/s)

    def __init__(self, mass, thrust_max, dock_axis, n_planes, N=40):
        super().__init__(mass, thrust_max, dock_axis, N=N, cone_deg=None, keep_out=None)
        o, X, J = self.opti, self.X, n_planes
        self.n_planes = J
        self.Pn = [o.parameter(J, 3) for _ in range(N + 1)]  # node k's plane normals
        self.Pb = [o.parameter(J) for _ in range(N + 1)]  # and offsets
        self.Ref = o.parameter(3, N + 1)  # positions the corridor was built around
        self.S = o.variable(2, N)  # slack per node and constraint set, >= 0
        o.subject_to(ca.vec(self.S) >= 0)
        box = TRUST_RADIUS / np.sqrt(3)  # per-axis box inside the trust ball
        for k in range(N):  # X_0 is fixed at x0, so its own planes are not imposed
            r_next = X[0:3, k + 1]
            # node k+1 inside its own planes, and inside node k's planes too, so
            # the whole segment k -> k+1 is inside node k's (convex) region
            o.subject_to(self.Pn[k + 1] @ r_next >= self.Pb[k + 1] - self.S[0, k])
            o.subject_to(self.Pn[k] @ r_next >= self.Pb[k] - self.S[1, k])
            o.subject_to(o.bounded(-box, r_next - self.Ref[:, k + 1], box))
        o.minimize(self.fuel + self.SLACK_WEIGHT * ca.sum1(ca.vec(self.S)))

    def solve(self, x0, T, r_eci_km, v_eci_km_s, planes, guess=None, shift=0.0, xf=None):
        """planes = (normals (N+1, J, 3), offsets (N+1, J), reference positions
        (N+1, 3)) from Corridor.build and the nodes it was built around."""
        normals, offsets, ref = planes
        J = normals.shape[1]
        pad_n = np.zeros((self.n_planes - J, 3))
        pad_b = np.full(self.n_planes - J, -1e9)
        for k in range(len(self.Pn)):
            self.opti.set_value(self.Pn[k], np.vstack([normals[k], pad_n]))
            self.opti.set_value(self.Pb[k], np.r_[offsets[k], pad_b])
        self.opti.set_value(self.Ref, np.asarray(ref, float).T)
        self.opti.set_initial(self.S, 0.0)
        sol = super().solve(x0, T, r_eci_km, v_eci_km_s, guess=guess, shift=shift, xf=xf)
        get = self.opti.debug.value
        sol["max_slack"] = float(np.max(get(self.S)))
        return sol


# --- Flying the plan: tracking controller + headless check --------------------


class PlanTracker:
    """action_fn that flies a plan in the mjorbit simulation (viewer or headless).

    Translation: John's track() from straight_dock_sim.py, i.e. the plan's
    thrust (feedforward) + PD on the planned position/velocity, computed in the
    world frame and rotated into the body frame for the body-axis thrusters.
    Attitude: John's PD from align_approach_sim.py, toward the planning attitude
    (planner.robot_quat, the docking attitude the corridor assumed).
    No replanning: the one plan is followed, then the hold point is held.

    The relative state is computed from qpos/qvel on a plain MuJoCo copy of the
    scene (positions and velocities of the two port sites), so it is current
    (sensors would lag one physics step) and in world axes like the plan.
    """

    def __init__(self, planner, plan):
        self.plan = plan
        self.q_ref = planner.robot_quat.copy()
        self.m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.d = mujoco.MjData(self.m)
        self.rid, self.tid = self.m.site(ROBOT_SITE).id, self.m.site(TARGET_SITE).id
        self.bid = self.m.body(ROBOT_BODY).id
        self.dof = int(self.m.jnt_dofadr[self.m.body(ROBOT_BODY).jntadr[0]])
        self.log = dict(t=[], r=[], v=[], r_ref=[], F=[], att=[])

    def state(self, data):
        """(x = [r, v] port relative to the ISS port, world-from-body R,
        attitude error rotation vector, body angular rate)."""
        m, d = self.m, self.d
        d.qpos[:] = np.asarray(data.qpos)
        d.qvel[:] = np.asarray(data.qvel)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        vel = np.zeros((2, 6))
        for i, sid in enumerate((self.rid, self.tid)):  # [angular; linear], world axes
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel[i], 0)
        r = d.site_xpos[self.rid] - d.site_xpos[self.tid]
        v = vel[0, 3:6] - vel[1, 3:6]
        R = d.xmat[self.bid].reshape(3, 3).copy()
        e_att = attitude_error(d.xquat[self.bid].copy(), self.q_ref)
        w_body = d.qvel[self.dof + 3 : self.dof + 6].copy()  # free joint: body frame
        return np.r_[r, v], R, e_att, w_body

    def __call__(self, data, t):
        x, R, e_att, w = self.state(data)
        F = track(self.plan, t, x, mass=MASS)  # world-frame thrust, N
        F_body = np.clip(R.T @ F, -THRUST_MAX, THRUST_MAX)
        tau = np.clip(-J @ (ATT_WN**2 * e_att + 2 * ATT_WN * w), -TORQUE_MAX, TORQUE_MAX)
        lg = self.log
        lg["t"].append(t)
        lg["r"].append(x[0:3])
        lg["v"].append(x[3:6])
        lg["r_ref"].append([np.interp(t, self.plan["t"], self.plan["x"][:, i]) for i in range(3)])
        lg["F"].append(F_body)
        lg["att"].append(np.degrees(np.linalg.norm(e_att)))
        return np.r_[F_body, tau]


def fly_headless(planner, plan, hold_time=FLY_HOLD):
    """Fly `plan` in the full mjorbit simulation (J2, drag, SRP, magnetic on,
    as in collision_avoidance.compile_model), then hold the hold point for
    hold_time s. Checks the ACTUAL chaser pose (its real attitude, not the
    planning one) against the ISS hulls every COLLISION_EVERY steps."""
    from collision_avoidance import compile_model

    from mjorbit import OrbitInit, mjo_forward, mjo_step

    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    model = compile_model(SIM_TIMESTEP, XML_PATH)
    data = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
    mjo_forward(model, data)
    tracker = PlanTracker(planner, plan)
    m, d = planner.m, planner.d  # collision copy: margin = CLEARANCE on every hull
    T_end = plan["t"][-1] + hold_time
    gaps, overlap_t, step = [], None, 0
    tic = time.perf_counter()
    while data.time < T_end:
        data.ctrl[:] = tracker(data, data.time)
        mjo_step(model, data)
        step += 1
        if step % COLLISION_EVERY == 0:
            d.qpos[:] = np.asarray(data.qpos)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            dist = d.contact.dist[: d.ncon]
            gaps.append((data.time, dist.min() if d.ncon else np.inf))
            if overlap_t is None and d.ncon and dist.min() < 0:
                overlap_t = data.time
    wall = time.perf_counter() - tic

    lg = {k: np.asarray(v) for k, v in tracker.log.items()}
    err = np.linalg.norm(lg["r"] - lg["r_ref"], axis=1)
    during = lg["t"] <= plan["t"][-1]
    g = np.array([x for _, x in gaps])
    dv = np.abs(lg["F"]).sum() * SIM_TIMESTEP / MASS  # same L1 measure as the solver's fuel
    sat = np.mean(np.abs(lg["F"]) >= THRUST_MAX - 1e-9)
    hold = HOLD_DISTANCE * planner.dock_axis
    print(f"[fly] {data.time:.0f} s simulated in {wall:.1f} s wall; tracking error max "
          f"{err[during].max():.2f} m (mean {err[during].mean():.2f} m) along the plan")
    print(f"[fly] at the end: {np.linalg.norm(lg['r'][-1] - hold):.2f} m from the hold point, "
          f"speed {np.linalg.norm(lg['v'][-1]) * 100:.2f} cm/s, attitude error "
          f"{lg['att'][-1]:.2f} deg (start {lg['att'][0]:.1f} deg)")
    print(f"[fly] fuel {dv:.3f} m/s (plan {plan['fuel']:.3f} m/s); thrust saturated "
          f"{100 * sat:.1f}% of the time")
    close = np.isfinite(g)
    print("[fly] actual chaser vs ISS hulls: min gap "
          + (f"{g[close].min():.2f} m" if close.any() else f"> {CLEARANCE:.0f} m (never within)")
          + ("; NO overlap" if overlap_t is None else f"; OVERLAP first at t = {overlap_t:.1f} s"))
    return lg


def run_stage(label, fn, *args):
    """Run one pipeline stage; return None (and say why) if it isn't ready yet."""
    try:
        return fn(*args)
    except NotImplementedError:
        print(f"[planner] {label}: not implemented yet (skipped)")
    except Exception:
        print(f"[planner] {label}: FAILED")
        traceback.print_exc()
    return None


def main() -> None:
    planner = PathPlanner()
    rng = np.random.default_rng(SEED)
    viz_data = {}  # everything PlannerViz draws; missing keys are just skipped

    # TODO: start = current chaser port minus target port (from the XML pose, or
    # from the sim's sensordata); goal = HOLD_DISTANCE * planner.dock_axis.
    rid = planner.m.site(ROBOT_SITE).id
    start = planner.d.site_xpos[rid] - planner.target_port
    goal = HOLD_DISTANCE * planner.dock_axis

    viz_data.update(start=start, goal=goal)

    path = None
    if start is not None and goal is not None:
        raw = run_stage("plan (RRT-Connect)", planner.plan, start, goal, rng)
        viz_data["raw_path"] = raw
        if raw is not None:
            path = run_stage("shortcut", planner.shortcut, raw, rng)
    else:
        print("[planner] start/goal not set yet (TODO in main): search skipped")
    viz_data["trees"] = planner.trees  # drawn even if the search failed
    viz_data["path"] = path

    if path is not None:
        timed = run_stage("time_parameterize", time_parameterize, path, N_SOLVER)
        if timed is not None:
            T, guess = timed
            viz_data["guess"] = guess
            L = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            raw_L = np.linalg.norm(np.diff(raw, axis=0), axis=1).sum()
            print(f"[planner] raw path {len(raw)} pts / {raw_L:.0f} m -> shortcut "
                  f"{len(path)} pts / {L:.0f} m (straight line "
                  f"{np.linalg.norm(goal - start):.0f} m), T = {T:.0f} s")
            print(f"[planner] guess: max |u| per axis {np.abs(guess['u']).max():.0f} N "
                  f"(limit {THRUST_MAX / np.sqrt(3):.0f}), nodes free "
                  f"{sum(planner.is_free(p) for p in guess['x'][:, :3])}/{N_SOLVER + 1}")

            # Step 4: optimise. "Before": John's DockingSolver alone, whose only
            # obstacle is a keep-out sphere at the port. "After": CorridorSolver,
            # the same problem plus separating planes to every ISS hull, rebuilt
            # around each new solution (successive convexification). The ISS is
            # static, so the solver's frame and the planner's frame are the same.
            r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
            x0, xf = guess["x"][0], np.r_[goal, np.zeros(3)]  # stop at the hold point
            # Planes keep CLEARANCE + a small buffer, so plans sit strictly inside
            # the clearance instead of exactly on it (is_free tests dist < CLEARANCE).
            corridor = Corridor(planner, clearance=CLEARANCE + CORRIDOR_BUFFER)
            check_gap = Corridor(planner)  # for exact gaps in report()
            guess_fuel = np.abs(guess["u"]).sum() * (T / N_SOLVER) / MASS
            print(f"[planner] guess fuel {guess_fuel:.3f} m/s")

            def free(p):
                """is_free, confirmed with the exact LP gap where it flags a point
                (its clearance reading is only good to about 0.1 m)."""
                return planner.is_free(p) or check_gap.gap(p) >= CLEARANCE

            def report(label, sol):
                """Print a solve; check its nodes and straight segments against
                the hulls. Returns the number of clear nodes + clear segments."""
                plan = sol["x"][:, 0:3]
                nodes_free = sum(free(p) for p in plan)
                edges_free = sum(all(free(p) for p in np.linspace(plan[k], plan[k + 1], 11))
                                 for k in range(N_SOLVER))
                slack = f", max slack {sol['max_slack']:.1e} m" if "max_slack" in sol else ""
                print(f"[planner] {label}: {sol['status']}, {sol['iterations']} it, "
                      f"{sol['solve_time'] * 1e3:.0f} ms, fuel {sol['fuel']:.3f} m/s{slack}; "
                      f"vs ISS hulls: nodes free {nodes_free}/{N_SOLVER + 1}, "
                      f"edges free {edges_free}/{N_SOLVER}")
                return nodes_free + edges_free

            # Before: keep-out sphere only.
            plain = DockingSolver(MASS, THRUST_MAX / np.sqrt(3), planner.dock_axis,
                                  N=N_SOLVER, cone_deg=None, keep_out=KEEP_OUT)
            before = run_stage("DockingSolver", plain.solve, x0, T, r_eci, v_eci, guess, 0.0, xf)
            if before is not None:
                report("keep-out sphere only", before)
                viz_data["plan_nocorr"] = before["x"][:, 0:3]
                viz_data["spheres"] = [(np.zeros(3), KEEP_OUT)]  # its keep-out

            # After: corridor. Each round builds planes around the latest plan and
            # re-solves; the trust region limits how far a round can move the plan.
            # Rounds are still not guaranteed to improve, so keep the best
            # collision-free round and stop when one fails to improve.
            print(f"[planner] corridor: {len(corridor.obstacles)} obstacle hulls; planes only "
                  f"for hulls a node could reach (nodes move <= {TRUST_RADIUS:.0f} m "
                  f"per round)")
            solver = None
            ref, warm, best = guess["x"][:, 0:3], guess, None  # best: (sol, planes)
            for rnd in range(1, SCP_ROUNDS + 1):
                tb = time.perf_counter()
                normals, offsets, gaps, n_lp = corridor.build(ref)
                tb = time.perf_counter() - tb
                planes = (normals, offsets, ref)
                if solver is None or normals.shape[1] > solver.n_planes:
                    # plane slots per node: room for growth before a rebuild
                    solver = CorridorSolver(MASS, THRUST_MAX / np.sqrt(3), planner.dock_axis,
                                            normals.shape[1] + 4, N=N_SOLVER)
                new = run_stage("CorridorSolver", solver.solve, x0, T, r_eci, v_eci, planes,
                                warm, 0.0, xf)
                if new is None:
                    break
                print(f"[planner]   corridor round {rnd}: {n_lp} planes over {len(ref)} nodes "
                      f"(max {normals.shape[1]} per node) built in {tb * 1e3:.0f} ms "
                      f"(closest segment-hull gap {gaps.min():.2f} m)")
                n_free = report(f"corridor round {rnd}", new)
                ok = new["success"] and new["max_slack"] < 1e-6 and n_free == 2 * N_SOLVER + 1
                improved = best is None or new["fuel"] < best[0]["fuel"] * (1 - 5e-3)
                if ok and (best is None or new["fuel"] < best[0]["fuel"]):
                    best = (new, planes)
                warm, ref = new, new["x"][:, 0:3]
                if not (ok and improved):
                    break

            if best is not None:
                sol, planes = best
                print(f"[planner]   kept the best round: fuel {sol['fuel']:.3f} m/s")
                viz_data["plan"] = sol["x"][:, 0:3]
                viz_data["corridor"] = (sol["x"][:, 0:3], planes[0], planes[1])
                # Warm vs cold on the same corridor; the solver is set up already,
                # so these times compare like with like.
                w = solver.solve(x0, T, r_eci, v_eci, planes, guess=guess, xf=xf)
                c = solver.solve(x0, T, r_eci, v_eci, planes, guess=None, xf=xf)
                print(f"[planner]   same corridor: warm start (RRT guess) {w['iterations']} it "
                      f"{w['solve_time'] * 1e3:.0f} ms, {w['status']}; cold start "
                      f"(straight line) {c['iterations']} it {c['solve_time'] * 1e3:.0f} ms, "
                      f"{c['status']}")

                # Step 5: fly the plan in the full simulation with a tracking
                # controller (headless), and give it to the viewer to fly live.
                viz_data["flight_plan"] = sol
                flown = run_stage("fly the plan", fly_headless, planner, sol)
                if flown is not None:
                    viz_data["flown"] = flown["r"][::20]  # every 0.2 s

    PlannerViz(viz_data, planner).run()


# --- Visualization only (not part of the planner) ----------------------------


class PlannerViz:
    """Browser view of the planning problem and whatever the planner produced.

    Opens the normal mjorbit viewer on the same XML (spacecraft visuals), PAUSED
    so the bodies stay where the planner assumed they are, and draws on top:

      * collision hulls (the convex hulls MuJoCo actually collides; the viewer
        itself hides these): obstacle red, chaser blue
      * target port + docking axis (white), XML start (green), hold point (yellow),
        and the sampling BOUNDS box (grey)
      * RRT trees (start tree cyan, goal tree magenta), raw path (orange),
        shortcut path (yellow), timed guess nodes (white), IPOPT plan (green),
        keep-out spheres (purple)
      * a chaser ghost (its collision hulls) you slide along the path

    Each layer has a checkbox in the "Planner" sidebar folder. Inputs come from
    `data` (dict, relative-to-target-port positions, m); missing ones are skipped.
    Geometry for drawing is computed here independently of PathPlanner, so this
    works before PathPlanner.__init__ is filled in.
    """

    COLORS = dict(
        obstacle=(230, 80, 80), robot=(80, 140, 255), port=(255, 255, 255),
        start=(60, 220, 90), goal=(255, 210, 0), bounds=(150, 150, 150),
        tree_start=(0, 200, 230), tree_goal=(230, 0, 200), raw_path=(255, 140, 0),
        path=(255, 230, 0), guess=(255, 255, 255), plan=(60, 230, 60),
        spheres=(170, 90, 255), ghost=(140, 200, 255),
        plan_nocorr=(170, 170, 170), corridor=(120, 255, 200), flown=(40, 110, 255),
    )

    def __init__(self, data: dict, planner: PathPlanner | None = None, port: int = 8080):
        self.data = data
        self.planner = planner
        self._geometry()
        self.viewer = self._make_viewer(port)
        self.server = self.viewer.server
        self._handles: dict[str, list] = {}
        self._visible: dict[str, bool] = {}
        self._ghost_index = 0
        self._gui()
        self.draw()

    # --- Geometry from a plain MuJoCo copy of the XML (initial pose) -----------

    def _geometry(self) -> None:
        m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        sid = m.site(TARGET_SITE).id
        self.target_port = d.site_xpos[sid].copy()
        self.dock_axis = -d.site_xmat[sid].reshape(3, 3)[:, 0]  # out of the port

        rid, bid = m.site(ROBOT_SITE).id, m.body(ROBOT_BODY).id
        R_body = d.xmat[bid].reshape(3, 3)
        self.robot_port_offset = R_body.T @ (d.site_xpos[rid] - d.xpos[bid])
        # Ghost attitude: the planner's, if set; otherwise aligned with the
        # target port (both port sites have identity orientation in this XML).
        self.ghost_quat = getattr(self.planner, "robot_quat", None)
        if self.ghost_quat is None:
            self.ghost_quat = d.xquat[m.body(OBSTACLE_BODY).id].copy()
        self.xml_start = d.site_xpos[rid] - self.target_port  # chaser port, relative

        # Convex hulls of every collision mesh geom, in world (and chaser body) frame.
        root = m.body_rootid[m.geom_bodyid]
        is_coll = (m.geom_contype | m.geom_conaffinity) > 0
        self.hulls = {"obstacle": [], "robot": []}
        self.robot_hulls_body = []
        for g in np.flatnonzero(is_coll & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            world = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            hull = ConvexHull(world)
            pts, faces = world[hull.vertices], hull.simplices
            remap = np.full(len(world), -1)
            remap[hull.vertices] = np.arange(len(hull.vertices))
            faces = remap[faces]
            if root[g] == m.body(OBSTACLE_BODY).id:
                self.hulls["obstacle"].append((pts, faces))
            elif root[g] == bid:
                self.hulls["robot"].append((pts, faces))
                self.robot_hulls_body.append(((pts - d.xpos[bid]) @ R_body, faces))

    def _make_viewer(self, port: int):
        from collision_avoidance import circular_orbit_eci, compile_model

        from mjorbit import OrbitInit, mjo_forward
        from mjorbit.constants import R_EARTH
        from viewer import MjOrbitViewer

        r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
        model = compile_model(0.01, XML_PATH)
        sim = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
        mjo_forward(model, sim)
        viewer = MjOrbitViewer(model, sim, port=port, show_earth=True, show_axes=True,
                               track_body=OBSTACLE_BODY, camera_distance=50000.0,
                               render_frame="eci")
        viewer.set_local_scene_scale(250.0)
        # Start paused: if the physics runs, relative-orbit motion moves the
        # bodies away from these (static) drawings within a minute or two.
        viewer._paused = True
        viewer._pause_btn.label = "Resume"
        return viewer

    # --- GUI ---------------------------------------------------------------------

    LAYERS = {
        "obstacle_hulls": "Obstacle collision hulls", "robot_hulls": "Chaser collision hulls",
        "markers": "Port, axis, start, hold point", "bounds": "Sampling box (BOUNDS)",
        "trees": "RRT trees", "raw_path": "Raw RRT path", "path": "Shortcut path",
        "guess": "Timed guess nodes",
        "plan_nocorr": "IPOPT plan, keep-out sphere only (before)",
        "plan": "IPOPT plan with corridor (after)",
        "corridor": "Corridor walls (closest plane per node)",
        "flown": "Flown trajectory (headless sim)",
        "spheres": "Keep-out spheres", "ghost": "Chaser ghost on path",
    }

    def _gui(self) -> None:
        with self.server.gui.add_folder("Planner"):
            self.summary = self.server.gui.add_markdown(self._summary())
            for key, label in self.LAYERS.items():
                self._visible[key] = key not in ("robot_hulls",)
                box = self.server.gui.add_checkbox(label, self._visible[key])
                box.on_update(lambda e, k=key, b=box: self._toggle(k, b.value))
            n = max(len(self._ghost_points()) - 1, 1)
            self.slider = self.server.gui.add_slider("Ghost position (node)", 0, n, 1, 0)
            self.slider.on_update(lambda e: self._move_ghost(int(self.slider.value)))
            self.server.gui.add_markdown(
                "Physics starts **paused** so the drawings match the bodies. "
                "Press **Resume** to fly the plan with the tracking controller "
                "(the Soyuz should follow the green line, then hold at the hold "
                "point). Changing the scale redraws everything.")
        threading.Thread(target=self._watch_scale, daemon=True).start()

    def _summary(self) -> str:
        def length(p):
            return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

        lines = [f"**start (XML)** = {np.round(self.xml_start, 1)} m"]
        for key, label in (("raw_path", "raw path"), ("path", "shortcut path")):
            p = self.data.get(key)
            if p is not None:
                lines.append(f"**{label}** = {len(p)} pts, {length(np.asarray(p)):.1f} m")
        g = self.data.get("guess")
        if g is not None:
            lines.append(f"**guess** = {len(g['t'])} nodes, T = {g['t'][-1]:.0f} s")
        if self.data.get("path") is None:
            lines.append("_no path yet: fill in the TODOs_")
        return "  \n".join(lines)

    def _toggle(self, key: str, value: bool) -> None:
        self._visible[key] = value
        for h in self._handles.get(key, []):
            h.visible = value

    def _watch_scale(self) -> None:
        scale = self.viewer._local_scene_scale
        while True:
            time.sleep(0.25)
            if self.viewer._local_scene_scale != scale:
                scale = self.viewer._local_scene_scale
                self.draw()

    # --- Drawing -----------------------------------------------------------------

    def _w(self, pts) -> np.ndarray:
        """World metres -> viewer scene units (eci render frame: just the scale)."""
        return (self.viewer._local_scene_scale * np.asarray(pts, float)).astype(np.float32)

    def _rel(self, pts) -> np.ndarray:
        """Relative-to-target-port positions -> world positions."""
        return self.target_port + np.asarray(pts, float)

    def _add(self, layer: str, handle) -> None:
        handle.visible = self._visible.get(layer, True)
        self._handles.setdefault(layer, []).append(handle)

    def _clear(self, layer: str) -> None:
        for h in self._handles.pop(layer, []):
            h.remove()

    def _polyline(self, layer, name, pts, color, width):
        pts = self._w(self._rel(pts))
        if len(pts) >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            self._add(layer, self.server.scene.add_line_segments(
                f"/planner/{name}", segs, color, line_width=width))

    def _sphere(self, layer, name, center_world, radius, color, opacity=None):
        s = self.viewer._local_scene_scale
        self._add(layer, self.server.scene.add_icosphere(
            f"/planner/{name}", radius=radius * s, color=color, opacity=opacity,
            position=tuple(self._w(center_world))))

    def _hull_meshes(self, layer, name, hulls, color, opacity):
        for i, (pts, faces) in enumerate(hulls):
            self._add(layer, self.server.scene.add_mesh_simple(
                f"/planner/{name}/{i}", self._w(pts), faces.astype(np.uint32),
                color=color, opacity=opacity, flat_shading=True))

    def draw(self) -> None:
        for layer in list(self._handles):
            self._clear(layer)
        c, data = self.COLORS, self.data

        self._hull_meshes("obstacle_hulls", "obstacle_hulls", self.hulls["obstacle"],
                          c["obstacle"], 0.25)
        self._hull_meshes("robot_hulls", "robot_hulls", self.hulls["robot"], c["robot"], 0.35)

        # Port, docking axis out to past the hold point, start, hold point.
        self._sphere("markers", "port", self.target_port, 0.6, c["port"])
        self._polyline("markers", "axis", [np.zeros(3), (HOLD_DISTANCE + 10) * self.dock_axis],
                       c["port"], 2.0)
        start = data.get("start")
        start = self.xml_start if start is None else start
        goal = data.get("goal")
        goal = HOLD_DISTANCE * self.dock_axis if goal is None else goal
        self._sphere("markers", "start", self._rel(start), 1.5, c["start"])
        self._sphere("markers", "goal", self._rel(goal), 1.5, c["goal"])

        # Sampling box edges.
        lo, hi = BOUNDS[:, 0], BOUNDS[:, 1]
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
                 if np.count_nonzero(corners[a] != corners[b]) == 1]
        segs = self._w(self._rel(corners))[np.array(edges)]
        self._add("bounds", self.server.scene.add_line_segments(
            "/planner/bounds", segs, c["bounds"], line_width=1.0))

        # RRT trees: one segment per (node, parent).
        for i, tree in enumerate(data.get("trees") or []):
            pts, parents = np.asarray(tree[0], float), np.asarray(tree[1])
            child = np.flatnonzero(parents >= 0)
            if child.size:
                world = self._w(self._rel(pts))
                segs = np.stack([world[child], world[parents[child]]], axis=1)
                self._add("trees", self.server.scene.add_line_segments(
                    f"/planner/tree{i}", segs, c["tree_start" if i == 0 else "tree_goal"],
                    line_width=1.0))

        for key, width in (("raw_path", 2.0), ("path", 4.0), ("plan", 4.0),
                           ("plan_nocorr", 2.0), ("flown", 3.0)):
            if data.get(key) is not None:
                self._polyline(key, key, data[key], c[key], width)

        # Corridor walls: for each node, its closest plane, drawn as a square on
        # the plane's boundary. The planes limit where the chaser PORT may go, so
        # the walls sit off the hulls by the chaser's size plus CLEARANCE.
        if data.get("corridor") is not None:
            nodes, normals, offsets = data["corridor"]
            for k, r in enumerate(nodes):
                room = normals[k] @ r - offsets[k]  # >= 0 inside, per plane
                j = int(np.argmin(room))
                if room[j] > 15.0:
                    continue  # far from every wall here
                n = normals[k, j]
                p0 = r - room[j] * n  # the port's limit point on this plane
                u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
                u /= np.linalg.norm(u)
                v = np.cross(n, u)
                quad = np.array([p0 + 4 * (a * u + b * v)
                                 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                self._add("corridor", self.server.scene.add_mesh_simple(
                    f"/planner/corridor/{k}", self._w(self._rel(quad)),
                    np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                    color=c["corridor"], opacity=0.35, side="double"))

        guess = data.get("guess")
        if guess is not None:
            pts = self._w(self._rel(np.asarray(guess["x"])[:, 0:3]))
            self._add("guess", self.server.scene.add_point_cloud(
                "/planner/guess", pts, c["guess"],
                point_size=0.8 * self.viewer._local_scene_scale, point_shape="circle"))

        for i, (center, radius) in enumerate(data.get("spheres") or []):
            self._sphere("spheres", f"spheres/{i}", self._rel(center), radius, c["spheres"], 0.2)

        self._move_ghost(self._ghost_index)
        self.summary.content = self._summary()

    def _ghost_points(self) -> np.ndarray:
        for key in ("guess", "path", "raw_path"):
            p = self.data.get(key)
            if p is not None:
                return np.asarray(p["x"])[:, 0:3] if key == "guess" else np.asarray(p)
        return np.array([self.xml_start])

    def _move_ghost(self, index: int) -> None:
        self._ghost_index = index
        self._clear("ghost")
        pts = self._ghost_points()
        r = pts[min(index, len(pts) - 1)]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.ghost_quat)
        R = R.reshape(3, 3)
        body_pos = self._rel(r) - R @ self.robot_port_offset
        hulls = [(body_pos + p @ R.T, f) for p, f in self.robot_hulls_body]
        self._hull_meshes("ghost", "ghost", hulls, self.COLORS["ghost"], 0.5)

    def run(self) -> None:
        plan = self.data.get("flight_plan")
        if plan is None or self.planner is None:
            print("Browser: http://localhost:8080  (physics paused; Ctrl+C to stop)")
            self.viewer.run(duration=None)
            return
        # Live flight: the same controller as fly_headless, on the viewer's sim.
        print("Browser: http://localhost:8080  (paused: press Resume to fly the plan; "
              "Ctrl+C to stop)")
        self.viewer.run(duration=None, action_fn=PlanTracker(self.planner, plan))


if __name__ == "__main__":
    main()
