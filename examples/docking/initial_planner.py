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

import mujoco
import numpy as np
from collision_avoidance import circular_orbit_eci, make_collision_model
from scipy.spatial import ConvexHull
from straight_dock_solver import DockingSolver

from mjorbit.constants import R_EARTH

XML_PATH = Path(__file__).with_name("collision_avoidance.xml")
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

            # Step 4: John's DockingSolver, UNCHANGED, configured like his align
            # phase (no cone, KEEP_OUT sphere around the target port, stop at the
            # hold point). It knows nothing about the ISS hulls except that one
            # sphere, so expect the plan to cut through the station.
            r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
            solver = DockingSolver(MASS, THRUST_MAX / np.sqrt(3), planner.dock_axis,
                                   N=N_SOLVER, cone_deg=None, keep_out=KEEP_OUT)
            xf = np.r_[goal, np.zeros(3)]
            sol = run_stage("DockingSolver", solver.solve, guess["x"][0], T, r_eci, v_eci,
                            guess, 0.0, xf)
            if sol is not None:
                plan = sol["x"][:, 0:3]
                nodes_free = sum(planner.is_free(p) for p in plan)
                edges_free = sum(planner.edge_free(plan[k], plan[k + 1])
                                 for k in range(N_SOLVER))
                guess_fuel = np.abs(guess["u"]).sum() * (T / N_SOLVER) / MASS
                print(f"[planner] IPOPT: {sol['status']}, {sol['iterations']} it, "
                      f"{sol['solve_time'] * 1e3:.0f} ms, fuel {sol['fuel']:.3f} m/s "
                      f"(guess {guess_fuel:.3f} m/s)")
                print(f"[planner] IPOPT plan vs ISS hulls: nodes free {nodes_free}/"
                      f"{N_SOLVER + 1}, edges free {edges_free}/{N_SOLVER}")
                viz_data["plan"] = plan
                viz_data["spheres"] = [(np.zeros(3), KEEP_OUT)]  # the solver's keep-out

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
        model = compile_model(0.01)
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
        "guess": "Timed guess nodes", "plan": "IPOPT plan", "spheres": "Keep-out spheres",
        "ghost": "Chaser ghost on path",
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
                "Changing the scale redraws everything.")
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

        for key, width in (("raw_path", 2.0), ("path", 4.0), ("plan", 4.0)):
            if data.get(key) is not None:
                self._polyline(key, key, data[key], c[key], width)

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
        print("Browser: http://localhost:8080  (physics paused; Ctrl+C to stop)")
        self.viewer.run(duration=None)


if __name__ == "__main__":
    main()
