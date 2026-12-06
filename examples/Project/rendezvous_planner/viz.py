"""Browser view (viser, http://localhost:8080) of the planner's output.

Opens the mjorbit viewer PAUSED (bodies where the planner assumed them) and
draws the layers below on top, each with a checkbox. Resume flies the plan
live with the same PlanTracker as the headless run.
"""

import threading
import time

import mujoco
import numpy as np
from config import HOLD_DISTANCE, OBSTACLE_BODY, ROBOT_BODY
from scipy.spatial import ConvexHull
from tracking import PlanTracker, make_sim

LAYERS = {  # key: (label, colour, on by default)
    "obstacle": ("ISS collision hulls", (230, 80, 80), True),
    "robot": ("Soyuz collision hulls", (80, 140, 255), False),
    "markers": ("Port + axis, start, hold point", (255, 255, 255), True),
    "trees": ("Planner tree(s)", (0, 200, 230), True),
    "raw_path": ("Tree path (nodes)", (255, 140, 0), True),
    "path": ("Warm-start path", (255, 230, 0), True),
    "baseline": ("Keep-out-sphere plan (baseline)", (170, 170, 170), True),
    "plan": ("Corridor plan", (60, 230, 60), True),
    "corridor": ("Corridor walls (closest plane per node)", (120, 255, 200), True),
    "flown": ("Flown trajectory (headless)", (40, 110, 255), True),
    "ghost": ("Soyuz ghost on the plan", (140, 200, 255), True),
}


class PlannerViz:
    def __init__(self, checker, out: dict, port: int = 8080):
        from viewer import MjOrbitViewer  # src/viewer (upstream)

        self.checker, self.out = checker, out
        self._hulls()
        model, data = make_sim()
        self.viewer = MjOrbitViewer(model, data, port=port, show_earth=True, show_axes=True,
                                    track_body=OBSTACLE_BODY, camera_distance=50000.0,
                                    render_frame="eci")
        self.viewer.set_local_scene_scale(250.0)
        self.viewer._paused = True  # keep the bodies on the static drawings
        self.viewer._pause_btn.label = "Resume"
        self.server = self.viewer.server
        self.handles, self.visible, self.ghost_k = {}, {}, 0
        # Every drawing is in the target frame F (= world at t = 0) under this node;
        # while flying it is turned with the target, about its CoM.
        self.frame = self.server.scene.add_frame("/planner", show_axes=False)
        with self.server.gui.add_folder("Planner"):
            for key, (label, _, on) in LAYERS.items():
                self.visible[key] = on
                box = self.server.gui.add_checkbox(label, on)
                box.on_update(lambda e, k=key, b=box: self._toggle(k, b.value))
            n = max(len(self._ghost_path()) - 1, 1)
            slider = self.server.gui.add_slider("Ghost node", 0, n, 1, 0)
            slider.on_update(lambda e: self._ghost(int(slider.value)))
        threading.Thread(target=self._watch_scale, daemon=True).start()
        self.draw()

    def _hulls(self):
        """Collision hulls at the XML pose (world), and the chaser's in body frame."""
        m = self.checker.m
        d = mujoco.MjData(m)  # fresh data: the XML pose
        mujoco.mj_kinematics(m, d)
        root = m.body_rootid[m.geom_bodyid]
        bid = m.body(ROBOT_BODY).id
        R_body = d.xmat[bid].reshape(3, 3)
        self.hulls = {"obstacle": [], "robot": []}
        self.robot_body = []
        for g in np.flatnonzero((m.geom_contype | m.geom_conaffinity) > 0):
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            V = d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T
            h = ConvexHull(V)
            remap = np.full(len(V), -1)
            remap[h.vertices] = np.arange(len(h.vertices))
            pts, faces = V[h.vertices], remap[h.simplices]
            if root[g] == m.body(OBSTACLE_BODY).id:
                self.hulls["obstacle"].append((pts, faces))
            elif root[g] == bid:
                self.hulls["robot"].append((pts, faces))
                self.robot_body.append(((pts - d.xpos[bid]) @ R_body, faces))

    # --- helpers ---------------------------------------------------------------

    def _w(self, world):  # world metres -> scene units
        return (self.viewer._local_scene_scale * np.asarray(world, float)).astype(np.float32)

    def _rel(self, r):  # port-relative -> world
        return self.checker.target_port + np.asarray(r, float)

    def _add(self, layer, handle):
        handle.visible = self.visible[layer]
        self.handles.setdefault(layer, []).append(handle)

    def _clear(self, layer):
        for h in self.handles.pop(layer, []):
            h.remove()

    def _toggle(self, layer, on):
        self.visible[layer] = on
        for h in self.handles.get(layer, []):
            h.visible = on

    def _watch_scale(self):
        scale = self.viewer._local_scene_scale
        while True:
            time.sleep(0.25)
            if self.viewer._local_scene_scale != scale:
                scale = self.viewer._local_scene_scale
                self.draw()

    def _line(self, layer, name, r, width, color=None):
        p = self._w(self._rel(r))
        if len(p) >= 2:
            self._add(layer, self.server.scene.add_line_segments(
                f"/planner/{name}", np.stack([p[:-1], p[1:]], 1),
                color or LAYERS[layer][1], line_width=width))

    def _ball(self, name, world, radius, color):
        self._add("markers", self.server.scene.add_icosphere(
            f"/planner/{name}", radius=radius * self.viewer._local_scene_scale, color=color,
            position=tuple(self._w(world))))

    def _meshes(self, layer, hulls, opacity):
        for i, (pts, faces) in enumerate(hulls):
            self._add(layer, self.server.scene.add_mesh_simple(
                f"/planner/{layer}/{i}", self._w(pts), faces.astype(np.uint32),
                color=LAYERS[layer][1], opacity=opacity, flat_shading=True))

    # --- drawing ---------------------------------------------------------------

    def draw(self):
        for layer in list(self.handles):
            self._clear(layer)
        out, c = self.out, self.checker
        self._meshes("obstacle", self.hulls["obstacle"], 0.25)
        self._meshes("robot", self.hulls["robot"], 0.35)

        self._ball("port", c.target_port, 0.6, (255, 255, 255))
        self._line("markers", "axis", [np.zeros(3), (HOLD_DISTANCE + 10) * c.dock_axis], 2.0)
        self._ball("start", self._rel(c.start), 1.5, (60, 220, 90))
        self._ball("goal", self._rel(HOLD_DISTANCE * c.dock_axis), 1.5, (255, 210, 0))

        for i, (pts, par) in enumerate(out.get("trees") or []):
            child = np.flatnonzero(par >= 0)
            if child.size:
                w = self._w(self._rel(pts))
                self._add("trees", self.server.scene.add_line_segments(
                    f"/planner/tree{i}", np.stack([w[child], w[par[child]]], 1),
                    (0, 200, 230) if i == 0 else (230, 0, 200), line_width=1.0))

        for key, width in (("raw_path", 2.0), ("path", 4.0), ("baseline", 2.0),
                           ("plan", 4.0), ("flown", 3.0)):
            if out.get(key) is not None:
                self._line(key, key, out[key], width)

        if out.get("corridor") is not None:  # closest plane per node, as a square
            nodes, normals, offsets = out["corridor"]
            for k, r in enumerate(nodes):
                room = normals[k] @ r - offsets[k]  # >= 0 inside each plane
                j = int(np.argmin(room))
                if room[j] > 15.0:
                    continue
                n = normals[k, j]
                p0 = r - room[j] * n
                u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
                u /= np.linalg.norm(u)
                v = np.cross(n, u)
                quad = [p0 + 4 * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                self._add("corridor", self.server.scene.add_mesh_simple(
                    f"/planner/corridor/{k}", self._w(self._rel(quad)),
                    np.array([[0, 1, 2], [0, 2, 3]], np.uint32),
                    color=LAYERS["corridor"][1], opacity=0.35, side="double"))
        self._ghost(self.ghost_k)

    def _ghost_path(self):
        for key in ("plan", "path"):
            if self.out.get(key) is not None:
                return np.asarray(self.out[key])
        return self.checker.start[None]

    def _ghost(self, k):
        self.ghost_k = k
        self._clear("ghost")
        path = self._ghost_path()
        r = path[min(k, len(path) - 1)]
        R = self.checker.robot_R
        body = self._rel(r) - R @ self.checker.port_offset
        self._meshes("ghost", [(body + p @ R.T, f) for p, f in self.robot_body], 0.5)

    def run(self):
        plan = self.out.get("flight_plan")
        print("Browser: http://localhost:8080  (paused"
              + ("; press Resume to fly the plan" if plan else "") + "; Ctrl+C to stop)")
        if not plan:
            self.viewer.run(duration=None)
            return
        tracker = PlanTracker(plan, self.checker, self.out["motion"])
        last = [-np.inf]

        def action(data, t):
            ctrl = tracker(data, t)
            if abs(t - last[0]) < 0.1:  # turn the drawings 10x per simulated second
                return ctrl
            last[0] = t
            R, s = tracker.R_rel, self.viewer._local_scene_scale
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.ravel())
            self.frame.wxyz = tuple(q)
            self.frame.position = tuple(s * (tracker.com - R @ tracker.com0))
            return ctrl

        self.viewer.run(duration=None, action_fn=action)
