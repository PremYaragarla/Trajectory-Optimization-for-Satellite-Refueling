"""Browser viewer for dock.py / endurance_dock.py (--viewer).

Overlay draws the plan, the FMT* warm start, the keep-out spheres, the meet
point and the final-approach tube, all mapped from the target frame F to world.
SpinDown is the Endurance viewer's epilogue after the latch (visual only).
"""

from __future__ import annotations

import mujoco
import numpy as np
from dock import SAFETY, TUBE, U_MAX
from scene import MASS, THRUST_MAX


class SpinDown:
    """Viewer-only epilogue after the latch: the docked stack is de-spun to rest
    by the chaser firing tangentially at the end of its lever arm, as in the film's
    docking scene: the chaser docks on the spin axis, so it fires its RCS as a
    couple (two thrusters on opposite sides, firing opposite ways), a pure torque
    against the spin. The latch is made rigid (the chaser pose is slaved to the target
    each step) and the target's spin is ramped down smoothly over DURATION s; the
    real time the Soyuz's thrusters would need is printed alongside, since the
    animation is compressed. Not part of the mission or its delta-v."""

    DELAY, DURATION = 10.0, 120.0  # s after the latch; s of de-spin (compressed)
    ARM = 1.5  # m, RCS thruster offset from the chaser axis (Soyuz hull radius ~1.4 m)

    def __init__(self, ms):
        self.ms, sc = ms, ms.sc
        m = sc.m  # same body/joint layout as ms.model
        self.c_dof = int(m.jnt_dofadr[m.body_jntadr[sc.chaser_id]])
        self.t0 = self.rel = None
        self.rate = 0.0

    def _pose(self, d, body):
        return d.xpos[body].copy(), d.xmat[body].reshape(3, 3).copy()

    def profile(self, t):
        """Fraction of the latch spin left at t (cosine ramp), and its slope."""
        tau = np.clip((t - self.t0 - self.DELAY) / self.DURATION, 0.0, 1.0)
        return 0.5 * (1 + np.cos(np.pi * tau)), (
            -0.5 * np.pi * np.sin(np.pi * tau) / self.DURATION if 0 < tau < 1 else 0.0
        )

    def start(self, t):
        d, sc = self.ms.data, self.ms.sc
        self.t0 = t
        pt, Rt = self._pose(d, sc.target_id)
        pc, Rc = self._pose(d, sc.chaser_id)
        self.rel = (Rt.T @ (pc - pt), Rt.T @ Rc)  # chaser body in target body axes
        w_b = d.qvel[sc.t_dof + 3 : sc.t_dof + 6].copy()
        self.w0 = float(np.linalg.norm(w_b))
        # Real de-spin time: target angular momentum / RCS couple (2 x thrust x arm).
        w = Rt @ w_b
        J = Rt @ np.diag(sc.m.body_inertia[sc.target_id]) @ Rt.T
        self.torque = 2 * THRUST_MAX * self.ARM
        self.real_time = float(np.linalg.norm(J @ w) / self.torque)

    def apply(self, t):
        """Call before each step once docked: de-spin the target, carry the chaser."""
        d, sc = self.ms.data, self.ms.sc
        if self.t0 is None:
            self.start(t)
        frac, _ = self.profile(t)
        w_b = d.qvel[sc.t_dof + 3 : sc.t_dof + 6]
        n = np.linalg.norm(w_b)
        if n > 1e-12:
            w_b *= self.w0 * frac / n
        pt, Rt = self._pose(d, sc.target_id)
        com = d.xipos[sc.target_id].copy()
        w = Rt @ w_b
        d.qvel[sc.t_dof : sc.t_dof + 3] = np.cross(w, pt - com)  # CoM stays put
        p_rel, R_rel = self.rel
        pc, Rc = pt + Rt @ p_rel, Rt @ R_rel
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rc.ravel())
        d.qpos[sc.c_qpos : sc.c_qpos + 3], d.qpos[sc.c_qpos + 3 : sc.c_qpos + 7] = pc, q
        d.qvel[self.c_dof : self.c_dof + 3] = d.qvel[sc.t_dof : sc.t_dof + 3] + np.cross(w, pc - pt)
        d.qvel[self.c_dof + 3 : self.c_dof + 6] = Rc.T @ w
        self.rate = self.w0 * frac
        return frac

    def plumes(self, t):
        """RCS couple for drawing: [(nozzle, exhaust direction, strength 0..1)] in world."""
        frac, slope = self.profile(t)
        if slope == 0.0:
            return []
        d, sc = self.ms.data, self.ms.sc
        _, Rt = self._pose(d, sc.target_id)
        w = Rt @ d.qvel[sc.t_dof + 3 : sc.t_dof + 6]
        if np.linalg.norm(w) < 1e-12:
            return []
        wh = w / np.linalg.norm(w)
        pc, Rc = d.xipos[sc.chaser_id], d.xmat[sc.chaser_id].reshape(3, 3)
        u = Rc[:, 1] - (Rc[:, 1] @ wh) * wh  # chaser side, across the spin axis
        if np.linalg.norm(u) < 1e-6:
            u = Rc[:, 2] - (Rc[:, 2] @ wh) * wh
        u /= np.linalg.norm(u)
        e = np.cross(wh, u)  # nozzle at +u exhausts along +e, at -u along -e: torque -w
        k = float(np.sin(np.pi * np.clip((t - self.t0 - self.DELAY) / self.DURATION, 0, 1)))
        return [(pc + self.ARM * u, e, k), (pc - self.ARM * u, -e, k)]


class Overlay:
    """Draws, on the viewer's scene, everything that lives in the target port
    frame F mapped to world with the current target pose (so it turns with it):

    * current IPOPT plan (dense reference): yellow; its nodes: small dots
    * FMT* warm start: thin cyan polyline (approach only)
    * keep-out: target sphere (red) and chaser sphere (blue), wireframe
    * meet point (green), docking axis and the 1 m final-approach tube (green)
    * sidebar readout: phase, delta-v, separation, attitude, solves, hold load

    With guides=False (the Endurance demo) only the keep-out spheres and the
    readout are drawn: no plan, FMT*, meet point, tube or spin-down thruster plume.
    """

    def __init__(self, viewer, ms, guides=True):
        self.v, self.ms, self.server = viewer, ms, viewer.server
        self.guides = guides
        self._h = {}
        self.readout = self.server.gui.add_markdown("**phase** = approach")
        self._cache = {}  # id(plan) -> its inertial path (fixed until the next re-plan)

    def _render(self, pts):
        rot, tr = self.v._world_transform()
        pts = np.asarray(pts, float)
        if rot is not None:
            pts = pts @ np.asarray(rot).T
        if tr is not None:
            pts = pts + tr
        return (self.v._local_scene_scale * pts).astype(np.float32)

    def _set(self, name, factory):
        old = self._h.pop(name, None)
        if old is not None:
            old.remove()
        if factory is not None:
            self._h[name] = factory()

    def _segs(self, name, pts, color, width):
        P = self._render(pts)
        segs = np.stack([P[:-1], P[1:]], axis=1)
        self._set(
            name,
            lambda: self.server.scene.add_line_segments(
                f"/local_scene/dock/{name}", segs, colors=color, line_width=width
            ),
        )

    def _inertial(self, key, frame, times, states, com, every=2.0):
        """World path of F states at `times` (s from the frame's epoch), cached."""
        k = id(key)
        if k not in self._cache or self._cache[k][0] is not key:
            if len(self._cache) > 8:
                self._cache.clear()
            idx = np.unique(
                np.r_[np.searchsorted(times, np.arange(0, times[-1], every)), len(times) - 1]
            )
            self._cache[k] = (
                key,
                np.array([frame.R_at(times[i]) @ (states[i, :3] + frame.c) for i in idx]),
            )
        return com + self._cache[k][1]

    def update(self, dv, dv_l2):
        ms, sc, L = self.ms, self.ms.sc, getattr(self.ms, "last", None)
        if L is None:
            return
        Rt, pt, Rc, p = L["Rt"], L["pt"], L["Rc"], L["p"]

        def world(rF):  # F -> world
            return pt + np.asarray(rF) @ Rt.T

        k = self.v._local_scene_scale
        ct = self._render(world(self.ms.c_t_F[None]))[0]
        cc = self._render((p + Rc @ sc.c_body)[None])[0]
        self._set(
            "target_sphere",
            lambda: self.server.scene.add_icosphere(
                "/local_scene/dock/target_sphere",
                radius=(sc.R_t + SAFETY) * k,
                color=(230, 80, 80),
                wireframe=True,
                opacity=0.25,
                position=tuple(ct),
            ),
        )
        self._set(
            "chaser_sphere",
            lambda: self.server.scene.add_icosphere(
                "/local_scene/dock/chaser_sphere",
                radius=sc.R_c * k,
                color=(80, 140, 230),
                wireframe=True,
                opacity=0.25,
                position=tuple(cc),
            ),
        )
        if not self.guides:
            return self._readout(dv, dv_l2, L)
        meet = self._render(world(ms.meet_F[None]))[0]
        self._set(
            "meet",
            lambda: self.server.scene.add_icosphere(
                "/local_scene/dock/meet", radius=0.4 * k, color=(60, 220, 90), position=tuple(meet)
            ),
        )
        # docking axis + tube: 4 lines along the axis at TUBE off it, and rings
        a = ms.axis_F
        e1 = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        s = np.linspace(0.0, ms.meet, 2)
        lines = [np.outer(s, a)]
        ang = np.linspace(0, 2 * np.pi, 25)
        ring = TUBE * (np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2))
        for th in np.linspace(0, 2 * np.pi, 4, endpoint=False):
            off = TUBE * (np.cos(th) * e1 + np.sin(th) * e2)
            lines.append(np.outer(s, a) + off)
        segs = [np.stack([L_[:-1], L_[1:]], 1) for L_ in lines]
        for d_ in (0.0, ms.meet / 2, ms.meet):
            R_ = ring + d_ * a
            segs.append(np.stack([R_[:-1], R_[1:]], 1))
        segs = np.concatenate(segs)
        flat = self._render(world(segs.reshape(-1, 3))).reshape(-1, 2, 3)
        self._set(
            "tube",
            lambda: self.server.scene.add_line_segments(
                "/local_scene/dock/tube", flat, colors=(60, 220, 90), line_width=1.0
            ),
        )
        # Plans: drawn as the path in space the chaser will fly (each point placed
        # with the target's *predicted* attitude at its time), so they match the
        # bodies on screen. Mapping them with the current attitude instead shows
        # them as seen from the turning target: spirals the chaser never flies.
        com = ms.data.xipos[sc.target_id].copy()  # the target CoM stays put
        plan = ms.plan
        if plan is not None and not ms.docked:
            self._segs(
                "plan",
                self._inertial(plan, plan["frame"], plan["t_fine"], plan["x_fine"], com),
                (255, 200, 0),
                3.0,
            )
        else:
            self._set("plan", None)
        if ms.phase == "approach":
            f = ms.fmt
            self._segs("fmt", self._inertial(f, ms.frame0, f["t"], f["x"], com), (0, 200, 230), 1.0)
        else:
            self._set("fmt", None)
        self._plume()
        self._readout(dv, dv_l2, L)

    def _plume(self):
        sd = getattr(self, "spindown", None)
        plumes = sd.plumes(self.ms.data.time) if sd is not None and sd.t0 is not None else []
        segs_all = []
        for o, e, k_ in plumes:
            e1 = np.cross(e, [0.0, 0.0, 1.0] if abs(e[2]) < 0.9 else [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e, e1)
            rng = np.random.default_rng()
            n_ = 24
            ang = rng.uniform(0, 2 * np.pi, n_)
            spread = rng.uniform(0.0, 0.35, n_)
            length = (2.0 + 8.0 * k_) * rng.uniform(0.6, 1.0, n_)
            ends = o + length[:, None] * (
                e + spread[:, None] * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
            )
            segs_all.append(np.stack([np.repeat(o[None], n_, 0), ends], 1))
        if segs_all:
            flat = self._render(np.concatenate(segs_all).reshape(-1, 3)).reshape(-1, 2, 3)
            self._set(
                "plume",
                lambda: self.server.scene.add_line_segments(
                    "/local_scene/dock/plume", flat, colors=(255, 210, 140), line_width=2.0
                ),
            )
        else:
            self._set("plume", None)

    def _readout(self, dv, dv_l2, L):
        ms, sd = self.ms, getattr(self, "spindown", None)
        if sd is not None and sd.t0 is not None:
            frac, _ = sd.profile(self.ms.data.time)
            state = (
                "holding"
                if self.ms.data.time < sd.t0 + sd.DELAY
                else "de-spinning"
                if frac > 1e-6
                else "at rest"
            )
            self.readout.content = (
                f"**{ms.label}**  \n**DOCKED: stack {state}**  \n"
                f"**spin** = {np.degrees(sd.rate):.3f} deg/s "
                f"({np.degrees(sd.rate) / 6:.3f} rpm)  \n"
                f"**mission delta-v** = {dv:.3f} m/s  \n"
                f"de-spin shown over {sd.DURATION:.0f} s; an RCS couple of 2 x {THRUST_MAX:.0f} N "
                f"at +-{sd.ARM:g} m ({sd.torque:.0f} N m) would take {sd.real_time / 60:.0f} min"
            )
            return
        a_max = U_MAX / MASS
        n_ok = sum(x["success"] for x in ms.solves)
        last = ms.solves[-1]["solve_time"] if ms.solves else 0.0
        phase = "DOCKED" if ms.docked else ("final approach" if ms.phase == "final" else "approach")
        self.readout.content = (
            f"**{ms.label}**  \n"
            f"**phase** = {phase}  \n"
            f"**delta-v** = {dv:.3f} m/s per-axis (magnitude {dv_l2:.3f})  \n"
            f"**separation** = {L['sep']:.2f} m  \n"
            f"**closing speed** = {L['closing']:.3f} m/s  \n"
            f"**attitude error** = {L['att']:.2f} deg  \n"
            f"**thrust** = {np.linalg.norm(L['F']):.0f} N  \n"
            f"**IPOPT** = {n_ok}/{len(ms.solves)} converged, last {last:.2f} s  \n"
            f"**closest keep-out gap** = {ms.min_keepout:.2f} m  \n"
            f"**meet-point hold** = {100 * ms.hold_accel / a_max:.0f}% of authority"
        )


def view(ms, speed=25.0, port=8080, spindown=False):
    """Live 3D view in the browser (mjorbit viewer) with the plan overlays."""
    from viewer import MjOrbitViewer
    from viewer.viewer import _SPEED_OPTIONS

    # No camera tracking: the target body origin is off its CoM, so it circles as
    # the target turns, and the tracker would keep overwriting the camera.
    v = MjOrbitViewer(
        ms.model,
        ms.data,
        port=port,
        show_earth=True,
        show_axes=True,
        track_body="target",
        track_camera=False,
        camera_distance=50000.0,
        render_frame="eci",
    )
    v.set_local_scene_scale(250.0)
    v._speed_index = min(range(len(_SPEED_OPTIONS)), key=lambda i: abs(_SPEED_OPTIONS[i] - speed))
    v._speed = _SPEED_OPTIONS[v._speed_index]
    v._speed_md.content = v._speed_markdown()
    overlay = Overlay(v, ms, guides=not spindown)
    sd = overlay.spindown = SpinDown(ms) if spindown else None
    print(f"Open http://localhost:{port} in your browser (Ctrl+C here to stop). Don't press Reset.")
    said = set()
    acc = dict(dv=0.0, l2=0.0, drawn=-np.inf, t=None)

    def step(data, t):
        if sd is not None and ms.docked:  # epilogue: rigid latch, de-spin, no control
            first = sd.t0 is None
            sd.apply(data.time)
            if first:
                print(
                    f"t = {data.time:6.0f} s  de-spin: {np.degrees(sd.w0):.2f} deg/s -> 0 over "
                    f"{sd.DURATION:.0f} s (real Soyuz thrusters: {sd.real_time / 60:.0f} min); "
                    "viewer slowed to 5x",
                    flush=True,
                )
                i = min(range(len(_SPEED_OPTIONS)), key=lambda k: abs(_SPEED_OPTIONS[k] - 5.0))
                if v._speed > _SPEED_OPTIONS[i]:
                    v._speed_index, v._speed = i, _SPEED_OPTIONS[i]
                    v._speed_md.content = v._speed_markdown()
            if data.time - acc["drawn"] >= 0.2:
                acc["drawn"] = data.time
                overlay.update(acc["dv"], acc["l2"])
            return np.zeros(len(data.ctrl))
        ctrl = ms(data.time)
        if acc["t"] is not None:  # previous step's thrust over the elapsed time
            h = data.time - acc["t"]
            acc["dv"] += np.abs(acc["u"]).sum() * h / MASS  # per-axis (body thrusters)
            acc["l2"] += np.linalg.norm(acc["u"]) * h / MASS
        acc["t"], acc["u"] = data.time, ctrl[:3].copy()
        if data.time - acc["drawn"] >= 1.0:
            acc["drawn"] = data.time
            overlay.update(acc["dv"], acc["l2"])
        for name, when in (
            ("meet point reached, final approach", ms.t_meet),
            ("DOCKED", ms.t_docked),
        ):
            if when is not None and name not in said:
                said.add(name)
                print(
                    f"t = {when:6.0f} s  {name}  (delta-v so far {acc['dv']:.3f} m/s)", flush=True
                )
        return ctrl

    v.run(duration=None, action_fn=step)
