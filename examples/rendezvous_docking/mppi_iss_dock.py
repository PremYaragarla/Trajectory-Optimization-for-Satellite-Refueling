"""Fly the Soyuz to a hold point off the ISS docking port with MPPI, avoiding collisions.

Stage 1 of docking. MPPI plans only the translation (world-frame thrust) and
keeps the Soyuz port outside a keep-out sphere around the ISS; a PD on the
reaction wheels holds the Soyuz attitude on the ISS port's (turning with the
tumbling ISS). The hold point is where the sphere meets the docking axis; near
it, a station-keeping PD (HoldPD) takes over the translation from MPPI.

Run from the repository root, then open http://localhost:8080
(from WSL: explorer.exe http://localhost:8080):

    pixi run python examples/rendezvous_docking/mppi_iss_dock.py
    pixi run python examples/rendezvous_docking/mppi_iss_dock.py --headless  # delta-v log only

MppiCemSolver mirrors references/mppi_cem.py, with the kinematic bicycle model
replaced by mjorbit rollouts of the ISS + Soyuz model.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.special import softmax

from mjorbit import MjoModel, OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import GM_EARTH, R_EARTH
from mjorbit.rollout import mjo_get_state, mjo_set_state, rollout
from viewer import MjOrbitViewer

# iss_explicit.xml plus relative-motion sensors used by the cost.
XML_PATH = Path(__file__).with_name("mppi_iss_dock.xml")
# Collision checks only: same bodies and joints (same qpos layout) as XML_PATH, but
# the ISS is the 97 CoACD convex pieces, not one hull per material-split mesh.
COLLISION_XML = Path(__file__).parent / "corridor_planner" / "scene.xml"

DURATION = 900.0  # s, simulation duration
SIM_TIMESTEP = 0.01  # s, physics step of the simulated plant
PLAN_TIMESTEP = 0.1  # s, coarser physics step for MPPI rollouts (must divide dt)
CLEARANCE = 10.0  # m, minimum hull-to-hull gap the keep-out sphere guarantees
ATT_WN = 0.1  # rad/s, attitude PD natural frequency (critically damped)
HOLD_WN = 0.2  # rad/s, station-keeping PD natural frequency (critically damped)
HOLD_CAPTURE = (5.0, 0.2)  # (m, m/s): MPPI hands over to the hold PD inside this
HOLD_RELEASE = 15.0  # m: and takes back over if the hold error grows past this
HOLD_SETTLE = (30.0, 0.5, 0.05)  # (s, m, m/s): hold this long, this close and slow, then dock
DOCK_SPEED = (0.05, 0.15, 0.01)  # closing speed (min m/s, max m/s, 1/s per m to go)
DOCK_ABORT = 2.0  # m: back to hold if the port drifts this far off the docking axis
LATCH = dict(sep=0.15, att=5.0, vel=0.1, rate=0.01)  # m, deg, m/s, rad/s: ports latch
ISS_TUMBLE_DEG_S = (0.10, 0.20, 0.30)  # ISS initial angular velocity, body frame (deg/s)
SHOW_HORIZON = True  # draw the MPPI plan and the best sampled rollouts
HORIZON_SAMPLES = 16  # lowest-cost sampled rollouts to draw


def circular_orbit_eci(radius_km: float, inclination_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ECI position/velocity for a circular orbit at true anomaly zero."""
    speed_km_s = np.sqrt(GM_EARTH / radius_km)
    r_eci = np.array([radius_km, 0.0, 0.0])
    v_eci = speed_km_s * np.array([0.0, np.cos(inclination_rad), np.sin(inclination_rad)])
    return r_eci, v_eci


def compile_model(mj_timestep: float, xml_path=XML_PATH) -> MjoModel:
    mjorbit = (
        '<mjorbit use_j2="true" use_drag="true" use_srp="true" '
        'use_magnetic="true">\n  </mjorbit>\n'
    )
    xml_path = Path(xml_path)
    xml = xml_path.read_text().replace("</mujoco>", f"  {mjorbit}</mujoco>")
    with tempfile.NamedTemporaryFile(
        suffix=".xml",
        mode="w",
        delete=False,
        dir=xml_path.parent,
    ) as file:
        file.write(xml)
        configured_path = Path(file.name)
    try:
        return MjoModel.from_xml_path(str(configured_path), mj_timestep=mj_timestep)
    finally:
        configured_path.unlink(missing_ok=True)


def make_collision_model(xml_path, obstacle_body: str, robot_body: str, margin: float = 0.0):
    """Plain MuJoCo copy of a scene with contacts on, filtered so only geom pairs
    between the obstacle and robot bodies (and their children) are tested.
    With margin > 0, pairs closer than margin are reported too (contact.dist =
    the gap). Returns (MjModel, MjData) for hulls_overlap."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    # The native CCD solver reports false contacts on the large ISS meshes.
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    root = m.body_rootid[m.geom_bodyid]
    is_coll = (m.geom_contype | m.geom_conaffinity) > 0
    obstacle = is_coll & (root == m.body(obstacle_body).id)
    robot = is_coll & (root == m.body(robot_body).id)
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    m.geom_contype[obstacle], m.geom_conaffinity[obstacle] = 1, 2
    m.geom_contype[robot], m.geom_conaffinity[robot] = 2, 1
    m.geom_margin[obstacle | robot] = margin
    return m, d


def hulls_overlap(m, d, qpos, clearance: float = 0.0) -> bool:
    """True if the robot's convex hulls are closer than `clearance` to the
    obstacle's at this qpos (0: overlapping). The collision model needs
    margin >= clearance (make_collision_model)."""
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    mujoco.mj_collision(m, d)
    return bool((d.contact.dist[: d.ncon] < clearance).any())


class MppiCemSolver:
    """references/mppi_cem.py's MPPI/CEM solver, rolled out through mjorbit.

    State (6): Soyuz port relative to the ISS port, in the (possibly tumbling)
        ISS port frame: [position (3), velocity (3)].
    Control (3): thrust x, y, z (N), world axes. The attitude is not MPPI's: the
        rollouts apply zero wheel torque, and since the thrust is in world axes
        and acts at the Soyuz CoM (= its port), the port's motion does not
        depend on the attitude, so the rollouts are exact for translation.
    Keep-out: w_keep_out * depth^2 for every rollout step (every
    model.opt.timestep) that the Soyuz port is `depth` inside the sphere of
    radius keep_out_radius around the ISS CoM.
    Fuel: w_fuel * the delta-v of the sampled thrust, sum |u_i| dt / mass (m/s,
    per-axis thrusters). It only works with a small sigma: MPPI flies the
    weighted mean of the samples, so their noise ends up in the thrust, and
    with a large sigma every sample carries about the same noise fuel, so the
    term cannot tell them apart (sigma 100 with the fuel term never reached the
    hold point; sigma 10 with w_fuel 1e6 cut the approach delta-v from 14.7 to
    5.1 m/s at the same capture time).
    """

    def __init__(
        self,
        model: MjoModel,
        workspace,
        x_goal,
        keep_out_radius,
        dt=1.0,
        T=90,
        num_samples=32,
        num_iter=4,
        kappa=50.0,
        sigma=(10.0, 10.0, 10.0),
        thrust_lim=(-400.0, 400.0),  # ctrlrange in the XML
        Q=np.diag([1.0] * 3 + [150.0] * 3),
        Qf=np.diag([1000.0] * 3 + [4.0e4] * 3),
        R=np.diag([1.5e-8] * 3),
        w_keep_out=1.0e7,
        w_fuel=1.0e6,
        mass=7000.0,
    ):
        # mjorbit replaces dynamics_step: `model` is the plant, `workspace` is
        # scratch MjoData for rollouts. Each control is held for dt seconds,
        # i.e. `substeps` physics steps.
        self.model = model
        self.workspace = workspace
        self.substeps = round(dt / model.opt.timestep)

        self.x_goal = np.asarray(x_goal, dtype=float)
        self.control_limits = np.array([thrust_lim] * 3, dtype=float)
        self.state_dim, self.control_dim = 6, 3

        self.Q = np.asarray(Q)
        self.Qf = np.asarray(Qf)
        self.R = np.asarray(R)

        self.dt = dt
        self.T = T
        self.num_samples = num_samples
        self.num_iter = num_iter
        self.kappa = kappa
        self.sigma = np.asarray(sigma, dtype=float)
        self.keep_out_radius = keep_out_radius
        self.w_keep_out = w_keep_out
        self.w_fuel, self.mass = w_fuel, mass

        # Where the state lives in sensordata (sensors are defined in the XML).
        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.rel_pos = sensor("soyuz_port_rel")
        self.rel_vel = sensor("soyuz_port_relvel")
        self.port_pos = sensor("soyuz_port_pos")  # world
        self.iss_com = sensor("iss_com_pos")  # world

        self.viz = {}  # visualization only: filled by trajectory_rollout / solve_mppi

    def trajectory_rollout(self, x0, controls):
        """Roll out thrust (N, T, 3); return states (N, T+1, 6) and the keep-out
        depth (N, T * substeps) at every physics step. x0: packed mjorbit state."""
        n = controls.shape[0]
        ctrl = np.concatenate([controls, np.zeros_like(controls)], axis=-1)  # no torque
        _, sensors = rollout(
            self.model,
            self.workspace,
            x0,
            np.repeat(ctrl, self.substeps, axis=1),  # zero-order hold
            nthread=os.cpu_count(),
        )
        gap = np.linalg.norm(sensors[..., self.port_pos] - sensors[..., self.iss_com], axis=-1)
        depth = np.maximum(self.keep_out_radius - gap, 0.0)
        # Keep the end of each control interval, and prepend x0 (rollout
        # returns post-step values only).
        end = slice(self.substeps - 1, None, self.substeps)
        mjo_set_state(self.model, self.workspace, x0)
        mjo_forward(self.model, self.workspace)
        sensors0 = np.broadcast_to(self.workspace.sensordata, (n, 1, sensors.shape[-1]))
        sensors = np.concatenate([sensors0, sensors[:, end]], axis=1)
        x = np.concatenate([sensors[..., self.rel_pos], sensors[..., self.rel_vel]], axis=-1)

        self.viz["port_pos"] = sensors[..., self.port_pos]  # visualization only
        return x, depth

    def cost(self, states, controls, depth):
        """Costs (N,) for states (N, T+1, 6), controls (N, T, 3), depth (N, steps)."""
        dx = states - self.x_goal
        return (
            np.einsum("ni,ij,nj->n", dx[:, -1], self.Qf, dx[:, -1])
            + np.einsum("nti,ij,ntj->n", dx[:, :-1], self.Q, dx[:, :-1])
            + np.einsum("nti,ij,ntj->n", controls, self.R, controls)
            + self.w_keep_out * np.sum(depth**2, axis=1)
            + self.w_fuel * np.abs(controls).sum(axis=(1, 2)) * self.dt / self.mass
        )

    def solve_mppi(self, x0, rng, controls=None):
        """MPPI; returns (states, controls). `controls` (T, 3) warm-starts the mean."""
        if controls is None:
            controls = np.zeros((self.T, self.control_dim))
        for _ in range(self.num_iter):
            eps = rng.standard_normal((self.num_samples, self.T, self.control_dim))
            U_samples = np.clip(controls + self.sigma * eps,
                                self.control_limits[:, 0], self.control_limits[:, 1])
            samples, depth = self.trajectory_rollout(x0, U_samples)
            costs = self.cost(samples, U_samples, depth)
            # visualization only
            self.viz.update(samples=self.viz["port_pos"], costs=costs,
                            inside=int((depth.max(axis=1) > 0).sum()))

            w = softmax(-costs / self.kappa)
            controls = np.sum(w[:, None, None] * U_samples, axis=0)

        states = self.trajectory_rollout(x0, controls[None])[0][0]
        self.viz["plan"] = self.viz["port_pos"][0]  # visualization only

        return states, controls


class AttitudePD:
    """Wheel torque that holds the Soyuz port frame on the ISS port frame (the
    docked attitude) and turns it at the ISS's rate. Port frames = body frames
    here (the port sites have no rotation), so the errors are body-frame:
    tau = -J (wn^2 e + 2 wn w_rel) + w x J w."""

    def __init__(self, model: MjoModel, wn=ATT_WN, torque_lim=150.0, xml_path=XML_PATH):
        m = mujoco.MjModel.from_xml_path(str(xml_path))  # same layout, for the names
        b = m.body("soyuz").id
        self.J = m.body_inertia[b].copy()  # principal = body axes (no iquat)
        self.dof = int(model.jnt_dofadr[m.body_jntadr[b]])
        self.wn, self.lim = wn, torque_lim

        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.rel_quat, self.rel_rate = sensor("soyuz_port_relquat"), sensor("soyuz_rate")

    def __call__(self, data) -> np.ndarray:
        q = np.asarray(data.sensordata[self.rel_quat])  # Soyuz port in the ISS port frame
        e = np.zeros(3)
        mujoco.mju_quat2Vel(e, q if q[0] >= 0 else -q, 1.0)  # rotation vector, same in both
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        w_rel = R.reshape(3, 3).T @ np.asarray(data.sensordata[self.rel_rate])  # body frame
        w = np.asarray(data.qvel[self.dof + 3 : self.dof + 6])
        tau = -self.J * (self.wn**2 * e + 2 * self.wn * w_rel) + np.cross(w, self.J * w)
        return np.clip(tau, -self.lim, self.lim)


class HoldPD:
    """World-frame thrust that keeps the Soyuz port at rest at a point fixed in
    the (tumbling) ISS port frame. PD on the position and velocity error seen in
    the ISS port frame, plus the feedforward that holds a point still there:
    the inertial acceleration of that point, w' x rho + w x (w x rho), minus the
    gravity gradient G rho the Soyuz already gets (rho: point relative to the ISS
    CoM, world axes). The final approach moves the point along the docking axis,
    which adds the Coriolis term 2 w x v."""

    def __init__(self, model: MjoModel, goal, wn=HOLD_WN, thrust_lim=400.0, xml_path=XML_PATH):
        m = mujoco.MjModel.from_xml_path(str(xml_path))  # same layout, for the names
        iss = m.body("iss_main").id
        self.mass = float(m.body_subtreemass[m.body("soyuz").id])
        self.J = m.body_inertia[iss].copy()  # ISS principal = body axes (no iquat)
        self.dof = int(model.jnt_dofadr[m.body_jntadr[iss]])
        self.goal, self.wn, self.lim = np.asarray(goal, float), wn, thrust_lim

        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.rel_pos, self.rel_vel = sensor("soyuz_port_rel"), sensor("soyuz_port_relvel")
        self.port_pos, self.port_quat = sensor("iss_port_pos"), sensor("iss_port_quat")
        self.com = sensor("iss_com_pos")

    def error(self, data):
        """Position error (m) and speed (m/s) relative to the hold point, port frame."""
        sd = np.asarray(data.sensordata)
        return np.linalg.norm(sd[self.rel_pos] - self.goal), np.linalg.norm(sd[self.rel_vel])

    def __call__(self, data, goal=None, goal_vel=None) -> np.ndarray:
        """goal, goal_vel: a point moving at goal_vel in the ISS port frame (default:
        the hold point, at rest)."""
        goal = self.goal if goal is None else np.asarray(goal, float)
        v_g = np.zeros(3) if goal_vel is None else np.asarray(goal_vel, float)
        sd = np.asarray(data.sensordata)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, sd[self.port_quat])
        R = R.reshape(3, 3)  # world-from-ISS port (= ISS body axes)
        e_p = goal - sd[self.rel_pos]
        e_v = v_g - sd[self.rel_vel]
        F = R @ (self.mass * (self.wn**2 * e_p + 2 * self.wn * e_v))

        w_b = np.asarray(data.qvel[self.dof + 3 : self.dof + 6])  # ISS rate, body frame
        w = R @ w_b
        wd = R @ (-np.cross(w_b, self.J * w_b) / self.J)  # torque-free Euler
        rho = sd[self.port_pos] + R @ goal - sd[self.com]
        r_eci = np.asarray(data.orbit.R_eci, float)
        rhat, n2 = r_eci / np.linalg.norm(r_eci), GM_EARTH / np.linalg.norm(r_eci) ** 3
        G = n2 * (3 * np.outer(rhat, rhat) - np.eye(3))
        a = (np.cross(wd, rho) + np.cross(w, np.cross(w, rho)) + 2 * np.cross(w, R @ v_g)
             - G @ rho)
        return np.clip(F + self.mass * a, -self.lim, self.lim)


def keep_out_sphere(clearance=CLEARANCE):
    """(radius, hold distance): the keep-out sphere around the ISS CoM for the
    Soyuz port, = ISS hull radius + Soyuz hull reach from its port + clearance
    (outside it every hull pair is >= clearance apart), and how far out on the
    docking axis it reaches past the ISS port (the hold point)."""
    m, d = make_collision_model(COLLISION_XML, "iss_main", "soyuz")
    mujoco.mj_kinematics(m, d)

    def verts(g):
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]

    com = d.xipos[m.body("iss_main").id]
    port = d.site_xpos[m.site("iss_dock_site").id]
    soyuz_port = d.site_xpos[m.site("soyuz_dock_site").id]
    r_iss = max(np.linalg.norm(verts(g) - com, axis=1).max()
                for g in np.flatnonzero(m.geom_contype == 1))
    r_soyuz = max(np.linalg.norm(verts(g) - soyuz_port, axis=1).max()
                  for g in np.flatnonzero(m.geom_contype == 2))
    radius = r_iss + r_soyuz + clearance
    return radius, radius - np.linalg.norm(port - com)  # docking axis passes the CoM


class DeltaV:
    """Delta-v spent by the Soyuz thrusters (m/s), per mode.

    Each call adds the thrust F commanded at the previous call, held over the sim
    time since then (zero-order hold, clipped to the actuator ctrlrange), times
    dt / m. The headline numbers (by_mode, total) are per-axis (L1): F is resolved
    into the Soyuz axes (quaternion q of the Soyuz port, fixed to its body) and
    |Fx| + |Fy| + |Fz| summed, what fixed body-axis thrusters spend, and what the
    planners minimize. l2 sums |F| instead, what a single gimballed engine would
    spend (a lower bound, l2 <= total <= sqrt(3) l2). Without q, F is taken as
    already in body axes.
    """

    def __init__(self, mass, thrust_lim=400.0):
        self.mass, self.thrust_lim = mass, thrust_lim
        self.by_mode: dict[str, float] = {}
        self.l2 = 0.0
        self._last = None  # (time, body-axis thrust, mode)
        self.hold_start = None  # (time, hold dv) when the current hold began

    def reset(self):
        self.__init__(self.mass, self.thrust_lim)

    @property
    def total(self):
        return sum(self.by_mode.values())

    def __call__(self, sim_time, thrust, mode, q=None):
        if self._last is not None:
            t0, F, m0 = self._last
            dt = max(sim_time - t0, 0.0)
            self.by_mode[m0] = self.by_mode.get(m0, 0.0) + np.abs(F).sum() * dt / self.mass
            self.l2 += np.linalg.norm(F) * dt / self.mass
        if mode == "hold" and (self._last is None or self._last[2] != "hold"):
            self.hold_start = (sim_time, self.by_mode.get("hold", 0.0))
        F = np.clip(thrust, -self.thrust_lim, self.thrust_lim)  # actuator range (world axes)
        if q is not None:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(q, float))
            F = R.reshape(3, 3).T @ F  # world -> Soyuz axes
        self._last = (sim_time, F, mode)

    def hold_rate(self, sim_time):
        """Station-keeping cost of the current hold, m/s per minute (None if not holding)."""
        if self._last is None or self._last[2] != "hold" or self.hold_start is None:
            return None
        t0, dv0 = self.hold_start
        return 60.0 * (self.by_mode.get("hold", 0.0) - dv0) / max(sim_time - t0, 1e-9)

    def summary(self, sim_time):
        parts = ", ".join(f"{k} {v:.3f}" for k, v in self.by_mode.items())
        rate = self.hold_rate(sim_time)
        return (f"delta-v {self.total:.3f} m/s per-axis ({parts}); "
                f"magnitude (gimballed) {self.l2:.3f} m/s"
                + (f"; holding at {rate:.3f} m/s per min" if rate is not None else ""))


# --- Visualization only (not part of the controller) -------------------------


class HorizonViz:
    """Draws the MPPI plan, the lowest-cost sampled rollouts, the keep-out
    sphere, and a readout.

    * the plan (rollout of the weighted-mean controls): thick yellow line + end marker
    * the num_samples cheapest samples: thin lines, green (cheapest) to red
    * the keep-out sphere around the ISS CoM (wireframe)
    * a sidebar readout: Soyuz port distance outside the sphere, attitude error,
      and how many samples entered the sphere

    Paths are the Soyuz docking port in the MuJoCo world frame, drawn on the
    viewer's own viser scene with the same transform and scale as the bodies.
    """

    def __init__(self, viewer, solver: MppiCemSolver, num_samples: int = 16):
        self.viewer = viewer
        self.server = viewer.server
        self.solver = solver
        self.num_samples = num_samples
        self._handles: dict[str, object] = {}
        self.readout = self.server.gui.add_markdown("**outside sphere** = – m")

    def _to_render(self, pts: np.ndarray) -> np.ndarray:
        # Same world -> scene mapping the viewer uses for bodies and trails.
        rotation, translation = self.viewer._world_transform()
        if rotation is not None:
            pts = pts @ np.asarray(rotation).T
        if translation is not None:
            pts = pts + translation
        return (self.viewer._local_scene_scale * pts).astype(np.float32)

    def _set(self, name: str, factory) -> None:
        old = self._handles.pop(name, None)
        if old is not None:
            old.remove()
        self._handles[name] = factory()

    def _mode_text(self, sd, mode, viz, costs) -> str:
        s = self.solver
        rel = sd[s.rel_pos]
        if mode == "approach":
            return f"**samples entering sphere** = {viz['inside']}/{costs.size}"
        if mode == "hold":
            return f"**hold error** = {np.linalg.norm(rel - s.x_goal[:3]):.3f} m"
        a = int(s.model.sensor("soyuz_port_relvel").adr)
        return (f"**to port** = {np.linalg.norm(rel):.2f} m  \n"
                f"**off axis** = {np.linalg.norm(rel[1:]):.3f} m  \n"
                f"**closing speed** = {-sd[a]:.3f} m/s")

    def update(self, data, mode="approach", dv=None) -> None:
        s, viz = self.solver, self.solver.viz
        costs = viz["costs"]
        sd = np.asarray(data.sensordata)
        gap = np.linalg.norm(sd[s.port_pos] - sd[s.iss_com]) - s.keep_out_radius
        a = int(s.model.sensor("soyuz_port_relquat").adr)
        q = sd[a : a + 4]
        att = np.degrees(2 * np.arccos(min(1.0, abs(q[0]))))
        dv_text = ""
        if dv is not None:
            rate = dv.hold_rate(data.time)
            dv_text = (f"**delta-v** (per-axis) = {dv.total:.3f} m/s  \n"
                       + "".join(f"&nbsp;&nbsp;{k} = {v:.3f} m/s  \n"
                                 for k, v in dv.by_mode.items())
                       + f"&nbsp;&nbsp;magnitude (gimballed) = {dv.l2:.3f} m/s  \n"
                       + (f"&nbsp;&nbsp;hold rate = {rate:.3f} m/s per min  \n"
                          if rate is not None else ""))
        self.readout.content = (
            f"**mode** = {mode}  \n" + dv_text +
            f"**outside sphere** = {gap:.2f} m  \n**attitude error** = {att:.2f} deg  \n"
            + self._mode_text(sd, mode, viz, costs)
        )

        scale = self.viewer._local_scene_scale
        com = self._to_render(sd[s.iss_com][None])[0]
        self._set("sphere", lambda: self.server.scene.add_icosphere(
            "/local_scene/mppi/keep_out", radius=s.keep_out_radius * scale,
            color=(230, 80, 80), wireframe=True, opacity=0.25, position=tuple(com)))
        if mode != "approach":  # no MPPI plan to draw
            for name in ("plan", "end", "samples"):
                old = self._handles.pop(name, None)
                if old is not None:
                    old.remove()
            return
        plan = self._to_render(np.asarray(viz["plan"]))
        self._set("plan", lambda: self.server.scene.add_spline_catmull_rom(
            "/local_scene/mppi/plan", points=plan, line_width=4.0, color=(255, 200, 0)))
        self._set("end", lambda: self.server.scene.add_icosphere(
            "/local_scene/mppi/end", radius=0.3 * scale,
            color=(255, 200, 0), position=tuple(plan[-1])))

        k = min(self.num_samples, costs.size)
        best = np.argsort(costs)[:k]
        paths = self._to_render(np.asarray(viz["samples"])[best])  # (k, T+1, 3)
        t = np.linspace(0.0, 1.0, k)[:, None]
        rgb = ((1 - t) * np.array([60, 220, 90]) + t * np.array([220, 60, 60])).astype(np.uint8)
        nseg = paths.shape[1] - 1
        colors = np.repeat(np.repeat(rgb[:, None, None, :], nseg, 1), 2, 2).reshape(-1, 2, 3)
        segs = np.stack([paths[:, :-1], paths[:, 1:]], axis=2).reshape(-1, 2, 3)
        self._set("samples", lambda: self.server.scene.add_line_segments(
            "/local_scene/mppi/samples", segs, colors=colors, line_width=1.0))


# -----------------------------------------------------------------------------


def set_tumble(model, data, rate_deg_s=ISS_TUMBLE_DEG_S, xml_path=XML_PATH) -> None:
    """Spin the ISS: free-joint angular velocity (body frame), then forward."""
    jid = mujoco.MjModel.from_xml_path(str(xml_path)).joint("iss_free").id  # same joint order
    dof = int(model.jnt_dofadr[jid])
    data.qvel[dof + 3 : dof + 6] = np.deg2rad(rate_deg_s)
    mjo_forward(model, data)


def make_controller(model, data, orbit, xml_path=XML_PATH, keep_out=None, thrust_lim=400.0,
                    compile_fn=None):
    """(solver, action_fn). Modes (translation; attitude is the PD every step):

      approach  MPPI thrust re-planned every solver.dt s, warm-started from the
                previous plan shifted by one interval, until the Soyuz is inside
                HOLD_CAPTURE of the hold point
      hold      HoldPD at the hold point (back to approach past HOLD_RELEASE);
                after HOLD_SETTLE it starts the final approach
      dock      HoldPD on a point sliding along the docking axis to the port at
                DOCK_SPEED (back to hold if it drifts DOCK_ABORT off the axis),
                until the ports are inside LATCH
      docked    HoldPD keeps the ports together (the XML weld cannot be switched
                on from Python here, so the thrusters stand in for the latch)"""
    # keep_out: (sphere radius about the target CoM, hold distance from its port);
    # other scenes (mppi_soyuz_roll.py) pass theirs, with the same body/site/sensor names.
    radius, hold = keep_out_sphere() if keep_out is None else keep_out
    # Goal, in the (tumbling) ISS port frame: Soyuz port at the hold point, at rest.
    x_goal = np.zeros(6)
    x_goal[0] = -hold
    # The solver uses a coarse-timestep copy of the model; states load into it directly.
    plan_model = (compile_fn or compile_model)(PLAN_TIMESTEP)
    mass = float(mujoco.MjModel.from_xml_path(str(xml_path)).body("soyuz").subtreemass[0])
    solver = MppiCemSolver(plan_model, plan_model.make_data(orbit=orbit), x_goal, radius,
                           mass=mass, thrust_lim=(-thrust_lim, thrust_lim))
    attitude = AttitudePD(model, xml_path=xml_path)
    hold_pd = HoldPD(model, x_goal[0:3], thrust_lim=thrust_lim, xml_path=xml_path)
    rng = np.random.default_rng(0)
    plan = {"time": -np.inf, "controls": None, "mode": "approach"}
    dock = {"since": None, "s": hold, "last": None}  # s: goal distance from the port

    def sensor(name):
        a = model.sensor(name)
        return slice(int(a.adr), int(a.adr) + int(a.dim))

    rel_pos, rel_vel = sensor("soyuz_port_rel"), sensor("soyuz_port_relvel")
    rel_quat, rel_rate = sensor("soyuz_port_relquat"), sensor("soyuz_rate")
    soyuz_quat = sensor("soyuz_port_quat")  # world; resolves the thrust into Soyuz axes
    dv = DeltaV(mass, thrust_lim)

    def action_fn(data, sim_time: float) -> np.ndarray:
        if sim_time < plan["time"]:  # viewer reset: start from scratch
            plan.update(time=-np.inf, controls=None, mode="approach")
            plan.pop("latch", None)
            plan.pop("min_gap", None)
            dock.update(since=None, s=hold, last=None)
            dv.reset()
        ctrl = command(data, sim_time)
        dv(sim_time, ctrl[0:3], plan["mode"], np.asarray(data.sensordata)[soyuz_quat])
        if plan["mode"] in ("approach", "hold"):  # the dock phase enters the sphere on purpose
            sd = np.asarray(data.sensordata)
            gap = np.linalg.norm(sd[solver.port_pos] - sd[solver.iss_com]) - radius
            plan["min_gap"] = min(plan.get("min_gap", np.inf), gap)
        return ctrl

    def latched(sd):
        q = sd[rel_quat]
        vals = dict(sep=np.linalg.norm(sd[rel_pos]),
                    att=np.degrees(2 * np.arccos(min(1.0, abs(q[0])))),
                    vel=np.linalg.norm(sd[rel_vel]), rate=np.linalg.norm(sd[rel_rate]))
        return vals if all(vals[k] <= LATCH[k] for k in LATCH) else None

    def command(data, sim_time: float) -> np.ndarray:
        sd = np.asarray(data.sensordata)
        dist, speed = hold_pd.error(data)
        mode = plan["mode"]
        if mode == "approach" and dist < HOLD_CAPTURE[0] and speed < HOLD_CAPTURE[1]:
            mode, dock["since"] = "hold", sim_time
        elif mode == "hold" and dist > HOLD_RELEASE:
            mode = "approach"
            plan.update(controls=None, time=-np.inf)
        elif mode == "hold":
            if dist > HOLD_SETTLE[1] or speed > HOLD_SETTLE[2]:
                dock["since"] = sim_time
            elif sim_time - dock["since"] >= HOLD_SETTLE[0]:
                mode, dock["s"], dock["last"] = "dock", hold, sim_time
        elif mode == "dock":
            if np.linalg.norm(sd[rel_pos][1:]) > DOCK_ABORT:
                mode, dock["since"] = "hold", sim_time
            elif (vals := latched(sd)) is not None:
                mode, plan["latch"] = "docked", dict(vals, t=sim_time)
        plan["mode"] = mode
        if mode != "approach":
            if sim_time - plan["time"] >= solver.dt - 1e-9:  # readout once a second
                plan["time"], plan["new"] = sim_time, True
            if mode == "hold":
                thrust = hold_pd(data)
            elif mode == "dock":  # slide the goal in along the axis (-x in the port frame)
                v_min, v_max, gain = DOCK_SPEED
                v = float(np.clip(gain * dock["s"], v_min, v_max))
                dock["s"] = max(dock["s"] - v * (sim_time - dock["last"]), -0.5)  # past contact
                dock["last"] = sim_time
                thrust = hold_pd(data, goal=[-dock["s"], 0, 0], goal_vel=[v, 0, 0])
            else:
                thrust = hold_pd(data, goal=np.zeros(3))
            return np.r_[thrust, attitude(data)]
        if sim_time - plan["time"] >= solver.dt - 1e-9:
            warm_start = None
            if plan["controls"] is not None:
                warm_start = np.vstack([plan["controls"][1:], np.zeros((1, solver.control_dim))])
            _, plan["controls"] = solver.solve_mppi(mjo_get_state(model, data), rng, warm_start)
            plan["time"] = sim_time
            plan["new"] = True
        return np.r_[plan["controls"][0], attitude(data)]

    action_fn.plan, action_fn.dv, action_fn.solver = plan, dv, solver
    return solver, action_fn


def run_headless(duration=DURATION, plot=None) -> None:
    """Fly without the viewer and print the delta-v every 30 s and at mode changes.
    plot: save a report figure (mppi_plots.py) to this path."""
    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)
    model = compile_model(SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    set_tumble(model, data)
    solver, control = make_controller(model, data, orbit)
    log = None
    if plot:
        from mppi_plots import FlightLog

        radius, _ = keep_out_sphere()

        def sphere_gap(_):
            sd = np.asarray(data.sensordata)
            return np.linalg.norm(sd[solver.port_pos] - sd[solver.iss_com]) - radius

        log = FlightLog(model, gap_fn=sphere_gap, gap_every=10)
    mode, next_print = "approach", 30.0
    while data.time < duration - 1e-9:
        data.ctrl[:] = control(data, data.time)
        mjo_step(model, data)
        if log is not None:
            log(data, data.ctrl, control.dv.total, control.plan["mode"])
        if control.plan["mode"] != mode or data.time >= next_print - 1e-9:
            if control.plan["mode"] != mode:
                mode = control.plan["mode"]
            else:
                next_print += 30.0
            print(f"t = {data.time:6.1f} s  {mode:8s}  {control.dv.summary(data.time)}", flush=True)
        latch = control.plan.get("latch")
        if latch is not None and data.time >= latch["t"] + 30.0:
            break
    report(control, data.time)
    if log is not None:
        from mppi_plots import plot_flight

        plot_flight(plot, log, "MPPI, Soyuz to the tumbling ISS", gap_label="keep-out sphere gap",
                    parts=control.dv.by_mode)


def report(control, sim_time) -> None:
    latch = control.plan.get("latch")
    if latch is None:
        print(f"NOT DOCKED (mode {control.plan['mode']})")
    else:
        print(f"DOCKED at t = {latch['t']:.1f} s: separation {latch['sep']:.3f} m, attitude "
              f"{latch['att']:.2f} deg, rel. speed {latch['vel']:.3f} m/s, "
              f"rate {latch['rate']:.4f} rad/s")
    print(f"closest to the keep-out sphere before docking: "
          f"{control.plan.get('min_gap', np.nan):+.3f} m (negative = inside)")
    print(f"final: {control.dv.summary(sim_time)}")


def main() -> None:
    import sys

    if "--headless" in sys.argv:
        plot = sys.argv[sys.argv.index("--plot") + 1] if "--plot" in sys.argv else None
        run_headless(plot=plot)
        return
    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)

    model = compile_model(SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    set_tumble(model, data)  # the rollouts start from this state, so they predict it
    solver, control = make_controller(model, data, orbit)

    viewer = MjOrbitViewer(
        model,
        data,
        port=8080,
        show_earth=True,
        show_axes=True,
        track_body="iss_main",
        camera_distance=50000.0,
        render_frame="eci",
    )
    viewer.set_local_scene_scale(250.0)
    horizon = HorizonViz(viewer, solver, HORIZON_SAMPLES) if SHOW_HORIZON else None

    last_mode = ["approach"]

    def action_fn(data, sim_time: float) -> np.ndarray:
        ctrl = control(data, sim_time)
        if horizon is not None and control.plan.pop("new", False):
            horizon.update(data, control.plan["mode"], control.dv)
        if control.plan["mode"] != last_mode[0]:
            if control.plan["mode"] == "docked":
                report(control, sim_time)
            print(f"t = {sim_time:6.1f} s  -> {control.plan['mode']:8s}  "
                  f"{control.dv.summary(sim_time)}", flush=True)
            last_mode[0] = control.plan["mode"]
        return ctrl

    print("=" * 60)
    print("Soyuz -> ISS: MPPI to the hold point, then final approach and latch")
    print("=" * 60)
    print(f"Model:   {XML_PATH.name}, {model.nu} actuators")
    print(f"MPPI:    {solver.num_samples} samples, {solver.T * solver.dt:g} s horizon")
    print(f"Sphere:  {solver.keep_out_radius:.1f} m around the ISS CoM "
          f"({CLEARANCE:g} m hull clearance)")
    print(f"Goal:    {-solver.x_goal[0]:.1f} m out on the docking axis (sphere edge)")
    print(f"ISS:     tumbling at {np.linalg.norm(ISS_TUMBLE_DEG_S):.2f} deg/s")
    print("Browser: http://localhost:8080  (Ctrl+C to stop)")
    print("=" * 60)

    viewer.run(duration=DURATION, action_fn=action_fn)
    report(control, data.time)


if __name__ == "__main__":
    main()
