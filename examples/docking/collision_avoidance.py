"""Fly the Soyuz to a hold point off the ISS docking port with MPPI, avoiding collisions.

Run from the repository root, then open http://localhost:8080
(from WSL: explorer.exe http://localhost:8080):

    pixi run python examples/docking/collision_avoidance.py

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

from mjorbit import MjoModel, OrbitInit, mjo_forward
from mjorbit.constants import GM_EARTH, R_EARTH
from mjorbit.rollout import mjo_get_state, mjo_set_state, rollout
from viewer import MjOrbitViewer

# iss_explicit.xml plus relative-motion sensors used by the cost.
XML_PATH = Path(__file__).with_name("collision_avoidance.xml")
# Collision checks only: same bodies and joints (same qpos layout) as XML_PATH, but
# the ISS is the 97 CoACD convex pieces, not one hull per material-split mesh.
COLLISION_XML = Path(__file__).parent / "rendezvous_planner" / "scene.xml"

DURATION = 200.0  # s, simulation duration
SIM_TIMESTEP = 0.01  # s, physics step of the simulated plant
PLAN_TIMESTEP = 0.1  # s, coarser physics step for MPPI rollouts (must divide dt)
GOAL_DISTANCE = 15.0  # m, hold point along the ISS port's -x (approach) axis (stage 1)
CLEARANCE = 10.0  # m, a sample closer than this to the ISS hulls counts as colliding
ISS_TUMBLE_DEG_S = (0.05, 0.10, 0.15)  # ISS initial angular velocity, body frame (deg/s)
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

    State (12): Soyuz port relative to the ISS port
        [position (3), attitude error (3), velocity (3), angular rate (3)],
        all relative to the (possibly tumbling) ISS port frame
    Control (6): [thrust x, y, z (N), wheel torque x, y, z (N*m)], body frame.
    """

    def __init__(
        self,
        model: MjoModel,
        workspace,
        x_goal,
        dt=1.0,
        T=90,
        num_samples=32,
        num_iter=4,
        kappa=50.0,
        sigma=(100.0, 100.0, 100.0, 40.0, 40.0, 40.0),
        thrust_lim=(-400.0, 400.0),  # ctrlrange in the XML
        torque_lim=(-150.0, 150.0),
        Q=np.diag([1.0] * 3 + [50.0] * 3 + [150.0] * 3 + [3000.0] * 3),
        Qf=np.diag([1000.0] * 3 + [3.0e4] * 3 + [4.0e4] * 3 + [4.0e5] * 3),
        R=np.diag([1.5e-8] * 3 + [1.0e-7] * 3),
        w_collision=1.0e9,
        clearance=CLEARANCE,
    ):
        state_dim = 12
        control_dim = 6

        # mjorbit replaces dynamics_step: `model` is the plant, `workspace` is
        # scratch MjoData for rollouts. Each control is held for dt seconds,
        # i.e. `substeps` physics steps.
        self.model = model
        self.workspace = workspace
        self.substeps = round(dt / model.opt.timestep)

        self.x_goal = np.asarray(x_goal, dtype=float)
        self.control_limits = np.array([thrust_lim] * 3 + [torque_lim] * 3, dtype=float)
        self.state_dim = state_dim
        self.control_dim = control_dim

        self.Q = np.asarray(Q)
        self.Qf = np.asarray(Qf)
        self.R = np.asarray(R)

        self.dt = dt
        self.T = T
        self.num_samples = num_samples
        self.num_iter = num_iter
        self.kappa = kappa
        self.sigma = np.asarray(sigma, dtype=float)
        self.w_collision = w_collision
        self.clearance = clearance

        # Where the state lives in sensordata (sensors are defined in the XML).
        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.rel_pos = sensor("soyuz_port_rel")
        self.rel_quat = sensor("soyuz_port_relquat")
        self.rel_vel = sensor("soyuz_port_relvel")
        self.rate = sensor("soyuz_rate")
        self.port_pos = sensor("soyuz_port_pos")  # world frame, for visualization

        # Obstacle = the ISS itself; only ISS <-> Soyuz geom pairs are tested.
        self.collision_model, self.collision_data = make_collision_model(
            COLLISION_XML, "iss_main", "soyuz", margin=clearance)

        self.viz = {}  # visualization only: filled by trajectory_rollout / solve_mppi

    def trajectory_rollout(self, x0, controls):
        """Roll out controls (N, T, 6); return states (N, T+1, 12) and qpos (N, T+1, nq).

        x0 is a packed mjorbit state from mjo_get_state.
        """
        n = controls.shape[0]
        states, sensors = rollout(
            self.model,
            self.workspace,
            x0,
            np.repeat(controls, self.substeps, axis=1),  # zero-order hold
            nthread=os.cpu_count(),
        )
        # Keep the end of each control interval, and prepend x0 (rollout
        # returns post-step values only).
        end = slice(self.substeps - 1, None, self.substeps)
        mjo_set_state(self.model, self.workspace, x0)
        mjo_forward(self.model, self.workspace)
        sensors0 = np.broadcast_to(self.workspace.sensordata, (n, 1, sensors.shape[-1]))
        sensors = np.concatenate([sensors0, sensors[:, end]], axis=1)
        nq = self.model.nq
        qpos0 = np.broadcast_to(x0[1 : 1 + nq], (n, 1, nq))
        qpos = np.concatenate([qpos0, states[:, end, 1 : 1 + nq]], axis=1)

        q = sensors[..., self.rel_quat]  # conj(q_iss_port) * q_soyuz_port
        # Rotation vector (angle * axis, |.| = angle in rad, 0..pi). q and -q are
        # the same rotation, so use |w|. Unlike 2*sin(angle/2), its squared cost
        # keeps pulling back near 180 deg instead of flattening out.
        v = np.where(q[..., :1] < 0.0, -1.0, 1.0) * q[..., 1:]
        sin_half = np.linalg.norm(v, axis=-1, keepdims=True)
        angle = 2.0 * np.arctan2(sin_half, np.abs(q[..., :1]))
        attitude = v * angle / np.maximum(sin_half, 1e-12)
        position = sensors[..., self.rel_pos]
        velocity = sensors[..., self.rel_vel]
        rate = sensors[..., self.rate]
        x = np.concatenate([position, attitude, velocity, rate], axis=-1)

        self.viz["port_pos"] = sensors[..., self.port_pos]  # visualization only
        return x, qpos

    def obstacle_cost(self, qpos):
        """w_collision if the Soyuz hulls are within `clearance` of the ISS at this qpos."""
        return self.w_collision * hulls_overlap(
            self.collision_model, self.collision_data, qpos, self.clearance)

    def cost(self, states, controls, qpos):
        """Cost for states (T+1, 12), controls (T, 6) and qpos (T+1, nq)."""
        dx = states - self.x_goal
        J = (
            dx[-1] @ self.Qf @ dx[-1]
            + np.einsum("ti,ij,tj->", dx[:-1], self.Q, dx[:-1])
            + np.einsum("ti,ij,tj->", controls, self.R, controls)
        )
        obs = sum(self.obstacle_cost(q) for q in qpos)
        return J + obs

    def solve_mppi(self, x0, rng, controls=None):
        """MPPI; returns (states, controls). `controls` (T, 6) warm-starts the mean."""
        sigma = self.sigma

        if controls is None:
            controls = np.zeros((self.T, self.control_dim))
        for k in range(self.num_iter):
            eps = rng.standard_normal((self.num_samples, self.T, self.control_dim))
            U_samples = np.clip(controls + sigma * eps,
                                self.control_limits[:, 0], self.control_limits[:, 1])
            samples, qpos = self.trajectory_rollout(x0, U_samples)
            costs = np.array([self.cost(*s) for s in zip(samples, U_samples, qpos)])
            self.viz.update(samples=self.viz["port_pos"], costs=costs)  # visualization only

            w = softmax(-costs / self.kappa)

            controls = np.sum(w[:, None, None] * U_samples, axis=0)

        states = self.trajectory_rollout(x0, controls[None])[0][0]
        self.viz["plan"] = self.viz["port_pos"][0]  # visualization only

        return states, controls


# --- Visualization only (not part of the controller) -------------------------


class HorizonViz:
    """Draws the MPPI plan, the lowest-cost sampled rollouts, and a clearance readout.

    * the plan (rollout of the weighted-mean controls): thick yellow line + end marker
    * the num_samples cheapest samples: thin lines, green (cheapest) to red
    * a sidebar readout: hull clearance and how many samples hit the ISS

    Paths are the Soyuz docking port in the MuJoCo world frame, drawn on the
    viewer's own viser scene with the same transform and scale as the bodies.
    """

    def __init__(self, viewer, solver: MppiCemSolver, num_samples: int = 16):
        self.viewer = viewer
        self.server = viewer.server
        self.solver = solver
        self.num_samples = num_samples
        self._handles: dict[str, object] = {}
        self.readout = self.server.gui.add_markdown("**clearance** = – m")
        # Every ISS-geom x Soyuz-geom pair, for the distance readout.
        m = solver.collision_model
        a = np.flatnonzero(m.geom_contype == 1).tolist()
        b = np.flatnonzero(m.geom_contype == 2).tolist()
        self.pairs = [(i, j) for i in a for j in b]

    def clearance(self, qpos) -> str:
        if self.solver.obstacle_cost(qpos) > 0.0:
            return f"**clearance** < {self.solver.clearance:g} m (inside the margin)"
        m, d = self.solver.collision_model, self.solver.collision_data
        # mj_geomDistance can report false negatives on these meshes; the
        # collision pass above already ruled out an overlap, so clamp at 0.
        dist = min(mujoco.mj_geomDistance(m, d, i, j, 1e3, None) for i, j in self.pairs)
        return f"**clearance** = {max(dist, 0.0):.3f} m"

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

    def update(self, qpos) -> None:
        viz = self.solver.viz
        costs = viz["costs"]
        hits = int((costs >= self.solver.w_collision).sum())
        self.readout.content = (
            f"{self.clearance(qpos)}  \n**colliding samples** = {hits}/{costs.size}"
        )

        plan = self._to_render(np.asarray(viz["plan"]))
        self._set("plan", lambda: self.server.scene.add_spline_catmull_rom(
            "/local_scene/mppi/plan", points=plan, line_width=4.0, color=(255, 200, 0)))
        self._set("end", lambda: self.server.scene.add_icosphere(
            "/local_scene/mppi/end", radius=0.3 * self.viewer._local_scene_scale,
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


def set_tumble(model, data, rate_deg_s=ISS_TUMBLE_DEG_S) -> None:
    """Spin the ISS: free-joint angular velocity (body frame), then forward."""
    jid = mujoco.MjModel.from_xml_path(str(XML_PATH)).joint("iss_free").id  # same joint order
    dof = int(model.jnt_dofadr[jid])
    data.qvel[dof + 3 : dof + 6] = np.deg2rad(rate_deg_s)
    mjo_forward(model, data)


def main() -> None:
    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)

    model = compile_model(SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    set_tumble(model, data)  # the rollouts start from this state, so they predict it

    # Goal, in the (tumbling) ISS port frame: Soyuz port GOAL_DISTANCE out on the
    # docking axis, ports aligned, at rest relative to the port.
    x_goal = np.zeros(12)
    x_goal[0] = -GOAL_DISTANCE
    # The solver uses a coarse-timestep copy of the model; states load into it directly.
    plan_model = compile_model(PLAN_TIMESTEP)
    solver = MppiCemSolver(plan_model, plan_model.make_data(orbit=orbit), x_goal)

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

    # Receding horizon: re-solve every solver.dt seconds, warm-started from the
    # previous plan shifted by one interval, and apply its first control.
    rng = np.random.default_rng(0)
    plan = {"time": -np.inf, "controls": None}

    def action_fn(data, sim_time: float) -> np.ndarray:
        if sim_time < plan["time"]:  # viewer reset: start from scratch
            plan["time"], plan["controls"] = -np.inf, None
        if sim_time - plan["time"] >= solver.dt - 1e-9:
            warm_start = None
            if plan["controls"] is not None:
                warm_start = np.vstack([plan["controls"][1:], np.zeros((1, solver.control_dim))])
            _, plan["controls"] = solver.solve_mppi(mjo_get_state(model, data), rng, warm_start)
            plan["time"] = sim_time
            if horizon is not None:
                horizon.update(data.qpos)
        return plan["controls"][0]

    print("=" * 60)
    print("Soyuz -> ISS hold point, MPPI with collision avoidance")
    print("=" * 60)
    print(f"Model:   {XML_PATH.name}, {model.nu} actuators")
    print(f"MPPI:    {solver.num_samples} samples, {solver.T * solver.dt:g} s horizon")
    print(f"Goal:    {GOAL_DISTANCE:g} m from the ISS port, {CLEARANCE:g} m hull clearance")
    print(f"ISS:     tumbling at {np.linalg.norm(ISS_TUMBLE_DEG_S):.2f} deg/s")
    print("Browser: http://localhost:8080  (Ctrl+C to stop)")
    print("=" * 60)

    viewer.run(duration=DURATION, action_fn=action_fn)


if __name__ == "__main__":
    main()
