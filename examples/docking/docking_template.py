"""Minimal mjorbit docking simulation + viewer template, with an MPPI controller.

Place this file in the same directory as iss_explicit.xml.

Run from the mjorbit repository root:
    pixi run python examples/docking/docking_template.py

Open the viewer:
    explorer.exe http://localhost:8080

The controller is the sampling-based MPPI/CEM solver from mppi_cem.py, with its
kinematic-bicycle rollout replaced by mjorbit's batched rollout of this exact
model. It flies the Soyuz docking port to a hold point GOAL_DISTANCE out from
the ISS docking port with the two ports lined up. Sampled trajectories that
overlap the ISS anywhere in the horizon get COLLISION_COST added. There is no
phase logic, logging, or docking/latching logic.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from mjorbit import MjoModel, OrbitInit, mjo_forward
from mjorbit.constants import GM_EARTH, R_EARTH
from mjorbit.rollout import mjo_get_state, mjo_set_state, rollout

# Values copied from iss_explicit.xml (the compiled MjoModel does not expose them).
THRUST_FORCE_MAX = 400.0  # N, thrust_x/y/z ctrlrange
WHEEL_TORQUE_MAX = 150.0  # N*m, wheel_x/y/z ctrlrange
SOYUZ_PORT_BODY_POS = np.array([5.2267, 0.2358, -0.067])  # soyuz_dock_port pos

# Hold point: Soyuz port position relative to the ISS port, expressed in the
# ISS-port frame. -x of that frame points out of the port along the approach axis.
GOAL_DISTANCE = 1.0  # m

# Added to the cost of any sampled trajectory whose hulls overlap anywhere in
# the horizon. Large vs. kappa, so those samples get ~zero MPPI weight.
COLLISION_COST = 1.0e6

# Run settings.
DURATION = 150.0  # s, simulation duration
TIMESTEP = 0.01  # s, MuJoCo integration timestep of the simulated plant
# MPPI rollouts use a separate copy of the model with this coarser timestep.
# Thrust is held for a whole control interval, so 0.1 s matches the 0.01 s
# trajectory to < 0.01 cm over a 30 s horizon and rolls out ~10x faster.
# Must divide the solver's dt evenly.
PLANNER_TIMESTEP = 0.1  # s
PORT = 8080  # browser viewer port
CAMERA_DISTANCE = 50000.0  # m, viewer camera distance
SHOW_EARTH = True
SCENE_SCALE = 5000.0  # visual scale applied to the local spacecraft scene
SHOW_HORIZON = True  # draw the MPPI plan and sampled rollouts
HORIZON_SAMPLES = 16  # lowest-cost sampled rollouts to draw (must be >= 1)


def circular_orbit_eci(
    radius_km: float,
    inclination_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return an initial circular-orbit position and velocity in ECI coordinates."""
    speed = np.sqrt(GM_EARTH / radius_km)
    r_eci = np.array([radius_km, 0.0, 0.0])
    v_eci = speed * np.array(
        [0.0, np.cos(inclination_rad), np.sin(inclination_rad)]
    )
    return r_eci, v_eci


def compile_model(xml_path: Path, mj_timestep: float) -> MjoModel:
    """Load the docking XML with mjorbit environmental perturbations disabled.

    The XML has no <mjorbit> block, so one is appended. The temporary copy sits
    beside the original so relative mesh/asset paths still resolve, and is
    deleted when the `with` block exits.
    """
    overlay = (
        '<mjorbit use_j2="false" use_drag="false" use_srp="false" '
        'use_magnetic="false"></mjorbit>\n'
    )
    xml = xml_path.read_text().replace("</mujoco>", f"{overlay}</mujoco>")
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=xml_path.parent) as f:
        f.write(xml)
        f.flush()
        return MjoModel.from_xml_path(f.name, mj_timestep=mj_timestep)


def sensor_slice(model: MjoModel, name: str) -> slice:
    """Return the slice of sensordata belonging to a named sensor."""
    sensor = model.sensor(name)
    return slice(int(sensor.adr), int(sensor.adr) + int(sensor.dim))


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v by unit quaternions q ([w, x, y, z], MuJoCo order)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_error(q_ref: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation-vector-like error of q relative to q_ref: 2 * vec(conj(q_ref) * q).

    Zero when the frames coincide; magnitude 2*sin(angle/2), so it equals the
    error angle for small errors and stays monotonic all the way to 180 deg.
    """
    w1, v1 = q_ref[..., :1], -q_ref[..., 1:]
    w2, v2 = q[..., :1], q[..., 1:]
    w = w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True)
    vec = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    return 2.0 * np.where(w < 0.0, -vec, vec)


class BodyDistance:
    """Min distance (m) between the convex collision hulls of two top-level bodies.

    Checks every collision geom of body_a against every collision geom of
    body_b, so new geometry is picked up automatically. Uses a plain MuJoCo copy
    of the XML (mjorbit hides its mjModel); its qpos layout and world frame match
    the sim, so data.qpos or rollout qpos can be passed straight in.

    Use overlaps()/any_overlap() for the yes/no "is d < 0" question: they run
    MuJoCo's collision pass, which is ~40x faster than __call__ and exact on
    this model, whereas the sign of __call__ is sometimes wrong (false overlaps).
    """

    def __init__(self, xml_path, body_a, body_b):
        m = self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(m)
        # The default native CCD solver returns false 0s on the big ISS meshes.
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        root = m.body_rootid[m.geom_bodyid]  # top-level body of every geom
        coll = (m.geom_contype | m.geom_conaffinity) > 0  # collision geoms only
        a = coll & (root == m.body(body_a).id)
        b = coll & (root == m.body(body_b).id)
        A, B = np.flatnonzero(a).tolist(), np.flatnonzero(b).tolist()
        self.pairs = [(i, j) for i in A for j in B]

        # Collision pass setup: contacts on (the XML disables them), and the
        # contype/conaffinity bits rewired so only body_a <-> body_b pairs are
        # tested (a geoms collide only with b geoms and vice versa).
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        m.geom_contype[:] = 0
        m.geom_conaffinity[:] = 0
        m.geom_contype[a], m.geom_conaffinity[a] = 1, 2
        m.geom_contype[b], m.geom_conaffinity[b] = 2, 1

    def __call__(self, qpos):
        """Min hull distance (m); trustworthy when positive."""
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return min(
            mujoco.mj_geomDistance(self.m, self.d, a, b, 1e3, None) for a, b in self.pairs
        )

    def overlaps(self, qpos):
        """True if the two bodies' hulls overlap (d < 0) at this qpos."""
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return self.d.ncon > 0 and bool((self.d.contact.dist < 0.0).any())

    def any_overlap(self, qpos_seq):
        """True if any qpos in the (T, nq) sequence overlaps; stops at the first hit."""
        return any(self.overlaps(q) for q in qpos_seq)


class HorizonViz:
    """Draws the MPPI horizon in the browser viewer.

    * the committed plan (the rollout of the weighted-mean controls): bright line
    * the lowest-cost sampled rollouts: faint lines, greener = cheaper
    * a small marker at the planned end point

    Everything is the Soyuz docking port position in the MuJoCo world frame,
    drawn on the viewer's own viser scene so it shares the spacecraft's scale.
    """

    def __init__(self, viewer, num_samples: int = 16):
        self.viewer = viewer
        self.server = viewer.server
        self.num_samples = num_samples
        self._handles: dict[str, object] = {}

    def _to_render(self, pts: np.ndarray) -> np.ndarray:
        # Same mapping the viewer uses for bodies and trails.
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

    @staticmethod
    def _segments(paths: np.ndarray) -> np.ndarray:
        """(K, P, 3) polylines -> (K*(P-1), 2, 3) line segments."""
        return np.stack([paths[:, :-1], paths[:, 1:]], axis=2).reshape(-1, 2, 3)

    def update(self, plan_pos, sample_pos, sample_costs) -> None:
        plan = self._to_render(np.asarray(plan_pos))
        self._set("plan", lambda: self.server.scene.add_spline_catmull_rom(
            "/local_scene/mppi/plan", points=plan, line_width=4.0, color=(255, 200, 0)))
        self._set("end", lambda: self.server.scene.add_icosphere(
            "/local_scene/mppi/end", radius=0.3 * self.viewer._local_scene_scale,
            color=(255, 200, 0), position=tuple(plan[-1])))

        k = self.num_samples
        best = np.argsort(sample_costs)[:k]
        paths = self._to_render(np.asarray(sample_pos)[best])  # (k, P, 3)
        # Colour each path from green (cheapest) to red (k-th cheapest).
        t = np.linspace(0.0, 1.0, k)[:, None]
        rgb = ((1 - t) * np.array([60, 220, 90]) + t * np.array([220, 60, 60])).astype(np.uint8)
        nseg = paths.shape[1] - 1
        colors = np.repeat(np.repeat(rgb[:, None, None, :], nseg, 1), 2, 2).reshape(-1, 2, 3)
        segs = self._segments(paths)
        self._set("samples", lambda: self.server.scene.add_line_segments(
            "/local_scene/mppi/samples", segs, colors=colors, line_width=1.0))


class MppiCemSolver:
    """mppi_cem.py's MPPI/CEM solver, rolled out through the mjorbit model.

    Differences from mppi_cem.py, all forced by swapping the plant:
      * trajectory_rollout() calls mjorbit.rollout (the same native dynamics the
        simulation steps with) instead of scanning a bicycle model in JAX, so it
        is NumPy rather than JAX and is batched rather than vmapped.
      * The cost state is the 12-D docking error
            [port position (3), port attitude error (3),
             port linear velocity (3), body angular rate (3)]
        of the Soyuz port relative to the ISS port, built from the rollout.
      * The cost is quadratic, plus COLLISION_COST for any sample whose Soyuz
        hull overlaps the ISS at any control interval in the horizon.
      * solve_*() accept a warm-start control sequence for receding-horizon use.
    """

    def __init__(
        self,
        model: MjoModel,
        workspace,
        x_goal,
        collision: BodyDistance,
        dt=1.0,
        T=30,
        num_samples=256,
        num_iter=5,
        num_elite=10,
        kappa=50.0,
        sigma=(100.0, 100.0, 100.0, 40.0, 40.0, 40.0),
        Q=np.diag([1.0] * 3 + [50.0] * 3 + [150.0] * 3 + [3000.0] * 3),
        Qf=np.diag([1000.0] * 3 + [3.0e4] * 3 + [4.0e4] * 3 + [4.0e5] * 3),
        R=np.diag([1.5e-8] * 3 + [1.0e-7] * 3),
        nthread=None,
    ):
        state_dim = 12
        control_dim = int(model.nu)

        self.model = model
        # Scratch MjoData used only for rollouts; the simulated plant is untouched.
        self.workspace = workspace
        self.x_goal = np.asarray(x_goal, dtype=float)
        self.collision = collision
        self.control_limits = np.array(
            [[-THRUST_FORCE_MAX, THRUST_FORCE_MAX]] * 3
            + [[-WHEEL_TORQUE_MAX, WHEEL_TORQUE_MAX]] * 3,
            dtype=float,
        )
        self.state_dim = state_dim
        self.control_dim = control_dim

        self.Q = np.eye(state_dim) if Q is None else np.asarray(Q)
        self.Qf = np.eye(state_dim) if Qf is None else np.asarray(Qf)
        self.R = np.eye(control_dim) if R is None else np.asarray(R)

        # dt is the length of one control interval (zero-order hold); the
        # physics underneath still integrates at the model timestep.
        self.dt = dt
        self.T = T
        self.substeps = int(round(dt / float(model.opt.timestep)))
        self.num_samples = num_samples
        self.num_elite = num_elite
        self.num_iter = num_iter
        self.kappa = kappa
        self.sigma = np.asarray(sigma, dtype=float)
        self.nthread = nthread or max(1, os.cpu_count() or 1)

        # Layout of the packed mjorbit state [time, qpos(nq), qvel(nv), ...].
        # The ISS free joint comes first, the Soyuz free joint second.
        nq = int(model.nq)
        self._qpos = slice(1, 1 + nq)
        self._soyuz_quat = slice(1 + 10, 1 + 14)
        self._iss_vlin = slice(1 + nq, 1 + nq + 3)
        self._soyuz_vlin = slice(1 + nq + 6, 1 + nq + 9)
        self._soyuz_rate = slice(1 + nq + 9, 1 + nq + 12)
        self._rel = sensor_slice(model, "soyuz_port_rel")
        self._soyuz_port_quat = sensor_slice(model, "soyuz_port_quat")
        self._iss_port_quat = sensor_slice(model, "iss_port_quat")
        self._soyuz_port_pos = sensor_slice(model, "soyuz_port_pos")

        # Filled by the solve_*() calls for visualization (world-frame Soyuz
        # port positions, metres): "plan" (T+1, 3), "samples" (N, T+1, 3),
        # "costs" (N,). Recording it is just a slice of data already computed.
        self.viz: dict[str, np.ndarray] = {}
        self._last_port_world: np.ndarray | None = None

    def error_state(self, states, sensors):
        """Map packed mjorbit states + sensors (..., n) to the 12-D cost state."""
        # Soyuz port position relative to the ISS port, in the ISS-port frame.
        pos = sensors[..., self._rel]
        # Port misalignment (zero when the two port frames are lined up).
        att = quat_error(
            sensors[..., self._iss_port_quat], sensors[..., self._soyuz_port_quat]
        )
        # Free-joint qvel is the velocity of the body origin (world frame) and
        # the angular rate in the body frame, so move the velocity to the port.
        rate = states[..., self._soyuz_rate]
        vel = (
            states[..., self._soyuz_vlin]
            + quat_rotate(
                states[..., self._soyuz_quat], np.cross(rate, SOYUZ_PORT_BODY_POS)
            )
            - states[..., self._iss_vlin]
        )
        return np.concatenate([pos, att, vel, rate], axis=-1)

    def trajectory_rollout(self, x0, controls):
        """Roll out controls (N, T, 6); return (error states (N, T+1, 12), qpos (N, T, nq)).

        x0 is a packed mjorbit state (mjo_get_state). Each control is held for
        `substeps` physics steps of the real model. qpos is the raw joint state at
        the end of each control interval (x0 excluded: it can't be changed).
        """
        step_controls = np.repeat(controls, self.substeps, axis=1)
        states, sensors = rollout(
            self.model, self.workspace, x0, step_controls, nthread=self.nthread
        )
        # Keep the state at the end of each control interval.
        last = slice(self.substeps - 1, None, self.substeps)
        traj = self.error_state(states[:, last], sensors[:, last])

        # The rollout only reports post-step states, so evaluate x0 separately.
        mjo_set_state(self.model, self.workspace, x0)
        mjo_forward(self.model, self.workspace)
        sensors0 = np.asarray(self.workspace.sensordata)
        start = self.error_state(x0, sensors0)
        start = np.broadcast_to(start, (traj.shape[0], 1, self.state_dim))

        # World-frame port positions along each rollout, for visualization.
        port0 = np.broadcast_to(sensors0[self._soyuz_port_pos], (traj.shape[0], 1, 3))
        self._last_port_world = np.concatenate(
            [port0, sensors[:, last, self._soyuz_port_pos]], axis=1
        )

        return np.concatenate([start, traj], axis=1), states[:, last, self._qpos]

    def cost(self, states, controls, qpos):
        """Cost for states (N, T+1, 12), controls (N, T, 6) and rollout qpos (N, T, nq)."""
        dx = states - self.x_goal

        J = (
            np.einsum("ni,ij,nj->n", dx[:, -1], self.Qf, dx[:, -1])
            + np.einsum("nti,ij,ntj->n", dx[:, :-1], self.Q, dx[:, :-1])
            + np.einsum("nti,ij,ntj->n", controls, self.R, controls)
        )

        # Collision: d < 0 anywhere in the horizon -> very high cost.
        hit = np.array([self.collision.any_overlap(q) for q in qpos])
        self.viz["hit"] = hit
        return J + COLLISION_COST * hit

    def solve_mppi(self, x0, rng, controls=None):
        """MPPI; returns (states, controls). Pass in a NumPy Generator for randomization.

        `controls` (T, 6) warm-starts the mean; it defaults to zeros.
        """
        sigma = self.sigma

        if controls is None:
            controls = np.zeros((self.T, self.control_dim))
        for k in range(self.num_iter):
            eps = rng.standard_normal((self.num_samples, self.T, self.control_dim))
            U_samples = np.clip(controls + sigma * eps,
                     self.control_limits[:, 0], self.control_limits[:, 1])
            samples, qpos = self.trajectory_rollout(x0, U_samples)
            costs = self.cost(samples, U_samples, qpos)
            self.viz["samples"], self.viz["costs"] = self._last_port_world, costs

            w = np.exp(-(costs - costs.min()) / self.kappa)
            w = w / w.sum()

            controls = np.sum(w[:, None, None] * U_samples, axis=0)

        states = self.trajectory_rollout(x0, controls[None])[0][0]
        self.viz["plan"] = self._last_port_world[0]

        return states, controls


def controller(
    data, sim_time: float, model: MjoModel, solver: MppiCemSolver, plan: dict
) -> np.ndarray:
    """USER CONTROLLER: return one control vector for the current simulation state.

    Args:
        data: Current mjorbit/MuJoCo simulation data.
        sim_time: Current simulation time in seconds.
        model: Compiled model; model.nu is the number of control inputs.
        solver: MPPI solver built in main().
        plan: Mutable receding-horizon state: {"time", "controls", "rng"}.

    Returns:
        A NumPy array with shape (model.nu,).

    Receding-horizon MPPI: every solver.dt seconds, re-solve from the current
    state (warm-started with the previous plan shifted one interval) and hold
    the first control of the new plan until the next solve.
    """
    elapsed = sim_time - plan["time"]
    if elapsed < 0.0:  # viewer reset: sim time went backwards, drop the old plan
        plan["controls"] = None
    if plan["controls"] is None or elapsed < 0.0 or elapsed >= solver.dt - 1e-9:
        warm_start = None
        if plan["controls"] is not None:
            warm_start = np.vstack(
                [plan["controls"][1:], np.zeros((1, solver.control_dim))]
            )
        x0 = mjo_get_state(model, data)
        _, plan["controls"] = solver.solve_mppi(x0, plan["rng"], warm_start)
        plan["time"] = sim_time
    return plan["controls"][0]


def main() -> None:
    # --- Environment / orbit initialization ---
    altitude_km = 400.0
    orbit_radius_km = R_EARTH + altitude_km
    r_eci, v_eci = circular_orbit_eci(
        orbit_radius_km,
        np.deg2rad(51.6),
    )
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)

    # --- Load the spacecraft and environment model ---
    xml_path = Path(__file__).with_name("iss_explicit.xml")
    model = compile_model(xml_path, mj_timestep=TIMESTEP)
    data = model.make_data(orbit=orbit)
    mjo_forward(model, data)

    # --- MPPI controller ---
    # Goal: Soyuz port GOAL_DISTANCE out from the ISS port along the approach
    # axis, ports lined up (zero attitude error), at rest.
    x_goal = np.zeros(12)
    x_goal[0] = -GOAL_DISTANCE
    # Hull-to-hull collision checker between the two spacecraft, from every
    # collision geom under each body (works unchanged for any other pair).
    clearance = BodyDistance(xml_path, "iss_main", "soyuz")
    # The solver gets its own coarse-timestep model; packed states from the
    # plant (mjo_get_state) have the same layout and load into it directly.
    planner_model = compile_model(xml_path, mj_timestep=PLANNER_TIMESTEP)
    solver = MppiCemSolver(
        planner_model, planner_model.make_data(orbit=orbit), x_goal, clearance
    )
    plan = {"time": 0.0, "controls": None, "rng": np.random.default_rng(0)}

    print(f"Loaded model: {xml_path}")
    print(f"Simulation timestep: {model.opt.timestep:g} s")
    print(f"Number of actuators: {model.nu}")
    print(f"Viewer URL: http://localhost:{PORT}")
    print(
        f"MPPI: {solver.num_samples} samples, horizon "
        f"{solver.T * solver.dt:g} s, goal {GOAL_DISTANCE:g} m from the ISS port."
    )

    # --- Browser viewer ---
    from viewer import MjOrbitViewer

    viewer = MjOrbitViewer(
        model,
        data,
        port=PORT,
        show_earth=SHOW_EARTH,
        show_axes=True,
        track_body="iss_main",
        camera_distance=CAMERA_DISTANCE,
        render_frame="eci",
    )
    viewer.set_local_scene_scale(SCENE_SCALE)

    def clearance_text(qpos) -> str:
        if clearance.overlaps(qpos):
            return "**clearance** = OVERLAPPING"
        # Not overlapping, so a negative distance here is a solver artefact.
        return f"**clearance** = {max(clearance(qpos), 0.0):.3f} m"

    print(f"Collision check: {len(clearance.pairs)} geom pairs, {clearance_text(data.qpos)}")
    clearance_md = viewer.server.gui.add_markdown("**clearance** = – m")

    horizon = HorizonViz(viewer, HORIZON_SAMPLES) if SHOW_HORIZON else None

    def action_fn(data_arg, sim_time: float) -> np.ndarray:
        # The viewer calls this to obtain the actuator command at each step.
        # Implement your controller in controller() above.
        previous_plan = plan["controls"]
        u = controller(data_arg, sim_time, model, solver, plan)
        if plan["controls"] is not previous_plan:  # MPPI just re-solved
            hit = solver.viz["hit"]
            clearance_md.content = (
                f"{clearance_text(data_arg.qpos)}  \n"
                f"**colliding samples** = {int(hit.sum())}/{hit.size}"
            )
            if horizon is not None:
                horizon.update(solver.viz["plan"], solver.viz["samples"], solver.viz["costs"])
        return u

    viewer.run(duration=DURATION, action_fn=action_fn)


if __name__ == "__main__":
    main()
