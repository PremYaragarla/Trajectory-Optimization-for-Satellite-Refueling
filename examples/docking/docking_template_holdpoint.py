"""MPPI controller for a 3 m Soyuz docking-port hold point.

Place this file beside iss_explicit.xml and run from the mjorbit repository root:
    pixi run python examples/docking/docking_template.py --viewer

The planner uses mjorbit's spacecraft rollouts and MppiPlanner. It guides the
Soyuz docking port to a point 3 m out from the ISS docking port, with the two
ports aligned. It does not perform final docking, collision avoidance, or latching.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from mjorbit import MjoModel, OrbitInit, mjo_forward
from mjorbit.constants import GM_EARTH, R_EARTH
from mjorbit.planning import MppiConfig, MppiPlanner
from mjorbit.rollout import mjo_control_size


# These limits match the six Soyuz actuators in iss_explicit.xml.
THRUST_FORCE_MAX = 400.0  # N, three body-axis translation thrusters
WHEEL_TORQUE_MAX = 150.0  # N*m, three body-axis reaction-wheel actuators


def circular_orbit_eci(radius_km: float, inclination_rad: float):
    """Circular orbit initial conditions in the inertial ECI frame."""
    speed = np.sqrt(GM_EARTH / radius_km)
    r_eci = np.array([radius_km, 0.0, 0.0])
    v_eci = speed * np.array(
        [0.0, np.cos(inclination_rad), np.sin(inclination_rad)]
    )
    return r_eci, v_eci


def sensor_slice(model: MjoModel, name: str) -> slice:
    """Return the slice in sensordata belonging to a named MuJoCo sensor."""
    sensor = model.sensor(name)
    return slice(int(sensor.adr), int(sensor.adr) + int(sensor.dim))


def compile_model(xml_path: Path, timestep: float) -> MjoModel:
    """Compile the docking XML with orbital perturbations disabled."""
    xml = xml_path.read_text()
    overlay = (
        '<mjorbit use_j2="false" use_drag="false" use_srp="false" '
        'use_magnetic="false"></mjorbit>\n'
    )
    if "</mujoco>" not in xml:
        raise ValueError(f"Could not find </mujoco> in {xml_path}")
    xml = xml.replace("</mujoco>", overlay + "</mujoco>")

    # Keep the temporary XML beside the original so relative mesh paths resolve.
    with tempfile.NamedTemporaryFile(
        suffix=".xml", mode="w", delete=False, dir=xml_path.parent
    ) as file:
        file.write(xml)
        temporary_xml = Path(file.name)
    try:
        return MjoModel.from_xml_path(
            str(temporary_xml), mj_timestep=timestep
        )
    finally:
        temporary_xml.unlink(missing_ok=True)


def quaternion_error_angle(q: np.ndarray, q_target: np.ndarray) -> np.ndarray:
    """Quaternion geodesic angle; q and q_target use MuJoCo [w, x, y, z]."""
    dot = np.sum(q * q_target, axis=-1)
    return 2.0 * np.arccos(np.clip(np.abs(dot), 0.0, 1.0))


def build_planner(model: MjoModel, data, args):
    """Create an MPPI planner for a fixed 3 m hold point in ISS-port coordinates."""
    nq = int(model.nq)

    # These sensors are defined by the docking model:
    # soyuz_port_rel: Soyuz port position relative to ISS port, in ISS-port axes.
    # soyuz_port_quat: Soyuz port orientation in world coordinates.
    # iss_port_quat: ISS port orientation in world coordinates.
    rel_sl = sensor_slice(model, "soyuz_port_rel")
    soyuz_quat_sl = sensor_slice(model, "soyuz_port_quat")
    iss_quat_sl = sensor_slice(model, "iss_port_quat")

    initial_sensors = np.asarray(data.sensordata)
    target_quat = initial_sensors[iss_quat_sl].copy()

    # In this model, -X of the ISS docking-port frame points outward from
    # the port along the approach axis. The target is therefore 3 m outward.
    goal_rel_iss = np.array([-args.goal_distance, 0.0, 0.0])

    # Packed mjorbit rollout state: [time, qpos(nq), qvel(nv), ...].
    # The ISS free joint is first; Soyuz free joint is second.
    # Soyuz qvel[6:9] is translational velocity and [9:12] angular velocity.
    soyuz_vlin_sl = slice(1 + nq + 6, 1 + nq + 9)
    soyuz_rate_sl = slice(1 + nq + 9, 1 + nq + 12)

    ncontrol = mjo_control_size(model)
    if ncontrol != int(model.nu) or ncontrol != 6:
        raise RuntimeError(
            f"Expected six Soyuz actuators, got model.nu={model.nu}, "
            f"mjo_control_size={ncontrol}"
        )

    # First three controls are body-axis thruster forces; last three are
    # reaction-wheel torques. Bounds should match the XML actuator ctrlrange.
    ctrl_low = np.array(
        [-THRUST_FORCE_MAX] * 3 + [-WHEEL_TORQUE_MAX] * 3,
        dtype=np.float64,
    )
    ctrl_high = -ctrl_low
    sigma = np.array(
        [args.sigma_thrust] * 3 + [args.sigma_wheel] * 3,
        dtype=np.float64,
    )

    # Normalize terms by tolerances so metres, radians, m/s, and rad/s
    # contribute on comparable dimensionless scales.
    inv_pos2 = 1.0 / args.pos_tol**2
    inv_att2 = 1.0 / np.deg2rad(args.att_tol)**2
    inv_vel2 = 1.0 / args.vel_tol**2
    inv_rate2 = 1.0 / args.rate_tol**2

    def cost_fn(
        states: np.ndarray,
        sensors: np.ndarray,
        controls: np.ndarray,
    ) -> np.ndarray:
        # Port-position error: the sensor has already transformed the
        # Soyuz port position into the ISS docking-port frame.
        rel = sensors[:, :, rel_sl]
        pos_error = rel - goal_rel_iss
        n_pos = np.sum(pos_error**2, axis=-1) * inv_pos2

        # Compare port orientations in the same world frame.
        soyuz_q = sensors[:, :, soyuz_quat_sl]
        att_error = quaternion_error_angle(
            soyuz_q, target_quat[None, None, :]
        )
        n_att = att_error**2 * inv_att2

        # Translational/angular velocity penalties. These qvel terms are
        # included as damping terms; see the explanation accompanying the file.
        soyuz_vlin = states[:, :, soyuz_vlin_sl]
        soyuz_rate = states[:, :, soyuz_rate_sl]
        n_vel = np.sum(soyuz_vlin**2, axis=-1) * inv_vel2
        n_rate = np.sum(soyuz_rate**2, axis=-1) * inv_rate2

        # Penalize using large actuator commands relative to their limits.
        n_ctrl = np.sum(
            (controls / ctrl_high[None, None, :])**2, axis=-1
        )

        return (
            args.w_pos * np.mean(n_pos, axis=1)
            + args.w_term_pos * n_pos[:, -1]
            + args.w_att * np.mean(n_att, axis=1)
            + args.w_term_att * n_att[:, -1]
            + args.w_vel * np.mean(n_vel, axis=1)
            + args.w_term_vel * n_vel[:, -1]
            + args.w_rate * np.mean(n_rate, axis=1)
            + args.w_term_rate * n_rate[:, -1]
            + args.w_ctrl * np.mean(n_ctrl, axis=1)
        )

    config = MppiConfig(
        horizon=args.horizon,
        num_rollouts=args.num_rollouts,
        num_nodes=args.num_nodes,
        spline_order="linear",
        sigma=sigma,
        temperature=args.temperature,
        use_noise_ramp=True,
        noise_ramp=2.5,
        nthread=max(1, args.nthread),
        seed=args.seed,
    )
    planner = MppiPlanner(
        model, config, cost_fn, ctrl_low=ctrl_low, ctrl_high=ctrl_high
    )
    planner.reset(data)

    return planner, rel_sl, soyuz_quat_sl, target_quat, goal_rel_iss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=150.0)
    parser.add_argument("--timestep", type=float, default=0.01)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--camera-distance", type=float, default=50000.0)
    parser.add_argument("--scene-scale", type=float, default=5000.0)

    parser.add_argument(
        "--goal-distance", type=float, default=3.0,
        help="standoff distance from the ISS docking port, in metres",
    )
    parser.add_argument("--horizon", type=float, default=5.0)
    parser.add_argument("--num-rollouts", type=int, default=128)
    parser.add_argument("--num-nodes", type=int, default=4)
    parser.add_argument("--replan-period", type=float, default=0.1)

    parser.add_argument("--sigma-thrust", type=float, default=150.0)
    parser.add_argument("--sigma-wheel", type=float, default=20.0)
    parser.add_argument("--temperature", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--nthread", type=int, default=max(1, os.cpu_count() or 1)
    )

    # Cost scales and weights.
    parser.add_argument("--pos-tol", type=float, default=0.25)
    parser.add_argument("--att-tol", type=float, default=5.0)
    parser.add_argument("--vel-tol", type=float, default=0.05)
    parser.add_argument("--rate-tol", type=float, default=0.01)
    parser.add_argument("--w-pos", type=float, default=1.0)
    parser.add_argument("--w-term-pos", type=float, default=60.0)
    parser.add_argument("--w-att", type=float, default=8.0)
    parser.add_argument("--w-term-att", type=float, default=250.0)
    parser.add_argument("--w-vel", type=float, default=8.0)
    parser.add_argument("--w-term-vel", type=float, default=100.0)
    parser.add_argument("--w-rate", type=float, default=6.0)
    parser.add_argument("--w-term-rate", type=float, default=40.0)
    parser.add_argument("--w-ctrl", type=float, default=0.05)
    args = parser.parse_args()

    # Initialise both vehicles on the same circular orbit. mjorbit propagates
    # their orbital motion; the controller acts on the Soyuz actuators.
    orbit_radius = R_EARTH + 400.0
    r_eci, v_eci = circular_orbit_eci(
        orbit_radius, np.deg2rad(51.6)
    )
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)

    xml_path = Path(__file__).with_name("iss_explicit.xml")
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"Expected iss_explicit.xml beside this script: {xml_path}"
        )

    model = compile_model(xml_path, args.timestep)
    data = model.make_data(orbit=orbit)
    mjo_forward(model, data)

    planner, rel_sl, soyuz_quat_sl, target_quat, goal_rel = build_planner(
        model, data, args
    )

    initial_rel = np.asarray(data.sensordata)[rel_sl]
    print("MPPI Soyuz 3 m hold-point controller")
    print(f"Actuators: {model.nu}; simulation timestep: {model.opt.timestep:g} s")
    print(f"Goal in ISS docking-port frame: {goal_rel} m")
    print(f"Initial port-relative position: {initial_rel} m")
    print("Target attitude: align Soyuz docking port with ISS docking port")
    print(f"Viewer: http://localhost:{args.port}")

    last_replan = [-np.inf]

    def controller(data_arg, sim_time: float):
        if sim_time - last_replan[0] >= args.replan_period - 1e-9:
            planner.update_action(data_arg)
            last_replan[0] = sim_time
        return planner.action(float(sim_time))

    from viewer import MjOrbitViewer

    viewer = MjOrbitViewer(
        model,
        data,
        port=args.port,
        show_earth=True,
        show_axes=True,
        track_body="iss_main",
        camera_distance=args.camera_distance,
        render_frame="eci",
    )
    viewer.set_local_scene_scale(args.scene_scale)
    viewer.run(duration=args.duration, action_fn=controller)


if __name__ == "__main__":
    main()
