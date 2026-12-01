"""Two identical Soyuz, not spinning: the chaser flies straight in and docks.

First validation case for the refueling project: checks the CasADi + IPOPT
solver (straight_dock_solver.py) in closed loop with mjorbit, and checks the
hull collision test from collision_avoidance.py on two mjorbit spacecraft.

Run from the repository root:

    pixi run python examples/docking/straight_dock_sim.py            # headless summary
    pixi run python examples/docking/straight_dock_sim.py --plot     # + straight_dock.png
    pixi run python examples/docking/straight_dock_sim.py --viewer   # http://localhost:8080

Scene: straight_dock.xml. The target is passive and sits on the reference
orbit; the chaser starts 30 m out on the target's docking axis. Receding
horizon: re-solve every REPLAN seconds from the measured state, and between
solves track the plan (feedforward thrust + PD on the planned position).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from collision_avoidance import circular_orbit_eci, hulls_overlap, make_collision_model
from mjorbit import MjoSpec, OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import R_EARTH
from straight_dock_solver import DockingSolver

XML_PATH = Path(__file__).with_name("straight_dock.xml")

SIM_TIMESTEP = 0.01  # s
APPROACH_TIME = 240.0  # s, planned time from start to contact
REPLAN = 5.0  # s between solves
LAST_REPLAN = 10.0  # s, below this much time left just follow the last plan
N = 40  # shooting intervals
MASS = 7000.0  # kg, chaser (as in the XML)
THRUST_MAX = 400.0  # N per axis (as in the XML)
DOCK_AXIS = np.array([-1.0, 0.0, 0.0])  # out of the target port, world frame
DOCK_GAP = 0.02  # m, ports considered docked
WN, ZETA = 0.2, 1.0  # tracking PD between solves
COLLISION_EVERY = 10  # check hulls every this many steps


def compile_model(timestep: float, xml_path=XML_PATH):
    spec = MjoSpec.from_xml_path(str(xml_path))
    spec.mjorbit.use_j2 = False  # keep it simple: two-body gravity only
    spec.mjorbit.use_drag = False
    spec.mjorbit.use_srp = False
    spec.mjorbit.use_magnetic = False
    return spec.compile(mj_timestep=timestep)


def track(plan, tau, x, mass=MASS):
    """Thrust (world frame) to follow `plan` at `tau` s after it was made:
    planned thrust (feedforward) + PD on the planned position/velocity."""
    x_ref = np.array([np.interp(tau, plan["t"], plan["x"][:, i]) for i in range(6)])
    k = min(int(tau / (plan["t"][1] - plan["t"][0])), len(plan["u"]) - 1)
    u_ff = plan["u"][k] if tau < plan["t"][-1] else np.zeros(3)
    e = x_ref - x
    return u_ff + mass * (WN**2 * e[0:3] + 2 * ZETA * WN * e[3:6])


class Controller:
    """action_fn for the viewer: returns the 6 chaser ctrl values."""

    def __init__(self, model, solver: DockingSolver):
        self.solver = solver

        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.s = {k: sensor(k) for k in ("chaser_port_pos", "chaser_port_vel",
                                         "target_port_pos", "target_port_vel",
                                         "chaser_port_relquat")}
        self.plan, self.plan_time, self.docked = None, -np.inf, False
        self.solves = []

    def relative_state(self, data):
        d, s = data.sensordata, self.s
        r = d[s["chaser_port_pos"]] - d[s["target_port_pos"]]
        v = d[s["chaser_port_vel"]] - d[s["target_port_vel"]]
        return np.r_[r, v]

    def __call__(self, data, t):
        x = self.relative_state(data)
        if np.linalg.norm(x[0:3]) < DOCK_GAP:
            self.docked = True
        T_left = APPROACH_TIME - t
        if not self.docked and T_left > LAST_REPLAN and t - self.plan_time >= REPLAN - 1e-9:
            sol = self.solver.solve(x, T_left, data.orbit.R_eci, data.orbit.V_eci,
                                    guess=self.plan, shift=t - self.plan_time)
            self.solves.append(dict(t=t, **{k: sol[k] for k in
                                            ("success", "iterations", "solve_time", "fuel")}))
            if sol["success"] or self.plan is None:
                self.plan, self.plan_time = sol, t

        if self.docked:  # hold the ports together
            e = -x
            u = MASS * (WN**2 * e[0:3] + 2 * ZETA * WN * e[3:6])
        else:
            u = track(self.plan, t - self.plan_time, x)
        return np.r_[np.clip(u, -THRUST_MAX, THRUST_MAX), np.zeros(3)]


def run_headless(model, data, controller):
    coll_m, coll_d = make_collision_model(XML_PATH, "target", "chaser")
    log = dict(t=[], r=[], v=[], u=[], gap=[])
    first_overlap, step = None, 0
    while data.time < APPROACH_TIME + 30.0:
        ctrl = controller(data, data.time)
        data.ctrl[:] = ctrl
        mjo_step(model, data)
        step += 1
        x = controller.relative_state(data)
        log["t"].append(data.time); log["r"].append(x[0:3]); log["v"].append(x[3:6])
        log["u"].append(ctrl[0:3]); log["gap"].append(np.linalg.norm(x[0:3]))
        if first_overlap is None and step % COLLISION_EVERY == 0 and hulls_overlap(coll_m, coll_d, data.qpos):
            first_overlap = (data.time, log["gap"][-1])
        if controller.docked:
            break
    log = {k: np.asarray(v) for k, v in log.items()}
    log["first_overlap"] = first_overlap
    return log


def summary(log, controller, data):
    s = controller.solves
    times = np.array([x["solve_time"] for x in s])
    its = np.array([x["iterations"] for x in s])
    r, v = log["r"][-1], log["v"][-1]
    dv = np.sum(np.abs(log["u"])) * SIM_TIMESTEP / MASS
    print("=" * 64)
    print("Straight-in docking, two Soyuz (mjorbit), CasADi + IPOPT MPC")
    print("=" * 64)
    print(f"docked:            {controller.docked}  at t = {log['t'][-1]:.1f} s")
    print(f"final port gap:    {np.linalg.norm(r):.3f} m")
    print(f"closing speed:     {-(v @ (r / max(np.linalg.norm(r), 1e-9))):.3f} m/s "
          f"(planned {controller.solver.dock_speed:.3f})")
    lat = r - (r @ DOCK_AXIS) * DOCK_AXIS
    print(f"lateral error:     {np.linalg.norm(lat) * 100:.1f} cm")
    # Docked = chaser port frame turned 180 deg about z from the target port frame.
    q = data.sensordata[controller.s["chaser_port_relquat"]]
    print(f"attitude error:    {np.degrees(2 * np.arccos(min(abs(q[3]), 1.0))):.3f} deg (no torque applied)")
    print(f"fuel (delta-v):    {dv:.3f} m/s flown, {s[0]['fuel']:.3f} m/s first plan")
    print(f"solves:            {len(s)}, {sum(x['success'] for x in s)} converged, "
          f"every {REPLAN:g} s")
    print(f"solve time:        first {times[0]:.3f} s, then mean {times[1:].mean():.3f} s, "
          f"max {times[1:].max():.3f} s ({its[1:].mean():.0f} iterations mean)")
    if log["first_overlap"] is None:
        print("hull collision:    none before docking")
    else:
        t, gap = log["first_overlap"]
        print(f"hull collision:    first overlap at t = {t:.1f} s, port gap {gap:.2f} m")
    print("=" * 64)


def plot(log, controller, path="straight_dock.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=False)
    ax[0].plot(log["t"], log["gap"], label="port gap")
    ax[0].plot(log["t"], np.linalg.norm(log["r"] - (log["r"] @ DOCK_AXIS)[:, None] * DOCK_AXIS, axis=1),
               label="lateral offset")
    if log["first_overlap"] is not None:
        ax[0].axvline(log["first_overlap"][0], color="r", ls="--", label="first hull overlap")
    ax[0].set_ylabel("m"); ax[0].set_yscale("symlog", linthresh=0.1); ax[0].legend()
    ax[1].plot(log["t"], log["u"], label=["Fx", "Fy", "Fz"])
    ax[1].set_ylabel("thrust (N)"); ax[1].set_xlabel("time (s)"); ax[1].legend()
    s = controller.solves
    ax[2].bar([x["t"] for x in s], [x["solve_time"] for x in s], width=2.0)
    ax[2].axhline(REPLAN, color="k", ls="--", label="re-plan period")
    ax[2].set_ylabel("IPOPT solve (s)"); ax[2].set_xlabel("time (s)"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    model = compile_model(SIM_TIMESTEP)
    data = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
    mjo_forward(model, data)

    solver = DockingSolver(MASS, THRUST_MAX, DOCK_AXIS, N=N)
    controller = Controller(model, solver)

    if args.viewer:
        from viewer import MjOrbitViewer

        viewer = MjOrbitViewer(model, data, port=8080, show_earth=True, show_axes=True,
                               track_body="target", camera_distance=50000.0, render_frame="eci")
        viewer.set_local_scene_scale(250.0)
        print("Browser: http://localhost:8080  (Ctrl+C to stop)")
        viewer.run(duration=APPROACH_TIME + 30.0, action_fn=controller)
        return

    log = run_headless(model, data, controller)
    summary(log, controller, data)
    if args.plot:
        plot(log, controller)


if __name__ == "__main__":
    main()
