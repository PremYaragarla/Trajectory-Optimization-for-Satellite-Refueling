"""Second step: align on the docking axis at a hold point, then approach and dock.

The target (passive, not spinning) is turned 90 deg, so its docking port faces
-y. The chaser starts 100 m away, off the docking axis, pointing -x. Two phases:

1. ALIGN    fly to a hold point HOLD m out on the target's docking axis and stop
            there (minimum-fuel plan, keep-out sphere around the target), while
            turning 90 deg so the chaser's port faces the target's port.
            The approach starts after HOLD_DWELL s at the hold point, once the
            chaser is at rest and aligned.
2. APPROACH straight in from the hold point and dock, as in straight_dock_sim.py.

Both phases use DockingSolver (straight_dock_solver.py), re-solved every
REPLAN s, with the same plan tracking as straight_dock_sim.py. Attitude is a
simple PD on the reaction wheels (not optimised yet). Collisions are checked
with collision_avoidance.hulls_overlap.

Run from the repository root:

    pixi run python examples/docking/align_approach_sim.py            # headless summary
    pixi run python examples/docking/align_approach_sim.py --plot     # + align_approach.png
    pixi run python examples/docking/align_approach_sim.py --viewer   # http://localhost:8080
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from collision_avoidance import circular_orbit_eci, hulls_overlap, make_collision_model
from mjorbit import OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import R_EARTH
from straight_dock_sim import DOCK_GAP, MASS, N, REPLAN, SIM_TIMESTEP, THRUST_MAX, WN, ZETA
from straight_dock_sim import LAST_REPLAN, compile_model, track
from straight_dock_solver import DockingSolver

XML_PATH = Path(__file__).with_name("align_approach.xml")

HOLD = 30.0  # m, hold point distance out along the docking axis
DOCK_AXIS = np.array([0.0, -1.0, 0.0])  # out of the target port, world frame
ALIGN_TIME = 300.0  # s, planned time to reach the hold point
APPROACH_TIME = 240.0  # s, planned time from the hold point to contact
KEEP_OUT = 20.0  # m, keep-out sphere around the target port while aligning
ALIGN_TOL = 1.0  # deg, attitude error allowed before starting the approach
HOLD_SPEED = 0.01  # m/s, "at rest" at the hold point
HOLD_DWELL = 20.0  # s, minimum wait at the hold point before the approach
TORQUE_MAX = 150.0  # N*m per axis (as in the XML)
J = np.diag([1.0e4, 3.0e4, 3.0e4])  # chaser inertia (as in the XML)
ATT_WN = 0.1  # rad/s, attitude PD
COLLISION_EVERY = 10
# Docked: chaser port frame = target port frame turned 180 deg about z.
Q_DOCKED_REL = np.array([0.0, 0.0, 0.0, 1.0])


def quat_mul(a, b):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, a, b)
    return q


def attitude_error(q, q_ref):
    """Rotation vector (body frame, rad) taking q_ref to q."""
    qc = np.zeros(4)
    mujoco.mju_negQuat(qc, q_ref)
    qe = quat_mul(qc, q)
    if qe[0] < 0:  # q and -q are the same attitude: take the short way
        qe = -qe
    e = np.zeros(3)
    mujoco.mju_quat2Vel(e, qe, 1.0)
    return e


class AlignApproachController:
    """action_fn for the viewer: returns the 6 chaser ctrl values."""

    def __init__(self, model):
        # Aligning: no cone, keep-out sphere. The chaser turns while it flies,
        # so plan inside a world box that fits its body-axis thrusters at any
        # attitude (400 / sqrt(3) N per world axis).
        self.solvers = {
            "align": DockingSolver(MASS, THRUST_MAX / np.sqrt(3), DOCK_AXIS, N=N,
                                   cone_deg=None, keep_out=KEEP_OUT),
            "approach": DockingSolver(MASS, THRUST_MAX, DOCK_AXIS, N=N),
        }
        self.x_hold = np.r_[HOLD * DOCK_AXIS, np.zeros(3)]

        def sensor(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.s = {k: sensor(k) for k in (
            "chaser_port_pos", "chaser_port_vel", "target_port_pos", "target_port_vel",
            "chaser_port_relquat", "chaser_quat", "chaser_rate", "target_quat")}
        self.phase, self.phase_start = "align", 0.0
        self.plan, self.plan_time = None, -np.inf
        self.docked = False
        self.solves, self.events = [], {}

    def relative_state(self, data):
        d, s = data.sensordata, self.s
        r = d[s["chaser_port_pos"]] - d[s["target_port_pos"]]
        v = d[s["chaser_port_vel"]] - d[s["target_port_vel"]]
        return np.r_[r, v]

    def attitude(self, data):
        """(chaser quat, docked reference quat, error rotation vector, body rate)."""
        d, s = data.sensordata, self.s
        q = d[s["chaser_quat"]]
        q_ref = quat_mul(d[s["target_quat"]], Q_DOCKED_REL)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        R = R.reshape(3, 3)
        return q, R, attitude_error(q, q_ref), R.T @ d[s["chaser_rate"]]

    def replan(self, data, t, x, T_left, xf=None):
        if T_left > LAST_REPLAN and t - self.plan_time >= REPLAN - 1e-9:
            sol = self.solvers[self.phase].solve(
                x, T_left, data.orbit.R_eci, data.orbit.V_eci,
                guess=self.plan, shift=t - self.plan_time, xf=xf)
            self.solves.append(dict(t=t, phase=self.phase, **{k: sol[k] for k in (
                "success", "iterations", "solve_time", "fuel")}))
            if sol["success"] or self.plan is None:
                self.plan, self.plan_time = sol, t

    def __call__(self, data, t):
        x = self.relative_state(data)
        _, R, e_att, w = self.attitude(data)

        if self.phase == "align":
            self.replan(data, t, x, ALIGN_TIME - t, xf=self.x_hold)
            if t < ALIGN_TIME:
                F = track(self.plan, t - self.plan_time, x)
            else:  # wait at the hold point until at rest and aligned
                e = self.x_hold - x
                F = MASS * (WN**2 * e[0:3] + 2 * ZETA * WN * e[3:6])
                if (t >= ALIGN_TIME + HOLD_DWELL
                        and np.degrees(np.linalg.norm(e_att)) < ALIGN_TOL
                        and np.linalg.norm(x[3:6]) < HOLD_SPEED):
                    self.events["hold"] = dict(t=t, x=x.copy(), att=np.degrees(np.linalg.norm(e_att)))
                    self.phase, self.phase_start = "approach", t
                    self.plan, self.plan_time = None, -np.inf  # new problem: cold start

        if self.phase == "approach":
            if np.linalg.norm(x[0:3]) < DOCK_GAP:
                self.docked = True
            if self.docked:  # hold the ports together
                e = -x
                F = MASS * (WN**2 * e[0:3] + 2 * ZETA * WN * e[3:6])
            else:
                self.replan(data, t, x, self.phase_start + APPROACH_TIME - t)
                F = track(self.plan, t - self.plan_time, x)

        # Thrust is planned in the world frame; the thrusters fire along body axes.
        F_body = np.clip(R.T @ F, -THRUST_MAX, THRUST_MAX)
        # Attitude: PD towards the docked attitude, from the start.
        tau = -J @ (ATT_WN**2 * e_att + 2 * ATT_WN * w)
        return np.r_[F_body, np.clip(tau, -TORQUE_MAX, TORQUE_MAX)]


def run_headless(model, data, controller):
    coll_m, coll_d = make_collision_model(XML_PATH, "target", "chaser")
    log = dict(t=[], phase=[], gap=[], r=[], v=[], att=[], F=[], tau=[])
    first_overlap, step = None, 0
    t_max = ALIGN_TIME + HOLD_DWELL + APPROACH_TIME + 120.0
    while data.time < t_max:
        ctrl = controller(data, data.time)
        data.ctrl[:] = ctrl
        mjo_step(model, data)
        step += 1
        x = controller.relative_state(data)
        log["t"].append(data.time); log["phase"].append(controller.phase)
        log["gap"].append(np.linalg.norm(x[0:3])); log["r"].append(x[0:3]); log["v"].append(x[3:6])
        log["att"].append(np.degrees(np.linalg.norm(controller.attitude(data)[2])))
        log["F"].append(ctrl[0:3]); log["tau"].append(ctrl[3:6])
        if first_overlap is None and step % COLLISION_EVERY == 0 and hulls_overlap(coll_m, coll_d, data.qpos):
            first_overlap = (data.time, log["gap"][-1], controller.phase)
        if controller.docked:
            break
    log = {k: np.asarray(v) for k, v in log.items()}
    log["first_overlap"] = first_overlap
    return log


def summary(log, controller):
    def dv(mask):
        return np.sum(np.abs(log["F"][mask])) * SIM_TIMESTEP / MASS

    def solve_line(phase):
        s = [x for x in controller.solves if x["phase"] == phase]
        tt = np.array([x["solve_time"] for x in s])
        return (f"{len(s)} solves, {sum(x['success'] for x in s)} converged; first {tt[0]:.3f} s, "
                f"then mean {tt[1:].mean():.3f} s, max {tt[1:].max():.3f} s")

    al = log["phase"] == "align"
    print("=" * 72)
    print("Align at the hold point, then approach: two Soyuz, CasADi + IPOPT MPC")
    print("=" * 72)
    h = controller.events.get("hold")
    if h is None:
        print("ALIGN     never reached the hold point at rest and aligned")
    else:
        err = np.linalg.norm(h["x"][0:3] - controller.x_hold[0:3])
        print(f"ALIGN     at hold point t = {h['t']:.1f} s: {err * 100:.1f} cm from it, "
              f"{np.linalg.norm(h['x'][3:6]) * 100:.2f} cm/s, attitude error {h['att']:.2f} deg")
        print(f"          fuel {dv(al):.3f} m/s; {solve_line('align')}")
    if controller.docked:
        r, v = log["r"][-1], log["v"][-1]
        lat = r - (r @ DOCK_AXIS) * DOCK_AXIS
        print(f"APPROACH  docked at t = {log['t'][-1]:.1f} s: gap {np.linalg.norm(r):.3f} m, "
              f"lateral {np.linalg.norm(lat) * 100:.1f} cm, closing "
              f"{-(v @ r) / np.linalg.norm(r):.3f} m/s, attitude error {log['att'][-1]:.3f} deg")
        print(f"          fuel {dv(~al):.3f} m/s; {solve_line('approach')}")
    else:
        print(f"APPROACH  not docked (gap {log['gap'][-1]:.2f} m at t = {log['t'][-1]:.1f} s)")
    if log["first_overlap"] is None:
        print("COLLISION none before docking")
    else:
        t, gap, phase = log["first_overlap"]
        print(f"COLLISION first hull overlap at t = {t:.1f} s ({phase}), port gap {gap:.2f} m")
    print("=" * 72)


def plot(log, controller, path="align_approach.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    r = log["r"]
    ax[0, 0].plot(r[:, 0], r[:, 1])
    ax[0, 0].plot(*(HOLD * DOCK_AXIS[0:2]), "ko", label="hold point")
    ax[0, 0].plot(0, 0, "rs", label="target port")
    ax[0, 0].add_patch(plt.Circle((0, 0), KEEP_OUT, fill=False, ls="--", color="gray"))
    ax[0, 0].set_aspect("equal"); ax[0, 0].set_xlabel("x (m)"); ax[0, 0].set_ylabel("y (m)")
    ax[0, 0].set_title("chaser port path (top view)"); ax[0, 0].legend()
    h = controller.events.get("hold", {}).get("t")
    for a in (ax[0, 1], ax[1, 0], ax[1, 1]):
        if h is not None:
            a.axvline(h, color="k", ls=":", label="start approach")
    ax[0, 1].plot(log["t"], log["gap"], label="port gap (m)")
    ax[0, 1].plot(log["t"], log["att"], label="attitude error (deg)")
    if log["first_overlap"] is not None:
        ax[0, 1].axvline(log["first_overlap"][0], color="r", ls="--", label="first hull overlap")
    ax[0, 1].set_yscale("symlog", linthresh=0.1); ax[0, 1].set_xlabel("time (s)"); ax[0, 1].legend()
    ax[1, 0].plot(log["t"], log["F"], label=["Fx body", "Fy body", "Fz body"])
    ax[1, 0].plot(log["t"], log["tau"][:, 2], "k", lw=0.8, label="torque z (N m)")
    ax[1, 0].set_xlabel("time (s)"); ax[1, 0].set_ylabel("N"); ax[1, 0].legend()
    s = controller.solves
    ax[1, 1].bar([x["t"] for x in s], [x["solve_time"] for x in s], width=2.0)
    ax[1, 1].axhline(REPLAN, color="k", ls="--", label="re-plan period")
    ax[1, 1].set_ylabel("IPOPT solve (s)"); ax[1, 1].set_xlabel("time (s)"); ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    model = compile_model(SIM_TIMESTEP, XML_PATH)
    data = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
    mjo_forward(model, data)
    controller = AlignApproachController(model)

    if args.viewer:
        from viewer import MjOrbitViewer

        viewer = MjOrbitViewer(model, data, port=8080, show_earth=True, show_axes=True,
                               track_body="target", camera_distance=50000.0, render_frame="eci")
        viewer.set_local_scene_scale(250.0)
        print("Browser: http://localhost:8080  (Ctrl+C to stop)")
        viewer.run(duration=ALIGN_TIME + HOLD_DWELL + APPROACH_TIME + 120.0, action_fn=controller)
        return

    log = run_headless(model, data, controller)
    summary(log, controller)
    if args.plot:
        plot(log, controller)


if __name__ == "__main__":
    main()
