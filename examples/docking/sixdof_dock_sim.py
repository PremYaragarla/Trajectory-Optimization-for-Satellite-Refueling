"""Both docking cases again, with the 6-DOF CasADi + IPOPT planner.

sixdof_solver.SixDofSolver plans translation and attitude together (body-axis
thrust + reaction-wheel torque, quaternion attitude in the state), so the
attitude is optimised instead of the PD used in align_approach_sim.py, and the
thrust no longer has to be planned inside the 400/sqrt(3) N world box.

    --scenario straight   first approach: straight_dock.xml, 30 m straight in
    --scenario align      second step: align_approach.xml, turn 90 deg and fly
                          to the 30 m hold point, hold, then approach

Everything else (scenes, MPC timing, run loop, summaries, plots, collision
check) is reused from straight_dock_sim.py and align_approach_sim.py.

Run from the repository root:

    pixi run python examples/docking/sixdof_dock_sim.py --scenario align [--plot | --viewer]
    pixi run python examples/docking/sixdof_dock_sim.py --scenario straight [--plot | --viewer]
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

import align_approach_sim as aa
import straight_dock_sim as sd
from collision_avoidance import circular_orbit_eci
from mjorbit import OrbitInit, mjo_forward
from mjorbit.constants import R_EARTH
from sixdof_solver import SixDofSolver

TORQUE_MAX, J, ATT_WN = aa.TORQUE_MAX, aa.J, aa.ATT_WN
APPROACH_W_ATT = 5.0  # attitude-error weight while approaching (port kept on the target)


def track6(plan, tau, x, q, w):
    """World thrust and body torque to follow a 6-DOF plan `tau` s after it was
    made: translation exactly as straight_dock_sim.track; attitude = planned
    wheel torque (feedforward) + PD on the planned quaternion and rate."""
    F = sd.track(plan, tau, x)
    t = plan["t"]
    if tau < t[-1]:
        k = min(int(tau / (t[1] - t[0])), len(plan["tau"]) - 1)
        s = (tau - t[k]) / (t[1] - t[0])
        q_ref = (1 - s) * plan["q"][k] + s * plan["q"][k + 1]
        w_ref = (1 - s) * plan["w"][k] + s * plan["w"][k + 1]
        tau_ff = plan["tau"][k]
    else:
        q_ref, w_ref, tau_ff = plan["q"][-1], np.zeros(3), np.zeros(3)
    e = aa.attitude_error(q, q_ref / np.linalg.norm(q_ref))
    torque = tau_ff - J @ (ATT_WN**2 * e + 2 * ATT_WN * (w - w_ref))
    return F, torque


def read_attitude(data, s):
    """(chaser quat, body->world matrix, body rate, docked attitude)."""
    d = data.sensordata
    q = d[s["chaser_quat"]].copy()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    q_des = aa.quat_mul(d[s["target_quat"]], aa.Q_DOCKED_REL)
    return q, R, R.T @ d[s["chaser_rate"]], q_des


def output(F_world, torque, R):
    return np.r_[np.clip(R.T @ F_world, -sd.THRUST_MAX, sd.THRUST_MAX),
                 np.clip(torque, -TORQUE_MAX, TORQUE_MAX)]


class StraightController6(sd.Controller):
    """First approach (straight_dock_sim.Controller) with the 6-DOF planner."""

    def __init__(self, model):
        solver = SixDofSolver(sd.MASS, J, sd.THRUST_MAX, TORQUE_MAX, sd.DOCK_AXIS, N=sd.N,
                              w_att=APPROACH_W_ATT)
        super().__init__(model, solver)
        for k in ("chaser_quat", "chaser_rate", "target_quat"):
            s = model.sensor(k)
            self.s[k] = slice(int(s.adr), int(s.adr) + int(s.dim))

    def __call__(self, data, t):
        x = self.relative_state(data)
        q, R, w, q_des = read_attitude(data, self.s)
        if np.linalg.norm(x[0:3]) < sd.DOCK_GAP:
            self.docked = True
        T_left = sd.APPROACH_TIME - t
        if not self.docked and T_left > sd.LAST_REPLAN and t - self.plan_time >= sd.REPLAN - 1e-9:
            sol = self.solver.solve(np.r_[x, q, w], q_des, T_left, data.orbit.R_eci,
                                    data.orbit.V_eci, guess=self.plan, shift=t - self.plan_time)
            self.solves.append(dict(t=t, **{k: sol[k] for k in
                                            ("success", "iterations", "solve_time", "fuel")}))
            if sol["success"] or self.plan is None:
                self.plan, self.plan_time = sol, t
        if self.docked:  # hold the ports together and the attitude
            e = -x
            F = sd.MASS * (sd.WN**2 * e[0:3] + 2 * sd.ZETA * sd.WN * e[3:6])
            torque = -J @ (ATT_WN**2 * aa.attitude_error(q, q_des) + 2 * ATT_WN * w)
        else:
            F, torque = track6(self.plan, t - self.plan_time, x, q, w)
        return output(F, torque, R)


class AlignController6(aa.AlignApproachController):
    """Align-then-approach (align_approach_sim) with the 6-DOF planner: the
    90 deg turn is planned together with the flight to the hold point."""

    def __init__(self, model):
        super().__init__(model)
        self.solvers = {
            "align": SixDofSolver(sd.MASS, J, sd.THRUST_MAX, TORQUE_MAX, aa.DOCK_AXIS, N=sd.N,
                                  cone_deg=None, keep_out=aa.KEEP_OUT),
            "approach": SixDofSolver(sd.MASS, J, sd.THRUST_MAX, TORQUE_MAX, aa.DOCK_AXIS, N=sd.N,
                                     w_att=APPROACH_W_ATT),
        }

    def replan(self, data, t, x, T_left, xf=None):
        if T_left > sd.LAST_REPLAN and t - self.plan_time >= sd.REPLAN - 1e-9:
            q, _, w, q_des = read_attitude(data, self.s)
            sol = self.solvers[self.phase].solve(
                np.r_[x, q, w], q_des, T_left, data.orbit.R_eci, data.orbit.V_eci,
                guess=self.plan, shift=t - self.plan_time, rvf=xf)
            self.solves.append(dict(t=t, phase=self.phase, **{k: sol[k] for k in (
                "success", "iterations", "solve_time", "fuel")}))
            if sol["success"] or self.plan is None:
                self.plan, self.plan_time = sol, t

    def __call__(self, data, t):
        x = self.relative_state(data)
        q, R, w, q_des = read_attitude(data, self.s)

        if self.phase == "align":
            self.replan(data, t, x, aa.ALIGN_TIME - t, xf=self.x_hold)
            # Past ALIGN_TIME the plan has ended: track6 holds its final state
            # (the hold point, docked attitude, at rest).
            F, torque = track6(self.plan, t - self.plan_time, x, q, w)
            e_att = np.degrees(np.linalg.norm(aa.attitude_error(q, q_des)))
            if (t >= aa.ALIGN_TIME + aa.HOLD_DWELL and e_att < aa.ALIGN_TOL
                    and np.linalg.norm(x[3:6]) < aa.HOLD_SPEED):
                self.events["hold"] = dict(t=t, x=x.copy(), att=e_att)
                self.phase, self.phase_start = "approach", t
                self.plan, self.plan_time = None, -np.inf  # new problem: cold start

        if self.phase == "approach":
            if np.linalg.norm(x[0:3]) < sd.DOCK_GAP:
                self.docked = True
            if self.docked:
                e = -x
                F = sd.MASS * (sd.WN**2 * e[0:3] + 2 * sd.ZETA * sd.WN * e[3:6])
                torque = -J @ (ATT_WN**2 * aa.attitude_error(q, q_des) + 2 * ATT_WN * w)
            else:
                self.replan(data, t, x, self.phase_start + aa.APPROACH_TIME - t)
                F, torque = track6(self.plan, t - self.plan_time, x, q, w)
        return output(F, torque, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=("straight", "align"), default="align")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    straight = args.scenario == "straight"
    xml = sd.XML_PATH if straight else aa.XML_PATH
    r_eci, v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    model = sd.compile_model(sd.SIM_TIMESTEP, xml)
    data = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
    mjo_forward(model, data)
    controller = StraightController6(model) if straight else AlignController6(model)

    if args.viewer:
        from viewer import MjOrbitViewer

        viewer = MjOrbitViewer(model, data, port=8080, show_earth=True, show_axes=True,
                               track_body="target", camera_distance=50000.0, render_frame="eci")
        viewer.set_local_scene_scale(250.0)
        print("Browser: http://localhost:8080  (Ctrl+C to stop)")
        duration = (sd.APPROACH_TIME + 30.0 if straight else
                    aa.ALIGN_TIME + aa.HOLD_DWELL + aa.APPROACH_TIME + 120.0)
        viewer.run(duration=duration, action_fn=controller)
        return

    print(f"6-DOF planner (sixdof_solver.py), scenario: {args.scenario}")
    if straight:
        log = sd.run_headless(model, data, controller)
        sd.summary(log, controller, data)
        if args.plot:
            sd.plot(log, controller, path="sixdof_straight.png")
    else:
        log = aa.run_headless(model, data, controller)
        aa.summary(log, controller)
        if args.plot:
            aa.plot(log, controller, path="sixdof_align.png")


if __name__ == "__main__":
    main()
