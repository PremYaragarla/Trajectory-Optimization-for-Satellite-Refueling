"""FMT* + IPOPT for the transfer, MPPI near the target, then hold and dock.

Scene: mppi_soyuz_roll.xml (final_docking's two Soyuz, target rolling SPIN deg/s
about its docking axis). Pipeline:

  1. FMT* warm start, once (corridor_planner/fmt.py) from the chaser to the
     hold point (MEET m out on the docking axis, at rest), outside the keep-out
     sphere about the target CoM.
  2. transfer  IPOPT (corridor_planner/solver.py, minimum L1 fuel, keep-out
     sphere) re-solved every REPLAN s to the same arrival time, warm-started by
     FMT* and then by its last plan. Followed with the planned thrust + a PD on
     the planned state (dense reference), like final_docking.
  3. MPPI      once the chaser is within MPPI_CLEARANCE of the keep-out sphere,
     mppi_iss_dock.make_controller takes over (its MPPI mean seeded with
     the rest of the IPOPT thrust): MPPI to the hold point, hold, final approach
     along the axis, latch.

Everything is planned in the target port frame F (target-fixed, so a plan
stays valid while the target turns): r'' = M (r + c) + W r' + u / m with the
target spin frozen at plan time and the gravity gradient turned with it
(PortMotion). Run from the repository root:

    pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --spin 3
    pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --viewer --spin 3  # browser
    pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --compare     # vs MPPI alone
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mppi_iss_dock as mppi
import mppi_soyuz_roll as sr
import mujoco
import numpy as np
from scipy.linalg import expm

from mjorbit import mjo_step

sys.path.insert(0, str(Path(__file__).parent / "corridor_planner"))
from fmt import FastTree, warm_start  # noqa: E402
from solver import TrajectorySolver, radial_directions  # noqa: E402

REPLAN = 10.0  # s between IPOPT solves
LAST_REPLAN = 20.0  # s, no new solve with less time than this left
MPPI_CLEARANCE = 1.0  # m: MPPI takes over this close to the keep-out sphere (15 m: +0.4-1.1 m/s)
TRACK_WN = 0.2  # rad/s, PD on the planned state (critically damped)
FMT_PAD = 30.0  # m, FMT* sampling box margin around the keep-out sphere


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


class Sensors:
    def __init__(self, model):
        def sl(name):
            s = model.sensor(name)
            return slice(int(s.adr), int(s.adr) + int(s.dim))

        self.rel_pos, self.rel_vel = sl("soyuz_port_rel"), sl("soyuz_port_relvel")
        self.port_pos, self.port_quat, self.com = sl("iss_port_pos"), sl("iss_port_quat"), \
            sl("iss_com_pos")
        self.c_port = sl("soyuz_port_pos")

    def state(self, data):
        sd = np.asarray(data.sensordata)
        return np.r_[sd[self.rel_pos], sd[self.rel_vel]]

    def R_port(self, data):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(data.sensordata)[self.port_quat])
        return R.reshape(3, 3)


class PortMotion:
    """The target port frame F seen from now: M, W of r'' = M (r + c) + W r' + u/m
    (corridor_planner/target_frame.py) with the target spin frozen at its current
    value; the gravity gradient follows the reference orbit and the turning frame."""

    def __init__(self, model, data, sensors, m):
        t = m.body("iss_main").id
        R_bp = np.zeros(9)  # port in target body axes (constant)
        mujoco.mju_quat2Mat(R_bp, m.body("iss_dock_port").quat)
        R_bp = R_bp.reshape(3, 3)
        J = m.body_inertia[t]  # principal = body axes (no iquat)
        dof = int(model.jnt_dofadr[m.body_jntadr[t]])
        w_b = np.asarray(data.qvel[dof + 3 : dof + 6]).copy()
        sd = np.asarray(data.sensordata)
        self.R0 = sensors.R_port(data)  # world-from-F now
        self.c = self.R0.T @ (sd[sensors.port_pos] - sd[sensors.com])
        self.w = R_bp.T @ w_b  # spin in F
        wd = R_bp.T @ (-np.cross(w_b, J * w_b) / J)
        self.Om, self.Wd = skew(self.w), skew(wd)
        self.orbit = (np.asarray(data.orbit.R_eci, float), np.asarray(data.orbit.V_eci, float))

    def R_at(self, t):
        return self.R0 @ expm(self.Om * t)

    def matrices(self, times, *_):
        n, rhat = radial_directions(*self.orbit, times)
        M = []
        for ti, r in zip(times, rhat):
            rF = self.R_at(ti).T @ r
            G = n**2 * (3 * np.outer(rF, rF) - np.eye(3))
            M.append(G - self.Om @ self.Om - self.Wd)
        return np.array(M), np.repeat((-2.0 * self.Om)[None], len(times), 0)


class SphereChecker:
    def __init__(self, radius, c):
        self.radius, self.c = radius, c

    def is_free(self, r):
        return np.linalg.norm(np.asarray(r) + self.c) >= self.radius - 1e-9


class Pipeline:
    def __init__(self, spin_deg_s):
        self.model, self.data, self.orbit, self.m = sr.make_scene(spin_deg_s)
        self.radius, self.hold, _ = sr.keep_out()
        self.sens = Sensors(self.model)
        self.mass = float(self.m.body("soyuz").subtreemass[0])
        _, self.mppi = mppi.make_controller(self.model, self.data, self.orbit, xml_path=sr.XML,
                                          keep_out=(self.radius, self.hold),
                                          thrust_lim=sr.THRUST, compile_fn=sr.compile_model)
        self.attitude = mppi.AttitudePD(self.model, xml_path=sr.XML)
        self.dv = mppi.DeltaV(self.mass, sr.THRUST)
        a = self.model.sensor("soyuz_port_quat")
        self.soyuz_quat = slice(int(a.adr), int(a.adr) + 4)
        self.goal = np.array([-self.hold, 0.0, 0.0])  # hold point in F (axis = -x)
        self.ipopt = TrajectorySolver(keep_out=self.radius, keep_out_com=True)
        self.solves, self.phase, self.handover = [], "transfer", None

        # 1. FMT* warm start (once).
        motion = PortMotion(self.model, self.data, self.sens, self.m)
        x0 = self.sens.state(self.data)
        centre = -motion.c
        lo = np.minimum(centre - self.radius - FMT_PAD, x0[0:3] - 10.0)
        hi = np.maximum(centre + self.radius + FMT_PAD, x0[0:3] + 10.0)
        ft = FastTree(SphereChecker(self.radius, motion.c), motion, None, None, box=(lo, hi))
        self.tree = ft.plan(x0, self.goal)
        self.T_end, self.guess = warm_start(ft, self.tree, self.ipopt.N)
        self.plan, self.plan_time, self.last_try = None, 0.0, -np.inf

    def replan(self, t):
        T = self.T_end - t
        if T <= LAST_REPLAN or t - self.last_try < REPLAN - 1e-9:
            return
        self.last_try = t
        motion = PortMotion(self.model, self.data, self.sens, self.m)
        x0 = self.sens.state(self.data)
        if self.plan is None:
            guess = self.guess  # FMT*
        else:  # last plan, shifted to now (F is target-fixed: no rotation needed)
            p = self.plan
            guess = dict(t=p["t"] - (t - self.plan_time), x=p["x"], u=p["u"])
        sol = self.ipopt.solve(x0, np.r_[self.goal, 0, 0, 0], T, *motion.orbit, motion,
                               guess=guess)
        self.solves.append(dict(t=t, success=sol["success"], fuel=sol["fuel"],
                                solve_time=sol["solve_time"]))
        if sol["success"] or self.plan is None:
            self.plan, self.plan_time = sol, t

    def follow(self, t):
        """World thrust: planned thrust + PD on the planned (dense) state, in F."""
        p, tau = self.plan, t - self.plan_time
        x = self.sens.state(self.data)
        if tau >= p["t"][-1]:
            u, ref = np.zeros(3), np.r_[self.goal, 0, 0, 0]
        else:
            k = min(int(tau // (p["t"][1] - p["t"][0])), len(p["u"]) - 1)
            u = p["u"][k]
            ref = np.array([np.interp(tau, p["t_fine"], p["x_fine"][:, i]) for i in range(6)])
        wn = TRACK_WN
        F = u + self.mass * (wn**2 * (ref[0:3] - x[0:3]) + 2 * wn * (ref[3:6] - x[3:6]))
        return np.clip(self.sens.R_port(self.data) @ F, -sr.THRUST, sr.THRUST)

    def seed_mppi(self, t):
        """MPPI's first mean: the rest of the IPOPT thrust (world axes, 1 s steps).
        make_controller drops the first row when it shifts the warm start."""
        s, p = self.mppi.solver, self.plan
        times = t + s.dt * np.arange(-1, s.T - 1)
        R = self.sens.R_port(self.data)
        u = np.zeros((s.T, 3))
        for i, ti in enumerate(times):
            tau = ti - self.plan_time
            if 0 <= tau < p["t"][-1]:
                k = min(int(tau // (p["t"][1] - p["t"][0])), len(p["u"]) - 1)
                u[i] = R @ p["u"][k]  # frame turn over the horizon neglected
        self.mppi.plan["controls"] = np.clip(u, -sr.THRUST, sr.THRUST)

    def __call__(self, t):
        if self.phase == "transfer":
            sd = np.asarray(self.data.sensordata)
            gap = np.linalg.norm(sd[self.sens.c_port] - sd[self.sens.com]) - self.radius
            if gap < MPPI_CLEARANCE:
                self.phase, self.handover = "mppi", t
                self.seed_mppi(t)
            else:
                self.replan(t)
                ctrl = np.r_[self.follow(t), self.attitude(self.data)]
                q = np.asarray(self.data.sensordata)[self.soyuz_quat]
                self.dv(t, ctrl[0:3], "transfer", q)
                return ctrl
        if self.dv._last is not None and self.dv._last[2] == "transfer":
            self.dv(t, np.zeros(3), "transfer")  # close the transfer tally
        return self.mppi(self.data, t)


def run_pipeline(spin_deg_s, log=None):
    """log: an mppi_plots.FlightLog (with a hull-gap function) to fill, or None."""
    tic = time.perf_counter()
    pl = Pipeline(spin_deg_s)
    model, data, m = pl.model, pl.data, pl.m
    gap = sr.HullGap(m, m.body("iss_main").id, m.body("soyuz").id)
    min_gap = np.inf
    if log is not None and log.gap_fn is None:
        log.gap_fn = gap  # the exact hull gap, every gap_every steps
    while data.time < sr.MAX_TIME:
        data.ctrl[:] = pl(data.time)
        mjo_step(model, data)
        mode = pl.phase if pl.phase == "transfer" else pl.mppi.plan["mode"]
        if log is not None:
            log(data, data.ctrl, pl.dv.total + pl.mppi.dv.total, mode)
        tick = round(data.time / mppi.SIM_TIMESTEP) % 100 == 0
        if mode in ("transfer", "approach", "hold") and tick:
            min_gap = min(min_gap, gap(np.asarray(data.qpos)))
        latch = pl.mppi.plan.get("latch")
        if latch is not None and data.time >= latch["t"] + 30.0:
            break
    latch = pl.mppi.plan.get("latch")
    parts = dict(pl.dv.by_mode)
    parts.update(pl.mppi.dv.by_mode)
    return dict(docked=latch is not None, t=latch["t"] if latch else None, latch=latch,
                dv=pl.dv.total + pl.mppi.dv.total, dv_l2=pl.dv.l2 + pl.mppi.dv.l2,
                parts=parts, min_gap=min_gap, wall=time.perf_counter() - tic,
                fmt=pl.tree, solves=pl.solves, handover=pl.handover, T_end=pl.T_end)


def describe(spin, r):
    f, s = r["fmt"], r["solves"]
    print(f"spin {spin:g} deg/s: FMT* {len(f['path']) - 1} hops, {f['duration']:.0f} s, "
          f"{f['fuel_l1']:.3f} m/s per-axis, {f['plan_time']:.2f} s | IPOPT {len(s)} solves, "
          f"{sum(x['success'] for x in s)} converged, "
          f"mean {np.mean([x['solve_time'] for x in s]):.2f} s, "
          f"first plan {s[0]['fuel']:.3f} m/s | MPPI from t = {r['handover']:.0f} s")
    print("  delta-v " + ", ".join(f"{k} {v:.3f}" for k, v in r["parts"].items())
          + f" m/s; total {r['dv']:.3f} m/s; docked {r['docked']} at {r['t']}; "
          f"min hull gap {r['min_gap']:.2f} m")


def view(spin_deg_s, port=8080):
    """Browser view: the IPOPT plan (orange, turning with the target) during the
    transfer, then mppi_iss_dock's MPPI drawings and readout."""
    from viewer import MjOrbitViewer

    pl = Pipeline(spin_deg_s)
    viewer = MjOrbitViewer(pl.model, pl.data, port=port, show_earth=True, show_axes=True,
                           track_camera=False,  # see mppi_soyuz_roll.view
                           track_body="iss_main", camera_distance=50000.0, render_frame="eci")
    viewer.set_local_scene_scale(250.0)
    horizon = mppi.HorizonViz(viewer, pl.mppi.solver, mppi.HORIZON_SAMPLES)
    state = {"drawn": -np.inf, "handle": None, "mode": None}

    def draw_plan(data, t):
        if state["handle"] is not None:
            state["handle"].remove()
            state["handle"] = None
        if pl.phase != "transfer" or pl.plan is None:
            return
        sd = np.asarray(data.sensordata)
        pts = sd[pl.sens.port_pos] + pl.plan["x_fine"][:, 0:3] @ pl.sens.R_port(data).T
        r = horizon._to_render(pts)
        state["handle"] = viewer.server.scene.add_line_segments(
            "/local_scene/ipopt/plan", np.stack([r[:-1], r[1:]], 1), (255, 140, 0),
            line_width=4.0)

    def action(data, t):
        ctrl = pl(t)
        mode = pl.phase if pl.phase == "transfer" else pl.mppi.plan["mode"]
        if t - state["drawn"] >= 1.0 or mode != state["mode"]:
            state["drawn"] = t
            draw_plan(data, t)
            if pl.phase == "transfer":
                horizon.readout.content = (
                    f"**mode** = transfer (IPOPT, {len(pl.solves)} solves)  \n"
                    f"**delta-v** (per-axis) = {pl.dv.total:.3f} m/s  \n"
                    f"**MPPI takes over** within {MPPI_CLEARANCE:g} m of the sphere")
        if pl.phase != "transfer" and pl.mppi.plan.pop("new", False):
            horizon.update(data, mode, pl.mppi.dv)
        if mode != state["mode"]:
            state["mode"] = mode
            print(f"t = {t:6.1f} s  -> {mode:8s}  transfer {pl.dv.total:.3f} m/s, "
                  f"{pl.mppi.dv.summary(t)}", flush=True)
        return ctrl

    print(f"Browser: http://localhost:{port}  (Ctrl+C to stop)")
    viewer.run(duration=sr.MAX_TIME, action_fn=action)


def compare():
    print(f"keep-out sphere {sr.keep_out()[0]:.1f} m, hold {sr.MEET:g} m out, "
          f"MPPI within {MPPI_CLEARANCE:g} m of the sphere")
    print(" spin  controller       docked  dv (m/s) magnitude min hull   latch speed, att."
          "         wall")
    for spin in sr.SPINS:
        r = run_pipeline(spin)
        sr.row("FMT*+IPOPT+MPPI", spin, r)
        sr.row("MPPI alone", spin, sr.run_mppi(spin))
        describe(spin, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spin", type=float, default=sr.SPIN)
    ap.add_argument("--compare", action="store_true",
                    help="vs MPPI alone over mppi_soyuz_roll.SPINS")
    ap.add_argument("--viewer", action="store_true", help="browser view, http://localhost:PORT")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--plot", metavar="PNG", help="save a report figure here (headless run)")
    args = ap.parse_args()
    if args.compare:
        compare()
    elif args.viewer:
        view(args.spin, args.port)
    elif args.plot:
        from mppi_plots import FlightLog, plot_flight

        pl_model = sr.make_scene(args.spin)[0]  # only for the sensor address
        log = FlightLog(pl_model, gap_fn=None)
        r = run_pipeline(args.spin, log)
        describe(args.spin, r)
        plot_flight(args.plot, log, f"FMT*+IPOPT then MPPI, Soyuz rolling {args.spin:g} deg/s",
                    gap_label="hull gap (MuJoCo)", parts=r["parts"])
    else:
        describe(args.spin, run_pipeline(args.spin))


if __name__ == "__main__":
    main()
