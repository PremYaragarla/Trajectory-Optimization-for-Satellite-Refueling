"""FMT*-guided MPPI to the hold point; compare with collision_avoidance.py (MPPI alone).

Same scene, keep-out sphere, attitude PD and hold PD as collision_avoidance.py.
What changes is the approach:

  * FMT* (rendezvous_planner/fmt.py) plans in the tumbling ISS port frame with
    the ISS spin frozen at plan time, around the keep-out sphere, from the
    current Soyuz state to the hold point. It is re-planned every REPLAN_FMT s
    from the current spin (a tumbling ISS changes its spin axis by ~7 deg/min),
    with coasts capped at FMT_DURATIONS (shorter coasts = less frozen-spin error).
  * Warm start: the FMT* burns, spread into world-frame thrust, are a candidate
    MPPI mean at each re-plan; MPPI keeps it only if it beats its own shifted
    plan on the rollout cost.
  * Cost: fuel (L1, |thrust| dt / m) + the fuel still needed after the horizon,
    estimated from FMT* run backward from the hold point (cost-to-go of every
    tree node; a horizon end state is scored through its cheapest steer into
    the tree), + the keep-out penalty, + a small pull toward the hold point.

Run from the repository root:

    pixi run python examples/docking/fmt_mppi.py              # viewer, http://localhost:8080
    pixi run python examples/docking/fmt_mppi.py --compare    # headless: MPPI alone vs this
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import collision_avoidance as ca
import mujoco
import numpy as np
from scipy.linalg import expm

from mjorbit import OrbitInit, mjo_step
from mjorbit.constants import GM_EARTH, R_EARTH
from mjorbit.rollout import mjo_get_state

sys.path.insert(0, str(Path(__file__).parent / "rendezvous_planner"))
from fmt import FastTree  # noqa: E402

REPLAN_FMT = 20.0  # s between FMT* re-plans (from the current ISS spin)
FMT_DURATIONS = (30.0, 60.0, 90.0, 120.0)  # s, coast times per edge (capped at 120 s)
FMT_PAD = 30.0  # m, sampling box margin around the keep-out sphere
W_FUEL = 1.0e6  # MPPI cost per m/s of delta-v (in the horizon and after it)
COMPARE_DURATION = 400.0  # s, headless comparison length


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


class PortFrameMotion:
    """The ISS port frame (= ISS body axes) at one instant, for FMT*: the
    rotating-frame model r'' = M (r + c) + W r' + u / m (see
    rendezvous_planner/target.py) with the spin frozen, c = ISS port relative
    to the ISS CoM, and R_at(t) = the port frame t s later (frozen spin)."""

    def __init__(self, model, data):
        m = mujoco.MjModel.from_xml_path(str(ca.XML_PATH))  # same layout, for the names
        iss = m.body("iss_main").id
        J = m.body_inertia[iss]
        dof = int(model.jnt_dofadr[m.body_jntadr[iss]])
        sd = np.asarray(data.sensordata)

        def sensor(name):
            s = model.sensor(name)
            return sd[int(s.adr) : int(s.adr) + int(s.dim)]

        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, sensor("iss_port_quat"))
        self.R = R.reshape(3, 3)  # world-from-port
        self.c = self.R.T @ (sensor("iss_port_pos") - sensor("iss_com_pos"))
        self.w = np.asarray(data.qvel[dof + 3 : dof + 6]).copy()  # body = port frame
        wd = -np.cross(self.w, J * self.w) / J
        r_eci = np.asarray(data.orbit.R_eci, float)
        rhat = self.R.T @ (r_eci / np.linalg.norm(r_eci))
        G = GM_EARTH / np.linalg.norm(r_eci) ** 3 * (3 * np.outer(rhat, rhat) - np.eye(3))
        Om = skew(self.w)
        self.M, self.W = G - Om @ Om - skew(wd), -2.0 * Om

    def matrices(self, times, *_):
        n = len(times)
        return np.repeat(self.M[None], n, 0), np.repeat(self.W[None], n, 0)

    def R_at(self, t):
        return self.R @ expm(skew(self.w) * t)


class SphereChecker:
    """FMT*'s collision check: the Soyuz port (relative to the ISS port, port
    frame) outside the keep-out sphere around the ISS CoM."""

    def __init__(self, radius, c):
        self.radius, self.c = radius, c

    def is_free(self, r):
        return np.linalg.norm(np.asarray(r) + self.c) >= self.radius - 1e-9


class FmtGuide:
    """FMT* re-planned from the current state and spin: the forward path (warm
    start) and the backward cost-to-go (MPPI's terminal cost)."""

    def __init__(self, solver, mass):
        self.solver, self.mass = solver, mass
        self.tree, self.motion, self.plan_time = None, None, -np.inf

    def replan(self, model, data, sim_time):
        s = self.solver
        motion = PortFrameMotion(model, data)
        R = s.keep_out_radius
        center = -motion.c
        sd = np.asarray(data.sensordata)
        x0 = np.r_[sd[s.rel_pos], sd[s.rel_vel]]
        lo = np.minimum(center - R - FMT_PAD, x0[0:3] - 10.0)
        hi = np.maximum(center + R + FMT_PAD, x0[0:3] + 10.0)
        ft = FastTree(SphereChecker(R, motion.c), motion, None, None,
                      durations=FMT_DURATIONS, box=(lo, hi))
        tic = time.perf_counter()
        try:
            tree = ft.plan(x0, s.x_goal[0:3], seed=int(sim_time))
        except RuntimeError:
            return None  # keep the previous guide
        ctg, _ = ft.cost_to_go(tree)
        ok = np.isfinite(ctg)
        nodes, node_ctg = tree["X"][ok], ctg[ok]
        s.cost_to_go = lambda xT: np.min(ft.costs_to(xT, nodes)[0] + node_ctg, axis=1)
        self.ft, self.tree, self.motion, self.plan_time = ft, tree, motion, sim_time
        self.compute_time = time.perf_counter() - tic
        return self.thrust(s.T, s.dt)

    def thrust(self, T, dt, lim=400.0):
        """The FMT* burns as world-frame thrust (T, 3), each spread over as many
        dt intervals as the thrust limit needs."""
        u = np.zeros((T, 3))
        _, _, impulses = self.ft.trajectory(self.tree)
        for ti, dv in impulses:
            f = self.mass * (self.motion.R_at(ti) @ dv)  # N*s, world
            n = max(1, int(np.ceil(np.abs(f).max() / (lim * dt))))
            k0 = int(ti // dt)
            for k in range(k0, min(k0 + n, T)):
                u[k] += f / (n * dt)
        return np.clip(u, -lim, lim)

    def path_world(self, data):
        """The FMT* path (port frame), placed with the current ISS port pose."""
        s = self.solver
        _, xs, _ = self.ft.trajectory(self.tree)
        sd = np.asarray(data.sensordata)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, sd[int(s.model.sensor("iss_port_quat").adr):][:4])
        port = sd[int(s.model.sensor("iss_port_pos").adr):][:3]
        return port + xs[:, 0:3] @ R.reshape(3, 3).T


class FmtMppiSolver(ca.MppiCemSolver):
    """MppiCemSolver with a fuel cost: W_FUEL * (L1 delta-v in the horizon + the
    FMT* cost-to-go from the horizon end) + keep-out + a small pull to the goal.
    solve_mppi also takes candidate means (the FMT* warm start)."""

    def __init__(self, *args, mass, w_fuel=W_FUEL, **kw):
        kw.setdefault("Q", np.diag([0.1] * 3 + [15.0] * 3))
        super().__init__(*args, **kw)
        self.mass, self.w_fuel = mass, w_fuel
        self.cost_to_go = None

    def cost(self, states, controls, depth):
        dx = states - self.x_goal
        fuel = np.linalg.norm(controls, axis=-1).sum(axis=1) * self.dt / self.mass
        J = (np.einsum("nti,ij,ntj->n", dx[:, :-1], self.Q, dx[:, :-1])
             + self.w_keep_out * np.sum(depth**2, axis=1) + self.w_fuel * fuel)
        if self.cost_to_go is None:  # before the first FMT* plan
            return J + np.einsum("ni,ij,nj->n", dx[:, -1], self.Qf, dx[:, -1])
        return J + self.w_fuel * self.cost_to_go(states[:, -1])

    def solve_mppi(self, x0, rng, controls=None, candidates=()):
        if candidates:
            means = [np.zeros((self.T, 3)) if controls is None else controls, *candidates]
            states, depth = self.trajectory_rollout(x0, np.stack(means))
            costs = self.cost(states, np.stack(means), depth)
            best = int(np.argmin(costs))
            self.viz["mean_source"] = "FMT*" if best > 0 else "MPPI"
            controls = means[best]
        return super().solve_mppi(x0, rng, controls)


def make_controller(model, data, orbit):
    """(solver, action_fn), the same interface as collision_avoidance.make_controller:
    FMT*-guided MPPI until HOLD_CAPTURE, then the hold PD; attitude PD always."""
    radius, hold = ca.keep_out_sphere()
    x_goal = np.zeros(6)
    x_goal[0] = -hold
    m = mujoco.MjModel.from_xml_path(str(ca.XML_PATH))
    mass = float(m.body_subtreemass[m.body("soyuz").id])
    plan_model = ca.compile_model(ca.PLAN_TIMESTEP)
    solver = FmtMppiSolver(plan_model, plan_model.make_data(orbit=orbit), x_goal, radius,
                           mass=mass)
    guide = FmtGuide(solver, mass)
    attitude, hold_pd = ca.AttitudePD(model), ca.HoldPD(model, x_goal[0:3])
    rng = np.random.default_rng(0)
    plan = {"time": -np.inf, "controls": None, "mode": "approach"}

    def action_fn(data, sim_time: float) -> np.ndarray:
        if sim_time < plan["time"]:  # viewer reset: start from scratch
            plan.update(time=-np.inf, controls=None, mode="approach")
            guide.plan_time, solver.cost_to_go = -np.inf, None
        dist, speed = hold_pd.error(data)
        if plan["mode"] == "approach" and dist < ca.HOLD_CAPTURE[0] and speed < ca.HOLD_CAPTURE[1]:
            plan["mode"] = "hold"
        elif plan["mode"] == "hold" and dist > ca.HOLD_RELEASE:
            plan.update(mode="approach", controls=None, time=-np.inf)
        if plan["mode"] == "hold":
            if sim_time - plan["time"] >= solver.dt - 1e-9:  # readout once a second
                plan["time"], plan["new"] = sim_time, True
            return np.r_[hold_pd(data), attitude(data)]
        if sim_time - plan["time"] >= solver.dt - 1e-9:
            candidates = ()
            if sim_time - guide.plan_time >= REPLAN_FMT - 1e-9:
                u_fmt = guide.replan(model, data, sim_time)
                if u_fmt is not None:
                    candidates = (u_fmt,)
            warm = None
            if plan["controls"] is not None:
                warm = np.vstack([plan["controls"][1:], np.zeros((1, 3))])
            _, plan["controls"] = solver.solve_mppi(
                mjo_get_state(model, data), rng, warm, candidates)
            plan["time"], plan["new"] = sim_time, True
        return np.r_[plan["controls"][0], attitude(data)]

    action_fn.plan, action_fn.guide = plan, guide
    return solver, action_fn


# --- Headless comparison -----------------------------------------------------


def run_headless(make, duration=COMPARE_DURATION):
    """Fly one controller from the scene start; return its metrics."""
    r_eci, v_eci = ca.circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)
    model = ca.compile_model(ca.SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    ca.set_tumble(model, data)
    solver, control = make(model, data, orbit)

    def sensor(name):
        s = model.sensor(name)
        return slice(int(s.adr), int(s.adr) + int(s.dim))

    pp, com, rp = sensor("soyuz_port_pos"), sensor("iss_com_pos"), sensor("soyuz_port_rel")
    mass = 7000.0
    fuel = {"approach": 0.0, "hold": 0.0}
    t_cap, min_out, compute = None, np.inf, 0.0
    while data.time < duration - 1e-9:
        tic = time.perf_counter()
        ctrl = control(data, data.time)
        compute += time.perf_counter() - tic
        control.plan.pop("new", None)
        mode = control.plan["mode"]
        if mode == "hold" and t_cap is None:
            t_cap = data.time
        fuel[mode] += np.linalg.norm(ctrl[0:3]) * ca.SIM_TIMESTEP / mass
        data.ctrl[:] = ctrl
        mjo_step(model, data)
        sd = np.asarray(data.sensordata)
        min_out = min(min_out, np.linalg.norm(sd[pp] - sd[com]) - solver.keep_out_radius)
    err = np.linalg.norm(np.asarray(data.sensordata)[rp] - solver.x_goal[0:3])
    return dict(t_cap=t_cap, fuel_approach=fuel["approach"], fuel_hold=fuel["hold"],
                min_out=min_out, err=err, compute=compute, duration=duration)


def compare():
    rows = []
    for name, make in (("MPPI alone", ca.make_controller), ("FMT* + MPPI", make_controller)):
        print(f"running {name} ...", flush=True)
        rows.append((name, run_headless(make)))
    print(f"\n{'':14s}{'capture':>10s}{'approach dv':>14s}{'hold dv':>10s}"
          f"{'min outside':>13s}{'final err':>11s}{'compute':>10s}")
    for name, r in rows:
        cap = f"{r['t_cap']:.0f} s" if r["t_cap"] is not None else "never"
        print(f"{name:14s}{cap:>10s}{r['fuel_approach']:>11.3f} m/s{r['fuel_hold']:>7.3f} m/s"
              f"{r['min_out']:>11.2f} m{r['err']:>9.3f} m{r['compute'] / r['duration']:>8.2f}x")
    print("compute = wall time per simulated second (controller only)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true", help="headless: MPPI alone vs FMT* + MPPI")
    args = ap.parse_args()
    if args.compare:
        compare()
        return

    from viewer import MjOrbitViewer

    r_eci, v_eci = ca.circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)
    model = ca.compile_model(ca.SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    ca.set_tumble(model, data)
    solver, control = make_controller(model, data, orbit)

    viewer = MjOrbitViewer(model, data, port=8080, show_earth=True, show_axes=True,
                           track_body="iss_main", camera_distance=50000.0, render_frame="eci")
    viewer.set_local_scene_scale(250.0)
    horizon = ca.HorizonViz(viewer, solver, ca.HORIZON_SAMPLES)

    def action_fn(data, sim_time: float) -> np.ndarray:
        ctrl = control(data, sim_time)
        if control.plan.pop("new", False):
            mode = control.plan["mode"]
            horizon.update(data, mode)
            guide = control.guide
            if mode == "approach" and guide.tree is not None:  # FMT* path, orange
                pts = horizon._to_render(guide.path_world(data))
                horizon._set("fmt", lambda: horizon.server.scene.add_spline_catmull_rom(
                    "/local_scene/mppi/fmt", points=pts, line_width=3.0, color=(255, 140, 0)))
            elif mode == "hold" and "fmt" in horizon._handles:
                horizon._handles.pop("fmt").remove()
        return ctrl

    print("=" * 60)
    print("Soyuz -> ISS hold point: FMT*-guided MPPI, keep-out sphere, PD attitude")
    print("=" * 60)
    print(f"Sphere:  {solver.keep_out_radius:.1f} m; "
          f"goal {-solver.x_goal[0]:.1f} m out on the axis")
    print(f"FMT*:    re-planned every {REPLAN_FMT:g} s, coasts up to {max(FMT_DURATIONS):g} s")
    print("Browser: http://localhost:8080  (Ctrl+C to stop)")
    print("=" * 60)
    viewer.run(duration=ca.DURATION, action_fn=action_fn)


if __name__ == "__main__":
    main()
