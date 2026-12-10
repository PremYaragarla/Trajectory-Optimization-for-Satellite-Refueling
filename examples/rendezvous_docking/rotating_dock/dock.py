"""Soyuz docks with a rotating Soyuz: final_docking's mission planned in the target frame.

Copy of final_docking's soyuz_roll_dock.py. The pipeline is the same; what
changes is that everything is planned and tracked in the target port frame F
(target_frame.py), so the target may roll about its docking axis (--spin) or tumble
about any axis (--tumble):

  0. setup     two Soyuz on a 400 km orbit (soyuz_scene.py); the target turns
  1. warm start  FMT* (fmt.py) in F from the chaser to the meet point, MEET m
               out on the docking axis and at rest in F, outside the keep-out
               spheres (both constant in F)
  2. approach  IPOPT (solver.py, "keepout") re-solved every REPLAN s to reach
               the meet point at T1, warm-started by FMT* and then by its last
               plan. The chaser attitude follows the target port the whole
               time, so its own keep-out sphere offset is constant in F too.
  3. final     at the meet point: IPOPT ("tube") flies straight in, inside a
               TUBE m tube around the docking axis, ending at the port at
               DOCK_SPEED.
  4. docked    when the ports meet within the latch envelope.

Between solves the chaser follows the latest plan: planned thrust + PD on the
planned state, in F. Each solve re-measures the target, re-predicts its
rotation (torque-free Euler) and plans with exact per-interval steps.

Holding still in F off the spin axis costs thrust: a point d m from the CoM
needs w_perp^2 d of acceleration (w_perp: spin across the docking axis). The
summary prints it against the thrust authority.

    pixi run python examples/rendezvous_docking/rotating_dock/dock.py  # 1 deg/s roll
    pixi run python examples/rendezvous_docking/rotating_dock/dock.py --spin 10
    pixi run python examples/rendezvous_docking/rotating_dock/dock.py --tumble 1 0.5 0.5
    pixi run python examples/rendezvous_docking/rotating_dock/dock.py --viewer
    pixi run python examples/rendezvous_docking/rotating_dock/dock.py --viewer --tumble 1 0.5 0.5

The viewer draws only the two spacecraft and the sidebar readout; add --keepout
for the keep-out spheres and --guides for the plan, FMT* path, meet point and
final-approach tube.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np
import soyuz_scene
from fmt import FMT
from scene import MASS, THRUST_MAX, TORQUE_MAX
from solver import N, Solver
from target_frame import TargetFrame, discretize, relative_state

from mjorbit import OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import GM_EARTH, R_EARTH

SIM_DT = 0.01  # s
SPIN = 1.0  # deg/s, default target roll rate about the docking axis
MEET = 20.0  # m, meet point distance from the target port, on the docking axis
SAFETY = 2.0  # m, extra margin on the keep-out spheres
REPLAN, LAST_REPLAN = 10.0, 20.0  # s between solves; no new solve with less time left
FINAL_TIME = 300.0  # s, meet point -> port
TUBE = 1.0  # m, tube radius around the docking axis (final approach)
DOCK_SPEED = 0.05  # m/s, closing speed at contact
ATT_WN = 0.1  # rad/s, attitude loop bandwidth (reaction wheels)
LATCH = dict(sep=0.15, att=10.0, vel=0.2, rate=0.1)  # m, deg, m/s, rad/s
U_MAX = THRUST_MAX / np.sqrt(3)  # N per F axis in IPOPT, fits the body box at any attitude


def circular_orbit(alt_km=400.0, inc_deg=51.6):
    r = R_EARTH + alt_km
    v = np.sqrt(GM_EARTH / r)
    i = np.radians(inc_deg)
    return np.array([r, 0.0, 0.0]), v * np.array([0.0, np.cos(i), np.sin(i)])


def att_error(R_ref, R):
    """Rotation vector (rad, world frame) from R_ref to R."""
    q, e = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, (R_ref.T @ R).ravel())
    mujoco.mju_quat2Vel(e, q if q[0] >= 0 else -q, 1.0)
    return R_ref @ e


def interp(t, ts, xs):
    """Linear interpolation of the rows of xs (len(ts), k) at times t."""
    return np.stack([np.interp(t, ts, xs[:, i]) for i in range(xs.shape[1])], 1)


DENSE_STEP = 0.5  # s, spacing of the tracking reference


def dense(plan):
    """The plan stepped from each node with that interval's thrust and model
    (exact steps, ~DENSE_STEP s): the reference between nodes. final_docking
    extrapolates a parabola from the node instead, which is fine in the world
    frame but drifts in a turning frame (a coast there curves). Returns times,
    states and, per fine segment, the accelerations at its two ends (for the
    cubic interpolation in follow())."""
    t, x, u, M, W, c = plan["t"], plan["x"], plan["u"], plan["M"], plan["W"], plan["c"]
    ts, xs, acc = [np.array([t[0]])], [x[:1]], []
    for k in range(len(u)):
        n = max(1, int(np.ceil((t[k + 1] - t[k]) / DENSE_STEP)))
        h = (t[k + 1] - t[k]) / n
        Phi, Gam, g = discretize(M[k], W[k], c, h, MASS)
        step = Gam @ u[k] + g
        s, out = x[k], np.empty((n + 1, 6))
        out[0] = s
        for i in range(n):
            s = Phi @ s + step
            out[i + 1] = s
        a = (out[:, :3] + c) @ M[k].T + out[:, 3:] @ W[k].T + u[k] / MASS
        acc.append(np.stack([a[:-1], a[1:]], 1))
        ts.append(t[k] + h * np.arange(1, n + 1))
        xs.append(out[1:])
    return np.concatenate(ts), np.concatenate(xs), np.concatenate(acc)


def hermite(s, h, y0, d0, y1, d1):
    """Cubic Hermite between (y0, slope d0) and (y1, slope d1), fraction s of h."""
    s2, s3 = s * s, s * s * s
    return (
        (2 * s3 - 3 * s2 + 1) * y0
        + (s3 - 2 * s2 + s) * h * d0
        + (-2 * s3 + 3 * s2) * y1
        + (s3 - s2) * h * d1
    )


def follow(plan, tau, x, goal, wn=0.2, zeta=1.0):
    """Thrust in F tau s into `plan`: planned thrust + PD on the dense planned
    state. After the plan: PD onto goal. The reference between dense points is
    cubic (position from the velocities, velocity from the accelerations):
    linear interpolation cuts the corners of the fast curving paths a turning
    frame produces, and the PD then thrusts all the way to pull outwards."""
    t, dt = plan["t"], plan["t"][1] - plan["t"][0]
    if tau >= t[-1]:
        u, (p, v) = np.zeros(3), goal
    else:
        u = plan["u"][min(int(tau // dt), len(plan["u"]) - 1)]
        tf, xf, af = plan["t_fine"], plan["x_fine"], plan["a_fine"]
        i = min(max(int(np.searchsorted(tf, tau)), 1), len(tf) - 1)
        h = tf[i] - tf[i - 1]
        s = (tau - tf[i - 1]) / h
        x0, x1, a0, a1 = xf[i - 1], xf[i], af[i - 1, 0], af[i - 1, 1]
        p = hermite(s, h, x0[:3], x0[3:], x1[:3], x1[3:])
        v = hermite(s, h, x0[3:], a0, x1[3:], a1)
    return u + MASS * (wn**2 * (p - x[:3]) + 2 * zeta * wn * (v - x[3:]))


class Mission:
    def __init__(
        self, start, spin_deg_s=SPIN, tumble_deg_s=None, scene=None, meet=MEET, target="Soyuz"
    ):
        # --- 0. setup -------------------------------------------------------------
        # scene: scene.Scene (soyuz_scene.make(), endurance_scene.make())
        self.sc = sc = scene or soyuz_scene.make()
        self.meet, self.target = meet, target
        self.r_eci, self.v_eci = circular_orbit()
        self.model = sc.orbit_model(SIM_DT)
        self.data = d = self.model.make_data(orbit=OrbitInit(R_eci=self.r_eci, V_eci=self.v_eci))
        port_local = sc.m.body_pos[sc.m.body("chaser_port").id]
        R0 = sc.R_port  # chaser port frame = target port frame (docked attitude)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R0.ravel())
        d.qpos[sc.c_qpos : sc.c_qpos + 3] = np.asarray(start) - R0 @ port_local
        d.qpos[sc.c_qpos + 3 : sc.c_qpos + 7] = q
        d.qvel[:] = 0.0
        # Target rotation: a roll about the docking axis, or any tumble (body axes);
        # the CoM stays put. The free joint takes the angular velocity in body axes.
        R_t0 = sc.d.xmat[sc.target_id].reshape(3, 3)
        if tumble_deg_s is None:
            w = R_t0.T @ (np.radians(spin_deg_s) * sc.axis)
            self.label = f"rolling {spin_deg_s:g} deg/s about its docking axis"
        else:
            w = np.radians(np.asarray(tumble_deg_s, float))
            self.label = f"tumbling ({', '.join(f'{v:g}' for v in tumble_deg_s)}) deg/s"
        origin = sc.d.xpos[sc.target_id]
        d.qvel[sc.t_dof : sc.t_dof + 6] = np.r_[np.cross(R_t0 @ w, origin - sc.com), w]
        mjo_forward(self.model, d)
        self.w0 = w

        # Constant in F: docking axis, meet point, target sphere centre, chaser sphere offset.
        self.axis_F = sc.R_port.T @ sc.axis  # (-1, 0, 0)
        self.meet_F = meet * self.axis_F
        self.c_t_F = sc.R_port.T @ (sc.c_t - sc.port)
        self.c_F = sc.c_body  # chaser port -> its sphere centre: body = F when aligned
        self.R_keep = sc.R_t + sc.R_c + SAFETY

        # --- 1. FMT* warm start (spin frozen at t = 0) ----------------------------------
        frame = self.frame0 = TargetFrame(sc, d, self.r_eci, self.v_eci)
        M0, W0 = frame.matrices([0.0])
        x0, _ = relative_state(sc, d)

        def free(P):
            return np.linalg.norm(P + self.c_F - self.c_t_F, axis=1) >= self.R_keep

        self.fmt = FMT(M0[0], W0[0], frame.c, free).plan(
            x0, np.r_[self.meet_F, 0, 0, 0], self.c_t_F
        )
        self.T1 = self.fmt["duration"]
        self.hold_accel = float(np.linalg.norm(M0[0] @ (self.meet_F + frame.c)))  # m/s^2

        self.solvers = dict(
            approach=Solver(MASS, U_MAX, "keepout"), final=Solver(MASS, U_MAX, "tube")
        )
        self.phase, self.docked = "approach", False
        self.plan, self.plan_time, self.last_try = None, 0.0, -np.inf
        self.t_meet = self.t_docked = None
        self.solves, self.min_keepout = [], np.inf

    # --- IPOPT, re-solved every REPLAN s -------------------------------------------
    def replan(self, t, x):
        t_end = self.T1 if self.phase == "approach" else self.t_meet + FINAL_TIME
        T = t_end - t
        if T <= LAST_REPLAN or t - self.last_try < REPLAN - 1e-9:
            return
        self.last_try = t
        dt = T / N
        node_t = t + dt * np.arange(N + 1)
        frame = TargetFrame(self.sc, self.data, self.data.orbit.R_eci, self.data.orbit.V_eci)
        Ms, Ws = frame.matrices(dt * np.arange(N) + dt / 2)
        steps = [discretize(Mk, Wk, frame.c, dt, MASS) for Mk, Wk in zip(Ms, Ws)]
        same = self.plan is not None and self.plan["phase"] == self.phase
        if same:  # warm start: the last plan, shifted to now (F is target-fixed)
            xg = interp(node_t, self.plan["t"] + self.plan_time, self.plan["x"])
            ug = interp(
                node_t[:-1] + dt / 2,
                self.plan["t"][:-1] + self.plan_time + self.plan["t"][1] / 2,
                self.plan["u"],
            )
        elif self.phase == "approach":  # warm start: FMT*, its impulses spread over one interval
            xg = interp(node_t, self.fmt["t"], self.fmt["x"])
            ug = np.zeros((N, 3))
            for ti, dv in self.fmt["impulses"]:
                k = min(int((ti - t) // dt), N - 1)
                if k >= 0:
                    ug[k] += MASS * dv / dt
        else:  # warm start: straight line to the port
            s = np.linspace(0, 1, N + 1)[:, None]
            xg = np.hstack([x[:3] * (1 - s), np.tile(-x[:3] / T, (N + 1, 1))])
            ug = np.zeros((N, 3))
        xg[0] = x
        if self.phase == "approach":
            xf = np.r_[self.meet_F, 0, 0, 0]
            a, b, r = self.c_F, self.c_t_F, self.R_keep
        else:
            xf = np.r_[np.zeros(3), -DOCK_SPEED * self.axis_F]
            a, b, r = np.zeros(3), self.axis_F, TUBE
        sol = self.solvers[self.phase].solve(x, xf, T, steps, a, b, r, (xg, ug))
        self.solves.append(
            dict(
                t=t,
                phase=self.phase,
                success=sol["success"],
                fuel=sol["fuel"],
                solve_time=sol["solve_time"],
            )
        )
        if sol["success"] or not same:
            sol.update(M=Ms, W=Ws, c=frame.c, frame=frame, t0=t)
            sol["t_fine"], sol["x_fine"], sol["a_fine"] = dense(sol)
            self.plan, self.plan_time = dict(sol, phase=self.phase), t

    # --- controller, called every simulation step ----------------------------------
    def __call__(self, t):
        sc, d = self.sc, self.data
        x, s = relative_state(sc, d)
        Rt, Rc, wc, wt = s["Rt"], s["Rc"], s["wc"], s["wt"]
        sep, rate = np.linalg.norm(x[:3]), np.linalg.norm(wc - wt)
        att = np.degrees(np.linalg.norm(att_error(Rt, Rc)))
        vrel = np.linalg.norm(s["v"] - s["vt"])

        gap = np.nan
        if self.phase == "approach":
            c_t = s["pt"] + Rt @ self.c_t_F
            gap = np.linalg.norm(s["p"] + Rc @ sc.c_body - c_t) - sc.R_t - sc.R_c
            self.min_keepout = min(self.min_keepout, gap)
            if (
                t >= self.T1
                and np.linalg.norm(x[:3] - self.meet_F) < 1.0
                and np.linalg.norm(x[3:]) < 0.05
            ):
                self.phase, self.t_meet = "final", t  # 3. final approach
        elif (
            not self.docked
            and sep <= LATCH["sep"]
            and att <= LATCH["att"]
            and vrel <= LATCH["vel"]
            and rate <= LATCH["rate"]
        ):
            self.docked, self.t_docked = True, t
            self.latch = dict(sep=sep, att=att, vel=vrel, rate=rate)

        if self.docked:  # hold the ports together (world PD, as final_docking)
            F = MASS * (0.04 * (s["pt"] - s["p"]) + 0.4 * (s["vt"] - s["v"]))
        else:
            self.replan(t, x)
            goal = (
                (self.meet_F, np.zeros(3))
                if self.phase == "approach"
                else (np.zeros(3), np.zeros(3))
            )
            F = Rt @ follow(self.plan, t - self.plan_time, x, goal)

        # Attitude: follow the target port the whole time (turning with it).
        e = att_error(Rt, Rc)
        w_b = Rc.T @ wc
        tau = -sc.J @ (ATT_WN**2 * (Rc.T @ e) + 2 * ATT_WN * (Rc.T @ (wc - wt))) + np.cross(
            w_b, sc.J @ w_b
        )
        self.last = dict(
            p=s["p"],
            pt=s["pt"],
            Rt=Rt,
            Rc=Rc,
            F=F,
            sep=sep,
            att=att,
            x=x,
            gap=gap,
            vrel=vrel,
            closing=-(x[:3] @ x[3:]) / max(sep, 1e-9),
        )
        return np.concatenate(
            (np.clip(Rc.T @ F, -THRUST_MAX, THRUST_MAX), np.clip(tau, -TORQUE_MAX, TORQUE_MAX))
        )


def run(ms, log=None):
    """Fly the mission; returns (per-axis delta-v (|Fx|+|Fy|+|Fz|) dt / m in body axes,
    magnitude delta-v |F| dt / m), m/s. With a
    dict log, appends t, x (F), sep, gap, att, F (body) and dv every 10 steps."""
    dv = dv_l2 = 0.0
    step = 0
    t_stop = ms.T1 + FINAL_TIME + 300.0
    while ms.data.time < t_stop:
        ctrl = ms(ms.data.time)
        ms.data.ctrl[:] = ctrl
        mjo_step(ms.model, ms.data)
        dv += np.abs(ctrl[:3]).sum() * SIM_DT / MASS  # body-axis thrusters
        dv_l2 += np.linalg.norm(ctrl[:3]) * SIM_DT / MASS  # gimballed engine (lower bound)
        if log is not None and step % 10 == 0:
            L = ms.last
            for k, v in (
                ("t", ms.data.time),
                ("x", L["x"]),
                ("sep", L["sep"]),
                ("gap", L["gap"]),
                ("att", L["att"]),
                ("F", ctrl[:3]),
                ("dv", dv),
            ):
                log.setdefault(k, []).append(v)
        step += 1
        if ms.docked:
            t_stop = min(t_stop, ms.t_docked + 30.0)
    return dv, dv_l2


def summary(ms, dv, dv_l2, wall):
    f = ms.fmt
    print("=" * 76)
    print(f"Soyuz -> {ms.target} {ms.label} (target frame)")
    print("=" * 76)
    print(
        f"keep-out         target sphere {ms.sc.R_t:.2f} m, chaser sphere {ms.sc.R_c:.2f} m, "
        f"margin {SAFETY} m"
    )
    a_max = U_MAX / MASS
    print(
        f"meet point hold  needs {ms.hold_accel * 1e3:.2f} mm/s^2 "
        f"({100 * ms.hold_accel / a_max:.0f}% of the {a_max * 1e3:.1f} mm/s^2 per-axis authority)"
    )
    print(
        f"FMT* warm start  {f['hops']} hops, {f['duration']:.0f} s, "
        f"{f['fuel_l1']:.3f} m/s per-axis ({f['fuel']:.3f} magnitude), "
        f"planned in {f['plan_time']:.2f} s"
    )
    for name in ("approach", "final"):
        s = [x for x in ms.solves if x["phase"] == name]
        if s:
            print(
                f"IPOPT {name:9s}  {len(s)} solves, {sum(x['success'] for x in s)} converged, "
                f"mean {np.mean([x['solve_time'] for x in s]):.2f} s; "
                f"first plan {s[0]['fuel']:.3f} m/s"
            )
    print(f"keep-out kept    closest sphere gap on the approach {ms.min_keepout:.2f} m")
    if ms.t_meet is not None:
        print(f"meet point       reached t = {ms.t_meet:.0f} s")
    if ms.docked:
        L = ms.latch
        print(
            f"DOCKED           t = {ms.t_docked:.0f} s: separation {L['sep']:.3f} m, "
            f"attitude {L['att']:.2f} deg, rel. speed {L['vel']:.3f} m/s, "
            f"rate {L['rate']:.4f} rad/s"
        )
    else:
        print(f"NOT DOCKED       separation {ms.last['sep']:.2f} m, phase {ms.phase}")
    print(f"delta-v          {dv:.3f} m/s per-axis (magnitude {dv_l2:.3f} m/s), wall {wall:.0f} s")
    print("=" * 76)


def main(make_scene=soyuz_scene.make, meet=MEET, target="Soyuz", spindown=False, keepout=False):
    """keepout: whether the viewer draws the keep-out spheres by default (--keepout /
    --no-keepout override it). Off for the Soyuz demo, on for the Endurance demo."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--start",
        type=float,
        nargs=3,
        default=(-40.0, -70.0, 5.0),
        help="chaser port position at spawn, world frame (m)",
    )
    ap.add_argument("--spin", type=float, default=SPIN, help="target roll rate (deg/s)")
    ap.add_argument(
        "--tumble",
        type=float,
        nargs=3,
        metavar=("WX", "WY", "WZ"),
        help="target angular velocity, body axes (deg/s); overrides --spin",
    )
    ap.add_argument("--viewer", action="store_true", help="live 3D view at http://localhost:PORT")
    ap.add_argument("--speed", type=float, default=25.0, help="viewer start speed (x real time)")
    ap.add_argument("--port", type=int, default=8080, help="viewer port")
    ap.add_argument(
        "--guides",
        action="store_true",
        help="viewer: also draw the plan, FMT* path, meet point and tube",
    )
    ap.add_argument(
        "--keepout",
        action=argparse.BooleanOptionalAction,
        default=keepout,
        help="viewer: draw the keep-out spheres",
    )
    ap.add_argument("--plot", metavar="PNG", help="save a report figure here (headless run)")
    args = ap.parse_args()

    ms = Mission(np.asarray(args.start, float), args.spin, args.tumble, make_scene(), meet, target)
    if args.viewer:
        from dock_viewer import view

        view(ms, args.speed, args.port, spindown, args.guides, args.keepout)
        return
    tic = time.perf_counter()
    log = {} if args.plot else None
    dv, dv_l2 = run(ms, log)
    summary(ms, dv, dv_l2, time.perf_counter() - tic)
    if args.plot:
        from plots import plot_mission

        plot_mission(args.plot, ms, {k: np.asarray(v) for k, v in log.items()})


if __name__ == "__main__":
    main()
