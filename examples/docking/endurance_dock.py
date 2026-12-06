"""Soyuz docks with the Endurance, which rolls 1 deg/s about its docking axis (mjorbit).

  0. setup     Soyuz chaser and Endurance target on a 400 km orbit; the target
               rolls about its docking axis (its centre of mass is on that axis,
               so the port stays put)
  1. warm start  FMT* (endurance_fmt.py) from the chaser to the meet point,
               MEET m out on the docking axis, at rest, outside the keep-out
               spheres around both craft (endurance_scene.py)
  2. approach  IPOPT (endurance_ipopt.py, "keepout" mode) re-solves every
               REPLAN s, warm-started by FMT* and then by its last plan, to
               reach the meet point. The chaser holds a fixed attitude.
  3. final     at the meet point: the reaction wheels start the same 1 deg/s
               roll as the target, and IPOPT ("tube" mode) flies straight in,
               inside a TUBE m tube around the docking axis, ending at the
               port at DOCK_SPEED.
  4. docked    when the ports meet within the latch envelope.

Between solves the chaser follows the latest plan: planned thrust + PD on the
planned state. Run from the repository root:

    pixi run python examples/docking/endurance_dock.py                    # summary
    pixi run python examples/docking/endurance_dock.py --start 60 -70 10  # other spawn
    pixi run python examples/docking/endurance_dock.py --plot     # + endurance_dock.png
    pixi run python examples/docking/endurance_dock.py --viewer   # 3D, http://localhost:8080
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

from mjorbit import OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import GM_EARTH, R_EARTH
from endurance_fmt import FMT
from endurance_ipopt import N, Solver, gravity_gradient
from endurance_scene import MASS, THRUST_MAX, TORQUE_MAX, Scene, orbit_model

SIM_DT = 0.01  # s
SPIN = 1.0  # deg/s, target roll rate
MEET = 30.0  # m, meet point distance from the target port, on the docking axis
#   (30, not 20: the Endurance keep-out sphere, R = 34.5 m around the 64 m ring,
#    plus the Soyuz sphere and SAFETY reaches 25.3 m out from the port)
SAFETY = 2.0  # m, extra margin on the keep-out spheres
REPLAN, LAST_REPLAN = 10.0, 20.0  # s between solves; no new solve with less time left
FINAL_TIME = 300.0  # s, meet point -> port
TUBE = 1.0  # m, tube radius around the docking axis (final approach)
DOCK_SPEED = 0.05  # m/s, closing speed at contact
ATT_WN = 0.1  # rad/s, attitude loop bandwidth (reaction wheels)
LATCH = dict(sep=0.15, att=10.0, vel=0.2, rate=0.1)  # m, deg, m/s, rad/s
U_MAX = THRUST_MAX / np.sqrt(3)  # N per world axis in IPOPT, fits the body box at any attitude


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


def follow(plan, tau, x, goal, wn=0.2, zeta=1.0):
    """World thrust tau s into `plan`: planned thrust + PD on the planned state.
    After the plan ends: PD onto goal = (p, v)."""
    t, dt = plan["t"], plan["t"][1] - plan["t"][0]
    if tau >= t[-1]:
        u, (p, v) = np.zeros(3), goal
    else:
        k = min(int(tau // dt), len(plan["u"]) - 1)
        s, u = tau - t[k], plan["u"][k]
        a = plan["G"][k] @ plan["x"][k, :3] + u / MASS
        p = plan["x"][k, :3] + plan["x"][k, 3:] * s + 0.5 * a * s**2
        v = plan["x"][k, 3:] + a * s
    return u + MASS * (wn**2 * (p - x[:3]) + 2 * zeta * wn * (v - x[3:]))


class Mission:
    def __init__(self, start, spin_deg_s=SPIN):
        # --- 0. setup -------------------------------------------------------------
        self.spin = spin_deg_s
        self.sc = sc = Scene()
        self.r_eci, self.v_eci = circular_orbit()
        self.model = orbit_model(SIM_DT)
        self.data = d = self.model.make_data(orbit=OrbitInit(R_eci=self.r_eci, V_eci=self.v_eci))
        port_local = sc.m.body_pos[sc.m.body("chaser_port").id]
        self.R0 = sc.R_port  # docked chaser attitude (its port frame = the target port frame)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.R0.ravel())
        d.qpos[sc.c_qpos:sc.c_qpos + 3] = np.asarray(start) - self.R0 @ port_local
        d.qpos[sc.c_qpos + 3:sc.c_qpos + 7] = q
        d.qvel[:] = 0.0
        w = np.radians(spin_deg_s) * sc.axis  # target roll, about the axis through its CoM
        origin = sc.d.xpos[sc.target_id]  # target body origin
        R_t = sc.d.xmat[sc.target_id].reshape(3, 3)  # freejoint: linear vel in world, angular in body frame
        d.qvel[sc.t_dof:sc.t_dof + 6] = np.r_[np.cross(w, origin - sc.com), R_t.T @ w]
        mjo_forward(self.model, d)

        # Keep-out: |p + c - c_t| >= R_keep for the chaser port p.
        self.c = self.R0 @ sc.c_body
        self.R_keep = sc.R_t + sc.R_c + SAFETY
        self.meet = sc.port + MEET * sc.axis

        # --- 1. FMT* warm start --------------------------------------------------
        free = lambda P: np.linalg.norm(P + self.c - sc.c_t, axis=1) >= self.R_keep  # noqa: E731
        G0 = gravity_gradient(self.r_eci, self.v_eci, [0.0])[0]
        self.fmt = FMT(G0, free).plan(np.r_[start, 0, 0, 0], np.r_[self.meet, 0, 0, 0], sc.c_t)
        self.T1 = self.fmt["duration"]

        self.solvers = dict(approach=Solver(MASS, U_MAX, "keepout"), final=Solver(MASS, U_MAX, "tube"))
        self.phase, self.docked = "approach", False
        self.plan, self.plan_time, self.last_try = None, 0.0, -np.inf
        self.t_meet = self.t_docked = None
        self.solves, self.min_keepout = [], np.inf

    # --- IPOPT, re-solved every REPLAN s -------------------------------------------
    def replan(self, t, x, pt, vt, axis):
        t_end = self.T1 if self.phase == "approach" else self.t_meet + FINAL_TIME
        T = t_end - t
        if T <= LAST_REPLAN or t - self.last_try < REPLAN - 1e-9:
            return
        self.last_try = t
        dt = T / N
        node_t = t + dt * np.arange(N + 1)
        G = gravity_gradient(self.r_eci, self.v_eci, node_t[:-1] + dt / 2)
        same = self.plan is not None and self.plan["phase"] == self.phase
        if same:  # warm start: the last plan, shifted to now
            xg = interp(node_t, self.plan["t"] + self.plan_time, self.plan["x"])
            ug = interp(node_t[:-1] + dt / 2, self.plan["t"][:-1] + self.plan_time + self.plan["t"][1] / 2,
                        self.plan["u"])
        elif self.phase == "approach":  # warm start: FMT*, its impulses spread over one interval
            xg = interp(node_t, self.fmt["t"], self.fmt["x"])
            ug = np.zeros((N, 3))
            for ti, dv in self.fmt["impulses"]:
                k = min(int((ti - t) // dt), N - 1)
                if k >= 0:
                    ug[k] += MASS * dv / dt
        else:  # warm start: straight line to the port
            s = np.linspace(0, 1, N + 1)[:, None]
            xg = np.hstack([x[:3] + s * (pt - x[:3]), np.tile((pt - x[:3]) / T, (N + 1, 1))])
            ug = np.zeros((N, 3))
        xg[0] = x
        if self.phase == "approach":
            xf = np.r_[self.meet, 0, 0, 0]
            a, b, r = self.c, self.sc.c_t, self.R_keep
        else:
            xf = np.r_[pt, vt - DOCK_SPEED * axis]
            a, b, r = pt, axis, TUBE
        sol = self.solvers[self.phase].solve(x, xf, T, G, a, b, r, (xg, ug))
        self.solves.append(dict(t=t, phase=self.phase, success=sol["success"], fuel=sol["fuel"],
                                solve_time=sol["solve_time"]))
        if sol["success"] or not same:
            self.plan, self.plan_time = dict(sol, phase=self.phase), t

    # --- controller, called every simulation step ----------------------------------
    def __call__(self, t):
        sc, d = self.sc, self.data
        (p, v, Rc, wc), (pt, vt, Rt, wt) = sc.ports(d.qpos, d.qvel)
        x, axis = np.r_[p, v], -Rt[:, 0]
        sep, rate = np.linalg.norm(p - pt), np.linalg.norm(wc - wt)
        att = np.degrees(np.linalg.norm(att_error(Rt, Rc)))

        if self.phase == "approach":
            self.min_keepout = min(self.min_keepout, np.linalg.norm(p + Rc @ sc.c_body - sc.c_t) - sc.R_t - sc.R_c)
            if t >= self.T1 and np.linalg.norm(p - self.meet) < 1.0 and np.linalg.norm(v - vt) < 0.05:
                self.phase, self.t_meet = "final", t  # 3. start the roll and the final approach
        elif not self.docked and sep <= LATCH["sep"] and att <= LATCH["att"] \
                and np.linalg.norm(v - vt) <= LATCH["vel"] and rate <= LATCH["rate"]:
            self.docked, self.t_docked = True, t
            self.latch = dict(sep=sep, att=att, vel=np.linalg.norm(v - vt), rate=rate)

        if self.docked:  # hold the ports together
            F = MASS * (0.04 * (pt - p) + 0.4 * (vt - v))
        else:
            self.replan(t, x, pt, vt, axis)
            goal = (self.meet, np.zeros(3)) if self.phase == "approach" else (pt, vt)
            F = follow(self.plan, t - self.plan_time, x, goal)

        # Attitude: fixed docked attitude on the approach, then roll with the target port.
        R_ref, w_ref = (self.R0, np.zeros(3)) if self.phase == "approach" else (Rt, wt)
        e = att_error(R_ref, Rc)
        tau = -sc.J @ (ATT_WN**2 * (Rc.T @ e) + 2 * ATT_WN * (Rc.T @ (wc - w_ref)))
        self.last = dict(p=p, pt=pt, F=F, sep=sep, att=att, vrel=v - vt, wt=wt, axis=axis)
        return np.r_[np.clip(Rc.T @ F, -THRUST_MAX, THRUST_MAX), np.clip(tau, -TORQUE_MAX, TORQUE_MAX)]


def run(ms, log=None):
    """Fly the mission in mjorbit; returns the fuel used (delta-v, m/s).
    If log is a dict, it is filled every 1 s for plot()."""
    fuel, t_stop = 0.0, ms.T1 + FINAL_TIME + 300.0
    while ms.data.time < t_stop:
        ctrl = ms(ms.data.time)
        ms.data.ctrl[:] = ctrl
        mjo_step(ms.model, ms.data)
        fuel += np.abs(ctrl[:3]).sum() * SIM_DT / MASS
        if log is not None and round(ms.data.time / SIM_DT) % 100 == 0:
            L = ms.last
            gap = np.linalg.norm(L["p"] + ms.c - ms.sc.c_t) - ms.R_keep + SAFETY
            for k, val in (("t", ms.data.time), ("p", L["p"]), ("sep", L["sep"]), ("gap", gap),
                           ("F", np.linalg.norm(L["F"])), ("fuel", fuel)):
                log.setdefault(k, []).append(val)
        if ms.docked:
            t_stop = min(t_stop, ms.t_docked + 30.0)
    return fuel


def summary(ms, fuel):
    f = ms.fmt
    print("=" * 72)
    print(f"Soyuz -> Endurance rolling at {ms.spin} deg/s (mjorbit)")
    print("=" * 72)
    print(f"keep-out         target sphere {ms.sc.R_t:.2f} m, chaser sphere {ms.sc.R_c:.2f} m, margin {SAFETY} m")
    print(f"FMT* warm start  {f['hops']} hops, {f['duration']:.0f} s, {f['fuel']:.3f} m/s, planned in {f['plan_time']:.2f} s")
    for name in ("approach", "final"):
        s = [x for x in ms.solves if x["phase"] == name]
        if s:
            print(f"IPOPT {name:9s}  {len(s)} solves, {sum(x['success'] for x in s)} converged, "
                  f"mean {np.mean([x['solve_time'] for x in s]):.2f} s; first plan {s[0]['fuel']:.3f} m/s")
    print(f"keep-out kept    closest sphere gap on the approach {ms.min_keepout:.2f} m")
    if ms.t_meet is not None:
        print(f"meet point       reached t = {ms.t_meet:.0f} s")
    if ms.docked:
        L = ms.latch
        print(f"DOCKED           t = {ms.t_docked:.0f} s: separation {L['sep']:.3f} m, attitude {L['att']:.2f} deg, "
              f"rel. speed {L['vel']:.3f} m/s, rate {L['rate']:.4f} rad/s")
    else:
        print(f"NOT DOCKED       separation {ms.last['sep']:.2f} m, phase {ms.phase}")
    print(f"fuel used        {fuel:.3f} m/s")
    print("=" * 72)


def plot(ms, log, path="endurance_dock.png"):
    """Top view of the path (world x-y) and the time histories."""
    import matplotlib.pyplot as plt

    L = {k: np.asarray(v) for k, v in log.items()}
    sc = ms.sc
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    a = ax[0]
    a.add_patch(plt.Circle(sc.c_t[:2], sc.R_t, color="tab:red", alpha=0.15, label="target keep-out sphere"))
    a.add_patch(plt.Circle(sc.c_t[:2], ms.R_keep, color="tab:red", fill=False, ls="--",
                           label="keep-out limit (both spheres + margin)"))
    a.plot(ms.fmt["x"][:, 0], ms.fmt["x"][:, 1], "k:", lw=1, label="FMT* warm start")
    a.plot(L["p"][:, 0], L["p"][:, 1], "tab:blue", lw=2, label="chaser port (flown)")
    a.plot(*L["p"][0, :2], "bo", label="start")
    a.plot(*ms.meet[:2], "g^", ms=9, label=f"meet point ({MEET:.0f} m out)")
    a.plot(*sc.port[:2], "rs", label="target port")
    a.set(xlabel="x (m)", ylabel="y (m)", title="Top view (world frame)", aspect="equal")
    a.legend(fontsize=8, loc="best")
    a.grid(alpha=0.3)

    a = ax[1]
    a.plot(L["t"], L["sep"], label="port separation (m)")
    t_end = ms.t_meet if ms.t_meet is not None else np.inf
    a.plot(L["t"], np.where(L["t"] <= t_end, L["gap"], np.nan), label="keep-out sphere gap, approach (m)")
    a.plot(L["t"], L["F"] / 10, label="thrust / 10 (N)")
    a.plot(L["t"], 100 * L["fuel"], label="fuel x 100 (m/s)")
    if ms.t_meet is not None:
        a.axvline(ms.t_meet, color="g", ls="--", lw=1, label="meet point: start roll + tube")
    if ms.docked:
        a.axvline(ms.t_docked, color="r", ls="--", lw=1, label="docked")
    a.set(xlabel="time (s)", title=f"Target rolling at {ms.spin} deg/s", ylim=(-5, None))
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def view(ms, speed=25.0):
    """Live 3D view in the browser (mjorbit viewer). Speed buttons in the panel."""
    from viewer import MjOrbitViewer
    from viewer.viewer import _SPEED_OPTIONS

    v = MjOrbitViewer(ms.model, ms.data, port=8080, show_earth=True, show_axes=True,
                      track_body="target", camera_distance=50000.0, render_frame="eci")
    v.set_local_scene_scale(250.0)
    v._speed_index = min(range(len(_SPEED_OPTIONS)), key=lambda i: abs(_SPEED_OPTIONS[i] - speed))
    v._speed = _SPEED_OPTIONS[v._speed_index]
    v._speed_md.content = v._speed_markdown()
    print("Open http://localhost:8080 in your browser (Ctrl+C here to stop). Don't press Reset.")
    said = set()

    def step(data, t):
        ctrl = ms(data.time)
        for name, when in (("meet point reached, rolling with the target", ms.t_meet), ("DOCKED", ms.t_docked)):
            if when is not None and name not in said:
                said.add(name)
                print(f"t = {when:6.0f} s  {name}", flush=True)
        return ctrl

    v.run(duration=None, action_fn=step)  # keeps running (docked) until Ctrl+C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs=3, default=(-40.0, -70.0, 5.0),
                    help="chaser port position at spawn, world frame (m)")
    ap.add_argument("--spin", type=float, default=SPIN, help="target roll rate (deg/s)")
    ap.add_argument("--plot", action="store_true", help="save endurance_dock.png")
    ap.add_argument("--viewer", action="store_true", help="live 3D view at http://localhost:8080")
    ap.add_argument("--speed", type=float, default=25.0, help="viewer start speed (x real time)")
    args = ap.parse_args()

    ms = Mission(np.asarray(args.start, float), args.spin)
    if args.viewer:
        view(ms, args.speed)
        return
    log = {} if args.plot else None
    summary(ms, run(ms, log))
    if args.plot:
        plot(ms, log)


if __name__ == "__main__":
    main()
