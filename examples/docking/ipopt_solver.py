"""CasADi + IPOPT docking: refine the FMT* warm start, then fly it in mjorbit.

Pipeline (one command does all three):
  1. make_collision_mesh.py  collision-only XML of the scene (target + chaser hulls)
  2. fast_tree.py            FMT* path from the spawn point to a hold point on the
                             target's docking axis, around the target's hulls
  3. this file               minimum-fuel trajectory through that path to the port,
                             re-solved every REPLAN s while mjorbit flies it

Optimal control problem (direct multiple shooting, N intervals, RK4, IPOPT):
  state    x = [p, v]  chaser port, mjorbit world frame (m, m/s)
  control  u = thrust (N), world frame; u = R_dock (u+ - u-) with
           0 <= u+-, <= THRUST_MAX, i.e. the body-axis thruster box at the
           docked attitude (the attitude is held there by the reaction wheels)
  dynamics p'' = n^2 (3 rhat rhat^T - I) p + u / m   (CW, exact rhat(t))
  cost     fuel  sum dt |u+ + u-|_1 / m   (delta-v, m/s)
  s.t.     x_0 = measured state
           tube   |p_k - p_ref(t_k)| <= rho(t_k)   p_ref: FMT* path, then the
                  straight leg to the port; rho: hull clearance of p_ref minus
                  SAFETY (the meshes enter the NLP through this tube)
           cone   on the last leg, inside a CONE_DEG cone about the docking axis
           x_N    at the port, closing at DOCK_SPEED along the axis
Between solves the plan is tracked: planned thrust (feedforward) + PD on the
planned state, propagated inside each interval with the plan's own dynamics. Docked = the latch envelope of main_mppi.py (port separation, attitude
error, relative speed and spin rate all small), so both methods are judged alike.

Run from the repository root:

    pixi run python examples/docking/ipopt_solver.py                      # headless summary
    pixi run python examples/docking/ipopt_solver.py --plot               # + ipopt_docking.png
    pixi run python examples/docking/ipopt_solver.py --viewer             # http://localhost:8080
    pixi run python examples/docking/ipopt_solver.py --start 60 -80 10    # spawn the chaser port there
    pixi run python examples/docking/ipopt_solver.py --random 3           # random spawn (seed 3)
"""

from __future__ import annotations

import argparse
import time

import casadi as ca
import mujoco
import numpy as np

from collision_avoidance import circular_orbit_eci
from fast_tree import FastTree
from make_collision_mesh import SCENE, CollisionMesh, collision_xml
from mjorbit import MjoSpec, OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import R_EARTH
from straight_dock_solver import radial_directions

SIM_TIMESTEP = 0.01  # s
N = 60  # shooting intervals
REPLAN = 10.0  # s between solves
LAST_REPLAN = 20.0  # s, below this much time left just follow the last plan
THRUST_MAX, TORQUE_MAX = 400.0, 150.0  # per body axis (as in iss_explicit.xml)
HOLD = 20.0  # m, FMT* goal: hold point this far out on the docking axis
APPROACH_TIME = 200.0  # s, hold point -> port
DOCK_SPEED = 0.05  # m/s, closing speed at contact
CONE_DEG = 10.0  # deg, approach cone half-angle on the last leg
SAFETY = 3.0  # m, hull clearance kept by FMT* and by the tube
TUBE_MIN, TUBE_MAX = 0.5, 10.0  # m
ATT_WN = 0.1  # rad/s, attitude hold (reaction wheels)
# Docked: main_mppi.py's latch envelope (--latch-sep/att/vel/rate defaults).
LATCH_SEP, LATCH_ATT, LATCH_VEL, LATCH_RATE = 0.15, 10.0, 0.2, 0.1


def compile_model(timestep, xml_path=SCENE):
    """mjorbit model with the perturbations off (as straight_dock_sim.compile_model)
    and no gravity-gradient torque, so the passive target keeps its attitude
    (stands in for its own attitude control); orbital relative motion stays."""
    spec = MjoSpec.from_xml_path(str(xml_path))
    for flag in ("use_j2", "use_drag", "use_srp", "use_magnetic", "use_gravity_gradient"):
        setattr(spec.mjorbit, flag, False)
    return spec.compile(mj_timestep=timestep)


class IpoptSolver:
    """The NLP above, built once in CasADi Opti; solve() re-solves it."""

    def __init__(self, mass, R_dock, N=N, cone_deg=CONE_DEG, cone_r0=0.1):
        self.N, self.m, self.R = N, mass, np.asarray(R_dock)
        opti = ca.Opti()
        X = opti.variable(6, N + 1)
        Up, Um = opti.variable(3, N), opti.variable(3, N)
        U = ca.DM(self.R) @ (Up - Um)  # world-frame thrust
        self.p = dict(x0=opti.parameter(6), xf=opti.parameter(6), dt=opti.parameter(),
                      ref=opti.parameter(3, N + 1), rho=opti.parameter(N + 1),
                      cone=opti.parameter(N + 1), port=opti.parameter(3), axis=opti.parameter(3))
        G = [opti.parameter(3, 3) for _ in range(N)]
        p = self.p

        xs, us, gs, hs = ca.SX.sym("x", 6), ca.SX.sym("u", 3), ca.SX.sym("G", 3, 3), ca.SX.sym("h")
        f = lambda x: ca.vertcat(x[3:6], gs @ x[0:3] + us / mass)  # noqa: E731
        k1 = f(xs); k2 = f(xs + hs / 2 * k1); k3 = f(xs + hs / 2 * k2); k4 = f(xs + hs * k3)
        rk4 = ca.Function("rk4", [xs, us, gs, hs], [xs + hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4)])

        opti.subject_to(X[:, 0] == p["x0"])
        tan_c = float(np.tan(np.radians(cone_deg)))
        for k in range(N):
            opti.subject_to(X[:, k + 1] == rk4(X[:, k], U[:, k], G[k], p["dt"]))
        for k in range(1, N + 1):
            r = X[0:3, k]
            opti.subject_to(ca.sumsqr(r - p["ref"][:, k]) <= p["rho"][k] ** 2)
            s = ca.dot(p["axis"], r - p["port"])
            lat = r - p["port"] - s * p["axis"]
            opti.subject_to(p["cone"][k] * (ca.sumsqr(lat) - (tan_c * s + cone_r0) ** 2) <= 0)
            opti.subject_to(p["cone"][k] * s >= 0)
        opti.subject_to(opti.bounded(0, ca.vec(Up), THRUST_MAX))
        opti.subject_to(opti.bounded(0, ca.vec(Um), THRUST_MAX))
        opti.subject_to(X[:, N] == p["xf"])
        self.fuel = p["dt"] * ca.sum1(ca.vec(Up + Um)) / mass
        opti.minimize(self.fuel)
        opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": False,
                              "ipopt.tol": 1e-6, "ipopt.mu_strategy": "adaptive",
                              "ipopt.max_iter": 300})
        self.opti, self.X, self.Up, self.Um, self.U, self.G = opti, X, Up, Um, U, G

    def solve(self, x0, T, r_eci, v_eci, ref, rho, cone, port, axis, guess):
        """Plan T s from x0. ref (N+1, 3), rho (N+1,), cone (N+1,) 0/1 at the
        node times; guess = (x (N+1, 6), u_world (N, 3))."""
        N, o, p = self.N, self.opti, self.p
        dt = T / N
        t = dt * np.arange(N + 1)
        n, rhat = radial_directions(r_eci, v_eci, t[:-1] + dt / 2)
        G = [n**2 * (3 * np.outer(r, r) - np.eye(3)) for r in rhat]
        for k in range(N):
            o.set_value(self.G[k], G[k])
        for key, val in (("x0", x0), ("xf", np.r_[port, -DOCK_SPEED * axis]), ("dt", dt),
                         ("ref", ref.T), ("rho", rho), ("cone", cone), ("port", port), ("axis", axis)):
            o.set_value(p[key], val)
        xg, ug = guess
        ub = np.clip(ug @ self.R, -THRUST_MAX, THRUST_MAX)  # world -> body
        o.set_initial(self.X, xg.T)
        o.set_initial(self.Up, np.maximum(ub, 0).T)
        o.set_initial(self.Um, np.maximum(-ub, 0).T)
        tic = time.perf_counter()
        try:
            sol, ok = o.solve(), True
            get = sol.value
        except RuntimeError:
            ok, get = False, o.debug.value
        st = o.stats()
        return dict(t=t, x=np.asarray(get(self.X)).T, u=np.asarray(get(self.U)).T, G=G,
                    fuel=float(get(self.fuel)), success=ok, iterations=st["iter_count"],
                    solve_time=time.perf_counter() - tic)


def follow(plan, tau, x, mass, wn=0.2, zeta=1.0):
    """World thrust to follow `plan` tau s after it was made: planned thrust
    + PD on the planned state, propagated from the last node with that
    interval's thrust and gravity gradient (no straight-line shortcuts)."""
    t, dt = plan["t"], plan["t"][1] - plan["t"][0]
    k = int(np.clip(tau // dt, 0, len(plan["u"]) - 1))
    s = min(tau - t[k], dt) if tau < t[-1] else 0.0
    if tau >= t[-1]:
        k, u = len(t) - 1, np.zeros(3)
        p, v = plan["x"][-1, 0:3], plan["x"][-1, 3:6]
    else:
        u = plan["u"][k]
        a = plan["G"][k] @ plan["x"][k, 0:3] + u / mass
        p = plan["x"][k, 0:3] + plan["x"][k, 3:6] * s + 0.5 * a * s**2
        v = plan["x"][k, 3:6] + a * s
    return u + mass * (wn**2 * (p - x[0:3]) + 2 * zeta * wn * (v - x[3:6]))


class Reference:
    """FMT* path + straight leg to the port, as functions of time from t=0,
    with the tube radius from the hull clearance along it."""

    def __init__(self, cm, ft, tree, mass):
        t, xs, impulses = ft.trajectory(tree)
        self.t_hold = t[-1]
        s = np.linspace(0, 1, int(APPROACH_TIME / 5) + 1)[1:]
        leg = cm.port + np.outer(1 - s, xs[-1, 0:3] - cm.port)
        v_leg = np.tile((cm.port - xs[-1, 0:3]) / APPROACH_TIME, (len(s), 1))
        self.t = np.r_[t, self.t_hold + APPROACH_TIME * s]
        self.x = np.vstack([xs, np.hstack([leg, v_leg])])
        self.T = self.t[-1]
        clear = np.array([cm.clearance(p) for p in self.x[:, 0:3]])
        self.rho = np.clip(clear - SAFETY, TUBE_MIN, TUBE_MAX)
        self.rho[self.t > self.t_hold] = TUBE_MIN + 1.0  # the cone does the work there
        self.impulses, self.mass = impulses, mass

    def at(self, times):
        times = np.clip(times, 0, self.T)
        x = np.stack([np.interp(times, self.t, self.x[:, i]) for i in range(6)], 1)
        rho = np.interp(times, self.t, self.rho)
        return x, rho, (times > self.t_hold - 1e-6).astype(float)

    def thrust(self, times, dt):
        """FMT* impulses spread over the interval they fall in (warm start)."""
        u = np.zeros((len(times) - 1, 3))
        for ti, dv in self.impulses:
            k = np.searchsorted(times, ti, side="right") - 1
            if 0 <= k < len(u):
                u[k] += self.mass * dv / dt
        return u


class Mission:
    """Spawn, plan (FMT* + IPOPT), and the action_fn that flies it."""

    def __init__(self, start, xml=SCENE):
        self.cm = cm = CollisionMesh(collision_xml(xml))
        self.r_eci, self.v_eci = circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
        self.model = compile_model(SIM_TIMESTEP, xml)
        self.data = d = self.model.make_data(orbit=OrbitInit(R_eci=self.r_eci, V_eci=self.v_eci))
        d.qpos[cm.qadr:cm.qadr + 3] = np.asarray(start) - cm.c_off_world  # chaser port at start,
        d.qpos[cm.qadr + 3:cm.qadr + 7] = cm.q_dock  # docked attitude, at rest
        d.qvel[:] = 0.0
        mjo_forward(self.model, d)

        self.ft = FastTree(cm, self.r_eci, self.v_eci, safety=SAFETY)
        x0 = np.r_[start, np.zeros(3)]
        self.tree = self.ft.plan(x0, np.r_[cm.port + HOLD * cm.axis, np.zeros(3)])
        if not self.tree["success"]:
            raise RuntimeError("FMT* found no path; try another --start")
        self.ref = Reference(cm, self.ft, self.tree, cm.mass)
        self.solver = IpoptSolver(cm.mass, cm.R_dock)
        self.plan, self.plan_time, self.docked = None, -np.inf, False
        self.solves, self.first_plan, self.on_plan = [], None, None
        self.J = np.diag(cm.inertia)

    def state(self, data):
        (p, v, Rc, wc), (pt, vt, Rt, wt) = self.cm.ports(data.qpos, data.qvel)
        return np.r_[p, v], (p, v, Rc, wc), (pt, vt, Rt, wt)

    def replan(self, data, t, x, port, axis):
        T_left = self.ref.T - t
        if self.docked or T_left <= LAST_REPLAN or t - self.plan_time < REPLAN - 1e-9:
            return
        node_t = t + T_left / N * np.arange(N + 1)
        ref, rho, cone = self.ref.at(node_t)
        if self.plan is None:  # warm start from FMT*
            guess = (ref, self.ref.thrust(node_t, T_left / N))
        else:  # previous plan, shifted
            tg = self.plan["t"] + self.plan_time
            xg = np.stack([np.interp(node_t, tg, self.plan["x"][:, i]) for i in range(6)], 1)
            mid = 0.5 * (node_t[:-1] + node_t[1:])
            tc = 0.5 * (tg[:-1] + tg[1:])
            guess = (xg, np.stack([np.interp(mid, tc, self.plan["u"][:, i]) for i in range(3)], 1))
        guess[0][0] = x
        sol = self.solver.solve(x, T_left, data.orbit.R_eci, data.orbit.V_eci, ref[:, 0:3], rho, cone,
                                port, axis, guess)
        self.solves.append(dict(t=t, **{k: sol[k] for k in ("success", "iterations", "solve_time", "fuel")}))
        if sol["success"] or self.plan is None:
            self.plan, self.plan_time = sol, t
            self.first_plan = self.first_plan or dict(sol, t0=t)
            if self.on_plan:
                self.on_plan(sol, t)

    def __call__(self, data, t):
        x, (p, v, Rc, wc), (pt, vt, Rt, wt) = self.state(data)
        # Attitude error: chaser port frame vs target port frame (docked = equal).
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (Rt.T @ Rc).ravel())
        e = np.zeros(3)
        mujoco.mju_quat2Vel(e, q if q[0] >= 0 else -q, 1.0)
        R_root = Rc @ self.cm.R_port_in_root.T
        w_root = R_root.T @ (wc - wt)
        e_root = self.cm.R_port_in_root @ e
        sep, att = np.linalg.norm(p - pt), np.degrees(np.linalg.norm(e))
        if (not self.docked and sep <= LATCH_SEP and att <= LATCH_ATT
                and np.linalg.norm(v - vt) <= LATCH_VEL and np.linalg.norm(wc - wt) <= LATCH_RATE):
            self.docked, self.t_docked = True, t
            self.latch = dict(sep=sep, att=att, vel=np.linalg.norm(v - vt), rate=np.linalg.norm(wc - wt))
        self.replan(data, t, x, pt, Rt @ self.cm.axis_site)  # measured port and axis
        if self.docked:  # hold the ports together
            ep = np.r_[pt - p, vt - v]
            F = self.cm.mass * (0.2**2 * ep[0:3] + 2 * 0.2 * ep[3:6])
        else:
            F = follow(self.plan, t - self.plan_time, x, self.cm.mass)
        tau = -self.J @ (ATT_WN**2 * e_root + 2 * ATT_WN * w_root)
        self.last = dict(p=p, v=v, F=F, R=R_root)
        return np.r_[np.clip(R_root.T @ F, -THRUST_MAX, THRUST_MAX), np.clip(tau, -TORQUE_MAX, TORQUE_MAX)]


def run_headless(ms):
    log = dict(t=[], p=[], v=[], F=[], sep=[])
    first_overlap, min_clear, step = None, np.inf, 0
    while ms.data.time < ms.ref.T + 60.0:
        ctrl = ms(ms.data, ms.data.time)
        ms.data.ctrl[:] = ctrl
        mjo_step(ms.model, ms.data)
        step += 1
        if step % 10 == 0:
            p = ms.last["p"]
            log["t"].append(ms.data.time); log["p"].append(p); log["v"].append(ms.last["v"])
            log["F"].append(ctrl[0:3]); log["sep"].append(np.linalg.norm(p - ms.cm.port))
            if first_overlap is None and ms.cm.overlap(ms.data.qpos):
                first_overlap = (ms.data.time, log["sep"][-1])
            if step % 100 == 0 and log["sep"][-1] > 1.0:
                min_clear = min(min_clear, ms.cm.clearance(p))
        if ms.docked:
            break
    log = {k: np.asarray(val) for k, val in log.items()}
    log["first_overlap"], log["min_clear"] = first_overlap, min_clear
    return log


def summary(ms, log):
    tr, s = ms.tree, ms.solves
    tt = np.array([x["solve_time"] for x in s])
    dv = np.sum(np.abs(log["F"])) * 10 * SIM_TIMESTEP / ms.cm.mass
    print("=" * 72)
    print("FMT* + CasADi/IPOPT docking (mjorbit, iss_explicit.xml)")
    print("=" * 72)
    print(f"start port      {np.round(log['p'][0], 1)} m, {np.linalg.norm(log['p'][0] - ms.cm.port):.0f} m from the target port")
    print(f"FMT*            {len(tr['X'])} samples, {len(tr['path']) - 1} hops, {tr['duration']:.0f} s, "
          f"{tr['fuel']:.3f} m/s (impulsive), planned in {tr['plan_time']:.2f} s")
    print(f"IPOPT           first plan {ms.first_plan['fuel']:.3f} m/s; {len(s)} solves, "
          f"{sum(x['success'] for x in s)} converged; first {tt[0]:.2f} s, then mean "
          f"{tt[1:].mean():.2f} s, max {tt[1:].max():.2f} s")
    if ms.docked:
        L = ms.latch
        print(f"DOCKED          t = {ms.t_docked:.1f} s: separation {L['sep']:.3f} m, attitude {L['att']:.2f} deg, "
              f"rel. speed {L['vel']:.3f} m/s, rate {L['rate']:.4f} rad/s")
    else:
        print(f"NOT DOCKED      separation {log['sep'][-1]:.2f} m at t = {log['t'][-1]:.0f} s")
    print(f"fuel flown      {dv:.3f} m/s (sum of body-axis |thrust| dt / m)")
    print(f"hull clearance  min {log['min_clear']:.2f} m away from the port; "
          + ("no overlap" if log["first_overlap"] is None else
             f"first overlap at t = {log['first_overlap'][0]:.1f} s, port separation {log['first_overlap'][1]:.2f} m"))
    print("=" * 72)


def plot(ms, log, path="ipopt_docking.png"):
    import matplotlib.pyplot as plt

    from fast_tree import draw_top_view

    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    _, xs, _ = ms.ft.trajectory(ms.tree)
    draw_top_view(ax[0, 0], ms.cm, ms.tree, xs)
    ax[0, 0].plot(ms.ref.x[:, 0], ms.ref.x[:, 1], ":", color="tab:orange")
    fp = ms.first_plan["x"]
    ax[0, 0].plot(fp[:, 0], fp[:, 1], "--", color="gold", lw=2, label="first IPOPT plan")
    ax[0, 0].plot(log["p"][:, 0], log["p"][:, 1], color="tab:blue", lw=1.5, label="flown")
    ax[0, 0].legend(loc="lower right"); ax[0, 0].set_title("top view")
    ax[0, 1].plot(log["t"], log["sep"], label="port separation (m)")
    ax[0, 1].plot(log["t"], np.linalg.norm(log["v"], axis=1), label="speed (m/s)")
    ax[0, 1].axvline(ms.ref.t_hold, color="k", ls=":", label="reach hold point (plan)")
    ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("time (s)"); ax[0, 1].legend()
    ax[1, 0].plot(log["t"], log["F"], label=["Fx body", "Fy body", "Fz body"])
    ax[1, 0].set_ylabel("thrust (N)"); ax[1, 0].set_xlabel("time (s)"); ax[1, 0].legend()
    s = ms.solves
    ax[1, 1].bar([x["t"] for x in s], [x["solve_time"] for x in s], width=4.0,
                 color=["tab:green" if x["success"] else "tab:red" for x in s])
    ax[1, 1].axhline(REPLAN, color="k", ls="--", label="re-plan period")
    ax[1, 1].set_ylabel("IPOPT solve (s)"); ax[1, 1].set_xlabel("time (s)"); ax[1, 1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


class ViewerDrawings:
    """Lines in the mjorbit viewer: FMT* tree (grey) and path (orange), the
    docking axis (green), the current IPOPT plan (yellow), and on the chaser
    its thrust (red, 40 m = 400 N), velocity (cyan, 10 m = 0.1 m/s) and port
    direction (magenta). The tree can be hidden from the sidebar."""

    def __init__(self, viewer, ms):
        self.v, self.s, self.ms, self.h, self.next = viewer, viewer.server, ms, {}, 0.0
        X, par = ms.tree["X"], ms.tree["parent"]
        kids = np.flatnonzero(par >= 0)
        self._lines("tree", np.stack([X[par[kids], 0:3], X[kids, 0:3]], 1), (150, 150, 150), 1.0)
        show = self.s.gui.add_checkbox("Show FMT* tree", initial_value=True)
        show.on_update(lambda _: setattr(self.h["tree"], "visible", show.value))
        _, xs, _ = ms.ft.trajectory(ms.tree)
        self._spline("fmt", xs[:, 0:3], (255, 140, 0), 3.0)
        cm = ms.cm
        self._lines("axis", np.array([[cm.port, cm.port + 40 * cm.axis]]), (60, 220, 90), 2.0)
        ms.on_plan = lambda sol, t: self._spline("plan", sol["x"][:, 0:3], (255, 220, 0), 4.0)

    def _render(self, pts):  # same world -> scene mapping as collision_avoidance.HorizonViz
        rot, tr = self.v._world_transform()
        pts = np.asarray(pts, float)
        if rot is not None:
            pts = pts @ np.asarray(rot).T
        if tr is not None:
            pts = pts + tr
        return (self.v._local_scene_scale * pts).astype(np.float32)

    def _set(self, name, factory):
        old = self.h.pop(name, None)
        if old is not None:
            old.remove()
        self.h[name] = factory()

    def _lines(self, name, segs, color, width):
        pts = self._render(np.asarray(segs).reshape(-1, 3)).reshape(-1, 2, 3)
        self._set(name, lambda: self.s.scene.add_line_segments(
            f"/local_scene/dock/{name}", pts, colors=color, line_width=width))

    def _spline(self, name, pts, color, width):
        pts = self._render(pts)
        self._set(name, lambda: self.s.scene.add_spline_catmull_rom(
            f"/local_scene/dock/{name}", points=pts, line_width=width, color=color))

    def vectors(self, t):
        if t < self.next or not hasattr(self.ms, "last"):
            return
        self.next = t + 0.5
        L = self.ms.last
        p = L["p"]
        for name, vec, color in (("thrust", L["F"] / THRUST_MAX * 40.0, (255, 50, 50)),  # 40 m = 400 N
                                 ("velocity", L["v"] * 100.0, (0, 220, 255)),  # 10 m = 0.1 m/s
                                 ("nose", L["R"] @ self.ms.cm.R_port_in_root @ np.array([12.0, 0, 0]),
                                  (230, 0, 230))):
            self._lines(name, np.array([[p, p + vec]]), color, 4.0)


def random_start(cm, seed, r_min=80.0, r_max=130.0):
    rng = np.random.default_rng(seed)
    while True:
        d = rng.normal(size=3)
        d[2] *= 0.3  # keep it roughly in the orbital plane of the ISS model
        p = d / np.linalg.norm(d) * rng.uniform(r_min, r_max)
        if not cm.hit(p, 2 * SAFETY):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=float, nargs=3, default=(-20.0, -90.0, 5.0),
                    help="chaser port position at spawn, world frame (m)")
    ap.add_argument("--random", type=int, default=None, help="random spawn with this seed")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    start = np.asarray(args.start, float)
    if args.random is not None:
        start = random_start(CollisionMesh(collision_xml(SCENE)), args.random)
    ms = Mission(start)

    if args.viewer:
        from viewer import MjOrbitViewer

        viewer = MjOrbitViewer(ms.model, ms.data, port=8080, show_earth=True, show_axes=True,
                               track_body="iss_main", camera_distance=50000.0, render_frame="eci")
        viewer.set_local_scene_scale(250.0)
        draw = ViewerDrawings(viewer, ms)

        def action_fn(data, t):
            ctrl = ms(data, t)
            draw.vectors(t)
            return ctrl

        print("Browser: http://localhost:8080  (Ctrl+C to stop)")
        viewer.run(duration=ms.ref.T + 120.0, action_fn=action_fn)
        return

    log = run_headless(ms)
    summary(ms, log)
    if args.plot:
        plot(ms, log)


if __name__ == "__main__":
    main()
