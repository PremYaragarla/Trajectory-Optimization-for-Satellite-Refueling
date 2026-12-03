"""Fuel-optimal docking with re-planning, in mjorbit (default) or plain MuJoCo.

The Ranger starts at rest at a random position 120-220 m from the Endurance.
The Endurance spins at --rpm with an optional --tumble-deg nutation. The
planner (optimal_docking.py, after Starek et al. 2016) re-solves at --replan-hz
using the Endurance's current pose.

    pixi run python examples/interstellar/run_optimal_docking.py                  # seed 0, 5.6 rpm, 0.5 deg tumble
    pixi run python examples/interstellar/run_optimal_docking.py --seed 3 --plot
    pixi run python examples/interstellar/run_optimal_docking.py --viewer
    pixi run python examples/interstellar/run_optimal_docking.py --planner casadi --viewer --replan-hz 0.5
    python run_optimal_docking.py --backend mujoco --plot      # plain MuJoCo, headless (no orbit, no viewer)
"""

from __future__ import annotations

import argparse
import re
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from docking_control import SceneInfo
from optimal_docking import OptimalDockingController

HERE = Path(__file__).resolve().parent
RPM = 2 * np.pi / 60

def make_viewer(model, data, args, track_body="endurance"):
    """mjorbit browser viewer at TRUE scale, black sky with stars.

    At scene scale 1 the 65 m Endurance is drawn 65 m wide, 400 km above the
    Earth (magnifying it 1e4x, as mjorbit's ISS example does, draws it 650 km
    wide, so it intersects the planet and looks like it is skimming it).
    """
    from viewer import MjOrbitViewer
    from viewer.earth import add_star_field

    R = float(np.linalg.norm(np.asarray(data.orbit.R_eci))) * 1000.0      # m
    viewer = MjOrbitViewer(model, data, port=args.port, show_earth=True, show_axes=False,
                           track_body=track_body, camera_distance=args.camera_distance,
                           render_frame="eci")
    viewer.set_local_scene_scale(args.scene_scale)
    srv = viewer.server
    srv.scene.set_background_image(np.zeros((2, 2, 3), dtype=np.uint8))   # space is black
    add_star_field(srv, radius=8.0 * R, count=args.stars)                  # same helper MjOrbitApp uses
    srv.initial_camera.far = 12.0 * R                                      # reach the star shell
    srv.initial_camera.near = 0.5                                          # better depth precision up close
    return viewer


def _set_body_pose(xml: str, body: str, pos, quat) -> str:
    """Rewrite a body's pos/quat (sets qpos0), skipping XML comments."""
    done = [False]

    def repl(m):
        if m.group(1) is not None or done[0]:
            return m.group(0)
        done[0] = True
        tag = re.sub(r'pos="[^"]*"', 'pos="%r %r %r"' % tuple(map(float, pos)), m.group(2))
        return re.sub(r'quat="[^"]*"', 'quat="%r %r %r %r"' % tuple(map(float, quat)), tag)

    return re.sub(rf'(<!--.*?-->)|(<body name="{body}"[^>]*?>)', repl, xml, flags=re.DOTALL)


def _compile_mjorbit(xml: str, near_dir: Path, mj_timestep: float):
    from mjorbit import MjoModel

    mjorbit = (
        '<mjorbit use_j2="true" use_drag="false" use_srp="false" '
        'use_magnetic="false" use_gravity_gradient="true">\n  </mjorbit>\n'
    )

    xml = xml.replace("</mujoco>", f"  {mjorbit}</mujoco>")

    with tempfile.NamedTemporaryFile(suffix=".xml", mode="w", delete=False, dir=near_dir) as file:
        file.write(xml)
        configured_path = Path(file.name)
    try:
        return MjoModel.from_xml_path(str(configured_path), mj_timestep=mj_timestep)
    finally:
        configured_path.unlink(missing_ok=True)


def initial_state(info: SceneInfo, rpm, tilt_deg, rng, r_range=(120.0, 220.0)):
    """Endurance CoM at the origin spinning about it; Ranger at rest at a random position."""
    qpos, qvel = (a.copy() for a in next(iter(info.keyframes.values())))   # debris states
    E, Rg = info.endurance, info.ranger
    w = rpm * RPM * np.array([np.sin(np.deg2rad(tilt_deg)), 0.0, np.cos(np.deg2rad(tilt_deg))])
    qpos[0:7] = np.r_[-E.com, 1, 0, 0, 0]
    qvel[0:6] = np.r_[np.cross(w, -E.com), w]                 # identity attitude: body w = world w
    u = rng.normal(size=3)
    u /= np.linalg.norm(u)
    com = rng.uniform(*r_range) * u
    R_R = E.port_R @ Rg.port_R.T                               # nose along the docking axis
    x, y, z, wq = Rot.from_matrix(R_R).as_quat()
    qpos[7:14] = np.r_[com - R_R @ Rg.com, wq, x, y, z]
    qvel[6:12] = 0.0
    return qpos, qvel


def summarize(ctl, t_latch, dt):
    L = ctl.log
    U = np.array(L["u_body"])
    dv = np.abs(U).sum() * dt
    ms = np.array(L["solve_ms"]) if L["solve_ms"] else np.zeros(1)
    print("-" * 72)
    print(f"latched: {'t = %.1f s' % t_latch if t_latch else 'NO'}   delta-v (L1, body axes): {dv:.2f} m/s   "
          f"max |a| per axis: {np.abs(U).max(0).round(3)} m/s^2")
    print(f"re-plans: {len(ms)}   solve time mean {ms.mean():.1f} ms, max {ms.max():.1f} ms")
    return dv


def plot(ctl, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot (pixi run python -m pip install matplotlib)")
        return
    L = ctl.log
    t = np.array(L["t"])
    P = np.array(L["p_rel"])
    U = np.array(L["u_body"])
    ph = np.array(L["phase"])
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    uu, vv = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
    R = ctl.koz_R
    ax.plot_wireframe(R * np.cos(uu) * np.sin(vv), R * np.sin(uu) * np.sin(vv), R * np.cos(vv),
                      color="0.75", lw=0.4)
    if ctl.fmt is not None and ctl.fmt.ok:
        W = ctl.fmt.samples[ctl.fmt.path]   # LVLH at plan time ~ world for these short plans
        C = ctl.frame0_C
        Ww = (C.T @ W[:, :3].T).T
        ax.plot(*Ww.T, "o--", color="tab:orange", ms=4, lw=1, label="FMT* waypoints")
    for name, col in (("TRANSFER", "tab:blue"), ("SPINUP", "tab:purple"), ("FINAL", "tab:green"),
                      ("DOCKED", "k")):
        m = ph == name
        if m.any():
            ax.plot(*P[m].T, color=col, lw=2, label=name.lower())
    ax.scatter(*P[0], color="r", s=40, label="start (at rest)")
    ax.scatter(*ctl.S, color="m", marker="x", s=60, label="staging point")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("Ranger CoM relative to Endurance CoM (world axes); sphere = KOZ")
    ax.legend(loc="upper left", fontsize=8)
    lim = np.abs(P).max() * 1.05
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)

    a1 = fig.add_subplot(3, 2, 2)
    for i, lab in enumerate("xyz"):
        a1.plot(t, U[:, i], lw=0.8, label=f"a_{lab} (body)")
    a1.axhline(ctl.a_max, color="r", ls=":", lw=1); a1.axhline(-ctl.a_max, color="r", ls=":", lw=1)
    a1.set_ylabel("accel [m/s²]"); a1.legend(fontsize=7, ncol=3); a1.set_title(title, fontsize=10)
    a2 = fig.add_subplot(3, 2, 4)
    dt = np.diff(t, prepend=t[0])
    a2.plot(t, np.cumsum(np.abs(U).sum(1) * dt), color="k")
    a2.set_ylabel("cum. Δv (L1) [m/s]")
    a3 = fig.add_subplot(3, 2, 6)
    a3.semilogy(t, np.maximum(np.array(L["sep"]), 1e-3), color="tab:green")
    a3.set_ylabel("port separation [m]"); a3.set_xlabel("time [s]")
    for a in (a1, a2, a3):
        for name, col in (("SPINUP", "tab:purple"), ("FINAL", "tab:green")):
            m = ph == name
            if m.any():
                a.axvspan(t[m][0], t[m][-1], color=col, alpha=0.08)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"plot saved: {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="interstellar_docking.xml")
    ap.add_argument("--backend", choices=["mjorbit", "mujoco"], default="mjorbit")
    ap.add_argument("--planner", choices=["lp", "casadi"], default="lp", help="receding-horizon solver")
    ap.add_argument("--rpm", type=float, default=5.6, help="Endurance spin rate")
    ap.add_argument("--tumble-deg", type=float, default=0.5, help="nutation (angle of omega off the spin axis)")
    ap.add_argument("--seed", type=int, default=0, help="random Ranger start position + FMT* samples")
    ap.add_argument("--replan-hz", type=float, default=1.0, help="re-planning (sampling) rate")
    ap.add_argument("--a-max", type=float, default=0.1, help="per-axis translational accel limit [m/s^2]")
    ap.add_argument("--duration", type=float, default=900.0)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--alt-km", type=float, default=400.0)
    ap.add_argument("--plot", action="store_true", help="save a trajectory/controls figure")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--camera-distance", type=float, default=None, help="viewer camera distance [m]; default auto-frames")
    ap.add_argument("--scene-scale", type=float, default=1.0, help="viewer magnification of the ships (1 = true scale)")
    ap.add_argument("--stars", type=int, default=4000, help="number of background stars")
    ap.add_argument("--track", choices=["endurance", "ranger"], default="endurance", help="body the camera follows")
    args = ap.parse_args()

    scene = (HERE / args.scene).resolve()
    info = SceneInfo.from_xml(scene)
    rng = np.random.default_rng(args.seed)
    qpos0, qvel0 = initial_state(info, args.rpm, args.tumble_deg, rng)
    if args.planner == "casadi":
        from casadi_controller import CasadiDockingController as Controller
    else:
        Controller = OptimalDockingController
    ctl = Controller(info, a_max=args.a_max, replan_hz=args.replan_hz, seed=args.seed,
                     hold_docked=args.viewer)
    d0 = np.linalg.norm(qpos0[7:10] - qpos0[0:3])
    print(f"scene={scene.name}  backend={args.backend}  planner={args.planner}  rpm={args.rpm}  tumble={args.tumble_deg} deg  "
          f"seed={args.seed}  start range ~{d0:.0f} m  replan {args.replan_hz} Hz  a_max {ctl.a_max} m/s^2")
    t_latch = None
    t_wall = time.time()

    if args.backend == "mujoco":
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(scene))
        m.opt.timestep = args.dt
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:] = qpos0, qvel0
        mujoco.mj_forward(m, d)
        ctl.frame0_C = np.eye(3)

        while d.time < args.duration and (t_latch is None or d.time < t_latch + 10):
            u, s = ctl(d.qpos, d.qvel, d.time)
            d.ctrl[:] = u
            if t_latch is None and ctl.phase == ctl.DOCKED:
                d.eq_active[0] = 1                    # plain MuJoCo can switch the weld on directly
                t_latch = d.time
                d.ctrl[:] = 0
            mujoco.mj_step(m, d)
    else:
        from mjorbit import OrbitInit, mjo_forward, mjo_get_state, mjo_set_state, mjo_step
        from mjorbit.constants import GM_EARTH, R_EARTH
        from optimal_docking import Frame

        xml_text = scene.read_text()
        model = _compile_mjorbit(xml_text, scene.parent, args.dt)
        r = R_EARTH + args.alt_km
        data = model.make_data(orbit=OrbitInit(R_eci=[r, 0, 0], V_eci=[0, np.sqrt(GM_EARTH / r), 0]))
        np.copyto(data.qpos, qpos0)
        np.copyto(data.qvel, qvel0)
        mjo_forward(model, data)
        orbit = lambda dd: (np.asarray(dd.orbit.R_eci), np.asarray(dd.orbit.V_eci))
        ctl.frame0_C = Frame(*orbit(data)).C

        if args.viewer:
            def action(dd, t):
                return ctl(np.asarray(dd.qpos), np.asarray(dd.qvel), float(t), orbit(dd))[0]

            viewer = make_viewer(model, data, args, track_body=args.track)
            print(f"Browser: http://localhost:{args.port}  (Ctrl+C to stop)")
            viewer.run(duration=args.duration, action_fn=action)
        else:
            while data.time < args.duration and (t_latch is None or data.time < t_latch + 10):
                u, s = ctl(np.asarray(data.qpos), np.asarray(data.qvel), float(data.time), orbit(data))
                np.copyto(data.ctrl, u if t_latch is None else np.zeros(6))
                mjo_step(model, data)
                if t_latch is None and ctl.phase == ctl.DOCKED:
                    # CPU backend: compile the welded twin and transfer the packed state
                    q = np.asarray(data.qpos)
                    twin = xml_text.replace('active="false"', 'active="true"')
                    twin = _set_body_pose(twin, "endurance", q[0:3], q[3:7])
                    twin = _set_body_pose(twin, "ranger", q[7:10], q[10:14])
                    tm = _compile_mjorbit(twin, scene.parent, args.dt)
                    state = mjo_get_state(model, data)
                    td = tm.make_data(orbit=OrbitInit(R_eci=orbit(data)[0], V_eci=orbit(data)[1]))
                    mjo_set_state(tm, td, state)
                    mjo_forward(tm, td)
                    model, data, t_latch = tm, td, float(data.time)

    summarize(ctl, t_latch, args.dt)
    print(f"wall time {time.time() - t_wall:.0f} s")
    if args.plot:
        out = HERE / f"optimal_docking_seed{args.seed}_{args.backend}_{args.planner}.png"
        plot(ctl, out, f"{args.rpm} rpm, tumble {args.tumble_deg}°, seed {args.seed}, "
                       f"replan {args.replan_hz} Hz, |a| ≤ {ctl.a_max} m/s²")


if __name__ == "__main__":
    main()
