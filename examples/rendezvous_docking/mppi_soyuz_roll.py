"""mppi_iss_dock.py's MPPI docking controller on the final_docking scene.

The scene (mppi_soyuz_roll.xml) is final_docking's: two Soyuz on a 400 km orbit,
the target rolling SPIN deg/s about its docking axis, chaser port spawned at
(-40, -70, 5) m. The controller is mppi_iss_dock.make_controller,
unchanged: MPPI (fuel term, keep-out sphere about the target CoM) to the hold
point, hold, final approach along the axis, latch. Matched to final_docking:

  * orbit perturbations off (J2, drag, SRP, magnetic, gravity-gradient torque)
  * hold point 20 m out on the docking axis (final_docking's meet point)
  * thrust +-400/sqrt(3) N per world axis (final_docking's IPOPT box)
  * the keep-out sphere covers both hulls with >= SAFETY m to spare, the same
    margin final_docking adds to its two spheres

    pixi run python examples/rendezvous_docking/mppi_soyuz_roll.py --spin 3  # headless
    pixi run python examples/rendezvous_docking/mppi_soyuz_roll.py --viewer  # browser
    pixi run python examples/rendezvous_docking/mppi_soyuz_roll.py --compare DIR  # vs final_docking

--compare DIR runs final_docking's soyuz_roll_dock.py (DIR = its
examples/docking folder, e.g. a `git worktree` of origin/final_docking) and
this controller over SPINS and prints one table.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mppi_iss_dock as mppi
import mujoco
import numpy as np

from mjorbit import MjoSpec, OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import R_EARTH

XML = Path(__file__).with_name("mppi_soyuz_roll.xml")
SPIN = 1.0  # deg/s, target roll rate about its docking axis
SPINS = (0.0, 1.0, 3.0, 6.0, 10.0)  # --compare
MEET = 20.0  # m, hold point distance from the target port (final_docking's meet point)
SAFETY = 2.0  # m, hull-to-hull margin the keep-out sphere must leave
THRUST = 400.0 / np.sqrt(3.0)  # N per world axis
MAX_TIME = 1500.0  # s, give up after this


def compile_model(mj_timestep: float):
    spec = MjoSpec.from_xml_path(str(XML))
    for flag in ("use_j2", "use_drag", "use_srp", "use_magnetic", "use_gravity_gradient"):
        setattr(spec.mjorbit, flag, False)
    return spec.compile(mj_timestep=mj_timestep)


def hull_points(m, d, root):
    """World vertices of the collision meshes (group 3) under one root body."""
    out = []
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root or m.geom_group[g] != 3:
            continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
    return np.vstack(out)


def keep_out():
    """(radius about the target CoM, hold distance from the target port). The
    radius puts the hold point MEET m out, after checking that it covers the
    target hull + the chaser's reach from its port + SAFETY."""
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    t, c = m.body("iss_main").id, m.body("soyuz").id
    com, port = d.xipos[t], d.site_xpos[m.site("iss_dock_site").id]
    c_port = d.site_xpos[m.site("soyuz_dock_site").id]
    need = (np.linalg.norm(hull_points(m, d, t) - com, axis=1).max()
            + np.linalg.norm(hull_points(m, d, c) - c_port, axis=1).max() + SAFETY)
    radius = np.linalg.norm(port - com) + MEET
    if radius < need:
        raise ValueError(f"hold point {MEET} m out is inside the needed {need:.1f} m sphere")
    return radius, MEET, need


class HullGap:
    """Closest hull-to-hull distance (m) between two root bodies (mj_geomDistance)."""

    def __init__(self, m, a, b, cutoff=40.0):
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)  # it reports false 0s
        self.m, self.d, self.cutoff = m, mujoco.MjData(m), cutoff
        root = m.body_rootid[m.geom_bodyid]
        g3 = np.flatnonzero(m.geom_group == 3)
        self.pairs = [(i, j) for i in g3[root[g3] == a] for j in g3[root[g3] == b]]

    def __call__(self, qpos):
        m, d = self.m, self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        return min(mujoco.mj_geomDistance(m, d, i, j, self.cutoff, None) for i, j in self.pairs)


def setup(spin_deg_s):
    model, data, orbit, m = make_scene(spin_deg_s)
    radius, hold, _ = keep_out()
    _, control = mppi.make_controller(model, data, orbit, xml_path=XML, keep_out=(radius, hold),
                                    thrust_lim=THRUST, compile_fn=compile_model)
    return model, data, control, m


def make_scene(spin_deg_s):
    """(model, data, orbit, plain MjModel) with the target rolling spin_deg_s."""
    r_eci, v_eci = mppi.circular_orbit_eci(R_EARTH + 400.0, np.deg2rad(51.6))
    orbit = OrbitInit(R_eci=r_eci, V_eci=v_eci)
    model = compile_model(mppi.SIM_TIMESTEP)
    data = model.make_data(orbit=orbit)
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    t = m.body("iss_main").id
    w = np.deg2rad(spin_deg_s) * np.array([1.0, 0.0, 0.0])  # docking axis, = body x at t = 0
    dof = int(model.jnt_dofadr[m.body_jntadr[t]])
    data.qvel[dof : dof + 6] = np.r_[np.cross(w, d.xpos[t] - d.xipos[t]), w]
    mjo_forward(model, data)
    return model, data, orbit, m


def run_mppi(spin_deg_s, log=print):
    model, data, control, m = setup(spin_deg_s)
    gap = HullGap(m, m.body("iss_main").id, m.body("soyuz").id)
    min_gap, tic = np.inf, time.perf_counter()
    while data.time < MAX_TIME:
        data.ctrl[:] = control(data, data.time)
        mjo_step(model, data)
        k = round(data.time / mppi.SIM_TIMESTEP)
        if control.plan["mode"] in ("approach", "hold") and k % 100 == 0:
            min_gap = min(min_gap, gap(np.asarray(data.qpos)))
        latch = control.plan.get("latch")
        if latch is not None and data.time >= latch["t"] + 30.0:
            break
    dv = control.dv
    latch = control.plan.get("latch")
    return dict(docked=latch is not None, t=latch["t"] if latch else None, latch=latch,
                dv=dv.total, dv_l2=dv.l2, parts=dict(dv.by_mode), min_gap=min_gap,
                wall=time.perf_counter() - tic)


def run_final_docking(folder, spin_deg_s):
    """final_docking's Mission, flown with its own loop plus the same metrics."""
    sys.path.insert(0, str(folder))
    import soyuz_roll_dock as fd

    ms = fd.Mission(np.array([-40.0, -70.0, 5.0]), spin_deg_s)
    gap = HullGap(ms.sc.m, ms.sc.target_id, ms.sc.chaser_id)
    dv = dv_l2 = 0.0
    min_gap, tic = np.inf, time.perf_counter()
    t_stop = ms.T1 + fd.FINAL_TIME + 300.0
    while ms.data.time < t_stop:
        ctrl = ms(ms.data.time)
        ms.data.ctrl[:] = ctrl
        mjo_step(ms.model, ms.data)
        dv += np.abs(ctrl[:3]).sum() * fd.SIM_DT / fd.MASS  # body-axis thrusters (per-axis)
        dv_l2 += np.linalg.norm(ctrl[:3]) * fd.SIM_DT / fd.MASS  # magnitude (gimballed)
        if ms.phase == "approach" and round(ms.data.time / fd.SIM_DT) % 100 == 0:
            min_gap = min(min_gap, gap(np.asarray(ms.data.qpos)))
        if ms.docked:
            t_stop = min(t_stop, ms.t_docked + 30.0)
    latch = getattr(ms, "latch", None)
    return dict(docked=ms.docked, t=ms.t_docked, latch=latch, dv=dv, dv_l2=dv_l2,
                parts=None, min_gap=min_gap, wall=time.perf_counter() - tic)


def row(name, spin, r):
    t = f"{r['t']:.0f} s" if r["docked"] else "no"
    lat = r["latch"]
    lat = f"{lat['vel']:.3f} m/s, {lat['att']:.2f} deg" if lat else "-"
    print(f"{spin:5.1f}  {name:15s}{t:>8s}{r['dv']:>9.3f}{r['dv_l2']:>10.3f}"
          f"{r['min_gap']:>10.2f}  {lat:22s}{r['wall']:>7.0f} s", flush=True)


def compare(folder):
    folder = Path(folder).resolve()
    print(f"keep-out sphere: radius {keep_out()[0]:.1f} m (needs {keep_out()[2]:.1f} m), "
          f"hold {MEET:g} m out")
    print(" spin  controller       docked  dv (m/s) magnitude min hull   latch speed, att."
          "         wall")
    print(" deg/s                                       (m/s)    gap (m)")
    for spin in SPINS:
        row("final_docking", spin, run_final_docking(folder, spin))
        row("MPPI", spin, run_mppi(spin))
    print("dv = per-axis (|Fx|+|Fy|+|Fz|) dt / m in Soyuz body axes; magnitude = |F| dt / m "
          "(gimballed engine); min hull gap before the final approach")


def view(spin_deg_s):
    from viewer import MjOrbitViewer

    model, data, control, _ = setup(spin_deg_s)
    # No camera tracking: it shifts the camera by the tracked body's origin every
    # frame, and the target's origin is 0.24 m off its roll axis, so it circles
    # and keeps overwriting the user's camera. The target hardly translates anyway.
    viewer = MjOrbitViewer(model, data, port=8080, show_earth=True, show_axes=True,
                           track_camera=False, track_body="iss_main", camera_distance=50000.0,
                           render_frame="eci")
    viewer.set_local_scene_scale(250.0)
    horizon = mppi.HorizonViz(viewer, control.solver, mppi.HORIZON_SAMPLES)
    last = ["approach"]

    def action(data, sim_time):
        ctrl = control(data, sim_time)
        if control.plan.pop("new", False):
            horizon.update(data, control.plan["mode"], control.dv)
        if control.plan["mode"] != last[0]:
            last[0] = control.plan["mode"]
            print(f"t = {sim_time:6.1f} s  -> {last[0]:8s}  {control.dv.summary(sim_time)}",
                  flush=True)
        return ctrl

    print("Browser: http://localhost:8080  (Ctrl+C to stop)")
    viewer.run(duration=MAX_TIME, action_fn=action)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spin", type=float, default=SPIN, help="target roll rate (deg/s)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--compare", metavar="DIR", help="final_docking's examples/docking folder")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
    elif args.viewer:
        view(args.spin)
    else:
        r = run_mppi(args.spin)
        print(f"spin {args.spin} deg/s: docked {r['docked']} at {r['t']}, delta-v {r['dv']:.3f} "
              f"m/s {r['parts']}, min hull gap {r['min_gap']:.2f} m, latch {r['latch']}")


if __name__ == "__main__":
    main()
