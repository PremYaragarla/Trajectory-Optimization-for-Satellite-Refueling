"""Flying a plan in the full mjorbit simulation: tracking controller + headless run."""

import tempfile
import time
from pathlib import Path

import mujoco
import numpy as np
from config import (
    ATT_WN,
    CLEARANCE,
    COLLISION_EVERY,
    FLY_HOLD,
    HOLD_DISTANCE,
    INERTIA,
    MASS,
    ORBIT_ALT_KM,
    ORBIT_INC_DEG,
    ROBOT_BODY,
    ROBOT_SITE,
    SIM_TIMESTEP,
    TARGET_SITE,
    THRUST_MAX,
    TORQUE_MAX,
    WN,
    XML_PATH,
    ZETA,
)

from mjorbit import MjoModel, OrbitInit, mjo_forward, mjo_step
from mjorbit.constants import GM_EARTH, R_EARTH


def reference_orbit():
    """ECI position (km) and velocity (km/s) of the circular reference orbit."""
    radius, inc = R_EARTH + ORBIT_ALT_KM, np.deg2rad(ORBIT_INC_DEG)
    speed = np.sqrt(GM_EARTH / radius)
    return np.array([radius, 0.0, 0.0]), speed * np.array([0.0, np.cos(inc), np.sin(inc)])


def make_sim(timestep=SIM_TIMESTEP):
    """mjorbit model + data with J2, drag, SRP and magnetic perturbations on."""
    tag = ('<mjorbit use_j2="true" use_drag="true" use_srp="true" '
           'use_magnetic="true"></mjorbit>\n')
    xml = XML_PATH.read_text().replace("</mujoco>", tag + "</mujoco>")
    # Written next to the scene so its relative asset paths still resolve.
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=XML_PATH.parent,
                                     delete=False) as f:
        f.write(xml)
    try:
        model = MjoModel.from_xml_path(f.name, mj_timestep=timestep)
    finally:
        Path(f.name).unlink(missing_ok=True)
    r_eci, v_eci = reference_orbit()
    data = model.make_data(orbit=OrbitInit(R_eci=r_eci, V_eci=v_eci))
    mjo_forward(model, data)
    return model, data


def attitude_error(q, q_ref):
    """Rotation vector (body frame, rad) taking q_ref to q, the short way."""
    qc, qe, e = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(qc, q_ref)
    mujoco.mju_mulQuat(qe, qc, q)
    if qe[0] < 0:
        qe = -qe
    mujoco.mju_quat2Vel(e, qe, 1.0)
    return e


class PlanTracker:
    """action_fn(data, t) -> ctrl. Translation: planned thrust + PD on the planned
    state (world frame), rotated to body axes. Attitude: PD to the docking
    attitude. After the plan ends it holds the final (hold) point."""

    def __init__(self, plan, q_ref):
        self.plan, self.q_ref = plan, q_ref
        self.m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.d = mujoco.MjData(self.m)
        self.rid, self.tid = self.m.site(ROBOT_SITE).id, self.m.site(TARGET_SITE).id
        self.bid = self.m.body(ROBOT_BODY).id
        self.dof = int(self.m.jnt_dofadr[self.m.body(ROBOT_BODY).jntadr[0]])
        self.log = dict(t=[], r=[], v=[], r_ref=[], F=[], att=[])

    def __call__(self, data, t):
        m, d, plan = self.m, self.d, self.plan
        d.qpos[:], d.qvel[:] = np.asarray(data.qpos), np.asarray(data.qvel)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        vel = np.zeros((2, 6))  # [angular; linear] of each port site, world axes
        for i, sid in enumerate((self.rid, self.tid)):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel[i], 0)
        r = d.site_xpos[self.rid] - d.site_xpos[self.tid]
        v = vel[0, 3:6] - vel[1, 3:6]
        R = d.xmat[self.bid].reshape(3, 3)
        e_att = attitude_error(d.xquat[self.bid].copy(), self.q_ref)
        w = d.qvel[self.dof + 3 : self.dof + 6]  # free joint: body-frame rate

        x_ref = np.array([np.interp(t, plan["t"], plan["x"][:, i]) for i in range(6)])
        k = min(int(t / (plan["t"][1] - plan["t"][0])), len(plan["u"]) - 1)
        u_ff = plan["u"][k] if t < plan["t"][-1] else np.zeros(3)
        F = u_ff + MASS * (WN**2 * (x_ref[0:3] - r) + 2 * ZETA * WN * (x_ref[3:6] - v))
        F_body = np.clip(R.T @ F, -THRUST_MAX, THRUST_MAX)
        tau = np.clip(-INERTIA @ (ATT_WN**2 * e_att + 2 * ATT_WN * w), -TORQUE_MAX, TORQUE_MAX)

        att = np.degrees(np.linalg.norm(e_att))
        for key, val in zip(self.log, (t, r, v, x_ref[0:3], F_body, att)):
            self.log[key].append(val)
        return np.r_[F_body, tau]


def fly(checker, plan):
    """Fly the plan headless, then hold for FLY_HOLD s. Checks the ACTUAL chaser
    pose (real attitude) against the obstacle hulls every COLLISION_EVERY steps."""
    model, data = make_sim()
    tracker = PlanTracker(plan, checker.robot_quat)
    gaps, step, tic = [], 0, time.perf_counter()
    while data.time < plan["t"][-1] + FLY_HOLD:
        data.ctrl[:] = tracker(data, data.time)
        mjo_step(model, data)
        step += 1
        if step % COLLISION_EVERY == 0:
            gaps.append(checker.min_gap(np.asarray(data.qpos)))
    lg = {k: np.asarray(v) for k, v in tracker.log.items()}
    gaps = np.array(gaps)

    during = lg["t"] <= plan["t"][-1]
    err = np.linalg.norm(lg["r"] - lg["r_ref"], axis=1)[during]
    hold = HOLD_DISTANCE * checker.dock_axis
    print(f"[fly] {data.time:.0f} s simulated in {time.perf_counter() - tic:.1f} s; "
          f"tracking error max {err.max():.2f} m, mean {err.mean():.2f} m")
    print(f"[fly] end: {np.linalg.norm(lg['r'][-1] - hold):.2f} m from the hold point, "
          f"{np.linalg.norm(lg['v'][-1]) * 100:.2f} cm/s, attitude error {lg['att'][-1]:.2f} deg "
          f"(start {lg['att'][0]:.1f} deg)")
    print(f"[fly] fuel {np.abs(lg['F']).sum() * SIM_TIMESTEP / MASS:.3f} m/s "
          f"(plan {plan['fuel']:.3f}); thrust saturated "
          f"{100 * np.mean(np.abs(lg['F']) >= THRUST_MAX - 1e-9):.1f}% of the time")
    close, hit = np.isfinite(gaps), gaps < 0
    t_hit = COLLISION_EVERY * SIM_TIMESTEP * (np.argmax(hit) + 1)
    print("[fly] min gap to the ISS "
          + (f"{gaps[close].min():.2f} m" if close.any() else f"> {CLEARANCE:.0f} m")
          + (f"; OVERLAP at t = {t_hit:.1f} s" if hit.any() else "; NO overlap"))
    return lg
