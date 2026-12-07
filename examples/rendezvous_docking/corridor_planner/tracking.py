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
    OBSTACLE_BODY,
    ORBIT_ALT_KM,
    ORBIT_INC_DEG,
    ROBOT_BODY,
    ROBOT_SITE,
    SIM_TIMESTEP,
    TARGET_SITE,
    TARGET_SPIN_DEG_S,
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


def make_sim(timestep=SIM_TIMESTEP, spin_deg_s=TARGET_SPIN_DEG_S):
    """mjorbit model + data with J2, drag, SRP and magnetic perturbations on, the
    target spinning at spin_deg_s (its body frame)."""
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
    m = mujoco.MjModel.from_xml_path(str(XML_PATH))  # same joint order, for the names
    dof = int(model.jnt_dofadr[m.body(OBSTACLE_BODY).jntadr[0]])
    data.qvel[dof + 3 : dof + 6] = np.deg2rad(spin_deg_s)  # free joint: body-frame rate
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
    """action_fn(data, t) -> ctrl. The plan is in the target frame F (target_frame.py);
    F is taken from the target's MEASURED pose and rate, so the chaser follows
    the plan relative to the target even if its spin differs from the prediction.
    Translation: planned thrust + PD on the planned state, in F, turned to the
    chaser's body axes; after the plan ends, PD on the hold point plus the thrust
    that holds it still in F. Attitude: PD to the docking attitude turning with
    the target, at the target's rate."""

    def __init__(self, plan, checker, motion):
        self.plan, self.R_dock, self.c = plan, checker.robot_R, motion.c
        self.m = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.d = mujoco.MjData(self.m)
        self.rid, self.tid = self.m.site(ROBOT_SITE).id, self.m.site(TARGET_SITE).id
        self.bid = self.m.body(ROBOT_BODY).id
        self.tbid = self.m.body(OBSTACLE_BODY).id
        self.dof = int(self.m.jnt_dofadr[self.m.body(ROBOT_BODY).jntadr[0]])
        mujoco.mj_kinematics(self.m, self.d)  # XML pose = the target at t = 0
        self.Rt0 = self.d.xmat[self.tbid].reshape(3, 3).copy()
        self.com0 = self.d.xipos[self.tbid].copy()
        self.R_rel, self.com = np.eye(3), self.com0.copy()  # latest F (for the viewer)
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
        # Target frame F from the measured target pose: world = R_rel @ F.
        R_rel = d.xmat[self.tbid].reshape(3, 3) @ self.Rt0.T
        self.R_rel, self.com = R_rel, d.xipos[self.tbid].copy()
        w_t = vel[1, 0:3]  # target angular velocity, world
        w_F = R_rel.T @ w_t
        r = R_rel.T @ (d.site_xpos[self.rid] - d.site_xpos[self.tid])
        v = R_rel.T @ (vel[0, 3:6] - vel[1, 3:6]) - np.cross(w_F, r)  # rate seen in F
        R = d.xmat[self.bid].reshape(3, 3)
        q_ref = np.zeros(4)
        mujoco.mju_mat2Quat(q_ref, (R_rel @ self.R_dock).ravel())
        e_att = attitude_error(d.xquat[self.bid].copy(), q_ref)
        w = d.qvel[self.dof + 3 : self.dof + 6]  # free joint: body-frame rate
        w_ref = R.T @ w_t  # turn with the target

        tf, xf = plan["t_fine"], plan["x_fine"]  # dense reference (curves in F)
        x_ref = np.array([np.interp(t, tf, xf[:, i]) for i in range(6)])
        if t < plan["t"][-1]:
            k = min(int(t / (plan["t"][1] - plan["t"][0])), len(plan["u"]) - 1)
            u_ff = plan["u"][k]
        else:  # hold still in F: cancel gravity gradient and centrifugal terms
            R_eci = np.asarray(data.orbit.R_eci, float)
            rhat = R_rel.T @ (R_eci / np.linalg.norm(R_eci))
            n2 = GM_EARTH / np.linalg.norm(R_eci) ** 3
            Om = np.array([[0, -w_F[2], w_F[1]], [w_F[2], 0, -w_F[0]], [-w_F[1], w_F[0], 0]])
            M = n2 * (3 * np.outer(rhat, rhat) - np.eye(3)) - Om @ Om
            u_ff = -MASS * M @ (x_ref[0:3] + self.c)
        F = u_ff + MASS * (WN**2 * (x_ref[0:3] - r) + 2 * ZETA * WN * (x_ref[3:6] - v))
        F_body = np.clip(R.T @ R_rel @ F, -THRUST_MAX, THRUST_MAX)
        tau = -INERTIA @ (ATT_WN**2 * e_att + 2 * ATT_WN * (w - w_ref)) + np.cross(w, INERTIA @ w)
        tau = np.clip(tau, -TORQUE_MAX, TORQUE_MAX)

        att = np.degrees(np.linalg.norm(e_att))
        for key, val in zip(self.log, (t, r, v, x_ref[0:3], F_body, att)):
            self.log[key].append(val)
        return np.r_[F_body, tau]


def fly(checker, plan, motion):
    """Fly the plan headless, then hold for FLY_HOLD s. Checks the ACTUAL poses
    (real chaser attitude, real target rotation) against each other's hulls every
    COLLISION_EVERY steps. Positions in the log are in F."""
    model, data = make_sim(spin_deg_s=np.degrees(motion.spin_body))
    tracker = PlanTracker(plan, checker, motion)
    gaps, step, tic = [], 0, time.perf_counter()
    while data.time < plan["t"][-1] + FLY_HOLD:
        data.ctrl[:] = tracker(data, data.time)
        mjo_step(model, data)
        step += 1
        if step % COLLISION_EVERY == 0:
            gaps.append(checker.min_gap(np.asarray(data.qpos)))
    lg = {k: np.asarray(v) for k, v in tracker.log.items()}
    gaps = np.array(gaps)
    lg["gap"] = gaps
    lg["t_gap"] = COLLISION_EVERY * SIM_TIMESTEP * np.arange(1, len(gaps) + 1)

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
