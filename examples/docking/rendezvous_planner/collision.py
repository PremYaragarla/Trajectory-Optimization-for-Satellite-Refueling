"""Collision queries on a plain MuJoCo copy of the scene.

Positions here are the chaser docking port RELATIVE to the target port, in
MuJoCo world axes (chief-centred, parallel to ECI), metres. While planning the
target stays at its XML pose and the chaser holds the docking attitude.
"""

import mujoco
import numpy as np
from config import (
    CLEARANCE,
    EDGE_RESOLUTION,
    OBSTACLE_BODY,
    ROBOT_BODY,
    ROBOT_SITE,
    TARGET_SITE,
    XML_PATH,
)


def make_collision_model(xml_path=XML_PATH):
    """MjModel/MjData with contacts on, filtered so only obstacle <-> robot
    collision-geom pairs are tested. NATIVECCD is off: it reports false
    contacts on the large ISS meshes."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    root = m.body_rootid[m.geom_bodyid]
    coll = (m.geom_contype | m.geom_conaffinity) > 0
    obstacle = coll & (root == m.body(OBSTACLE_BODY).id)
    robot = coll & (root == m.body(ROBOT_BODY).id)
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    m.geom_contype[obstacle], m.geom_conaffinity[obstacle] = 1, 2
    m.geom_contype[robot], m.geom_conaffinity[robot] = 2, 1
    return m, d


class CollisionChecker:
    """Port geometry, the docking attitude, and clearance checks."""

    def __init__(self, clearance=CLEARANCE):
        self.m, self.d = make_collision_model()
        m, d = self.m, self.d
        self.clearance = clearance
        # mj_collision finds overlaps reliably, but with a margin it misses many
        # pairs that are closer than a large clearance, so the gaps come from
        # mj_geomDistance on every pair whose bounding spheres are within reach.
        self.pa = np.repeat(np.flatnonzero(m.geom_contype == 1), np.sum(m.geom_contype == 2))
        self.pb = np.tile(np.flatnonzero(m.geom_contype == 2), np.sum(m.geom_contype == 1))
        self.reach = m.geom_rbound[self.pa] + m.geom_rbound[self.pb] + clearance

        mujoco.mj_kinematics(m, d)
        self.q_ref = d.qpos.copy()  # XML pose (the target stays here)
        tid, rid = m.site(TARGET_SITE).id, m.site(ROBOT_SITE).id
        bid = m.body(ROBOT_BODY).id
        self.target_port = d.site_xpos[tid].copy()
        R_port = d.site_xmat[tid].reshape(3, 3).copy()
        self.dock_axis = -R_port[:, 0]  # out of the target port
        self.start = d.site_xpos[rid] - self.target_port  # chaser port at the XML pose

        self.robot_qadr = int(m.jnt_qposadr[m.body(ROBOT_BODY).jntadr[0]])
        R_body = d.xmat[bid].reshape(3, 3)
        self.port_offset = R_body.T @ (d.site_xpos[rid] - d.xpos[bid])  # body frame

        # Docking attitude: chaser port frame = target port frame.
        R_site_in_body = R_body.T @ d.site_xmat[rid].reshape(3, 3)
        self.robot_R = R_port @ R_site_in_body.T  # world-from-body
        self.robot_quat = np.zeros(4)
        mujoco.mju_mat2Quat(self.robot_quat, self.robot_R.ravel())

    def to_qpos(self, r):
        """Full qpos with the chaser port at relative position r, docking attitude."""
        q = self.q_ref.copy()
        a = self.robot_qadr
        q[a : a + 3] = self.target_port + np.asarray(r, float) - self.robot_R @ self.port_offset
        q[a + 3 : a + 7] = self.robot_quat
        return q

    def min_gap(self, qpos):
        """Smallest chaser-obstacle hull gap at qpos (negative: overlapping), or
        inf if every pair is at least `clearance` apart."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        if d.ncon and d.contact.dist[: d.ncon].min() < 0:
            return float(d.contact.dist[: d.ncon].min())
        near = np.flatnonzero(
            np.linalg.norm(d.geom_xpos[self.pa] - d.geom_xpos[self.pb], axis=1) < self.reach)
        gaps = [mujoco.mj_geomDistance(m, d, self.pa[k], self.pb[k], self.clearance, None)
                for k in near]
        gap = min(gaps, default=np.inf)
        return float(gap) if gap < self.clearance else np.inf

    def is_free(self, r) -> bool:
        return self.min_gap(self.to_qpos(r)) >= self.clearance

    def edge_free(self, a, b) -> bool:
        """Every point EDGE_RESOLUTION apart along a -> b is free."""
        n = int(np.ceil(np.linalg.norm(np.subtract(b, a)) / EDGE_RESOLUTION)) + 1
        return all(self.is_free(p) for p in np.linspace(a, b, n))
