"""Collision-only copy of a two-spacecraft scene, saved as XML, and a checker for it.

Same recipe as collision_avoidance.make_collision_model: contacts on, MuJoCo's
native CCD off (it reports false contacts on the big ISS meshes), and only the
convex hulls of the collision meshes (geom group 3) of the target and of the
chaser can touch each other; every other geom is switched off. Here the result
is written to <scene>_collision.xml, so the planner, the solver and a viewer
all use the same collision geometry. Works for any scene with two free bodies
whose collision meshes are in group 3 (as in the mjorbit Soyuz / ISS assets).

The docking ports are marked by hand in the scene (one site per spacecraft);
CollisionMesh reads them to know where the chaser has to go and in which
attitude.

Run from the repository root:

    pixi run python examples/docking/make_collision_mesh.py      # iss_explicit.xml -> iss_explicit_collision.xml
    pixi run python examples/docking/make_collision_mesh.py my_scene.xml --target t --chaser c
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
SCENE = HERE / "iss_explicit.xml"
TARGET, CHASER = "iss_main", "soyuz"  # root bodies in SCENE
TARGET_PORT, CHASER_PORT = "iss_dock_site", "soyuz_dock_site"  # port sites (manual)
TARGET_PORT_AXIS = (-1.0, 0.0, 0.0)  # out of the target port, in its site frame
COLLISION_GROUP = 3


def make_collision_xml(scene=SCENE, target=TARGET, chaser=CHASER, out=None) -> Path:
    """Write the collision-only copy of `scene` and return its path."""
    scene = Path(scene)
    out = Path(out) if out else scene.with_name(f"{scene.stem}_collision.xml")
    spec = mujoco.MjSpec.from_file(str(scene))
    spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    for g in spec.geoms:
        g.contype, g.conaffinity = 0, 0
    for name, (ctype, caff) in ((target, (1, 2)), (chaser, (2, 1))):
        for g in spec.body(name).find_all(mujoco.mjtObj.mjOBJ_GEOM):
            if g.group == COLLISION_GROUP and g.type == mujoco.mjtGeom.mjGEOM_MESH:
                g.contype, g.conaffinity = ctype, caff
    # Meshes from <attach>ed models lose their folder in to_xml(): point every
    # mesh file at its real location, then store it relative to the output file.
    files = {}
    for mesh in spec.meshes:
        f = Path(mesh.file)
        src = f if f.is_absolute() else next(scene.parent.rglob(f.name), None)
        if src is None:
            raise FileNotFoundError(f"mesh file {mesh.file} not found under {scene.parent}")
        mesh.file = str(src.resolve())
        files[mesh.file] = os.path.relpath(mesh.file, out.parent.resolve())
    xml = spec.to_xml()
    for absolute, relative in files.items():
        xml = xml.replace(f'file="{absolute}"', f'file="{relative}"')
    out.write_text(xml)
    return out


def collision_xml(scene=SCENE, target=TARGET, chaser=CHASER) -> Path:
    """The stored collision XML of `scene`, made first if it is not there yet."""
    out = Path(scene).with_name(f"{Path(scene).stem}_collision.xml")
    return out if out.exists() else make_collision_xml(scene, target, chaser, out)


class CollisionMesh:
    """Hull-vs-hull checks on the collision XML, with the chaser placed by its port.

    The target stays where the scene puts it. The chaser is always placed at
    its docked attitude (port facing the target port), so a chaser pose is just
    the position of its port.
    """

    def __init__(self, xml, target=TARGET, chaser=CHASER, target_port=TARGET_PORT,
                 chaser_port=CHASER_PORT, target_port_axis=TARGET_PORT_AXIS):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        m, d = self.m, self.d
        mujoco.mj_kinematics(m, d)
        self.qpos0 = d.qpos.copy()
        self.qadr = int(m.jnt_qposadr[m.body_jntadr[m.body(chaser).id]])
        self.vadr = int(m.jnt_dofadr[m.body_jntadr[m.body(chaser).id]])
        root = m.body(chaser).id

        def site(name):
            s = m.site(name).id
            return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()

        p_t, R_t = site(target_port)
        p_c, R_c = site(chaser_port)
        R_root = d.xmat[root].reshape(3, 3)
        self.port = p_t  # target port, world frame (m)
        self.axis_site = np.asarray(target_port_axis, float)
        self.axis = R_t @ self.axis_site  # out of the port, world
        # Chaser root pose from its port position, at the docked attitude
        # (chaser port frame = target port frame, as in the scene's dock_latch weld).
        c_off = R_root.T @ (p_c - d.xpos[root])  # port offset, chaser root frame
        self.R_port_in_root = R_port_in_root = R_root.T @ R_c
        self.R_dock = R_t @ R_port_in_root.T  # chaser root orientation when docked
        self.inertia = m.body_inertia[root].copy()  # chaser principal inertia (kg m^2)
        self.mass = float(m.body_subtreemass[root])
        self.q_dock = np.zeros(4)
        mujoco.mju_mat2Quat(self.q_dock, self.R_dock.ravel())
        self.c_off_world = self.R_dock @ c_off
        self.chaser_port_site, self.target_port_site = m.site(chaser_port).id, m.site(target_port).id
        self.coll = np.flatnonzero((m.geom_contype | m.geom_conaffinity) > 0)
        self.pairs = [(i, j) for i in self.coll[m.geom_contype[self.coll] == 1]
                      for j in self.coll[m.geom_contype[self.coll] == 2]]

    def _place(self, p_port):
        d = self.d
        d.qpos[:] = self.qpos0
        d.qpos[self.qadr:self.qadr + 3] = np.asarray(p_port) - self.c_off_world
        d.qpos[self.qadr + 3:self.qadr + 7] = self.q_dock
        mujoco.mj_kinematics(self.m, d)

    def hit(self, p_port, margin=0.0) -> bool:
        """True if the hulls are closer than `margin` (m) with the chaser port at p_port."""
        self.m.geom_margin[self.coll] = max(margin, 0.0)
        self._place(p_port)
        mujoco.mj_collision(self.m, self.d)
        return bool((self.d.contact.dist[: self.d.ncon] < margin).any())

    def clearance(self, p_port, cap=50.0) -> float:
        """Smallest hull-to-hull distance (m, capped), 0 if overlapping."""
        if self.hit(p_port):
            return 0.0
        return max(0.0, min(mujoco.mj_geomDistance(self.m, self.d, i, j, cap, None)
                            for i, j in self.pairs))

    def overlap(self, qpos) -> bool:
        """True if the hulls overlap at a full simulation qpos (same scene layout)."""
        self.m.geom_margin[self.coll] = 0.0
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return bool((self.d.contact.dist[: self.d.ncon] < 0).any())

    def ports(self, qpos, qvel):
        """World position, velocity, rotation matrix and angular velocity of
        both port sites at a simulation state: ((p, v, R, w) chaser, (...) target)."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        out = []
        for s in (self.chaser_port_site, self.target_port_site):
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, vel, 0)
            out.append((d.site_xpos[s].copy(), vel[3:].copy(),
                        d.site_xmat[s].reshape(3, 3).copy(), vel[:3].copy()))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", default=str(SCENE))
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--chaser", default=CHASER)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = make_collision_xml(args.scene, args.target, args.chaser, args.out)
    cm = CollisionMesh(out, args.target, args.chaser)
    print(f"wrote {out}")
    print(f"collision geoms: {len(cm.coll)} ({len(cm.pairs)} target-chaser pairs)")
    print(f"target port {np.round(cm.port, 3)} m, approach axis {np.round(cm.axis, 3)}")


if __name__ == "__main__":
    main()
