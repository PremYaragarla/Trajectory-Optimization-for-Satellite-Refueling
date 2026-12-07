"""What dock.py needs from a scene XML (soyuz_scene.py or endurance_scene.py).

Both scenes have a passive "target" with a "target_port" site and a Soyuz
"chaser" with a "chaser_port" site and 6 motors (3 thrusters, 3 wheels).

Collision model: one keep-out sphere per craft, sized from the mesh vertices.
The target sphere is centred on the roll axis, so it covers the target at every
roll angle. Keep-out holds when

    |p + c - c_t| >= R_t + R_c + margin

with p the chaser port, c the (fixed) offset from the chaser port to its sphere
centre, c_t / R_t the target sphere and R_c the chaser sphere radius.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
import numpy as np

from mjorbit import MjoSpec

MASS = 7000.0  # kg, Soyuz chaser
THRUST_MAX = 400.0  # N per body axis
TORQUE_MAX = 150.0  # N m per body axis
SOYUZ_MESH = (
    Path(__file__).resolve().parents[2]
    / "docking"
    / "assets"
    / "Soyuz"
    / "Soyuz_lowpoly"
    / "Soyuz_lowpoly.xml"
)


class Scene:
    """The scene in mjorbit (orbit_model) and as a plain MuJoCo copy (m, d).

    The copy is needed because MjoModel keeps its mjModel inside C++: geometry
    (mesh vertices, site poses) and site velocities (mj_objectVelocity) are read
    from this copy, set to the simulation's qpos / qvel.
    """

    def __init__(self, xml, filename, target_group):
        """xml: the scene; filename: where to write it (temp folder);
        target_group: geom group of the target's collision meshes."""
        # Written to a file so the viewer can find the meshes it references.
        self.path = Path(tempfile.gettempdir()) / filename
        if not self.path.exists() or self.path.read_text() != xml:
            self.path.write_text(xml)
        self.m = m = mujoco.MjModel.from_xml_path(str(self.path))
        self.d = d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        self.target_id, self.chaser_id = m.body("target").id, m.body("chaser").id
        self.t_site, self.c_site = m.site("target_port").id, m.site("chaser_port").id
        self.t_dof = int(m.jnt_dofadr[m.body_jntadr[self.target_id]])
        self.c_qpos = int(m.jnt_qposadr[m.body_jntadr[self.chaser_id]])
        self.J = np.diag(m.body_inertia[self.chaser_id])  # chaser, principal = body axes

        # Target port and docking axis (points out of the port, away from the target).
        self.port = d.site_xpos[self.t_site].copy()
        self.R_port = d.site_xmat[self.t_site].reshape(3, 3).copy()
        self.axis = -self.R_port[:, 0]  # port x points into the target
        self.com = d.xipos[self.target_id].copy()  # on the axis: the roll centre

        # Target keep-out sphere: centred on the docking axis, covers every vertex.
        pts = self._vertices(self.target_id, target_group)
        s = (pts - self.port) @ self.axis
        self.c_t = self.port + 0.5 * (s.min() + s.max()) * self.axis
        self.R_t = float(np.linalg.norm(pts - self.c_t, axis=1).max())
        # Chaser keep-out sphere: around its bounding-box centre. c_body is the offset
        # port -> sphere centre in the chaser body frame (constant).
        pts = self._vertices(self.chaser_id, 3)
        centre = 0.5 * (pts.min(0) + pts.max(0))
        self.R_c = float(np.linalg.norm(pts - centre, axis=1).max())
        R_c0 = d.xmat[self.chaser_id].reshape(3, 3)
        self.c_body = R_c0.T @ (centre - d.site_xpos[self.c_site])

    def orbit_model(self, timestep):
        """mjorbit model: orbital relative motion on, other perturbations off."""
        spec = MjoSpec.from_xml_path(str(self.path))
        for flag in ("use_j2", "use_drag", "use_srp", "use_magnetic", "use_gravity_gradient"):
            setattr(spec.mjorbit, flag, False)
        return spec.compile(mj_timestep=timestep)

    def _vertices(self, body, group):
        """World positions of the vertices of one craft's mesh geoms in `group`."""
        m, d, out = self.m, self.d, []
        for g in range(m.ngeom):
            if (
                m.body_rootid[m.geom_bodyid[g]] == body
                and m.geom_group[g] == group
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            ):
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def ports(self, qpos, qvel):
        """World (position, velocity, rotation, angular velocity) of the chaser port
        and of the target port, at this qpos / qvel."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        out = []
        for s in (self.c_site, self.t_site):
            vel = np.zeros(6)  # [angular, linear]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, vel, 0)
            out.append(
                (
                    d.site_xpos[s].copy(),
                    vel[3:].copy(),
                    d.site_xmat[s].reshape(3, 3).copy(),
                    vel[:3].copy(),
                )
            )
        return out
