# ruff: noqa: E501  (long lines kept as in the final_endurance original, for diffing)
"""Scene for the rotating-target docking with the Endurance (copy of final_endurance's
endurance_scene.py; same interface as soyuz_scene.py, so dock.py runs on either).

  target   passive Endurance (the Interstellar ring ship, meshes from the STL
           files in examples/docking/assets/endurance): 500 t, 64 m ring, centre
           of mass on its spin/docking axis, so it rolls about that axis
           (endurance_dock.py: --spin or --tumble). Docking port on the hub,
           12.7 m from the centre of mass, facing +x.
  chaser   Soyuz with 6 actuators: 3 thrusters (+-400 N per body axis) and
           3 reaction wheels (+-150 N m). Its centre of mass is on its port, so
           "chaser position" = "chaser port position".

Collision model: one keep-out sphere per craft, sized from the mesh vertices.
The target sphere is centred on the roll axis, so it covers the target at every
roll angle. Keep-out holds when
    |p + c - c_t| >= R_t + R_c + margin
with p the chaser port, c the (fixed) offset from the chaser port to its sphere
centre, c_t / R_t the target sphere and R_c the chaser sphere radius.

The scene is written as XML here (no separate .xml file needed); it loads the
Soyuz and Endurance meshes from examples/docking/assets.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mujoco
import numpy as np

from mjorbit import MjoSpec

HERE = Path(__file__).resolve()
ASSET = HERE.parents[2] / "docking" / "assets" / "Soyuz" / "Soyuz_lowpoly" / "Soyuz_lowpoly.xml"  # chaser mesh
ENDURANCE = HERE.parents[1] / "assets" / "endurance"  # target meshes (frame + modules STL)
MASS = 7000.0  # kg, Soyuz chaser
THRUST_MAX = 400.0  # N per body axis
TORQUE_MAX = 150.0  # N m per body axis
TARGET_MASS = 5.0e5  # kg, Endurance
TARGET_INERTIA = "1.468e8 1.558e8 2.777e8"  # kg m^2, principal; spin axis = body z
# STL frame -> centre of mass (the mesh origin is not the centre of mass).
MESH_OFFSET = "-0.05284316 0.20182162 -0.05973520"

XML = f"""
<mujoco model="endurance_roll">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" integrator="implicitfast">
    <flag contact="disable"/>
  </option>
  <asset>
    <model name="soyuz_model" file="{ASSET}"/>
    <mesh name="endurance_modules" file="{ENDURANCE / 'endurance_modules.stl'}" inertia="shell"/>
    <mesh name="endurance_frame" file="{ENDURANCE / 'endurance_frame.stl'}" inertia="shell"/>
    <material name="endurance_hull" rgba="0.82 0.82 0.80 1" specular="0.4" shininess="0.3"/>
    <material name="endurance_frame" rgba="0.55 0.57 0.60 1" specular="0.3"/>
  </asset>
  <worldbody>
    <!-- Endurance: body origin = centre of mass, body z = spin axis, rotated so the
         port (body -z) faces world +x. -->
    <body name="target" pos="0 0 0" quat="0.70710678 0 -0.70710678 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="{TARGET_MASS}" diaginertia="{TARGET_INERTIA}"/>
      <geom type="mesh" mesh="endurance_modules" pos="{MESH_OFFSET}" material="endurance_hull"
            group="2" contype="0" conaffinity="0" mass="0"/>
      <geom type="mesh" mesh="endurance_frame" pos="{MESH_OFFSET}" material="endurance_frame"
            group="2" contype="0" conaffinity="0" mass="0"/>
      <body name="target_port" pos="0 0 -12.71" quat="0 0.70710678 0 0.70710678">
        <geom type="cylinder" size="1.2 0.15" rgba="0.9 0.3 0.1 1" group="2" contype="0"
              conaffinity="0" mass="0" euler="0 1.5707963 0"/>
        <site name="target_port" size="0.3" rgba="1 0 0 1"/>
      </body>
    </body>
    <body name="chaser" pos="-60 20 5" quat="0 0 0 1">
      <freejoint/>
      <inertial pos="5.2267 0.2358 -0.067" mass="{MASS}" diaginertia="1.0e4 3.0e4 3.0e4"/>
      <attach model="soyuz_model" body="Soyuz_lowpoly" prefix="chaser_"/>
      <site name="chaser_com" pos="5.2267 0.2358 -0.067" size="0.1"/>
      <body name="chaser_port" pos="5.2267 0.2358 -0.067">
        <site name="chaser_port" size="0.2" rgba="0 1 0 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor site="chaser_com" gear="1 0 0 0 0 0" ctrlrange="-{THRUST_MAX} {THRUST_MAX}" ctrllimited="true"/>
    <motor site="chaser_com" gear="0 1 0 0 0 0" ctrlrange="-{THRUST_MAX} {THRUST_MAX}" ctrllimited="true"/>
    <motor site="chaser_com" gear="0 0 1 0 0 0" ctrlrange="-{THRUST_MAX} {THRUST_MAX}" ctrllimited="true"/>
    <motor site="chaser_com" gear="0 0 0 1 0 0" ctrlrange="-{TORQUE_MAX} {TORQUE_MAX}" ctrllimited="true"/>
    <motor site="chaser_com" gear="0 0 0 0 1 0" ctrlrange="-{TORQUE_MAX} {TORQUE_MAX}" ctrllimited="true"/>
    <motor site="chaser_com" gear="0 0 0 0 0 1" ctrlrange="-{TORQUE_MAX} {TORQUE_MAX}" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


def scene_path() -> Path:
    """Write the scene XML once to the temp folder and return its path."""
    path = Path(tempfile.gettempdir()) / "rotating_dock_endurance_scene.xml"
    if not path.exists() or path.read_text() != XML:
        path.write_text(XML)
    return path


def orbit_model(timestep=0.01):
    """mjorbit model: orbital relative motion on, other perturbations off."""
    spec = MjoSpec.from_xml_path(str(scene_path()))
    for flag in ("use_j2", "use_drag", "use_srp", "use_magnetic", "use_gravity_gradient"):
        setattr(spec.mjorbit, flag, False)
    return spec.compile(mj_timestep=timestep)


class Scene:
    """Plain MuJoCo copy of the scene, used for geometry and measurements."""

    def __init__(self):
        self.m = m = mujoco.MjModel.from_xml_path(str(scene_path()))
        self.d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, self.d)
        self.target_id, self.chaser_id = m.body("target").id, m.body("chaser").id
        self.t_site, self.c_site = m.site("target_port").id, m.site("chaser_port").id
        self.t_dof = int(m.jnt_dofadr[m.body_jntadr[self.target_id]])
        self.c_qpos = int(m.jnt_qposadr[m.body_jntadr[self.chaser_id]])
        self.J = np.diag(m.body_inertia[self.chaser_id])  # chaser inertia (principal axes = body axes)

        # Target port and docking axis (points out of the port, away from the target).
        self.port = self.d.site_xpos[self.t_site].copy()
        self.R_port = self.d.site_xmat[self.t_site].reshape(3, 3).copy()
        self.axis = -self.R_port[:, 0]  # port x points into the target
        self.com = self.d.xipos[self.target_id].copy()  # on the axis: the roll centre

        # Keep-out spheres.
        pts_t = self._vertices(self.target_id, group=2)
        s = (pts_t - self.port) @ self.axis
        self.c_t = self.port + 0.5 * (s.min() + s.max()) * self.axis  # on the roll axis
        rel = pts_t - self.c_t
        along = rel @ self.axis
        self.R_t = float(np.sqrt(along**2 + np.sum((rel - np.outer(along, self.axis))**2, 1)).max())
        pts_c = self._vertices(self.chaser_id, group=3)
        p_c = self.d.site_xpos[self.c_site]
        centre = 0.5 * (pts_c.min(0) + pts_c.max(0))
        self.R_c = float(np.linalg.norm(pts_c - centre, axis=1).max())
        # Offset port -> sphere centre in the chaser body frame (the chaser holds a fixed attitude
        # while the keep-out is used, so its world value is fixed too).
        self.c_body = self.d.xmat[self.chaser_id].reshape(3, 3).T @ (centre - p_c)

    def _vertices(self, body, group):
        """World positions of the mesh vertices of one craft's mesh geoms in `group`."""
        m, d, out = self.m, self.d, []
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != group:
                continue
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.vstack(out)

    def ports(self, qpos, qvel):
        """((p, v, R, w) of the chaser port, (p, v, R, w) of the target port), world frame."""
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = qpos, qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        out = []
        for s in (self.c_site, self.t_site):
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, s, vel, 0)
            out.append((d.site_xpos[s].copy(), vel[3:].copy(), d.site_xmat[s].reshape(3, 3).copy(), vel[:3].copy()))
        return out
