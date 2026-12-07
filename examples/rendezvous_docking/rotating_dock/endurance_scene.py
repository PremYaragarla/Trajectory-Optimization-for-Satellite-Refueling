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

make() loads it into scene.Scene (keep-out spheres, port measurements). It uses the
Soyuz and Endurance meshes from examples/docking/assets.
"""

from __future__ import annotations

from pathlib import Path

from scene import MASS, SOYUZ_MESH, THRUST_MAX, TORQUE_MAX, Scene

ENDURANCE = Path(__file__).resolve().parents[1] / "assets" / "endurance"  # target STL meshes
TARGET_MASS = 5.0e5  # kg, Endurance
TARGET_INERTIA = "1.468e8 1.558e8 2.777e8"  # kg m^2, principal; spin axis = body z
# STL frame -> centre of mass (the mesh origin is not the centre of mass).
MESH_OFFSET = "-0.05284316 0.20182162 -0.05973520"

# ruff: noqa: E501  (long XML lines)
XML = f"""
<mujoco model="endurance_roll">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" integrator="implicitfast">
    <flag contact="disable"/>
  </option>
  <asset>
    <model name="soyuz_model" file="{SOYUZ_MESH}"/>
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


def make():
    return Scene(XML, "rotating_dock_endurance_scene.xml", target_group=2)
