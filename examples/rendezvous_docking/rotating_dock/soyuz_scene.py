"""Scene for the rotating-target docking (copy of final_docking's soyuz_roll_scene.py).

  target   passive Soyuz, centre of mass on its docking axis. dock.py gives it a
           roll about that axis (--spin) or any tumble (--tumble). Nose (port) toward +x.
  chaser   Soyuz with 6 actuators: 3 thrusters (+-400 N per body axis) and
           3 reaction wheels (+-150 N m). Its centre of mass is on its port, so
           "chaser position" = "chaser port position".

make() loads it into scene.Scene (keep-out spheres, port measurements). It uses the
Soyuz mesh from examples/docking/assets.
"""

from __future__ import annotations

from scene import MASS, SOYUZ_MESH, THRUST_MAX, TORQUE_MAX, Scene

# ruff: noqa: E501  (long XML lines)
XML = f"""
<mujoco model="soyuz_roll">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 0" integrator="implicitfast">
    <flag contact="disable"/>
  </option>
  <asset>
    <model name="soyuz_model" file="{SOYUZ_MESH}"/>
  </asset>
  <worldbody>
    <body name="target" pos="-1.5 0 0">
      <freejoint/>
      <inertial pos="1.5 0.2358 -0.067" mass="{MASS}" diaginertia="1.0e4 3.0e4 3.0e4"/>
      <attach model="soyuz_model" body="Soyuz_lowpoly" prefix="target_"/>
      <body name="target_port" pos="5.7 0.2358 -0.067" quat="0 0 0 1">
        <site name="target_port" size="0.2" rgba="1 0 0 1"/>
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
    return Scene(XML, "rotating_dock_scene.xml", target_group=3)
