"""Scene description for the Interstellar docking controllers.

SceneInfo reads the Endurance and Ranger mass properties, docking-port frames,
actuator limits and keyframes from the scene XML; _free unpacks a free body's
pose and velocity from qpos/qvel. Used by optimal_docking.py and
casadi_controller.py. State layout: Endurance free joint first, Ranger second,
then the debris bodies.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def quat_R(q_wxyz) -> np.ndarray:
    w, x, y, z = q_wxyz
    return Rot.from_quat([x, y, z, w]).as_matrix()


def _vec(s):
    return np.array([float(x) for x in s.split()])


@dataclass
class BodyInfo:
    mass: float
    com: np.ndarray        # body frame
    inertia: np.ndarray    # about CoM, body axes
    port_pos: np.ndarray   # body frame
    port_R: np.ndarray     # port frame axes in body frame


@dataclass
class SceneInfo:
    endurance: BodyInfo
    ranger: BodyInfo
    f_max: np.ndarray      # per-axis force limits [N]
    t_max: np.ndarray      # per-axis torque limits [N m]
    keyframes: dict        # name -> (qpos, qvel)

    @classmethod
    def from_xml(cls, path) -> "SceneInfo":
        root = ET.parse(path).getroot()
        bodies = {b.get("name"): b for b in root.iter("body")}

        def body(name, port):
            b = bodies[name]
            inr = b.find("inertial")
            Ixx, Iyy, Izz, Ixy, Ixz, Iyz = _vec(inr.get("fullinertia"))
            I = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
            p = bodies[port]
            return BodyInfo(float(inr.get("mass")), _vec(inr.get("pos")), I,
                            _vec(p.get("pos")), quat_R(_vec(p.get("quat"))))

        lim = {m.get("name"): _vec(m.get("ctrlrange"))[1] for m in root.iter("motor")}
        keys = {k.get("name"): (_vec(k.get("qpos")), _vec(k.get("qvel"))) for k in root.iter("key")}
        return cls(body("endurance", "endurance_dock_port"), body("ranger", "ranger_dock_port"),
                   np.array([lim["ranger_fx"], lim["ranger_fy"], lim["ranger_fz"]]),
                   np.array([lim["ranger_tx"], lim["ranger_ty"], lim["ranger_tz"]]), keys)


def _free(qpos, qvel, i):
    """Pose/velocity of the i-th free body. MuJoCo: qvel = [v_origin world, omega body]."""
    p, q = qpos[7 * i:7 * i + 3], qpos[7 * i + 3:7 * i + 7]
    R = quat_R(q)
    return p, R, qvel[6 * i:6 * i + 3], R @ qvel[6 * i + 3:6 * i + 6], qvel[6 * i + 3:6 * i + 6]
