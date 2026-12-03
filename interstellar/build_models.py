"""Generate mjorbit / MuJoCo models for the Interstellar docking sequence.

Outputs (written next to this file):
    assets/*.obj                      visual meshes, one file per ship per color
    ranger.xml                        Ranger alone (chaser)
    endurance.xml                     Endurance, intact 12-module ring (target)
    endurance_damaged.xml             Endurance after Mann's explosion (2 modules gone)
    interstellar_docking.xml          film scene: damaged Endurance + Ranger + debris
    interstellar_docking_intact.xml   same scene with the intact Endurance

Conventions (match mjorbit's examples/docking/iss.xml):
    * SI units, gravity off (mjorbit adds orbital gravity), contact disabled by
      default; the only coupling is the conditional weld `dock_latch`.
    * Endurance body frame: +z = spin axis, ring in the x-y plane, hub at origin.
      Docking port on the hub's -z face.
    * Ranger body frame: +x = nose, +z = dorsal. Docking collar on the back
      (dorsal); the Ranger docks lying flat, back toward the hub, and matches
      the spin by yawing about its vertical axis.
    * Port frames are defined so a perfect dock means the two port frames
      coincide (relative pose = identity), exactly like the ISS/Soyuz example.
      Each port frame's +z axis points out of the Endurance hub (= into the
      Ranger nose when docked).
    * Ranger actuation = 6 MuJoCo motors on a site at the CoM, body frame:
      ctrl[0:3] = force [N], ctrl[3:6] = torque [N m].

All dimensions and masses are engineering estimates sized from film
references (Endurance ring diameter ~65 m, 12 modules); they are not canon.

Usage:
    python build_models.py                 # defaults
    python build_models.py --debris 25 --seed 3
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"

COLORS = {
    "white": "0.88 0.88 0.86 1",
    "panel": "0.52 0.58 0.68 1",
    "gray": "0.42 0.43 0.45 1",
    "dark": "0.10 0.10 0.11 1",
}

RPM = 2.0 * math.pi / 60.0


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def T(pos=(0, 0, 0), rotvec=None, R=None) -> np.ndarray:
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    elif rotvec is not None:
        M[:3, :3] = Rot.from_rotvec(rotvec).as_matrix()
    M[:3, 3] = pos
    return M


def chamfer_box(size, c) -> trimesh.Trimesh:
    """Box of full size (lx, ly, lz) with all edges chamfered by c."""
    hx, hy, hz = (s / 2 for s in size)
    c = min(c, 0.45 * min(size))
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts += [
                    (sx * hx, sy * (hy - c), sz * (hz - c)),
                    (sx * (hx - c), sy * hy, sz * (hz - c)),
                    (sx * (hx - c), sy * (hy - c), sz * hz),
                ]
    return trimesh.convex.convex_hull(np.array(pts))


def box(size) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=size)


def cyl(radius, height, sections=24) -> trimesh.Trimesh:
    """Cylinder along +z, centered at origin."""
    return trimesh.creation.cylinder(radius=radius, height=height, sections=sections)


def cyl_between(p0, p1, radius, sections=20) -> trimesh.Trimesh:
    return trimesh.creation.cylinder(radius=radius, segment=np.array([p0, p1]), sections=sections)


def frustum(r0, r1, height, sections=24) -> trimesh.Trimesh:
    """Truncated cone along +z: radius r0 at z=0, r1 at z=height."""
    a = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    ring0 = np.c_[r0 * np.cos(a), r0 * np.sin(a), np.zeros_like(a)]
    ring1 = np.c_[r1 * np.cos(a), r1 * np.sin(a), np.full_like(a, height)]
    return trimesh.convex.convex_hull(np.vstack([ring0, ring1]))


def plate(poly2d, thickness) -> trimesh.Trimesh:
    """Convex polygon in the x-y plane extruded symmetrically along z."""
    p = np.asarray(poly2d, float)
    top = np.c_[p, np.full(len(p), thickness / 2)]
    bot = np.c_[p, np.full(len(p), -thickness / 2)]
    return trimesh.convex.convex_hull(np.vstack([top, bot]))


def hull(points) -> trimesh.Trimesh:
    return trimesh.convex.convex_hull(np.asarray(points, float))


# ----------------------------------------------------------------------------
# Part bookkeeping: visual meshes grouped by color + lumped mass properties
# ----------------------------------------------------------------------------
@dataclass
class Part:
    mesh: trimesh.Trimesh
    color: str
    mass: float = 0.0  # kg; 0 => visual only (trim, windows, panels)


@dataclass
class Ship:
    name: str
    parts: list[Part] = field(default_factory=list)
    collision: list[str] = field(default_factory=list)  # MJCF geom snippets

    def add(self, mesh, color, mass=0.0, M=None):
        if M is not None:
            mesh = mesh.copy()
            mesh.apply_transform(M)
        self.parts.append(Part(mesh, color, mass))

    # -- mass properties: each massive part is a uniform solid of its mass --
    def mass_properties(self):
        mtot, mc, parts = 0.0, np.zeros(3), []
        for p in self.parts:
            if p.mass <= 0:
                continue
            m = p.mesh
            if not m.is_watertight or m.volume <= 0:
                raise RuntimeError(f"{self.name}: massive part is not a closed solid")
            com = m.center_mass
            I_unit = m.moment_inertia / m.volume  # inertia per unit density / volume -> per kg below
            I = I_unit * p.mass  # about part COM, body axes
            parts.append((p.mass, com, I))
            mtot += p.mass
            mc += p.mass * com
        com = mc / mtot
        I = np.zeros((3, 3))
        for m, c, Ic in parts:
            d = c - com
            I += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return mtot, com, I

    def export_meshes(self, prefix):
        files = {}
        for color in COLORS:
            meshes = [p.mesh for p in self.parts if p.color == color]
            if not meshes:
                continue
            m = trimesh.util.concatenate(meshes)
            fname = f"{prefix}_{color}.obj"
            m.export(ASSETS / fname, include_normals=False)
            files[color] = fname
        return files


def fmt(v, nd=5):
    return " ".join(f"{x:.{nd}g}" for x in np.ravel(v))


def quat_wxyz(R) -> np.ndarray:
    x, y, z, w = Rot.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q if q[0] >= 0 else -q


# ----------------------------------------------------------------------------
# Ranger
# ----------------------------------------------------------------------------
RANGER_MASS = 40_000.0  # kg (estimate; Shuttle orbiter ~78 t at 37 m length)
DORSAL_PORT_Z = 1.85   # collar face height above the body x-axis (dorsal surface ~1.3 m)
RANGER_PORT_Z = 0.133  # legacy name for the nose airlock height (cosmetic)
# Dorsal docking port, overwritten in main(): on the yaw principal axis through the CoM.
RANGER_PORT_POS = np.array([0.0, 0.0, DORSAL_PORT_Z])
# Port frame columns in Ranger body coords: x_p=+x_b, y_p=-y_b, z_p=-z_b (into the Ranger)
RANGER_PORT_R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)


def build_ranger() -> Ship:
    s = Ship("ranger")

    # Main lifting-body hull: chamfered hexagonal slab, x in [-12, 7.5].
    outline = [(7.5, 4.6), (4.0, 4.8), (-8.0, 4.0), (-12.0, 3.0)]  # (x, half-width)

    def z_top(x):
        return 1.0 + 0.5 * (x + 12.0) / 19.5

    def z_bot(x):
        return -(0.9 + 0.4 * (x + 12.0) / 19.5)

    pts = []
    for x, w in outline:
        for sy in (-1, 1):
            pts += [
                (x, sy * w, 0.25), (x, sy * w, -0.25),           # side band
                (x, sy * (w - 0.7), z_top(x)),                  # top chamfer edge
                (x, sy * (w - 0.8), z_bot(x)),                  # bottom chamfer edge
            ]
    s.add(hull(pts), "white", mass=0.70 * RANGER_MASS)

    # Dark perimeter band (the black edge trim in the reference photo).
    band = []
    for x, w in outline:
        for sy in (-1, 1):
            band += [(x + 0.04 * np.sign(x), sy * (w + 0.06), 0.5),
                     (x + 0.04 * np.sign(x), sy * (w + 0.06), -0.5),
                     (x, sy * (w - 0.45), 0.95), (x, sy * (w - 0.45), -0.95)]
    s.add(hull(band), "dark")

    # Nose block (blunt front with docking collar).
    s.add(chamfer_box((4.0, 8.0, 3.6), 0.5), "white", mass=0.20 * RANGER_MASS,
          M=T((9.5, 0, 0.2)))
    for sy in (-1, 1):  # RCS grille banks on the nose sides
        s.add(box((2.6, 0.08, 2.2)), "dark", M=T((9.6, sy * 4.02, 0.2)))
        s.add(box((0.10, 0.5, 2.6)), "dark", M=T((11.53, sy * 2.6, 0.2)))  # front vanes
    # Nose airlock ring (cosmetic: the round mechanism in the reference photo).
    s.add(cyl(1.35, 0.6), "gray", M=T((11.8, 0, RANGER_PORT_Z), rotvec=(0, np.pi / 2, 0)))
    s.add(cyl(0.95, 0.62), "dark", M=T((11.81, 0, RANGER_PORT_Z), rotvec=(0, np.pi / 2, 0)))
    for k in range(4):  # latch hooks
        a = k * np.pi / 2  # staggered 45 deg from the hub's hooks so they interleave
        s.add(box((0.25, 0.25, 0.25)), "white",
              M=T((11.98, 1.15 * np.cos(a), RANGER_PORT_Z + 1.15 * np.sin(a))))

    # Dorsal docking collar (the actual docking port): the Ranger docks lying flat,
    # back toward the Endurance hub. Centered on the yaw principal axis.
    px, pz = RANGER_PORT_POS[0], RANGER_PORT_POS[2]
    zt = z_top(px)
    s.add(cyl(1.4, pz - zt + 0.1), "gray", M=T((px, 0, 0.5 * (pz + zt - 0.1))))
    s.add(cyl(1.0, pz - zt + 0.12), "dark", M=T((px, 0, 0.5 * (pz + zt - 0.1) + 0.01)))
    s.add(cyl(1.75, 0.12), "dark", M=T((px, 0, zt + 0.08)))
    for k in range(4):
        a = k * np.pi / 2  # staggered 45 deg from the hub's hooks so they interleave
        s.add(box((0.25, 0.25, 0.25)), "white",
              M=T((px + 1.2 * np.cos(a), 1.2 * np.sin(a), pz - 0.12)))

    # Cockpit windows: polygonal panes on the forward dorsal surface (mirrored).
    panes = [
        (5.6, 0.9, [(-0.5, -0.4), (0.6, -0.5), (0.4, 0.5), (-0.6, 0.3)]),
        (5.4, 2.3, [(-0.4, -0.5), (0.5, -0.3), (0.3, 0.4), (-0.5, 0.4)]),
        (3.9, 0.6, [(-0.7, -0.3), (0.7, -0.4), (0.5, 0.4), (-0.6, 0.4)]),
        (3.8, 2.1, [(-0.6, -0.5), (0.6, -0.4), (0.6, 0.3), (-0.4, 0.5)]),
        (2.3, 1.2, [(-0.6, -0.6), (0.7, -0.4), (0.5, 0.5), (-0.7, 0.4)]),
        (2.4, 2.9, [(-0.4, -0.3), (0.4, -0.4), (0.3, 0.3), (-0.4, 0.3)]),
    ]
    for x, y, poly in panes:
        for sy in (-1, 1):
            p = [(x + px, sy * (y + py)) for px, py in poly]
            s.add(plate(p, 0.08), "dark", M=T((0, 0, z_top(x) + 0.01)))

    # Aft engine block and nozzles.
    s.add(chamfer_box((1.0, 5.4, 1.6), 0.25), "dark", mass=0.06 * RANGER_MASS,
          M=T((-12.3, 0, 0)))
    for sy in (-1, 1):
        s.add(frustum(0.45, 0.7, 0.8), "gray",
              M=T((-12.75, sy * 1.4, 0.0), rotvec=(0, -np.pi / 2, 0)))
        s.add(box((1.6, 0.6, 1.0)), "dark", M=T((-10.5, sy * 3.35, -0.4)))  # side RCS pods

    # Canted wings (swept, ~30 deg dihedral).
    for sy in (-1, 1):
        root_y, tip_y = 3.3, 6.2
        pts = [(-11.6, sy * root_y, 0.3), (-7.6, sy * root_y, 0.45),
               (-9.4, sy * tip_y, 1.9), (-11.9, sy * tip_y, 1.8)]
        thick = [(x, y, z + dz) for x, y, z in pts for dz in (-0.08, 0.08)]
        s.add(hull(thick), "dark", mass=0.02 * RANGER_MASS)

    # Collision primitives (group 3, hidden). Contact is disabled in the scenes,
    # but these give cheap distance queries for keep-out / hazard constraints.
    s.collision += [
        '<geom name="ranger_col_hull" type="box" pos="-2.25 0 0.05" size="9.75 4.4 1.2"/>',
        '<geom name="ranger_col_nose" type="box" pos="9.6 0 0.2" size="2.5 4.0 1.8"/>',
        '<geom name="ranger_col_wing_l" type="box" pos="-9.5 4.8 1.0" size="2.2 1.5 0.9"/>',
        '<geom name="ranger_col_wing_r" type="box" pos="-9.5 -4.8 1.0" size="2.2 1.5 0.9"/>',
    ]
    return s


# ----------------------------------------------------------------------------
# Endurance
# ----------------------------------------------------------------------------
RING_R = 28.0                  # module-center radius [m]; outer diameter ~65 m
MOD = (11.0, 8.0, 6.5)         # module size: tangential, radial, axial [m]
HUB_R, HUB_H = 3.0, 10.0
ENDURANCE_PORT_POS = np.array([0.0, 0.0, -(HUB_H / 2 + 1.0)])  # hub -z collar face
ENDURANCE_PORT_R = Rot.from_rotvec([np.pi, 0, 0]).as_matrix()  # port +z = body -z

# 12 modules (per film references: 4 engine, 4 lander/cargo, 2 hab, lab, command)
MODULE_TYPES = ["engine", "landing", "command",
                "engine", "landing", "hab",
                "engine", "landing", "lab",
                "engine", "landing", "hab"]
MODULE_MASS = {"engine": 32_000.0, "landing": 24_000.0,
               "command": 20_000.0, "hab": 20_000.0, "lab": 20_000.0}
SPOKE_NODES = [1, 4, 7, 10]    # node k sits between modules k and k+1 (angle 30k+15 deg)
DAMAGED_MODULES = {6, 7}       # engine + cargo module destroyed (film: Mann's explosion)


def module_frame(k) -> np.ndarray:
    th = np.deg2rad(30.0 * k)
    return T((RING_R * np.cos(th), RING_R * np.sin(th), 0.0), rotvec=(0, 0, th - np.pi / 2))


def add_module(s: Ship, k: int, kind: str):
    F = module_frame(k)
    lx, ly, lz = MOD

    def put(mesh, color, pos=(0, 0, 0), rotvec=None, mass=0.0):
        s.add(mesh, color, mass=mass, M=F @ T(pos, rotvec=rotvec))

    put(chamfer_box(MOD, 0.55), "white", mass=MODULE_MASS[kind])
    # darker inner (hub-facing) side panel, as seen in the reference stills
    put(box((lx - 1.6, 0.06, lz - 1.6)), "gray", pos=(0, -ly / 2 - 0.02, 0))

    if kind == "engine":
        put(box((lx - 2.0, ly - 2.4, 0.06)), "panel", pos=(0, 0.3, lz / 2 + 0.02))
        for x in (-3.2, 0.0, 3.2):  # main engine nozzles on the -z (aft) face
            put(frustum(1.0, 1.5, 1.4), "dark", pos=(x, 0.4, -lz / 2 - 1.4))
        for sx in (-1, 1):
            for sy in (-1, 1):  # RCS quads on the corners
                put(box((0.6, 0.6, 0.6)), "dark", pos=(sx * (lx / 2 - 0.6), sy * (ly / 2 - 0.6), lz / 2 + 0.25))
    elif kind == "landing":
        put(box((lx - 1.4, 0.06, lz - 2.2)), "gray", pos=(0, ly / 2 + 0.02, 0))
        for sx in (-1, 1):
            for sy in (-1, 1):  # small dark ports near one end of the top face
                put(box((0.7, 0.7, 0.06)), "dark", pos=(lx / 2 - 1.6 + sx * 0.5, sy * 0.6, lz / 2 + 0.02))
    else:  # habitat / lab / command: long window + solar strips on top
        for y in (-1.5, 1.5):
            put(box((lx - 3.0, 1.6, 0.06)), "panel", pos=(-0.6, y, lz / 2 + 0.02))
        for sx in (-1, 1):
            for sy in (-1, 1):
                put(box((0.55, 0.55, 0.06)), "dark", pos=(lx / 2 - 1.0 + sx * 0.4, sy * 0.45, lz / 2 + 0.02))
        put(box((lx - 2.0, 0.06, 1.2)), "panel", pos=(0, ly / 2 + 0.02, 0.8))  # outer window band
        if kind == "command":  # raised cockpit
            put(chamfer_box((3.0, 3.6, 1.4), 0.4), "white", pos=(-3.2, 0.0, lz / 2 + 0.7))
            put(box((0.06, 2.6, 0.7)), "dark", pos=(-4.72, 0.0, lz / 2 + 0.8))


def build_endurance(damaged: bool) -> Ship:
    s = Ship("endurance_damaged" if damaged else "endurance")
    alive = [k for k in range(12) if not (damaged and k in DAMAGED_MODULES)]
    for k in alive:
        add_module(s, k, MODULE_TYPES[k])
        lx, ly, lz = MOD
        F = module_frame(k)
        c = F[:3, 3]
        s.collision.append(
            f'<geom name="end_col_mod{k}" type="box" pos="{fmt(c)}" '
            f'quat="{fmt(quat_wxyz(F[:3, :3]))}" size="{fmt(np.array(MOD) / 2)}"/>'
        )

    # Connector nodes between neighbouring modules (node k between k and k+1).
    for k in range(12):
        a, b = k, (k + 1) % 12
        nbrs = [m for m in (a, b) if m in alive]
        if not nbrs:
            continue
        th = np.deg2rad(30.0 * k + 15.0)
        node = np.array([RING_R * np.cos(th), RING_R * np.sin(th), 0.0])
        s.add(cyl(1.6, 3.6), "white", mass=1_500.0, M=T(node))
        for dz in (-1.83, 1.83):
            s.add(cyl(0.9, 0.06), "dark", M=T(node + (0, 0, dz)))  # hatch discs
        for m in nbrs:
            F = module_frame(m)
            side = 1 if m == a else -1  # module a's +x face / module b's -x face
            face = (F @ np.array([side * MOD[0] / 2, 0, 0, 1]))[:3]
            s.add(cyl_between(node, face, 0.95), "white", mass=500.0)
            ring_pos = node + 0.75 * (face - node)
            s.add(cyl_between(ring_pos - 0.12 * (face - node), ring_pos, 1.1), "gray")

    # Hub with docking collars on both axial faces.
    s.add(cyl(HUB_R, HUB_H, 32), "white", mass=22_000.0)
    for sz in (-1, 1):
        s.add(cyl(HUB_R + 0.15, 0.5, 32), "gray", M=T((0, 0, sz * (HUB_H / 2 - 1.2))))
        s.add(cyl(1.6, 1.0), "gray", mass=500.0, M=T((0, 0, sz * (HUB_H / 2 + 0.5))))
        s.add(cyl(1.15, 1.02), "dark", M=T((0, 0, sz * (HUB_H / 2 + 0.5))))
        for q in range(4):
            a = q * np.pi / 2 + np.pi / 4
            s.add(box((0.3, 0.3, 0.4)), "white",
                  M=T((1.35 * np.cos(a), 1.35 * np.sin(a), sz * (HUB_H / 2 + 1.0))))
    s.collision.append(f'<geom name="end_col_hub" type="cylinder" size="{HUB_R} {HUB_H / 2 + 1.0}"/>')

    # Spokes from hub to four ring nodes.
    for k in SPOKE_NODES:
        if damaged and k in DAMAGED_MODULES and (k + 1) % 12 in DAMAGED_MODULES:
            continue
        th = np.deg2rad(30.0 * k + 15.0)
        u = np.array([np.cos(th), np.sin(th), 0.0])
        p0, p1 = HUB_R * u, (RING_R - 1.6) * u
        s.add(cyl_between(p0, p1, 1.0), "white", mass=3_000.0)
        for t in (0.12, 0.88):
            q = p0 + t * (p1 - p0)
            s.add(cyl_between(q - 0.3 * u, q + 0.3 * u, 1.2), "gray")
        mid = 0.5 * (p0 + p1)
        s.collision.append(
            f'<geom name="end_col_spoke{k}" type="capsule" fromto="{fmt(p0)} {fmt(p1)}" size="1.0"/>'
        )
    return s


# ----------------------------------------------------------------------------
# MJCF writers
# ----------------------------------------------------------------------------
def body_xml(ship: Ship, body: str, mesh_files: dict, pos, quat, port_pos, port_R,
             port_name: str, extra_sites: str = "", indent="    ", mass_override=None) -> tuple[str, dict]:
    m, com, I = mass_override if mass_override is not None else ship.mass_properties()
    geoms = "\n".join(
        f'{indent}  <geom name="{body}_vis_{c}" type="mesh" mesh="{ship.name}_{c}" '
        f'material="{c}" class="visual"/>'
        for c in mesh_files
    )
    cols = "\n".join(f'{indent}  ' + g.replace("<geom ", '<geom class="collision" ') for g in ship.collision)
    full = f"{I[0, 0]:.6g} {I[1, 1]:.6g} {I[2, 2]:.6g} {I[0, 1]:.6g} {I[0, 2]:.6g} {I[1, 2]:.6g}"
    xml = f"""{indent}<body name="{body}" pos="{fmt(pos)}" quat="{fmt(quat)}">
{indent}  <freejoint name="{body}_free"/>
{indent}  <!-- Lumped mass properties computed from the solid parts in build_models.py -->
{indent}  <inertial pos="{fmt(com, 6)}" mass="{m:.6g}" fullinertia="{full}"/>
{geoms}
{cols}
{indent}  <site name="{body}_com" pos="{fmt(com, 6)}" size="0.4" rgba="0.2 0.6 1 0.6" group="4"/>
{extra_sites}{indent}  <body name="{port_name}" pos="{fmt(port_pos)}" quat="{fmt(quat_wxyz(port_R), 7)}">
{indent}    <site name="{port_name}_site" size="0.3" rgba="0 1 0 1" group="4"/>
{indent}    <site name="{port_name}_axis" type="cylinder" pos="0 0 0.6" size="0.06 0.6" rgba="0 1 0 0.8" group="4"/>
{indent}  </body>
{indent}</body>"""
    info = dict(mass=m, com=com, inertia=I, port_pos=np.asarray(port_pos), port_R=port_R)
    return xml, info


def assets_xml(mesh_sets: list[tuple[str, dict]]) -> str:
    lines = [f'    <material name="{c}" rgba="{rgba}" specular="0.3" shininess="0.3"/>' for c, rgba in COLORS.items()]
    for shipname, files in mesh_sets:
        for c, f in files.items():
            lines.append(f'    <mesh name="{shipname}_{c}" file="assets/{f}"/>')
    return "\n".join(lines)


HEADER = """<mujoco model="{model}">
  <compiler angle="radian" autolimits="true"/>
  <!-- Units: m, kg, s. Gravity is off: mjorbit supplies orbital/differential
       gravity. Contact is disabled; collision geoms (group 3) exist for
       distance queries and can be enabled for contact studies. -->
  <option timestep="0.01" gravity="0 0 0" integrator="RK4">
    <flag contact="disable"/>
  </option>
  <visual>
    <global offwidth="1920" offheight="1080" fovy="40"/>
    <map znear="0.01" zfar="5000"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/>
  </visual>
  <default>
    <default class="visual">
      <geom contype="0" conaffinity="0" group="1" mass="0"/>
    </default>
    <default class="collision">
      <geom contype="1" conaffinity="1" group="3" mass="0" rgba="1 0.3 0.3 0.25"/>
    </default>
  </default>
"""

RANGER_ACTUATORS = """  <!-- ===================== Ranger actuation =====================
       Fully actuated 6-DOF stand-in for the Ranger RCS (same pattern as the
       Soyuz in mjorbit's ISS example). All motors act through ranger_com so
       ctrl is body-frame force [N] and torque [N m].
         translation: +/-4 kN per axis   (0.1 m/s^2 at 40 t; fixed, non-gimbaled thrusters)
         roll (x):    +/-3.0e5 N m       (~6 s to spin up to 68 rpm)
         pitch/yaw:   +/-8.0e5 N m
       These are tunable assumptions, not film data. For per-thruster fuel
       bookkeeping, replace these with mjorbit <thruster> elements. -->
  <actuator>
    <motor name="ranger_fx" site="ranger_com" gear="1 0 0 0 0 0" ctrlrange="-4000 4000"/>
    <motor name="ranger_fy" site="ranger_com" gear="0 1 0 0 0 0" ctrlrange="-4000 4000"/>
    <motor name="ranger_fz" site="ranger_com" gear="0 0 1 0 0 0" ctrlrange="-4000 4000"/>
    <motor name="ranger_tx" site="ranger_com" gear="0 0 0 1 0 0" ctrlrange="-300000 300000"/>
    <motor name="ranger_ty" site="ranger_com" gear="0 0 0 0 1 0" ctrlrange="-800000 800000"/>
    <motor name="ranger_tz" site="ranger_com" gear="0 0 0 0 0 1" ctrlrange="-800000 800000"/>
  </actuator>
"""

SENSORS = """  <sensor>
    <framepos name="end_port_pos" objtype="site" objname="endurance_dock_port_site"/>
    <framequat name="end_port_quat" objtype="site" objname="endurance_dock_port_site"/>
    <framepos name="ranger_port_pos" objtype="site" objname="ranger_dock_port_site"/>
    <framequat name="ranger_port_quat" objtype="site" objname="ranger_dock_port_site"/>
    <!-- Ranger port relative to the Endurance port, expressed in the Endurance port frame -->
    <framepos name="port_rel_pos" objtype="site" objname="ranger_dock_port_site"
              reftype="site" refname="endurance_dock_port_site"/>
    <framequat name="port_rel_quat" objtype="site" objname="ranger_dock_port_site"
               reftype="site" refname="endurance_dock_port_site"/>
    <framelinvel name="port_rel_linvel" objtype="site" objname="ranger_dock_port_site"
                 reftype="site" refname="endurance_dock_port_site"/>
    <frameangvel name="port_rel_angvel" objtype="site" objname="ranger_dock_port_site"
                 reftype="site" refname="endurance_dock_port_site"/>
    <frameangvel name="endurance_angvel" objtype="body" objname="endurance"/>
    <frameangvel name="ranger_angvel" objtype="body" objname="ranger"/>
  </sensor>
"""




# ----------------------------------------------------------------------------
# Debris (hazards)
# ----------------------------------------------------------------------------
def build_debris(n, rng):
    shapes, bodies = [], []
    for i in range(min(n, 6)):
        pts = rng.normal(size=(7, 3)) * rng.uniform(0.4, 1.4, size=3)
        shapes.append(hull(pts))
    for i in range(n):
        si = i % len(shapes)
        r = rng.uniform(8.0, 45.0)
        th = rng.uniform(np.deg2rad(150), np.deg2rad(260))  # biased toward the blast gap
        z = rng.uniform(-70.0, 5.0)
        pos = np.array([r * np.cos(th), r * np.sin(th), z])
        vel = rng.normal(size=3) * 0.6 + 0.4 * np.array([np.cos(th), np.sin(th), 0.0])
        bodies.append(dict(name=f"debris{i}", shape=si, pos=pos, vel=vel,
                           quat=Rot.random(random_state=rng.integers(1 << 31)).as_quat()[[3, 0, 1, 2]],
                           mass=float(rng.uniform(50, 600)),
                           color=["white", "gray", "dark"][i % 3]))
    return shapes, bodies


# ----------------------------------------------------------------------------
# Keyframes
# ----------------------------------------------------------------------------
def free_state(pos, quat, v_world, w_world):
    """qpos/qvel for a MuJoCo free joint. qvel = [v_origin (world), omega (BODY frame)]."""
    R = Rot.from_quat(np.r_[quat[1:], quat[0]]).as_matrix()
    return np.r_[pos, quat], np.r_[v_world, R.T @ w_world]


def endurance_spin_state(info, rpm, tilt_deg):
    """Endurance with its CoM at the world origin, spinning about the CoM.

    The angular velocity is tilted by `tilt_deg` from the body z axis (0 = pure
    spin about the geometric axis; >0 = torque-free tumbling/nutation).
    """
    com = info["com"]
    w = rpm * RPM * np.array([np.sin(np.deg2rad(tilt_deg)), 0.0, np.cos(np.deg2rad(tilt_deg))])
    pos = -com  # identity orientation -> CoM at origin
    v_origin = np.cross(w, pos - 0.0)  # v = w x (r_origin - r_com), r_com = 0
    return free_state(pos, np.array([1.0, 0, 0, 0]), v_origin, w), w


def ranger_approach_quat():
    """Ranger attitude aligned with the (identity-oriented) Endurance port: flat, back up."""
    return quat_wxyz(ENDURANCE_PORT_R @ RANGER_PORT_R.T)


def ranger_approach_state(e_info, standoff):
    """Ranger on the Endurance spin axis (through the CoM), nose up, at rest."""
    port_world_z = (-e_info["com"] + e_info["port_pos"])[2]
    q = ranger_approach_quat()
    R = Rot.from_quat(np.r_[q[1:], q[0]]).as_matrix()
    port_target = np.array([0.0, 0.0, port_world_z - standoff])  # on the CoM spin axis
    pos = port_target - R @ RANGER_PORT_POS
    return free_state(pos, q, np.zeros(3), np.zeros(3))


def ranger_docked_state(e_qpos, e_info, w_world):
    """Ranger rigidly docked: port frames coincide, co-rotating with Endurance."""
    pE, qE = e_qpos[:3], e_qpos[3:7]
    RE = Rot.from_quat(np.r_[qE[1:], qE[0]]).as_matrix()
    R_port = RE @ e_info["port_R"]
    p_port = pE + RE @ e_info["port_pos"]
    R_r = R_port @ RANGER_PORT_R.T
    pos = p_port - R_r @ RANGER_PORT_POS
    com_world = pE + RE @ e_info["com"]
    v = np.cross(w_world, pos - com_world)
    return free_state(pos, quat_wxyz(R_r), v, w_world)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def write_single(path, model, asset_sets, body):
    path.write_text(HEADER.format(model=model) + f"""  <asset>
{assets_xml(asset_sets)}
  </asset>
  <worldbody>
    <light pos="0 0 200" dir="0 0 -1" directional="true"/>
{body}
  </worldbody>
</mujoco>
""")


def write_scene(path, model, e_xml, e_info, e_name, e_files, r_xml, r_info, r_files,
                debris_shapes, debris, keyframes_spec):
    dbg_assets = "\n".join(
        f'    <mesh name="debris_shape{i}" file="assets/debris_shape{i}.obj"/>' for i in range(len(debris_shapes))
    )
    dbg_bodies = "\n".join(
        f"""    <body name="{d['name']}" pos="{fmt(d['pos'])}" quat="{fmt(d['quat'])}">
      <freejoint/>
      <geom type="mesh" mesh="debris_shape{d['shape']}" material="{d['color']}" mass="{d['mass']:.1f}"
            contype="1" conaffinity="1" group="1"/>
    </body>"""
        for d in debris
    )

    # Keyframes
    keys = []
    for name, rpm, tilt, mode in keyframes_spec:
        (eq, eqv), w = endurance_spin_state(e_info, rpm, tilt)
        if mode == "approach":
            rq, rqv = ranger_approach_state(e_info, standoff=60.0)
        else:
            rq, rqv = ranger_docked_state(eq, e_info, w)
        qpos, qvel = [eq, rq], [eqv, rqv]
        for d in debris:
            qpos.append(np.r_[d["pos"], d["quat"]])
            qvel.append(np.r_[d["vel"], np.zeros(3)])
        keys.append(f'    <key name="{name}" time="0" qpos="{fmt(np.concatenate(qpos), 9)}"\n'
                    f'         qvel="{fmt(np.concatenate(qvel), 9)}"/>')

    path.write_text(HEADER.format(model=model) + f"""  <asset>
{assets_xml([(e_name, e_files), ("ranger", r_files)])}
{dbg_assets}
  </asset>

  <worldbody>
    <light pos="0 0 300" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <light pos="200 -200 -100" dir="-1 1 0.5" directional="true" diffuse="0.3 0.3 0.35"/>
    <camera name="chase" mode="targetbody" target="endurance" pos="35 -110 -95"/>
    <camera name="axial_up" mode="targetbody" target="endurance" pos="0.5 0 -140"/>

    <!-- ===================== Endurance (target) ===================== -->
{e_xml}

    <!-- ===================== Ranger (chaser) ===================== -->
{r_xml}

    <!-- ===================== Debris field (hazards) ===================== -->
{dbg_bodies}
  </worldbody>

  <!-- Conditional docking latch: inactive during approach. At capture, set it
       active (plain MuJoCo: data.eq_active[0] = 1; mjorbit: recompile with
       active="true" and transfer state, as in mjorbit's capture demo). -->
  <equality>
    <weld name="dock_latch" body1="endurance_dock_port" body2="ranger_dock_port"
          relpose="0 0 0 1 0 0 0" active="false" solref="0.1 1"/>
  </equality>

{RANGER_ACTUATORS}
{SENSORS}
  <!-- No mjorbit config block here so the file also loads in plain MuJoCo;
       run_docking.py injects it before compiling with mjorbit. -->

  <!-- Keyframes. Endurance CoM at the world origin, spinning about its CoM.
       approach: Ranger 60 m below the hub port on the spin axis, at rest.
       docked:   Ranger latched and co-rotating (start of the de-spin problem). -->
  <keyframe>
{chr(10).join(keys)}
  </keyframe>
</mujoco>
""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--debris", type=int, default=15, help="debris bodies in the damaged scene")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    ASSETS.mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Dorsal docking port on the Ranger's YAW principal axis through the CoM, port
    # axis along it. Co-rotating with the Endurance is then a pure yaw about a
    # principal axis: no steady force or torque needed to hold the spin.
    global RANGER_PORT_POS, RANGER_PORT_R
    _, c, I = build_ranger().mass_properties()
    w, V = np.linalg.eigh(I)
    ax = V[:, np.argmax(w)] * np.sign(V[2, np.argmax(w)])
    RANGER_PORT_POS = c + ax * (DORSAL_PORT_Z - c[2]) / ax[2]
    zp = -ax                                   # port +z points down into the Ranger
    xp = np.array([1.0, 0.0, 0.0]); xp -= (xp @ zp) * zp; xp /= np.linalg.norm(xp)
    RANGER_PORT_R = np.column_stack([xp, np.cross(zp, xp), zp])
    ranger = build_ranger()
    r_files = ranger.export_meshes("ranger")
    ships = {d: build_endurance(d) for d in (False, True)}
    e_files = {d: ships[d].export_meshes(ships[d].name) for d in ships}

    def ranger_body(pos=(0, 0, 0), quat=(1, 0, 0, 0)):
        return body_xml(ranger, "ranger", r_files, pos, quat, RANGER_PORT_POS, RANGER_PORT_R,
                        "ranger_dock_port")

    # "Film physics": damaged geometry, but mass properties of a balanced ring
    # (CoM on the hub), so it spins about the hub as shown on screen. A real
    # damaged ring spins about its shifted CoM (see the *_physical scene).
    m_int, _, I_int = ships[False].mass_properties()
    m_dmg = ships[True].mass_properties()[0]
    film_mass = (m_dmg, np.zeros(3), I_int * m_dmg / m_int)

    def end_body(d, pos=(0, 0, 0), film=False):
        return body_xml(ships[d], "endurance", e_files[d], pos, (1, 0, 0, 0),
                        ENDURANCE_PORT_POS, ENDURANCE_PORT_R, "endurance_dock_port",
                        mass_override=film_mass if film else None)

    r_xml, r_info = ranger_body()
    write_single(HERE / "ranger.xml", "interstellar_ranger", [("ranger", r_files)], r_xml)
    (HERE / "ranger.xml").write_text((HERE / "ranger.xml").read_text().replace(
        "</mujoco>", RANGER_ACTUATORS + "</mujoco>"))
    for d, fname in ((False, "endurance.xml"), (True, "endurance_damaged.xml")):
        xml, _ = end_body(d)
        write_single(HERE / fname, f"interstellar_{ships[d].name}", [(ships[d].name, e_files[d])], xml)

    keyframes = [
        ("nominal_5p6rpm", 5.6, 0.0, "approach"),       # 1 g artificial-gravity spin (default)
        ("tumble_5p6rpm_0p5deg", 5.6, 0.5, "approach"),  # small nutation: port moves
        ("onscreen_20rpm", 20.0, 0.0, "approach"),      # what the film shot shows
        ("film_68rpm", 68.0, 0.0, "approach"),          # CASE: "67, 68 RPM"
        ("docked_5p6rpm", 5.6, 0.0, "docked"),
    ]
    summary = {}
    shapes, debris_all = build_debris(args.debris, rng) if args.debris else ([], [])
    for i, sh in enumerate(shapes):
        sh.export(ASSETS / f"debris_shape{i}.obj", include_normals=False)
    scenes = (
        # (damaged geometry, film physics, file, debris)
        (True, True, "interstellar_docking.xml", debris_all),             # main demo
        (True, False, "interstellar_docking_physical.xml", debris_all),   # physics check
        (False, False, "interstellar_docking_intact.xml", []),
    )
    for d, film, fname, debris in scenes:
        e_info = end_body(d, film=film)[1]
        r_pos, r_q = ranger_approach_state(e_info, 60.0)[0][:3], ranger_approach_quat()
        e_xml = end_body(d, pos=-e_info["com"], film=film)[0]
        r_xml = ranger_body(pos=r_pos, quat=r_q)[0]
        write_scene(HERE / fname, fname[:-4], e_xml, e_info, ships[d].name, e_files[d],
                    r_xml, r_info, r_files, shapes if debris else [], debris, keyframes)
        summary[fname[:-4].replace("interstellar_docking", "endurance in scene")] = e_info
    summary["ranger"] = r_info

    for k, v in summary.items():
        I = v["inertia"]
        ev = np.linalg.eigvalsh(I)
        print(f"{k:30s} mass {v['mass'] / 1e3:8.1f} t   CoM {fmt(v['com'], 4):>24s} m   "
              f"principal I {fmt(ev, 4)} kg m^2")
    print(f"Ranger dorsal port {fmt(RANGER_PORT_POS, 6)} m, axis tilt {np.degrees(np.arccos(-RANGER_PORT_R[2, 2])):.4f} deg from body z")
    print("wrote:", ", ".join(sorted(p.name for p in HERE.glob("*.xml"))))


if __name__ == "__main__":
    main()
