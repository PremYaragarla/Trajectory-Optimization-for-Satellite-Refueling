# Collision-free rendezvous pipeline (Soyuz → ISS hold point)

This document explains `examples/docking/initial_planner.py` and everything it
depends on: what each stage does, the math behind it, the assumptions it makes,
where the code lives, what it produces, and how to reuse it for other scenes
(e.g. Endurance / Ranger).

> One-line summary. A sampling planner (RRT-Connect) finds *a* collision-free
> path for the Soyuz docking port around the ISS. It is smoothed and timed into
> an initial guess. A fuel-optimal trajectory optimizer (John's CasADi/IPOPT
> `DockingSolver`) then refines it. A **safe corridor** of separating planes
> around every ISS convex piece keeps it collision-free, rebuilt for a few
> rounds (successive convexification). The result is flown in the full mjorbit
> simulation by a feedforward + PD tracker, checked against the hulls, and shown
> in the browser.

---

## Contents

1. [The big picture](#1-the-big-picture)
2. [Where everything lives](#2-where-everything-lives)
3. [Packages and environment](#3-packages-and-environment)
4. [Frames, units and conventions](#4-frames-units-and-conventions)
5. [Stage 0 – collision geometry (CoACD, offline)](#5-stage-0--collision-geometry-coacd-offline)
6. [Stage 1 – the collision model and `is_free`](#6-stage-1--the-collision-model-and-is_free)
7. [Stage 2 – RRT-Connect](#7-stage-2--rrt-connect)
8. [Stage 3 – shortcutting](#8-stage-3--shortcutting)
9. [Stage 4 – time parameterization (the warm start)](#9-stage-4--time-parameterization-the-warm-start)
10. [Stage 5 – the trajectory optimizer (DockingSolver)](#10-stage-5--the-trajectory-optimizer-dockingsolver)
11. [Stage 6 – the safe corridor (Corridor + CorridorSolver)](#11-stage-6--the-safe-corridor-corridor--corridorsolver)
12. [Stage 7 – verification (`report`)](#12-stage-7--verification-report)
13. [Stage 8 – flying the plan (PlanTracker, fly_headless)](#13-stage-8--flying-the-plan-plantracker-fly_headless)
14. [Stage 9 – the viewer (PlannerViz)](#14-stage-9--the-viewer-plannerviz)
15. [How `main()` strings it together](#15-how-main-strings-it-together)
16. [Results (seed 0)](#16-results-seed-0)
17. [Every constant, and how to tune it](#17-every-constant-and-how-to-tune-it)
18. [All assumptions and known limitations](#18-all-assumptions-and-known-limitations)
19. [How to run it](#19-how-to-run-it)
20. [Future use: extending the pipeline](#20-future-use-extending-the-pipeline)
21. [Glossary](#21-glossary)

---

## 1. The big picture

```
  OFFLINE (once per spacecraft model)
  ┌────────────────────────────────────────────────────────────────────────┐
  │ make_coacd_iss.py: ISS_lowpoly_{0..5}.obj ──CoACD──► 97 convex pieces   │
  │   ► assets_coacd/ISS_coacd/ISS_coacd.xml, collision_avoidance_coacd.xml │
  └────────────────────────────────────────────────────────────────────────┘
                                   │ XML_PATH
  ONLINE (initial_planner.py main()) ▼
  ┌───────────────┐   start, goal (port-relative, m)
  │ PathPlanner   │── collision model (MuJoCo, margin = CLEARANCE)
  │  __init__     │── docking attitude, port offset, dock axis
  └──────┬────────┘
         ▼
  ┌───────────────┐  raw path (≈245 m)   ┌──────────┐  short path (≈189 m)
  │ RRT-Connect   │─────────────────────►│ shortcut │───────────┐
  └───────────────┘                      └──────────┘           ▼
                                               ┌──────────────────────────┐
                                               │ time_parameterize        │
                                               │ trapezoid → T, guess     │
                                               │ (t, x=[r,v], u) N=40     │
                                               └───────────┬──────────────┘
         ┌─────────────────────────────────────────────────┤
         ▼ "before" (reference only)                       ▼ "after"
  ┌─────────────────────┐              ┌──────────────────────────────────┐
  │ DockingSolver       │              │ for round in 1..SCP_ROUNDS:      │
  │ keep-out sphere only│              │   Corridor.build(ref) → planes   │
  │ (goes through ISS)  │              │   CorridorSolver.solve(warm)     │
  └─────────────────────┘              │   report(); keep best; ref = new │
                                       └───────────────┬──────────────────┘
                                                       ▼ best plan
                                       ┌──────────────────────────────────┐
                                       │ fly_headless: full mjorbit sim   │
                                       │ (J2, drag, SRP, magnetic)        │
                                       │ PlanTracker: FF + PD, attitude PD│
                                       │ hull check every 10 steps        │
                                       └───────────────┬──────────────────┘
                                                       ▼
                                       ┌──────────────────────────────────┐
                                       │ PlannerViz (viser, :8080)        │
                                       │ all layers; Resume = fly live    │
                                       └──────────────────────────────────┘
```

Why the stages exist:

| Stage | Problem it solves | Why not skip it |
|---|---|---|
| CoACD | MuJoCo collides the *convex hull* of each mesh. The ISS has 6 meshes whose hulls are up to 59×70×105 m and fill all the gaps. | With fat hulls, "collision-free" means "far from a giant box". Real clearances are impossible to express. |
| RRT-Connect | Finding *any* path around a non-convex obstacle. | The optimizer is local. Started on a straight line, it can converge to a path through the station or get stuck. |
| Shortcut | RRT paths zig-zag. | Shorter guess means less fuel and fewer solver iterations. |
| Time parameterization | The optimizer needs states and controls on a time grid, not points. | Without it, the RRT path can't be a warm start, and the horizon T has no principled value. |
| DockingSolver | Fuel-optimal, dynamically feasible trajectory (orbital relative motion, thrust limits). | RRT paths ignore dynamics and fuel. |
| Corridor | IPOPT can't use mesh collision directly. Planes turn "stay outside every piece" into **linear** constraints. | Without them, the only obstacle the solver knows is a 20 m sphere, so its plan goes through the ISS (35/41 nodes free in the test). |
| Flight | Checks that the plan works with the real dynamics and controller. | Plans are only models. Tracking error and attitude change the real clearance. |

---

## 2. Where everything lives

All paths are relative to the repository root.

### Files this pipeline owns (user-created; safe to edit)

| File | What it is |
|---|---|
| `examples/docking/initial_planner.py` | **The pipeline.** Constants, `PathPlanner` (collision checks, RRT-Connect, shortcut), `time_parameterize`, `Corridor`, `CorridorSolver`, `PlanTracker`, `fly_headless`, `run_stage`, `main`, `PlannerViz`. |
| `examples/docking/make_coacd_iss.py` | Offline generator: CoACD convex decomposition of the ISS collision meshes, writes the new ISS model and scene XML. |
| `examples/docking/assets_coacd/ISS_coacd/ISS_coacd_<mesh>_<k>.obj` | 97 generated convex pieces. |
| `examples/docking/assets_coacd/ISS_coacd/ISS_coacd.xml` | Generated ISS model. It has the same visual meshes as the upstream model plus the CoACD collision geoms. |
| `examples/docking/collision_avoidance_coacd.xml` | Generated copy of `collision_avoidance.xml` that attaches `ISS_coacd` instead of `ISS_lowpoly`. |
| `examples/docking/collision_avoidance.py` | Shared helpers: `compile_model` (perturbations on), `make_collision_model`, `hulls_overlap`, `circular_orbit_eci`, and an older `MppiCemSolver`. |
| `examples/docking/PIPELINE.md` | This document. |

### John's files (used as-is, **never edited**)

| File | Used for |
|---|---|
| `examples/docking/straight_dock_solver.py` | `DockingSolver` (CasADi Opti + IPOPT, CW dynamics, RK4 multiple shooting, L1 fuel) and `radial_directions`. |
| `examples/docking/straight_dock_sim.py` | `track()`, the feedforward + PD tracking law (`WN = 0.2`, `ZETA = 1.0`). |
| `examples/docking/align_approach_sim.py` | `attitude_error`, `ATT_WN = 0.1`, `J = diag(1e4, 3e4, 3e4)`, `TORQUE_MAX = 150`. |
| `straight_dock.xml`, `align_approach.xml` | His validation scenes (two Soyuz). Not used by this pipeline. |

### Upstream mjorbit files (read-only; never edit, never delete)

| File | Used for |
|---|---|
| `examples/docking/collision_avoidance.xml` | The scene: `iss_main` (free joint, 420 t), `iss_dock_port`/`iss_dock_site`, `soyuz` (free joint, 7000 kg), `soyuz_dock_site`, 3 body-frame thrust motors (±400 N), 3 body-frame torque motors (±150 N·m), and port sensors. Option: `timestep=0.01`, `gravity=0`, `implicitfast`. |
| `examples/docking/assets/ISS/ISS_lowpoly/*` | ISS visual meshes and the original 6 collision meshes (class `collision`, group 3). |
| `examples/docking/assets/Soyuz/Soyuz_lowpoly/*` | Soyuz meshes. |
| `src/mjorbit/` | Simulator (`MjoModel`, `MjoData`, `mjo_step`, `mjo_forward`, `OrbitInit`, constants). |
| `src/viewer/` | `MjOrbitViewer` (viser), whose `run(duration, action_fn)` is used by `PlannerViz`. |

Rule for future changes: anything inherited from upstream mjorbit stays
untouched. XML changes go in **new** files (as `make_coacd_iss.py` does).

### Map of `initial_planner.py`

| Lines (approx.) | Part |
|---|---|
| 1–25 | Module docstring (**stale**: still says "SKELETON / steps 1-3 / TODO") |
| 27–45 | Imports |
| 47–83 | Constants (scene, planner, timing, optimizer, corridor, flight) |
| 86 | `class PathPlanner` |
| 89 | `__init__`: collision model, margins, port geometry, docking attitude |
| 151 | `to_qpos(r)`: port position → full `qpos` |
| 166 | `is_free(r)` |
| 175 | `edge_free(a, b)` |
| 190 | `plan(start, goal, rng)`: RRT-Connect |
| 266 | `shortcut(path, rng)` |
| 280 | `time_parameterize(path, N)` |
| 331 | `class Corridor` (`__init__` 355, `lower_bound` 382, `_plane` 391, `gap` 408, `build` 419) |
| 462 | `class CorridorSolver(DockingSolver)` (`__init__` 474, `solve` 493) |
| 514 | `class PlanTracker` (`state` 539, `__call__` 558) |
| 573 | `fly_headless(planner, plan)` |
| 626 | `run_stage(label, fn, *args)` |
| 638 | `main()` |
| 779 | `class PlannerViz` (viewer only) |

---

## 3. Packages and environment

| Package | Version tested | Used for | Where |
|---|---|---|---|
| Python | 3.11–3.12 (pixi: `>=3.11,<3.13`) | | |
| `mujoco` | 3.7.0 | kinematics, collision (`mj_collision` with margins), `mj_objectVelocity`, quaternion helpers | everywhere |
| `mjorbit` (this repo, editable) | | orbital simulation (`MjoModel`, `mjo_step`), constants `R_EARTH`, `GM_EARTH` | `fly_headless`, solver |
| `numpy` | 1.26.4 | everything | |
| `scipy` | 1.17.1 | `spatial.ConvexHull` (hull vertices), `optimize.linprog` with HiGHS (separating-plane LPs) | `Corridor` |
| `casadi` | 3.8.2 (pixi: `>=3.6`, PyPI) | `Opti` modelling + **IPOPT** (bundled, with MUMPS linear solver) | `DockingSolver`, `CorridorSolver` |
| `viser` | 1.0.30 | browser 3-D viewer (through `src/viewer`) | `PlannerViz` |
| `coacd` | latest from PyPI | approximate convex decomposition | **only** `make_coacd_iss.py` (offline) |

Environment notes:

- Run everything with `pixi run python ...` from the repo root. The pixi
  environment has all packages except `coacd`.
- `coacd` is needed only to regenerate the convex pieces, and the results are
  committed. On this machine it was installed outside pixi with
  `pip install --target <dir> coacd`, then run with
  `PYTHONPATH=<dir> python3 -S examples/docking/make_coacd_iss.py`.
  `-S` avoids a system numpy/scipy conflict. `make_coacd_iss.py` needs only
  numpy and coacd, because it reads and writes OBJ files itself (trimesh would
  need PIL).
- No GPU is needed. Everything here is the CPU backend `mjorbit`.

---

## 4. Frames, units and conventions

### Units

The planner works in **SI** (m, s, kg, N), because that is MuJoCo's internal
system. mjorbit's orbit state (`OrbitInit`, `data.orbit`) is in **km and km/s**.
The only places that cross over are:

- `circular_orbit_eci(R_EARTH + 400 km, 51.6°)`, which gives the reference orbit in km and km/s
- `radial_directions(r_eci_km, v_eci_km_s, times)`, which uses km only for the orbit's *direction* and mean motion, so the result is unitless

### The planning coordinate: port-relative position

Every point in the planner is

```
r = p_chaser_port − p_target_port        (metres, MuJoCo world axes)
```

That is, the Soyuz docking-port site relative to the ISS docking-port site.
MuJoCo **world** in mjorbit is chief-centred with axes **parallel to ECI**
(non-rotating). It is *not* LVLH. This is exactly the state `DockingSolver`
uses (`x = [r, v]`), so planner output plugs straight into the solver.

### The docking axis

```
dock_axis = −(first column of iss_dock_site's world rotation)   (= −x of the site)
```

This is the unit vector pointing *out of* the ISS port. The **hold point**
(the goal) is `HOLD_DISTANCE · dock_axis` = 30 m out along it.

### The planning attitude (fixed)

The chaser is assumed to hold the **docking attitude** for the whole plan:
the chaser port frame equals the target port frame. If `R_port` is the
world-from-ISS-port rotation and `R_site_in_body` the chaser port's rotation
relative to the chaser body, then

```
R_body = R_port · R_site_inᵀ_body           (world-from-chaser-body)
```

This is computed once in `PathPlanner.__init__` as `robot_quat` / `robot_R`.
The fixed attitude is what makes the collision constraints **linear in r**
(section 11).

### Port to body (`to_qpos`)

MuJoCo needs the chaser *body origin*, not the port position:

```
p_port  = p_body + R_body · port_offset         (port_offset in body frame)
p_body  = p_target_port + r − R_body · port_offset
```

`to_qpos(r)` writes this body position and `robot_quat` into the chaser's
7 free-joint `qpos` entries. The ISS stays at its XML pose (`q_ref`).

### MuJoCo conventions this code relies on

- A free joint's `qvel[3:6]` is the **body-frame** angular velocity. `PlanTracker` uses it directly as ω.
- The thrust and torque motors act through site `soyuz_com` with gears along its axes, so `ctrl[0:3]` is a **body-frame force** and `ctrl[3:6]` a **body-frame torque**. A world-frame force `F` is commanded as `Rᵀ F`.
- `mj_objectVelocity(..., flg_local=0)` returns `[ω; v]` in **world axes** at the site's position.
- `mj_collision` reports a contact for every geom pair whose distance is below the sum of margins. `contact.dist` is the signed gap: positive means separated, negative means penetrating. In MuJoCo a pair uses the **larger** of its two geoms' margins.

---

## 5. Stage 0 – collision geometry (CoACD, offline)

**File:** `examples/docking/make_coacd_iss.py`. Run it once; its outputs are committed.

### The problem

MuJoCo collides the **convex hull** of each mesh geom. The upstream ISS
collision model is 6 meshes (one per material group). Their hulls are huge
(up to 59 × 70 × 105 m) and fill all the space between truss, modules, and
solar arrays. With those hulls, a 2 m clearance means staying out of a giant
blob, and many real approach corridors look blocked.

### The algorithm: CoACD

CoACD (Wei et al., SIGGRAPH 2022, "Approximate Convex Decomposition for 3D
Meshes with Collision-Aware Concavity and Tree Search") splits a mesh into
convex parts so that each part's *concavity* stays below a threshold. Concavity
is measured as the distance between the part's surface and its convex hull, so
it reflects collision behaviour rather than volume.

1. Optional manifold preprocessing (`preprocess_mode="auto"`).
2. Recursively cut the mesh with planes. Each cut is chosen by Monte-Carlo
   tree search over candidate planes, scoring how much it reduces concavity.
3. Stop splitting a part when its concavity is below `threshold`. The
   threshold is relative to the mesh's own size.
4. Merge parts back together while the merged hull still meets the threshold.
   It stops at `max_convex_hull` parts.

### What the script does, step by step

1. Reads `assets/ISS/ISS_lowpoly/ISS_lowpoly.xml` with regexes to get the
   `<material>` tags and the 6 `(mesh, material)` visual geoms.
2. For each mesh `ISS_lowpoly_<i>.obj`:
   - `read_obj` loads it, fan-triangulating polygons and handling 1-based and
     negative indices.
   - Caps the part count: `cap = max(4, int(diagonal / piece_size))` with
     `piece_size = 2 m`. Without the cap, the relative threshold makes *small*
     meshes split into many pieces smaller than the clearance. Those pieces add
     constraints and cost without adding accuracy.
   - Runs `coacd.run_coacd(Mesh(V, F), threshold=0.03, preprocess_mode="auto", max_convex_hull=cap, seed=0)`.
   - Drops degenerate pieces (fewer than 4 vertices, or matrix rank below 3),
     because they have no volume and MuJoCo can't hull them.
   - Writes each piece as `ISS_coacd_<i>_<k>.obj`.
3. Writes `ISS_coacd.xml`:
   - **visual** class: group 2, `contype=0`, `conaffinity=0`, `mass=0`, meshes loaded from the upstream folder with relative paths
   - **collision** class: group 3 (hidden by the viewer), `mass=0`, `inertia="shell"`. Mass is 0 so the pieces don't change the ISS's inertial properties, which come from `<inertial>` on `iss_main`.
4. Writes `collision_avoidance_coacd.xml`, a text copy of
   `collision_avoidance.xml` with the `<model>`/`<attach>` lines pointing at
   `ISS_coacd`. An `assert` fails loudly if the upstream file changes.

### Result

| mesh | 0 | 1 | 2 | 3 | 4 | 5 | total |
|---|---|---|---|---|---|---|---|
| pieces | 5 | 12 | 8 | 47 | 19 | 6 | **97** |

- Volume is **3.4 %** of the 6 fat hulls.
- 98.5 % of the original mesh vertices lie inside a piece, and the rest lie within 0.9 m of one. The 2 m clearance covers that error.

`USE_COACD = False` in `initial_planner.py` switches back to the 6 fat hulls,
which is useful as a sanity comparison.

---

## 6. Stage 1 – the collision model and `is_free`

### `make_collision_model(xml, "iss_main", "soyuz")` (in `collision_avoidance.py`)

This builds a *plain MuJoCo* (not mjorbit) copy of the scene, used only for
geometry queries:

1. Contacts are re-enabled (`mjDSBL_CONTACT` off).
2. **NATIVECCD is disabled.** MuJoCo's native convex collision reported false
   contacts on the big ISS meshes; the libccd fallback does not.
3. Contact filtering is rewired. Every collision geom whose root body is
   `iss_main` gets `contype=1, conaffinity=2`. Every collision geom under
   `soyuz` gets `contype=2, conaffinity=1`. All other geoms get 0. MuJoCo
   collides a pair only if `(contype_a & conaffinity_b) || (contype_b & conaffinity_a)`,
   so ISS–ISS and Soyuz–Soyuz pairs never collide. Only ISS–Soyuz pairs are
   tested.

### Clearance through margins (`PathPlanner.__init__`)

```python
m.geom_margin[coll] = CLEARANCE      # 2 m on every obstacle and chaser collision geom
```

With a margin, `mj_collision` also reports pairs that are *closer than*
2 m, with `contact.dist` equal to their real gap. So one call answers
"is anything within 2 m?":

```python
def is_free(r):
    d.qpos[:] = to_qpos(r)
    mj_kinematics(m, d)          # place all geoms
    mj_collision(m, d)           # contacts for pairs closer than the margin
    return not (d.contact.dist[:d.ncon] < CLEARANCE).any()
```

### `edge_free(a, b)`

This checks points every `EDGE_RESOLUTION = 0.5 m` along the segment, both
ends included, and stops at the first blocked point. The spacing must be
smaller than the thinnest obstacle piece, or an edge can "tunnel" through
it. With a 2 m clearance, a 0.5 m step can't skip a wall.

### Accuracy findings (verified with an exact LP)

- **Overlap detection is exact.** An exact separating-hyperplane LP agreed with
  `is_free` on every tested pose.
- **The clearance *value* is only good to about ±0.1 m.** The gap reported for
  pairs inside the margin comes from the GJK/EPA path and isn't exact. That is
  why the planner's corridor adds `CORRIDOR_BUFFER = 0.1 m`, and why `report()`
  double-checks flagged points with the exact LP gap (section 12).
- `mj_geomDistance` is **not** used. On these meshes it gave 118 false
  overlaps out of 300 test poses.

---

## 7. Stage 2 – RRT-Connect

**Code:** `PathPlanner.plan(start, goal, rng)`.
**Reference:** Kuffner & LaValle, "RRT-Connect: An Efficient Approach to
Single-Query Path Planning", ICRA 2000.

### Problem

Find a polyline from `start` (the chaser port's XML pose, port-relative) to
`goal` (the hold point) in the 3-D configuration space `r ∈ BOUNDS = [−150, 150]³ m`.
Every point must be `is_free`, with the chaser at the fixed docking attitude.
The configuration space is only 3-D because attitude is fixed.

### Data structures

There are two trees, each `{"pts": [points], "par": [parent indices]}`, with
root parent `−1`. Tree A starts at `start` and tree B at `goal`.

### Sub-routines

- **nearest(tree, q):** brute-force argmin of squared distance. That is fine
  for a few hundred nodes; use `cKDTree` for thousands.
- **extend(tree, q):**
  1. `p` = nearest node. Step toward `q` by at most `STEP = 5 m`: `new = q`
     if `|q − p| ≤ STEP`, otherwise `new = p + STEP·(q − p)/|q − p|`.
  2. If `edge_free(p, new)`, add `new` with parent `p`. Return `reached` if
     `new == q`, otherwise `advanced`.
  3. Otherwise return `trapped`.
- **connect(tree, q):** call `extend` repeatedly until the result is not
  `advanced`. This greedy step is what makes RRT-Connect fast in open space:
  one tree runs straight at the other until it's blocked.
- **walk(tree, i):** follow parents from node `i` back to the root.

### Main loop (up to `MAX_ITERS = 5000`)

1. **Sample.** With probability 5 % (goal bias), `q` is the *other* tree's
   root. Otherwise `q ~ Uniform(BOUNDS)`.
2. **Extend** tree A toward `q`.
3. If that wasn't `trapped`, **connect** tree B toward A's new node.
4. If connect `reached` it, the trees touch. The path is:
   - `walk(A, new)` reversed (A's root up to the meeting node)
   - followed by `walk(B, meeting)` without its first element (the duplicated meeting node)
5. Because the trees swap roles each iteration, A may be the goal tree. If
   `path[0] ≠ start`, reverse the path.
6. **Swap** A and B.

Both trees are saved to `self.trees` on success *and* on failure, so the viewer
can show where the search got stuck. Before the loop, `start` and `goal` are
checked with `is_free`. A failure there raises immediately, because then the
endpoints are the problem, not the search.

### Properties and assumptions

- **Probabilistically complete.** If a path with positive clearance exists,
  the chance of finding it goes to 1. It is **not optimal.** The path is
  whatever the random samples produced (≈245 m here vs. a straight-line
  distance of ≈100 m). The optimizer fixes this.
- **Seeded** (`SEED = 0`), so runs are reproducible.
- **Geometric only.** It ignores dynamics, fuel and time. The ISS is static
  in this search.
- **Why RRT at all, if IPOPT refines it?** IPOPT and SCP are *local*. The
  sampler picks the **homotopy class**: which side of the truss, above or
  below the arrays. It also gives a collision-free starting reference for
  the corridor, so the first round's planes are well-defined. A cold start
  (straight line through the station) gives planes built around a colliding
  trajectory, and the solver can't make the line move across the station.
  On a *fixed* corridor, warm vs. cold barely differ in speed (39 vs. 41
  iterations). The RRT's value is **feasibility and topology**, not raw
  solve speed.

---

## 8. Stage 3 – shortcutting

**Code:** `PathPlanner.shortcut(path, rng, iters=200)`.

The standard random shortcut:

```
repeat 200 times:
    pick two random indices i < j with j − i ≥ 2
    if edge_free(path[i], path[j]):
        delete everything strictly between i and j
```

Every replacement edge is collision-checked, so the result stays feasible. The
path can only get shorter, since a straight segment is never longer than the
polyline it replaces. Here it goes from 245 m to **189 m**.

---

## 9. Stage 4 – time parameterization (the warm start)

**Code:** `time_parameterize(path, N)`, returns `(T, guess)`.

The solver works on a time grid of `N = 40` shooting intervals. It needs a total
time `T` and a guess for the state `x_k = [r_k, v_k]` at each node and the
thrust `u_k` on each interval.

### Arc length

```
s_0 = 0,   s_i = s_{i−1} + |p_i − p_{i−1}|,   L = s_K
```

### Trapezoidal speed profile

The profile accelerates at `A_MAX` from rest to `V_MAX`, cruises, then decelerates
to rest:

```
t_acc = V_MAX / A_MAX                d_acc = ½ A_MAX t_acc²
if L ≥ 2 d_acc:   T = 2 t_acc + (L − 2 d_acc) / V_MAX           (trapezoid)
else:             v_peak = √(A_MAX L),  t_acc = v_peak/A_MAX,  T = 2 t_acc   (triangle)

s(t) = ½ A t²                       for t < t_acc
     = d_acc + v_peak (t − t_acc)   for t_acc ≤ t ≤ T − t_acc
     = L − ½ A (T − t)²             for t > T − t_acc
```

With `V_MAX = 0.5 m/s` and `A_MAX = 0.5·400/7000 ≈ 0.0286 m/s²`:

- `t_acc ≈ 17.5 s` and `d_acc ≈ 4.4 m`
- for L = 189 m, **T ≈ 396 s**

`A_MAX` is *half* the thrust authority, which leaves room for the controller
to correct errors.

### Sampling

- `t_k = linspace(0, T, N+1)`
- `pos_k = path interpolated at arc length s(t_k)`, per axis, with `np.interp`
- `vel_k = np.gradient(pos, t)`, then forced to `vel_0 = vel_N = 0` (start and end at rest)
- `u_k = MASS · (vel_{k+1} − vel_k) / Δt` (Newton's law, *ignoring* the small CW gravity-gradient term; IPOPT corrects it)
- `x = [pos, vel]`. The order matters: `DockingSolver`'s state is `[r, v]`.

The dict `{t, x, u}` has the **same layout `DockingSolver.solve` returns**, so it
can be passed as `guess=`.

> Note: the guess is *not* exactly feasible. Interpolating corners, using finite
> differences, and omitting gravity all break the shooting constraints slightly.
> That's fine for a warm start, which only needs to be near a solution, but it
> is not a trajectory you could fly open-loop.

---

## 10. Stage 5 – the trajectory optimizer (DockingSolver)

**File:** `straight_dock_solver.py` (John's, unchanged).

### Dynamics: Clohessy–Wiltshire in non-rotating axes

For a chaser near a reference (chief) on a circular orbit of radius `R` and
mean motion `n = √(μ/R³)`, the relative acceleration from gravity, linearized
to first order in `r/R`, is the **gravity gradient**:

```
r̈ = −μ (R + r)/|R + r|³ + μ R/|R|³ ≈ (μ/R³)(3 r̂ r̂ᵀ − I) r = n² (3 r̂ r̂ᵀ − I) r
```

Here `r̂(t)` is the chief's radial unit vector. Because the planning frame is
**non-rotating** (world is parallel to ECI), there are no Coriolis or
centrifugal terms. Those appear only when CW is written in rotating LVLH. The
frame's rotation is instead carried by `r̂(t)`, which rotates at `n`:

```
r̂(t) = cos(n t) ê_r + sin(n t) ê_t          (radial_directions)
```

Here `ê_r = R_eci/|R_eci|` and `ê_t` is the in-plane along-track direction. Adding
thrust, the model is

```
ṙ = v,     v̇ = G(t) r + u / m,     G(t) = n² (3 r̂ r̂ᵀ − I)
```

At 400 km altitude, `n ≈ 1.13e-3 rad/s` (a 92.6 min period), so over a 400 s
plan the gravity gradient gives at most cm/s-level corrections. The model is
**linear**, which matters for the corridor (section 11).

The model ignores J2, drag, SRP and the nonlinearity in `r/R`, all of which
are present in the simulation. The tracker absorbs them.

### Transcription: direct multiple shooting with RK4

- Decision variables: `X ∈ ℝ^{6×(N+1)}` (states at the nodes) and
  `U ∈ ℝ^{3×N}` (thrust, **piecewise constant** per interval).
- `G_k` is evaluated at each interval's midpoint time and passed as a
  **parameter**, so the problem stays linear in the decision variables.
- Continuity constraint per interval, one RK4 step of length `Δt = T/N`:

```
k1 = f(x_k, u_k), k2 = f(x_k + Δt/2 k1, u_k), k3 = f(x_k + Δt/2 k2, u_k), k4 = f(x_k + Δt k3, u_k)
x_{k+1} = x_k + Δt/6 (k1 + 2k2 + 2k3 + k4)
```

Multiple shooting (rather than single shooting) keeps each step's sensitivity
local. That makes the problem better conditioned, and it lets a guess state
trajectory be imposed even if it isn't dynamically consistent.

### Cost: L1 fuel, written smoothly

Fuel for per-axis thrusters is `Δv = Σ_k Δt Σ_i |u_ik| / m`. The absolute value
is non-smooth, so it is split exactly:

```
u = U⁺ − U⁻,   U⁺, U⁻ ≥ 0,   minimize Δt Σ (U⁺ + U⁻) / m
```

At the optimum, at most one of `U⁺_ik, U⁻_ik` is non-zero for each `(i, k)`
(otherwise both could be reduced). So the cost equals the L1 norm. L1 fuel
gives **bang-off-bang** thrust (burn, coast, burn). Here it shows up as coasting
arcs with short burns.

### Constraints

| Constraint | Form | In this pipeline |
|---|---|---|
| initial state | `X_0 = x0` | from the guess (the start, at rest) |
| dynamics | RK4 equality per interval | yes |
| thrust | `0 ≤ U± ≤ thrust_max` per axis | `THRUST_MAX/√3 ≈ 231 N` per *world* axis |
| approach cone | `|r_lat|² ≤ (tan θ · s + r0)²`, `s ≥ 0` | **off** (`cone_deg=None`) |
| keep-out sphere | `|r|² ≥ keep_out²` | "before" solve only (20 m); the corridor solver has it off |
| final state | `X_N = xf` | `xf = [hold point, 0]`: arrive at rest at the hold point |

**Why `THRUST_MAX/√3`?** The solver limits each *world* axis. The real
thrusters limit each *body* axis, and the body is rotated relative to world.
A world vector with components no larger than `F/√3` has norm no larger than
`F`, so every body component is no larger than `F` **for any rotation**. That
is conservative but always feasible.

### Solver: IPOPT

IPOPT is a primal-dual interior-point method for NLPs (Wächter & Biegler, 2006).
Each iteration solves a Newton system of the KKT conditions with log-barriers
on the inequalities. Options: `tol = 1e-8`, `mu_strategy = adaptive`, MUMPS
linear solver. CasADi provides exact derivatives (automatic differentiation).
The corridor problem is in fact an **LP**: linear dynamics, linear
constraints and a linear cost. IPOPT solves it as an NLP that happens to be
linear, which is robust but not the fastest option (see section 20).

### Warm start (`solve(..., guess=, shift=)`)

The guess's `x` and `u` are re-sampled onto the new time grid (shifted by
`shift` seconds, for receding-horizon use) and passed to `set_initial`. `U±`
start at `max(±u, 0)`. With `guess=None`, the default is a straight line at
constant velocity with zero thrust.

### Output

`dict(t, x (N+1, 6), u (N, 3), fuel [m/s], success, status, iterations, solve_time)`.
If IPOPT fails, the last iterate is returned with `success=False`.

---

## 11. Stage 6 – the safe corridor (Corridor + CorridorSolver)

This is the core of collision avoidance. IPOPT can't use "MuJoCo says these
meshes are 2 m apart" as a constraint: it is non-smooth, has no derivatives,
and is non-convex. The corridor replaces it with **linear inequalities** that
are *sufficient* for clearance.

### 11.1 Geometry preparation (`Corridor.__init__`)

1. Every collision geom is split into obstacle geoms (root `iss_main`) and
   robot geoms (root `soyuz`).
2. For each geom, the mesh vertices are transformed to world
   (`geom_xpos + V · geom_xmatᵀ`), reduced to their **convex hull vertices**
   (`scipy.spatial.ConvexHull`), and made relative to the ISS port. This
   is exactly the shape MuJoCo collides.
3. **Chaser.** With the port at `r = 0` and the planning attitude, the hull of
   *all* chaser pieces together is `self.chaser`. Using one convex shape for
   the chaser is conservative, because the union's hull contains the pieces.
   With the port at `r`, the chaser is `chaser + r`, since attitude is fixed.
4. **Obstacles.** One vertex array per ISS piece (97 with CoACD), at its XML pose.
5. **Bounding spheres** for pruning: chaser centre and radius, and each
   obstacle's centre and radius (centre = vertex mean, radius = farthest vertex).

### 11.2 The separating-plane LP (`_plane`)

**Fact (separating hyperplane theorem):** two compact convex sets are disjoint
if and only if a plane strictly separates them. For polytopes it is enough to
check the vertices.

Given obstacle vertices `O` and chaser vertices `C`, find the plane with the
largest margin:

```
maximize    s
over        n ∈ ℝ³, c ∈ ℝ, s ∈ ℝ
subject to  n·o ≤ c          ∀ o ∈ O      (obstacle on the low side)
            n·v ≥ c + s      ∀ v ∈ C      (chaser on the high side, s beyond)
            −1 ≤ n_i ≤ 1                   (bounds the scale; otherwise unbounded)
```

This is solved with `scipy.optimize.linprog(method="highs")`. The result is
normalized: `n ← n/|n|`, `c ← c/|n|`, `s ← s/|n|`.

- `s > 0` means they are separated, and `s` is a lower bound on their true
  distance along `n`. With the box bound instead of `|n| = 1`, `s` is a slightly
  conservative stand-in for the exact distance. In practice it is close.
- `s < 0` means they overlap.

### 11.3 Turning a plane into a linear constraint on the port

Keep the plane `(n, c)` fixed and move the port to `r`. Chaser vertex `v`
moves to `v + r`. For the chaser to stay on its side with clearance `d`:

```
min_v n·(v + r) ≥ c + d     ⟺     n·r ≥ c + d − min_v (n·v)  =:  b
```

So each plane gives **one linear inequality `n·r ≥ b`** on the port position.
This only works because the chaser **translates without rotating**. With
rotation, `n·(R(θ) v + r)` is nonlinear in θ.

`d = CLEARANCE + CORRIDOR_BUFFER = 2.1 m`. The plane's own LP margin is
returned too (`gap`), for diagnostics.

**Note on clearance semantics.** The plane guarantees that the distance *along
`n`* is at least `d`. The Euclidean distance is at least that, so the
constraint is sufficient but conservative. It never under-reports.

### 11.4 Making whole segments safe, not just nodes

Constraints at the nodes alone would let a straight segment between two safe
nodes clip a corner. Two measures prevent that:

1. **Swept chaser.** Planes for segment `k` are computed against the chaser at
   *both* ends, `C_k = (chaser + r_k^ref) ∪ (chaser + r_{k+1}^ref)`. Its convex
   hull is exactly the chaser swept along the segment, because the chaser is
   convex and translates linearly.
2. **Both ends in node k's planes.** The solver requires

   ```
   Pn[k]   · X_{k+1} ≥ Pb[k]   − S[1,k]       (node k+1 inside node k's planes)
   Pn[k+1] · X_{k+1} ≥ Pb[k+1] − S[0,k]       (node k+1 inside its own planes)
   ```

   Node `k` is inside node `k`'s planes from the previous iteration of this
   loop, or as `X_0 = x0`. Each set of planes defines a convex region (an
   intersection of half-spaces). A segment with both ends in a convex region
   lies entirely inside it, so the **straight segment k→k+1 is safe**.

   Caveat: the RK4 trajectory *between* nodes is not exactly a straight
   segment. At 5–10 m spacing and these speeds, the deviation is
   millimetre-level, far below the 2 m clearance.

### 11.5 Pruning: which hulls get planes (`lower_bound`, `build`)

With 97 pieces × 41 nodes, building every LP is too slow (≈78 s on the first
attempt). Three filters are applied in order:

1. **Bounding-sphere lower bound.** The distance from the obstacle sphere centre
   to the segment swept by the chaser's sphere centre, minus both radii. This
   never over-estimates the true gap. Hulls with a bound of at least
   `PRUNE_DIST = 25 m` get no plane.
2. **Cheap exact plane.** Take the plane normal from the hull centre toward
   the nearest point of the swept chaser centre. Using actual vertex extrema
   along it, `(C·n).min − (O·n).max` is an *exact* lower bound on the
   separation along that direction. If it exceeds `TRUST_RADIUS + clearance`,
   the hull can't be reached this round, so it is skipped without an LP.
3. Only the remaining close hulls get the real max-margin LP.

The result is about 284–405 planes per round, built in 1–1.7 s.

**Why skipping hulls is safe: the trust region.** `CorridorSolver` limits
every node to a box of half-width `TRUST_RADIUS/√3` per axis around the
reference it was built around, so it moves at most `TRUST_RADIUS = 10 m` in
Euclidean distance. A hull skipped for being more than
`PRUNE_DIST = 25 m` away (or `TRUST + clearance` along a plane) can't come
within `25 − 10 = 15 m > 2.1 m` of a node. The code checks this:

```python
assert PRUNE_DIST - TRUST_RADIUS > CLEARANCE + CORRIDOR_BUFFER
```

The trust region also stabilizes successive convexification. The planes are
only a good model of the free space near the reference, so steps must stay
local.

### 11.6 Packing into fixed-size parameters

CasADi `Opti` problems are built once. Their constraints are fixed and only
parameter *values* change. `build` returns `normals (K, J, 3)` and
`offsets (K, J)`, where `J` is the maximum number of planes at any node.
Unused slots are padded with `0·r ≥ −1e9`, which is always true.
`CorridorSolver` is created with `J + 4` slots so that later rounds can add a
few planes without a rebuild. If a round needs more, `main()` builds a new
solver.

### 11.7 `CorridorSolver(DockingSolver)`

This subclasses John's solver without modifying it. `super().__init__` builds
the whole original problem (dynamics, thrust, `X_N = xf`, fuel) with
`cone_deg=None, keep_out=None`. The subclass then adds, on the same `Opti`:

- parameters `Pn[k] (J×3)`, `Pb[k] (J)` for k = 0..N, and `Ref (3×(N+1))`
- variables `S (2×N) ≥ 0`, one **slack** per node and constraint set
- the two plane constraints per node (above) and the trust box
- a new objective, `fuel + 1e3 · ΣS`. This replaces the parent's objective;
  `Opti.minimize` overwrites it.

**Why slack?** If the corridor is momentarily infeasible (for example, the
trust region is too small to get around a corner this round), a hard
constraint would make IPOPT fail with no useful output. With heavily
penalised slack, the solve always succeeds and `max_slack` reports exactly how
much the plan violates. At 1e3 per metre against about 1.5 m/s of fuel, any
feasible plan wins. A round is accepted only if `max_slack < 1e-6`.

`solve(...)` pads the planes, sets the parameters, calls the parent's `solve`
(which handles the warm start), and adds `max_slack` to the result.

### 11.8 Successive convexification (the loop in `main`)

```
ref  = guess positions (from the RRT), warm = guess, best = None
for round in 1..SCP_ROUNDS (4):
    planes = Corridor.build(ref)                      # around the latest plan
    new    = CorridorSolver.solve(x0, T, ..., planes, guess=warm, xf=hold)
    ok     = success ∧ max_slack < 1e-6 ∧ every node and edge free (report)
    if ok and fuel(new) < fuel(best): best = new
    if not ok or improvement < 0.5 %: stop
    ref, warm = new positions, new
```

Each round's problem is convex (an LP), so it is solved to global optimality
*within its corridor*. The corridor is then rebuilt around the new solution.
That lets the planes "slide" with the trajectory, so the next round can
shorten corners the previous planes had cut off. Fuel goes down
monotonically in practice (1.914 → 1.633 → 1.537 → 1.508 m/s), but SCP is not
guaranteed to improve, which is why the **best feasible round** is kept.

This is the same idea as the corridor or safe-flight-corridor methods in
quadrotor planning (e.g. Liu et al. 2017; Deits & Tedrake's IRIS 2014) and
the SCvx / GuSTO family in spacecraft trajectory optimization (Mao, Szmuk &
Açıkmeşe; Bonalli et al.). Ours is the simplest variant: one plane per
nearby hull, from a max-margin LP.

---

## 12. Stage 7 – verification (`report`)

Every solve (the "before" solve and each corridor round) is checked
independently against the real hulls:

```python
def free(p):  # is_free, confirmed by the exact LP gap where is_free flags a point
    return planner.is_free(p) or check_gap.gap(p) >= CLEARANCE
nodes_free = Σ free(node)                               # 41 nodes
edges_free = Σ all(free(p) for p in 11 points on edge)  # 40 edges
```

`check_gap = Corridor(planner)` has clearance exactly `CLEARANCE`. Its `gap(r)`
is the minimum LP margin to all hulls whose bounding-sphere bound is within
`clearance + 5 m`, which is a lower bound on the true distance. The fallback
exists because `is_free`'s gap reading is only good to about 0.1 m (section 6).

---

## 13. Stage 8 – flying the plan (PlanTracker, fly_headless)

### The simulation (`fly_headless`)

- `collision_avoidance.compile_model(0.01, XML_PATH)` injects
  `<mjorbit use_j2 use_drag use_srp use_magnetic>`. So the flight has **all**
  perturbations, not just the CW model the planner used.
- Reference orbit: circular, 400 km altitude, 51.6° inclination.
- **Both** spacecraft are free bodies. The ISS is passive (no control).
- The simulation runs for `T + FLY_HOLD (60 s)` at 10 ms steps, with
  `data.ctrl = tracker(data, data.time)` before each `mjo_step`.
- Every `COLLISION_EVERY = 10` steps, the **actual** `qpos` is copied into
  the collision model (with the chaser's real attitude, not the planning one),
  `mj_collision` is run, and the minimum `contact.dist` and the first overlap
  (dist < 0) are recorded.
- It prints the tracking error, end state at the hold point, fuel flown (same
  L1 measure), thrust saturation percentage, minimum gap and overlap.

### The controller (`PlanTracker.__call__`)

**State estimate (`state`).** `qpos`/`qvel` are copied into a plain MuJoCo
model. It then calls `mj_kinematics`, `mj_comPos`, `mj_comVel`, and
`mj_objectVelocity` for both port sites, which gives world-axis linear
velocities at the sites. From these:

```
r = p_chaser_site − p_target_site,   v = v_chaser_site − v_target_site
```

This uses ground truth rather than sensors, and it is current (sensordata
would lag a step). It also returns the world-from-body `R`, the attitude error,
and the body rate `qvel[3:6]`.

**Translation (John's `track`):**

```
x_ref(t) = plan state interpolated at t
u_ff     = plan thrust of the current interval (0 after the plan ends)
F_world  = u_ff + m (ω_n² e_r + 2 ζ ω_n e_v),   e = x_ref − x,   ω_n = 0.2 rad/s, ζ = 1
F_body   = clip(Rᵀ F_world, ±400 N)
```

This is a critically damped PD with a 5 s time constant, plus feedforward.
After `T`, `x_ref` stays at the hold point (np.interp clamps), so the same law
**holds** there.

**Attitude (John's PD from `align_approach_sim.py`):**

```
e   = attitude_error(q, q_ref)    # rotation vector (body frame) taking q_ref to q
τ   = clip(−J (ω_a² e + 2 ω_a ω), ±150 N·m),   ω_a = 0.1 rad/s, J = diag(1e4, 3e4, 3e4)
```

This is critically damped with a 10 s time constant. `attitude_error` uses
`q_ref⁻¹ ⊗ q`, flips the sign for the short way round, and converts to a
rotation vector with `mju_quat2Vel`. The chaser starts **28° off** the
planning attitude and rotates to it early in the flight (the time constant is
about 10 s, but the 150 N·m torque limit slows a large turn). The planner
assumed it was already there, which is the main reason the flown gap (1.93 m) is a
little below the planned 2.1 m.

**Output:** `ctrl = [F_body (3), τ (3)]`.

---

## 14. Stage 9 – the viewer (PlannerViz)

`PlannerViz(viz_data, planner).run()` opens the standard `MjOrbitViewer`
(viser, http://localhost:8080) on the same XML, **paused**, so the bodies sit
where the planner assumed. It draws these layers, each with a checkbox in the
"Planner" sidebar folder:

| Layer | Colour | What |
|---|---|---|
| obstacle hulls | red | the convex pieces MuJoCo collides (normally hidden in group 3) |
| robot hulls | blue | chaser pieces |
| markers | white / green / yellow | port and docking axis, start, hold point |
| bounds | grey | RRT sampling box |
| trees | cyan / magenta | start and goal RRT trees |
| raw path | orange | RRT-Connect output |
| path | yellow | after shortcutting |
| guess | white | the 41 timed guess nodes |
| plan_nocorr | grey | "before": keep-out-sphere-only plan (goes through the ISS) |
| spheres | purple | that plan's 20 m keep-out sphere |
| plan | green | best corridor plan |
| corridor | mint | the closest plane at each node (drawn as small walls) |
| flown | blue | the headless flight's actual port trajectory |
| ghost | light blue | chaser hulls you slide along the path |

The viewer's `run()` is given `action_fn = PlanTracker(planner, flight_plan)`,
so pressing **Resume** flies the plan live with the same controller as the
headless run.

`src/viewer` is upstream and backend-agnostic. All drawing is done from
`initial_planner.py` through the viewer's `server` (viser) handle.

---

## 15. How `main()` strings it together

1. `planner = PathPlanner()` builds the collision model and geometry, and prints the dock axis and port offset.
2. `start = soyuz_dock_site − iss_dock_site` (XML pose) and `goal = 30 m · dock_axis`.
3. `raw = plan(start, goal, rng)`, then `path = shortcut(raw, rng)`.
4. `T, guess = time_parameterize(path, 40)`. It prints the lengths, `T`, the guess's maximum thrust, the number of free guess nodes, and the guess fuel.
5. **Before:** `DockingSolver(..., keep_out=20)` gives the plan with only the sphere, and `report`s it. This shows *why* the corridor is needed.
6. **After:** the SCP loop of section 11.8 keeps `best`.
7. **Warm vs. cold:** solve the *same* final corridor twice, from the RRT guess and from `guess=None`, then print the iterations and times. This compares the solver with itself on an identical problem.
8. **Fly:** `fly_headless(planner, best)`.
9. `PlannerViz(viz_data, planner).run()` runs at the end, whether or not earlier stages succeeded.

`run_stage(label, fn, *args)` wraps each stage. If one raises, it prints the
traceback and returns `None`, so later stages are skipped but the viewer still
opens with whatever exists. That is useful for debugging a failed search
(the trees are still drawn).

---

## 16. Results (seed 0)

CoACD scene, `USE_COACD = True`:

| Quantity | Value |
|---|---|
| RRT raw path | 245 m |
| after shortcut | 189 m |
| horizon `T` | 396 s |
| keep-out-only plan | nodes free 35/41 (**passes through the ISS**) |
| corridor round 1 → 4 fuel | 1.914 → 1.633 → 1.537 → **1.508 m/s** |
| every round | 41/41 nodes and 40/40 edges clear, slack 0 |
| planes per round | 284–405, built in 1.0–1.7 s |
| IPOPT per round | ≈0.65 s |
| warm vs. cold (same corridor) | 39 it / 542 ms vs. 41 it / 609 ms |
| flight: tracking error | max 0.40 m |
| flight: end | at the hold point, at rest |
| flight: fuel | 1.685 m/s (plan 1.508; the extra is attitude transient + perturbations) |
| flight: min gap / overlap | **1.93 m, no overlap** |
| total wall time | ≈19 s planning, plus the flight |

With fat hulls (`USE_COACD = False`), the same code gives 1.812 m/s,
collision-free, and a 1.96 m minimum flight gap. CoACD's tighter geometry
saves about 17 % fuel, because the plan can cut closer to the real structure.

---

## 17. Every constant, and how to tune it

| Constant | Value | Meaning | Tuning notes |
|---|---|---|---|
| `USE_COACD` | True | choose the CoACD or fat-hull scene | |
| `XML_PATH` | derived | scene file | |
| `OBSTACLE_BODY` / `ROBOT_BODY` | `iss_main` / `soyuz` | top-level bodies (all children included) | change for a new scene |
| `TARGET_SITE` / `ROBOT_SITE` | `iss_dock_site` / `soyuz_dock_site` | port frames; dock axis = −x of the target site | |
| `HOLD_DISTANCE` | 30 m | goal on the docking axis | must be is_free |
| `BOUNDS` | ±150 m per axis | RRT sampling box around the target port | must contain start, goal and a way around |
| `STEP` | 5 m | RRT extension length | larger: faster in open space, more failed extensions near structure |
| `EDGE_RESOLUTION` | 0.5 m | spacing of edge checks | keep below the thinnest obstacle piece |
| `CLEARANCE` | 2 m | required chaser–ISS gap | must exceed tracking error plus geometry error (CoACD ≤ 0.9 m) |
| `MAX_ITERS` | 5000 | RRT iterations | |
| `SEED` | 0 | reproducibility | |
| `MASS` | 7000 kg | Soyuz mass (XML) | |
| `V_MAX` | 0.5 m/s | guess cruise speed | sets `T`. Slower means longer and cheaper; real operations use about 0.1–0.3 m/s near a station |
| `A_MAX` | 0.5·400/7000 m/s² | guess acceleration | half the authority, which leaves margin |
| `THRUST_MAX` | 400 N | per body axis (XML) | solver gets `/√3` per world axis |
| `KEEP_OUT` | 20 m | "before" solve's sphere | reference only |
| `N_SOLVER` | 40 | shooting intervals (node spacing ≈ 5–10 m here) | more nodes: finer corridor, slower solve |
| `SCP_ROUNDS` | 4 | maximum corridor rounds | fuel still falling at round 4; try 6–8 |
| `CORRIDOR_BUFFER` | 0.1 m | extra plane clearance | covers is_free's ±0.1 m reading |
| `PRUNE_DIST` | 25 m | hulls beyond this get no plane | must satisfy the assert |
| `TRUST_RADIUS` | 10 m | maximum node move per round | bigger: faster convergence, more planes |
| `SIM_TIMESTEP` | 0.01 s | physics step | |
| `FLY_HOLD` | 60 s | hold time after the plan | |
| `COLLISION_EVERY` | 10 | steps between hull checks in flight | |

Constraint between constants: `PRUNE_DIST − TRUST_RADIUS > CLEARANCE + CORRIDOR_BUFFER` (asserted).

---

## 18. All assumptions and known limitations

**Geometry**

1. **The ISS is static while planning.** It is frozen at its XML pose. In
   flight it is a free body, and gravity-gradient torque rotates it about
   2° over the run, which this case tolerates. A spinning ISS (tested at
   0.0011 rad/s) collided at t ≈ 213 s, because the corridor doesn't move with
   it. Rotation support was deliberately reverted for now.
2. **The chaser attitude is fixed** at the docking attitude for the whole
   plan. This is what makes the corridor linear. The real chaser starts 28°
   off and turns early in the flight.
3. **The chaser is one convex hull** (its pieces merged), which is conservative.
4. **CoACD approximates the ISS.** 1.5 % of vertices lie up to 0.9 m outside
   any piece, which the 2 m clearance covers. The decomposition is of the
   *lowpoly* meshes, not the real station.
5. **Only nodes and straight segments are certified,** not the RK4 arcs
   between nodes (millimetre-level difference).

**Dynamics**

6. **Linearized CW relative motion about a circular reference orbit.** It
   assumes a circular orbit and `|r| ≪ R`. J2, drag, SRP and magnetic effects
   are not modelled in the plan but are in the simulation.
7. **The chief is the scene origin.** `circular_orbit_eci` puts the
   reference orbit at true anomaly 0, and the ISS sits on it.
8. **Piecewise-constant thrust** per interval (`T/N ≈ 10 s`). There is no
   minimum impulse bit and no thruster geometry or plume model.
9. **Per-axis thrust in world axes, `F/√3`.** This is conservative for any
   attitude.
10. **The mass is constant.** Propellant use is ignored (about 4 kg at 1.6 m/s with Isp ≈ 300 s, about 0.05 % of the mass).

**Control and estimation**

11. **Perfect state knowledge**: ground-truth `qpos`/`qvel`, no sensor noise.
12. **No replanning.** One plan is followed open-loop in reference, with PD
    feedback. Disturbances are rejected only by tracking.
13. **No final approach or latch.** The pipeline stops at the 30 m hold point.
    John's `align_approach_sim.py` has the approach phase. The weld
    `dock_latch` exists in the XML but isn't used here.

**Algorithmic**

14. **RRT is not optimal,** and the homotopy class it picks is random (seed).
    SCP only refines within that class.
15. **SCP is local, and convergence is not proven** for this setup. The best
    round is kept; fuel is still decreasing at round 4.
16. **The solve is not real time** as an online MPC: ≈19 s total, ≈0.65 s per IPOPT
    LP plus 1–1.7 s of plane building in Python.

---

## 19. How to run it

From the repository root:

```bash
pixi run python examples/docking/initial_planner.py
```

Then open http://localhost:8080. The terminal prints every stage. The viewer
opens paused with all layers drawn; press **Resume** to fly the plan live.

To regenerate the CoACD pieces (only needed if the ISS meshes or settings change):

```bash
pip install --target /path/to/coacd_pkgs coacd
```

```bash
PYTHONPATH=/path/to/coacd_pkgs python3 -S examples/docking/make_coacd_iss.py --threshold 0.03 --piece-size 2.0
```

Lint (project rules):

```bash
pixi run lint
```

---

## 20. Future use: extending the pipeline

### 20.1 A new scene (e.g. Endurance + Ranger)

Most of the code is scene-agnostic. It needs:

1. **Models.** Convert the meshes to OBJ, write a MuJoCo XML for each craft,
   each with a free joint, `<inertial>`, a docking-port **site** whose −x axis
   points out of the port, and body-frame thrust/torque motors. Make a scene XML
   like `collision_avoidance.xml` (new file).
2. **Collision geometry.** Generalize `make_coacd_iss.py` (paths and the regex
   for visual geoms) and run CoACD on the target. The chaser can also be
   decomposed. The planner already merges chaser pieces into one hull.
3. **Constants.** Set `OBSTACLE_BODY`, `ROBOT_BODY`, `TARGET_SITE`,
   `ROBOT_SITE`, `MASS`, `THRUST_MAX`, `HOLD_DISTANCE`, `BOUNDS`, and
   `CLEARANCE` (scale with the structure).
4. **Rotation.** The Endurance spins (about 7 rad/s in the film). A hub port
   *on the spin axis* rotates in place, so in a frame **co-rotating** with the
   target the port is fixed. Then:
   - plan RRT and the corridor in the target body frame (the geometry is static there)
   - add the rotating-frame terms (Coriolis `−2ω×v`, centrifugal `−ω×(ω×r)`) to the solver's dynamics; they are still linear in `[r, v]` for constant ω
   - make the chaser attitude match the spin (`q_ref(t)` rotating), so its hull is fixed in the target frame and the corridor stays linear
   - the matching burn is the expensive part (closing on a port at 7 rad/s needs the chaser to spin up first)

### 20.2 A rotating or moving target, generally

Plan in the target's body frame and predict its attitude over the horizon.
For slow tumbles, the planes can be built per node at the *predicted* target
pose (the obstacle vertices rotate, but the constraint is still linear in `r`
at each node). Replan as the prediction drifts.

### 20.3 Replanning (receding horizon)

`DockingSolver.solve(..., guess=prev, shift=elapsed)` already supports warm
starts in time. A loop would be:

- every few seconds, re-solve from the measured state with the corridor rebuilt around the shifted previous plan
- keep `T_left` shrinking, as John's `Controller` does in `straight_dock_sim.py`

Per-replan cost today is about 1–2 s for planes plus 0.6 s for the solve. For
real time:

- build planes only for nodes that changed
- vectorize `_plane`, or replace it with a GJK-based closest-point plane
- solve the LP with a dedicated QP/LP solver (HiGHS, OSQP, Clarabel) or **acados** (SQP-RTI, condensing, about ms per iteration for this size)

The problem is an LP, so a warm-started simplex or ADMM solver would be far
faster than IPOPT.

### 20.4 Completing the mission

1. Hold at 30 m (done).
2. **Align and approach:** John's phase logic in `align_approach_sim.py`
   (cone constraint, `dock_speed = 0.05 m/s`).
3. Contact and latch: enable the `dock_latch` weld when the port gap is below 2 cm.
4. Abort safety: passive-safe trajectories (a failed burn drifts away, not into
   the target). Check the CW free-drift from each node against the corridor.

### 20.5 Other planners

- **FMT\* / RRT\*:** asymptotically optimal, so the initial homotopy class is
  less random. A kinodynamic version with two-impulse CW steering would make
  the guess dynamically consistent. That is only useful if the SCP stage is
  the bottleneck, which it currently is not.
- **Multiple homotopies:** run RRT with several seeds, run SCP on each, and
  keep the cheapest. This is easy and parallel.

### 20.6 Using pieces of this elsewhere

| Piece | Reusable as |
|---|---|
| `make_coacd_iss.py` | a convex-decomposition step for any mesh obstacle |
| `PathPlanner.is_free` / `edge_free` | clearance queries for any MuJoCo scene (margins trick) |
| `plan` / `shortcut` | a generic 3-D RRT-Connect with a callback collision checker |
| `Corridor` | separating-plane constraints for any translating convex robot vs. convex obstacles |
| `CorridorSolver` | the pattern for adding constraints to John's solver without editing it |
| `PlanTracker` | a feedforward + PD tracker for any `{t, x, u}` plan |

---

## 21. Glossary

| Term | Meaning |
|---|---|
| **chief / reference orbit** | the circular orbit the scene origin follows (`data.orbit`) |
| **world frame** | MuJoCo frame: chief-centred, axes parallel to ECI (GCRF) |
| **LVLH** | local-vertical/local-horizontal rotating frame (not used for planning here) |
| **CW / Hill's equations** | linearized relative motion about a circular orbit |
| **hold point** | the station-keeping point 30 m out on the docking axis |
| **convex hull** | smallest convex set containing a shape; what MuJoCo collides |
| **CoACD** | approximate convex decomposition into a set of convex pieces |
| **margin** | MuJoCo per-geom distance at which contacts start being reported |
| **RRT-Connect** | bidirectional rapidly-exploring random tree with greedy connect |
| **homotopy class** | the "way around" the obstacle a path takes; local optimizers can't switch it |
| **multiple shooting** | transcription with states at every node and continuity constraints |
| **IPOPT** | interior-point NLP solver |
| **L1 fuel** | Σ |u_i| Δt / m, the Δv for independent per-axis thrusters |
| **separating hyperplane** | a plane with one convex set on each side |
| **safe corridor** | a sequence of convex regions (here: intersections of half-spaces) the trajectory must stay in |
| **SCP / successive convexification** | repeatedly convexify around the latest solution and re-solve |
| **trust region** | a limit on how far one round may move the solution |
| **slack** | a penalized variable that lets a constraint be violated, and measures by how much |
