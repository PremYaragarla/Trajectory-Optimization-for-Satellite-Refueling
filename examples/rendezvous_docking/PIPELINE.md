# Soyuz rendezvous and docking with a rotating target

This document explains everything in `examples/rendezvous_docking/`. It covers the
problem, the two dynamics models, each method (what it does, the math, the
settings), how they compare, what is known to be weak, and where to go next.

> **One-line summary.** Two families of controllers were built and compared on
> the same scenes. *Sampling-based* MPPI is robust and simple, but it spends
> 5–17× the fuel of a planner. *Optimisation-based* FMT\* + IPOPT is near
> fuel-optimal. Planned in the target's rotating frame (`rotating_dock`), it
> also docks with tumbling targets that the original `final_docking` cannot,
> on a Soyuz or the much larger Endurance. §8 explains its code in depth.
> The recommendation (§12) is to build on the rotating-frame IPOPT approach and
> earn robustness with re-planning, margins and Monte Carlo testing, rather
> than with MPPI.

---

## Contents

1. [The problem](#1-the-problem)
2. [Where everything lives](#2-where-everything-lives)
3. [Frames, units and the two dynamics models](#3-frames-units-and-the-two-dynamics-models)
4. [Collision geometry (CoACD, keep-out spheres)](#4-collision-geometry-coacd-keep-out-spheres)
5. [Method A: MPPI + hold + dock (`mppi_iss_dock.py`)](#5-method-a-mppi--hold--dock-collision_avoidancepy)
6. [Method B: rendezvous planner (`corridor_planner/`)](#6-method-b-rendezvous-planner-corridor_planner)
7. [Method C: FMT\* + IPOPT + MPPI (`hybrid_soyuz_roll.py`)](#7-method-c-fmt--ipopt--mppi-soyuz_roll_pipelinepy)
8. [Method D: rotating-frame docking (`rotating_dock/`)](#8-method-d-rotating-frame-docking-rotating_dock)
   1. [Overview](#81-overview) ·
   2. [Scene](#82-the-scene-scenepy-endurance_scenepy) ·
   3. [Target-frame model](#83-the-target-frame-model-framepy) ·
   4. [FMT\*](#84-the-fmt-warm-start-fmtpy) ·
   5. [IPOPT](#85-the-ipopt-trajectory-optimisation-ipoptpy) ·
   6. [Mission](#86-the-mission-dockpy) ·
   7. [Viewer](#87-the-viewer-view-overlay-spindown) ·
   8. [Function map](#88-function-map) ·
   9. [vs final_docking](#89-differences-from-final_docking)
9. [Results side by side](#9-results-side-by-side)
10. [Assumptions](#10-assumptions)
11. [Design choices and the literature](#11-design-choices-and-the-literature)
12. [Assessment and recommended next step](#12-assessment-and-recommended-next-step)
13. [Known limitations](#13-known-limitations)
14. [How to run everything](#14-how-to-run-everything)
15. [Glossary](#15-glossary)

---

## 1. The problem

A chaser spacecraft (a 7 t Soyuz with ±400 N thrusters per body axis and
±150 N·m reaction wheels) must reach a target's docking port and latch:

- **without hitting the target.** The chaser keeps a hull-to-hull clearance on
  the way in.
- **with little fuel.** Δv in m/s is the figure of merit throughout.
- **while the target rotates.** A slow roll about its docking axis is the easy
  case. A tumble about any axis sweeps the docking port around, so the chaser
  must chase a moving point and match a turning attitude.

Two scenes are used:

| Scene | Target | Chaser start | Perturbations | Used by |
|---|---|---|---|---|
| ISS (`mppi_iss_dock.xml`, `corridor_planner/scene.xml`) | ISS, 420 t, tumbling (default (0.1, 0.2, 0.3) °/s for MPPI, 0.2 °/s about z for the planner) | ~80 m away, beside the station | J2, drag, SRP, magnetic on | Methods A, B |
| Two Soyuz (`mppi_soyuz_roll.xml`, `rotating_dock/soyuz_scene.py`), from the `final_docking` branch | Soyuz, 7 t, J = diag(1e4, 3e4, 3e4) kg·m², CoM on its docking axis; rolls (`--spin`) or tumbles (`--tumble`) | port at (−40, −70, 5) m, at rest | off (as in final_docking) | Methods C, D, and the final_docking comparison |
| Endurance (`rotating_dock/endurance_scene.py`), from the `final_endurance` branch | Endurance ring, 500 t, 64 m, J = diag(1.468e8, 1.558e8, 2.777e8) kg·m², port on the hub 12.7 m from the CoM; rolls or tumbles | port at (−40, −70, 5) m, at rest | off | Method D, and the final_endurance comparison |

`final_docking` (branch `origin/final_docking`, John Nitsos) is the reference.
It runs FMT\* and then IPOPT, re-solved every 10 s in the world frame, to a meet
point 20 m out. There it matches the target's roll and flies a 1 m tube to the
port. It only handles a roll about the docking axis (§8).

---

## 2. Where everything lives

```
examples/rendezvous_docking/
├── mppi_iss_dock.py / .xml     Method A (also the shared MPPI controller)
├── corridor_planner/           Method B
│   ├── run.py                  pipeline: warm start → corridor SCP → fly → viewer
│   ├── config.py               every setting
│   ├── target_frame.py         TargetMotion: predicted rotation, rotating-frame M, W
│   ├── fmt.py                  FastTree (FMT*) in the target frame, cost-to-go, warm_start
│   ├── rrt.py                  RRT-Connect, shortcut, time_parameterize (older warm start)
│   ├── solver.py               TrajectorySolver: CasADi/IPOPT multiple shooting
│   ├── corridor.py             separating-plane safe corridor
│   ├── collision.py            CollisionChecker on the CoACD hulls
│   ├── tracking.py             make_sim, PlanTracker, fly
│   ├── viz.py                  browser layers
│   └── scene.xml               ISS (CoACD collision) + Soyuz
├── hybrid_soyuz_roll.py        Method C
├── mppi_soyuz_roll.py / .xml   two-Soyuz scene for the MPPI controller (needed by C)
├── rotating_dock/              Method D
│   ├── dock.py                 mission (copy of final_docking's soyuz_roll_dock.py)
│   ├── target_frame.py         TargetFrame: predicted rotation, M, W; relative_state
│   ├── fmt.py                  FMT* in the target frame (copy, modified)
│   ├── solver.py               IPOPT in the target frame (copy, modified)
│   ├── dock_viewer.py          browser viewer: Overlay, SpinDown, view
│   ├── scene.py                Scene: loads a scene XML, keep-out spheres, port states
│   ├── soyuz_scene.py          two-Soyuz scene XML (copy)
│   ├── endurance_dock.py       the same mission on the Endurance (+ post-dock spin-down in the viewer)
│   └── endurance_scene.py      Endurance scene XML (from final_endurance)
├── assets/endurance/           Endurance STL meshes (from final_endurance)
└── coacd/
    ├── make_coacd.py           offline CoACD decomposition of the ISS collision meshes
    └── iss_coacd/              97 convex pieces + ISS_coacd.xml
```

All scenes load the upstream ISS and Soyuz meshes from `examples/docking/assets/`. Nothing
outside `examples/rendezvous_docking/` was changed, apart from the README, a comment in
`pixi.toml`, and `.gitignore`.

---

## 3. Frames, units and the two dynamics models

**Units.** These scripts use SI units (m, s, kg, N), which is MuJoCo's
convention. mjorbit's orbit state (`data.orbit`) is in km and km/s. It is only
used for the reference-orbit direction and mean motion.

**World frame.** mjorbit's MuJoCo `world` frame is centred on the
chief/reference orbit. Its axes are parallel to ECI (they do not rotate with
the orbit). Free-joint `qpos`/`qvel` are offsets in this frame.

**Clohessy-Wiltshire (CW) in world axes.** This is the model final_docking and
the MPPI rollouts effectively use. A point at offset `p` from the chief feels
the linearised gravity gradient of the reference orbit:

```
p'' = G(t) p + u / m,      G = n² (3 r̂ r̂ᵀ − I)
```

Here `n` is the orbit's mean motion and `r̂(t)` is the radial direction, which
turns once per orbit. Because the axes do not rotate, there are no Coriolis
terms. This is CW written in inertial axes.

**Target frame F (rotating).** F is fixed to the target's docking port and
turns with the target. In F the target's geometry, the docking axis, the meet
or hold point and the keep-out sphere are all constant, whatever the target
does. Let `r` be the chaser port relative to the target port (in F), `c` the
target port relative to the target CoM, and `ω` the target's angular velocity
(in F). Then:

```
r'' = G_F (r + c) − ω × (ω × (r + c)) − ω' × (r + c) − 2 ω × r' + u / m
    = M (r + c) + W r' + u / m,     M = G_F − [ω]² − [ω']ₓ,   W = −2 [ω]ₓ
```

- **`G_F` is the same CW gravity gradient**, expressed in F. It is still CW;
  only the axes changed.
- **The other three terms are the frame's rotation:** centrifugal, Euler
  (angular acceleration) and Coriolis.
- **With ω = 0, M = G and W = 0.** This is exactly the world-frame model.
- **`ω(t)` is predicted** from the measured target state with Euler's
  equations: torque-free in `rotating_dock/target_frame.py`, plus the
  gravity-gradient torque in `corridor_planner/target_frame.py`. `ω` is re-measured
  at every re-plan.

**Which model to use.** Pick the frame in which the constraints are constant.

- **Roll about the docking axis:** the port, tube and spheres do not move in
  world axes either, so the world frame is simpler and exact.
- **Off-axis tumble:** in world axes the docking axis sweeps around, so the
  meet point, tube and keep-out shape are all time-varying. In F they are
  constants, and the motion goes into `M` and `W`.

**Four numerical requirements of the rotating frame** (all found the hard way):

1. **The step must be exact for the rotation.** With `M`, `W` and the thrust
   held over an interval the motion is linear, so `frame.discretize()` takes
   the exact step from a 10×10 matrix exponential (IPOPT and the reference
   both use it). A plain RK4 step is wrong once a 10 °/s target turns 90° per
   interval, and RK4 sub-steps small enough to fix that made each solve 4×
   slower.
2. **The tracking reference must be integrated, not extrapolated.**
   final_docking extrapolates a parabola from each node. That is exact in
   world axes, but in F a coasting chaser follows a curve. The parabola drifts
   about 1 m per 24 s interval, and the PD burns fuel fighting it (1.51 instead
   of 0.43 m/s). `rotating_dock.dock.dense()` integrates the plan every 0.5 s
   with its own model.
3. **…and interpolated with a cubic, not linearly.** Far off the spin axis a
   chaser at rest in space moves fast in F (ω × 70 m ≈ 12 m/s at 10 °/s) on a
   tight curve, and a straight line between the 0.5 s points cuts inside it by
   a few cm. The PD then thrusts outwards the whole way. `follow()` uses cubic
   Hermite interpolation (position from the velocities, velocity from the
   accelerations), which took the 10 °/s approach from 1.02 to 0.40 m/s.
4. **FMT\* samples must be near inertial rest, not rest in F.** Its sampled
   velocities are `−ω × ρ` (at rest in space) plus up to 0.2 m/s. Sampled
   around rest in F, every edge from the start pays to co-rotate with the
   target: that made FMT\* pick short, costly routes, and on the Endurance
   (a bigger keep-out sphere) find no path at all above 1 °/s.

**Feasibility limit.** To stay at rest in F at a point `d` from the target CoM,
off the spin axis, the chaser must supply about `ω⊥² d` of acceleration
continuously. Here `ω⊥` is the spin component across the docking axis. For
the Soyuz (33 mm/s² per axis) at the 20 m meet point (about 24 m from the
CoM), that limits `ω⊥` to roughly 2.5–3 °/s. `rotating_dock` prints this
requirement as a percentage of the available thrust.

---

## 4. Collision geometry (CoACD, keep-out spheres)

**CoACD hulls (`coacd/`).** MuJoCo collides the convex hull of each mesh. The 6
ISS collision meshes are split by material, so their hulls fill the gaps
between modules and arrays. `make_coacd.py` runs CoACD (threshold 0.03) and
splits them into 97 convex pieces that follow the real shape. The output is
committed, so `coacd` is only needed to regenerate it.

**Hull distance.** Distances use `mj_geomDistance` (libccd) on the hull pairs,
after pruning by bounding spheres. MuJoCo's `mj_collision` margin is
unreliable for large clearances: it missed about half of the 10 m cases. The
`NATIVECCD` flag is turned off because it reports false 0 m distances for
these meshes.

**Keep-out spheres** are a simple, rotation-proof stand-in for the hulls:

- **MPPI on the ISS:** a sphere about the ISS CoM for the Soyuz port. Its
  radius is the ISS hull radius (62.1 m), plus the Soyuz's reach from its port
  (8.6 m), plus the 10 m clearance: 80.7 m. The docking axis passes through the
  CoM, so the sphere meets the axis 34.8 m out, and that is the hold point.
  The sphere is centred on the CoM, so the target's rotation cannot move it.
- **Two-Soyuz scene, MPPI:** radius 24.2 m about the target CoM, which puts
  the hold point at final_docking's 20 m meet point. The hulls need only
  16.5 m (both hulls + 2 m), so this is conservative.
- **final_docking and rotating_dock:** two spheres. One is about the target
  (5.91 m, centred on its axis), the other about the chaser (5.89 m, at a
  fixed offset from its port), plus a 2 m margin. In F both are constant,
  because the chaser's attitude is locked to the target port's.

---

## 5. Method A: MPPI + hold + dock (`mppi_iss_dock.py`)

The Soyuz approaches the tumbling ISS, with all perturbations on.

**Translation only.** MPPI plans world-frame thrust only; attitude belongs to
a PD on the wheels. Thrusters are world-frame (`refsite`), so the rollouts do
not depend on attitude and are exact for translation.

**MPPI** (`MppiCemSolver`):

- **Re-planning:** every 1 s, warm-started from the previous plan shifted by
  one step.
- **Sampling:** 32 samples × 4 iterations, a 90 s horizon at 1 s per control,
  and softmax weighting with κ = 50.
- **Rollouts:** run through mjorbit on a 0.1 s-timestep copy of the model, so
  the samples see the real tumble and orbit. State: Soyuz port position and
  velocity in the ISS port frame.
- **Cost:**
  - Q = diag(1, 1, 1, 150, 150, 150) on the error from the hold point
  - Qf = diag(1000, …, 4e4, …) at the end of the horizon
  - a keep-out penalty, 1e7 · depth² per physics step inside the sphere
  - **a fuel term**, 1e6 · Σ|uᵢ|·dt / m
- **Sampling noise σ = 10 N.** This and the fuel term are what cut the fuel
  (§9). MPPI flies the weighted mean of the samples, so their noise ends up in
  the thrust. With σ = 100 N every sample carries about the same "noise fuel",
  and a fuel term cannot tell them apart.

**Modes** (in `make_controller`):

| Mode | Translation | Switches when |
|---|---|---|
| approach | MPPI | within 5 m and below 0.2 m/s of the hold point → hold |
| hold | `HoldPD` (ω_n = 0.2) at the hold point, with feedforward for a point fixed in the turning port frame: `ω'×ρ + ω×(ω×ρ) − Gρ` | 30 s inside 0.5 m / 0.05 m/s → dock (back to approach past 15 m) |
| dock | `HoldPD` on a target point sliding along the axis at `clip(0.01·s, 0.05, 0.15)` m/s, with the Coriolis term `2ω×v` | latch (0.15 m, 5°, 0.1 m/s, 0.01 rad/s) → docked; > 2 m off the axis → hold |
| docked | `HoldPD` holds the ports together; the thrusters stand in for the weld, which can't be switched on from Python | — |

**Attitude.** `AttitudePD` (ω_n = 0.1) holds the Soyuz port frame on the ISS
port frame, turning at the ISS rate, with the `ω × Jω` term.

**Δv accounting.** `DeltaV` resolves each (world-axis) thrust command into the
Soyuz body axes and integrates the per-axis sum `(|Fx| + |Fy| + |Fz|) dt / m`
per mode: the fuel of fixed body-axis thrusters, and what every planner here
minimises. It also keeps `|F| dt / m` (`l2`, a single gimballed engine, a lower
bound). It is shown in the viewer sidebar and the terminal, and logged by
`--headless`.

`make_controller(model, data, orbit, xml_path, keep_out, thrust_lim,
compile_fn)` takes any scene with the same body, site and sensor names. That
is how Methods C and the MPPI comparison reuse it.

---

## 6. Method B: rendezvous planner (`corridor_planner/`)

This flies the Soyuz to a hold point 30 m out on the ISS docking axis, with a
10 m hull clearance, as one fuel-optimal plan.

1. **Target motion** (`target_frame.py`). `TargetMotion` predicts the ISS rotation:
   Euler's equations with the gravity-gradient torque, RK4 at 0.5 s. It gives
   `M(t)`, `W(t)` (§3), and the start velocity in F of a chaser at rest in the
   world.
2. **Warm start, FMT\*** (`fmt.py`, the default).
   - **Samples:** 400 Halton samples over position and velocity (|vᵢ| ≤ 0.4 m/s).
   - **Edges:** two-impulse coasts `x_f = Φ(T)(x₀ + B dv₁) + B dv₂`, with
     cost `|dv₁| + |dv₂|`. Φ comes from the rotating-frame model frozen at
     t = 0; coast times are 30–240 s.
   - **Search:** neighbours have cost < `j_max` = 0.3 m/s, widened if the tree
     gets stuck. Edges are checked lazily every 1 s along the arc.
   - **Result:** the cheapest path becomes the initial guess. `--planner rrt`
     uses the older RRT-Connect → shortcut → trapezoidal timing instead.
3. **Trajectory optimisation** (`solver.py`).
   - **Formulation:** CasADi Opti with IPOPT, direct multiple shooting with
     RK4, and `N = max(40, T/24 s)` intervals.
   - **Cost:** L1 fuel, using `u = u⁺ − u⁻` with `u⁺, u⁻ ≥ 0`.
   - **Thrust limit:** `|uᵢ| ≤ 400/√3` N per axis, so the thrust fits the body
     box at any attitude.
   - **Dynamics:** the rotating-frame model with per-interval `M_k`, `W_k`.
4. **Safe corridor** (`corridor.py`). This runs 4 rounds of successive
   convexification:
   - Around each plan node, separating planes to every nearby hull (closer than
     25 m) are found with small LPs.
   - The next solve keeps each node, and each segment's end, on the free side,
     with a 0.1 m buffer.
   - A 10 m trust region per round makes pruning safe. A slack, weighted 1e3,
     keeps it feasible.
5. **Flying** (`tracking.py`). The plan's thrust is applied as feedforward,
   plus a PD (ω_n = 0.2) on a fine-grained reference integrated with the plan's
   own dynamics. The tracker uses the *measured* target pose, and the attitude
   PD turns with the target. Hull gaps are checked every 10 steps.
6. **Viewer** (`viz.py`). It shows the hulls, the tree, the warm start, the
   corridor planes, the plan, the flown path and a ghost Soyuz. The drawings
   turn with the target while the plan flies.

---

## 7. Method C: FMT\* + IPOPT + MPPI (`hybrid_soyuz_roll.py`)

This runs on the two-Soyuz scene.

1. **FMT\*** (`corridor_planner/fmt.py`) plans once, in the target port
   frame, around the keep-out sphere to the 20 m hold point.
2. **Transfer.** IPOPT (`corridor_planner/solver.py` with
   `keep_out_com=True`) is re-solved every 10 s to the same arrival time. It
   is warm-started by FMT\* first and then by the previous plan shifted in
   time; no rotation is needed because F is fixed to the target. The chaser
   follows the plan with feedforward thrust plus PD on the fine-grained
   reference. `PortMotion` freezes the spin at plan time and turns the gravity
   gradient with it.
3. **MPPI handover.** Within `MPPI_CLEARANCE` (1 m) of the keep-out sphere,
   Method A's controller takes over. Its first plan is seeded with the rest of
   the IPOPT thrust. It then flies MPPI → hold → dock → latch.

The handover distance was swept over 15, 5 and 1 m (§9); 1 m was best for
0–6 °/s. Even so, MPPI's short stretch plus the hold costs 2–2.6 m/s.

---

## 8. Method D: rotating-frame docking (`rotating_dock/`)

This is the recommended method. It is final_docking's mission (FMT\* warm
start, IPOPT re-solved every 10 s, meet point, 1 m tube, latch), with
everything planned and tracked in the target port frame F (§3). That makes it
work for any target rotation: a roll about the docking axis (`--spin`) or a
tumble about any axis (`--tumble WX WY WZ`, body axes, °/s). It runs on the
Soyuz target (`dock.py`) or the Endurance (`endurance_dock.py`).

### 8.1 Overview

```
 once, at t = 0
   Scene ─► TargetFrame (spin frozen) ─► FMT* ─► route to the meet point, duration T1
 every 10 s (re-plan)
   TargetFrame (re-measured) ─► M_k, W_k ─► discretize ─► IPOPT ─► plan ─► dense()
                       warm start: last plan shifted │ FMT* │ straight line
 every 0.01 s (control)
   relative_state ─► x = [r, v] in F ─► follow(plan) ─► thrust in F ─► world ─► body thrusters
   target port attitude ─► attitude PD ─► reaction-wheel torques
```

| Phase | Starts when | Goal | IPOPT mode | Horizon |
|---|---|---|---|---|
| approach | t = 0 | the meet point, `MEET` m out on the docking axis, at rest in F, at t = T1 | `keepout` | T1 − t |
| final | t ≥ T1, within 1 m and 0.05 m/s of the meet point | the port, arriving at `DOCK_SPEED` along the axis | `tube` | t_meet + 300 − t |
| docked | the ports are inside the latch envelope | hold the ports together | none | none |

Settings (`dock.py` module constants):

| Constant | Value | Meaning |
|---|---|---|
| `SIM_DT` | 0.01 s | simulation and control step |
| `MEET` | 20 m (30 m for the Endurance) | meet point distance from the port |
| `SAFETY` | 2 m | margin added to the keep-out spheres |
| `REPLAN`, `LAST_REPLAN` | 10 s, 20 s | time between solves; no new solve with less time left |
| `FINAL_TIME` | 300 s | meet point → port |
| `TUBE` | 1 m | final-approach tube radius |
| `DOCK_SPEED` | 0.05 m/s | closing speed at contact |
| `ATT_WN` | 0.1 rad/s | attitude loop bandwidth |
| `LATCH` | 0.15 m, 10°, 0.2 m/s, 0.1 rad/s | separation, attitude error, relative speed, relative rate |
| `U_MAX` | 400/√3 ≈ 231 N | per-axis thrust limit in IPOPT (see §8.5) |
| `DENSE_STEP` | 0.5 s | spacing of the tracking reference |
| `ipopt.N` | 40 | shooting intervals per solve |
| `frame.STEP` | 0.5 s | attitude prediction step |

### 8.2 The scene (`scene.py`, `soyuz_scene.py`, `endurance_scene.py`)

- **XML inline.** Each scene module holds its MuJoCo XML as a string;
  `make()` hands it to `scene.Scene`, which writes it once to the temp folder
  (the viewer resolves the meshes from that path) and loads it. The Soyuz mesh comes from
  `examples/docking/assets/Soyuz`; the Endurance meshes from
  `examples/rendezvous_docking/assets/endurance`.
- **Target:** a passive free body.
  - Soyuz: 7 t, J = diag(1e4, 3e4, 3e4) kg·m², CoM on its docking axis, port
    toward +x.
  - Endurance: 500 t, J = diag(1.468e8, 1.558e8, 2.777e8) kg·m², spin and
    docking axis = body z, port on the hub 12.71 m from the CoM, the body
    rotated so the port faces +x.
- **Chaser:** a Soyuz with six motors at `chaser_com`: three forces of ±400 N
  along its body axes and three torques of ±150 N·m. The torques stand in for
  reaction wheels, with no momentum limit. The chaser's CoM is placed at its
  port, so thrust makes no torque and "chaser position" means "chaser port
  position".
- **`Scene.orbit_model()`** compiles the scene with mjorbit: orbit-following relative
  motion on, J2, drag, SRP, magnetic and gravity-gradient torque off. The
  simulation is therefore mjorbit's own orbital relative motion; the planner's
  CW model is a linearisation of it.
- **Keep-out spheres,** sized once from the mesh vertices (`_vertices`):
  - target sphere centre `c_t`: on the docking axis, at the middle of the
    mesh's extent along it; radius `R_t` = the farthest vertex (5.91 m for the
    Soyuz, 34.47 m for the Endurance);
  - chaser sphere: centred on its bounding box, radius `R_c` = 5.89 m, at a
    fixed offset `c_body` from its port in body axes.
- **`ports(qpos, qvel)`** returns the position, linear velocity, orientation and
  angular velocity of both port sites, in world axes, from
  `mj_objectVelocity` on a private `MjData`.

### 8.3 The target-frame model (`target_frame.py`)

**`TargetFrame(sc, data, r_eci, v_eci)`** takes a snapshot of the target and
predicts F from it. It stores:

- `w_b0`: target angular velocity now, body axes (from the free joint's
  `qvel`);
- `R0`: world-from-F now; `R_bp`: the port's orientation in the target body
  (constant); `R_body0 = R0 R_bpᵀ`: the target body now;
- `J`: the target's principal inertia (body axes are principal here);
- `c`: the target port relative to the target CoM, in F (constant);
- `n`, `e_r`, `e_t`: mean motion and an orthonormal basis of the orbit plane,
  so the radial direction at time t is `r̂(t) = cos(nt) e_r + sin(nt) e_t`.

**Prediction (`_extend`, `_at`).** Torque-free Euler equations in body axes,

```
ω1' = (J2 − J3)/J1 ω2 ω3,   ω2' = (J3 − J1)/J2 ω3 ω1,   ω3' = (J1 − J2)/J3 ω1 ω2
```

integrated with RK4 at `STEP` = 0.5 s on plain floats. The attitude is carried
as `Q(t)` (body now ← body at t): each step right-multiplies the Rodrigues
rotation of the midpoint rate × h (right, because ω is in body axes). Steps are
cached and only extended when a later time is asked for. `_at(t)` returns ω at
t (linear between steps) and Q at the nearest step; `R_at(t) = R_body0 Q(t)
R_bp` is world-from-F at t.

**`matrices(times)`** builds the dynamics at each time:
`ω_F = R_bpᵀ ω_b`, `ω'_F` from the Euler equations,
`G_F = n² (3 r̂_F r̂_Fᵀ − I)` with `r̂_F = R(t)ᵀ r̂(t)`, then
`M = G_F − [ω_F]² − [ω'_F]ₓ` and `W = −2 [ω_F]ₓ`.

**`discretize(M, W, c, h, m)`** gives the exact step over h seconds with M, W
and u held constant. The motion is then linear and time-invariant, so it is
one matrix exponential of an augmented system with state `[r, v, u, 1]`:

```
     ⎡ 0  I   0    0  ⎤
 A = ⎢ M  W  I/m  M c ⎥        E = exp(A h)
     ⎢ 0  0   0    0  ⎥        Φ = E[0:6, 0:6],  Γ = E[0:6, 6:9],  g = E[0:6, 9]
     ⎣ 0  0   0    0  ⎦        x⁺ = Φ x + Γ u + g
```

`expm` is SciPy's (`scipy.linalg.expm`).

**`relative_state(sc, data)`** turns the world state into the planner's state:

```
r   = Rtᵀ (p − pt)                       chaser port relative to the target port, F axes
v_F = Rtᵀ (v − vt) − ω_F × r             velocity seen in the turning frame (transport theorem)
```

It also returns the world quantities (`Rt`, `Rc`, `wc`, `wt`, `p`, `v`, `pt`,
`vt`) for the controller.

**Speed.** The first version spent most of its time in RK4 sub-steps inside
IPOPT; exact steps in place of them are what make re-solving every 10 s
affordable. The code now uses SciPy's `expm` and `Rotation` and NumPy's
`cross`; hand-written float versions of these ran a mission about twice as
fast (25 s against 53 s of wall time for the tumble case) with identical
results, and were removed for readability.

### 8.4 The FMT\* warm start (`fmt.py`)

Based on Starek et al. (arXiv 1601.00042), Algorithm 1, with two-impulse edges.

- **Model.** M, W at t = 0, frozen, written in `ρ = r + c` (the chaser port
  relative to the target CoM). Then `ρ'' = M ρ + W ρ'` is linear and
  homogeneous, with `A = [[0, I], [M, W]]`. `Φ(T) = exp(A T)` is precomputed
  every `EDGE_DT` = 5 s up to 240 s.
- **Samples.** 400 Halton points in 6-D. Positions fill a box spanning the
  start, the goal and the target sphere centre, padded by 40 m; samples inside
  the keep-out are discarded. Velocities are **inertial rest** plus noise:
  `v = ½ W ρ + U(−0.2, 0.2)` m/s per axis, since `½ W ρ = −ω × ρ` is the F
  velocity of a point at rest in space (§3, point 4).
- **Edges (`steer`, `costs`).** Two impulses, Δv₁ at the start and Δv₂ at the
  end, from `x_f = Φ(T)(x₀ + B Δv₁) + B Δv₂`: a 6×6 linear solve,
  `[Φ B, B] [Δv₁; Δv₂] = x_f − Φ x₀`. The cost is `|Δv₁| + |Δv₂|`. Each pair of
  samples is tried with T ∈ {30, 60, 90, 120, 180, 240} s and keeps the
  cheapest, vectorised over all pairs.
- **Tree (`plan`).** FMT\*: grow from the start in order of cost-to-come,
  connecting each unvisited sample within the neighbour threshold `j_max` =
  0.3 m/s to its cheapest open neighbour. Collision checks are lazy: only the
  chosen edge's coast arc is checked, every 5 s, against the keep-out spheres.
  If the goal is not reached, `j_max` grows ×1.5, up to four tries.
- **Output.** States every 5 s, the impulse list, hops, fuel, `duration` (this
  becomes T1, the approach's arrival time) and planning time (0.2–1 s).
- **Use.** The first approach solve takes FMT\*'s states at its nodes, and each
  impulse spread over one interval as thrust `m Δv / Δt`.

### 8.5 The IPOPT trajectory optimisation (`solver.py`)

One CasADi `Opti` problem per mode, built once and reused. Everything that
changes between solves is a parameter.

```
minimise   Σ_k Σ_i (u⁺_ik + u⁻_ik) Δt / m                         L1 fuel (per-axis Δv), m/s
subject to x_{k+1} = Φ_k x_k + Γ_k (u⁺_k − u⁻_k) + g_k            k = 0..39 (exact steps, §8.3)
           x_0 = measured state,   x_40 = goal state
           0 ≤ u⁺, u⁻ ≤ U_MAX
  keepout: |r_k + c_F − c_t,F|² ≥ R_keep²                          k = 1..39
  tube:    |r_k − s_k a|² ≤ TUBE²,  s_k = a · r_k ≥ 0              k = 1..39
```

- **States** `x = [r, v_F]` at 41 nodes; **controls** piecewise constant over 40
  intervals of Δt = T/40.
- **L1 fuel with split controls.** `u = u⁺ − u⁻` with both non-negative makes
  the absolute value smooth; at the optimum one of each pair is zero. L1 is the
  fuel of per-axis thrusters and gives bang-off-bang, coast-heavy plans.
- **`U_MAX = 400/√3`.** Thrust is planned in F but fired by body-axis
  thrusters. A vector inside ±400/√3 on every F axis has a norm ≤ 400 N, so it
  fits the ±400 N body box at any attitude.
- **Keep-out.** The chaser sphere centre `r + c_F` must stay `R_keep = R_t + R_c
  + SAFETY` from the target sphere centre `c_t,F`. Both offsets are constant in
  F because the chaser's attitude follows the target port. The constraint is
  non-convex; IPOPT solves it locally from a warm start on the right side.
- **Tube.** `a` = the docking axis in F; `s_k` is the distance along it, and
  the lateral offset must stay inside `TUBE`, in front of the port.
- **Goals.** Approach: `[meet_F, 0]`. Final: `[0, −DOCK_SPEED a]`, at the port
  and moving into it at 5 cm/s.
- **Solver.** IPOPT, tolerance 1e-6, at most 500 iterations, 0.07–0.09 s per
  solve. A failed solve returns its last iterate with `success = False`.

### 8.6 The mission (`dock.py`)

**Setup, `Mission.__init__(start, spin, tumble, scene, meet, target)`.**

1. Builds the scene and a circular 400 km, 51.6° orbit.
2. Places the chaser so its port is at `start`, in the docked attitude
   (aligned with the target port), at rest.
3. Gives the target its rotation: a roll `ω = R_t0ᵀ(spin · axis)` or the
   `--tumble` vector, both in body axes. Its linear velocity is set to
   `−ω × (origin − CoM)` so the CoM stays put.
4. Computes the F constants: `axis_F`, `meet_F = MEET · axis_F`, `c_t_F`,
   `c_F`, `R_keep`.
5. Runs FMT\* (`self.fmt`, `self.T1`) and stores `hold_accel =
   |M(0)(meet_F + c)|`, the thrust needed to stay at the meet point.

**Re-plan, `replan(t, x)`.**

1. Skip if less than 10 s since the last attempt, or 20 s or less left.
2. Horizon `T = t_end − t`, `Δt = T/40`.
3. A new `TargetFrame` from the current state; M, W at each interval's
   midpoint; `discretize` gives each interval's exact step.
4. Warm start: the previous plan of the same phase, shifted to now (valid
   without any rotation, because F is target-fixed); otherwise FMT\* for the
   first approach, or a straight line to the port for the first final solve.
5. Solve. The plan is kept if it converged, or if it is the phase's first.
6. `dense(plan)` steps each interval in ⌈Δt/0.5⌉ exact sub-steps with that
   interval's thrust, giving `t_fine`, `x_fine`, and the accelerations
   `a = M(r + c) + W v + u/m` at both ends of each sub-segment, `a_fine`.

**Control, `Mission.__call__(t)`, every 0.01 s.**

1. `relative_state` gives `x = [r, v_F]` and the world port states.
2. Phase switches (table in §8.1). The closest keep-out gap is logged on the
   approach.
3. **Translation.**
   - Docked: a world-frame PD onto the target port, `m (0.04 Δp + 0.4 Δv)`.
   - Otherwise `replan`, then `follow(plan)`:
     `u = u_k + m (ωₙ² (p_ref − r) + 2 ζ ωₙ (v_ref − v_F))`, with ωₙ = 0.2 rad/s
     and ζ = 1. The reference comes from `x_fine` by cubic Hermite
     interpolation (`hermite()`; position from the end velocities, velocity
     from the end accelerations; §3, point 3). After the plan ends, the PD
     pulls onto the goal.
   - `u` is in F; the world force is `Rt u`, and the body command `Rcᵀ Rt u` is
     clipped to ±400 N per axis.
4. **Attitude.** With `e` the rotation vector from the target port's attitude
   to the chaser's,
   `τ = −J (ωₐ² Rcᵀ e + 2 ωₐ Rcᵀ (ω_c − ω_t)) + ω_b × J ω_b`, ωₐ = 0.1 rad/s,
   clipped to ±150 N·m. The last term cancels the gyroscopic torque, so a
   rotating chaser can keep matching a tumbling port.

**`run(ms)`** steps until 30 s after docking (or T1 + 600 s) and integrates
two Δv figures: `Σ |F_i| dt / m` over body axes (fuel burned by per-axis
thrusters, the headline) and `Σ |F| dt / m` (the thrust vector, a gimballed
engine). **`summary()`** prints the
keep-out sizes, the meet-point hold requirement as a percentage of the 33 mm/s²
per-axis authority, the FMT\* route, the IPOPT solve count and time, the closest
keep-out gap, the meet and latch times and values, Δv and wall time.

### 8.7 The viewer (`dock_viewer.py`: `view`, `Overlay`, `SpinDown`)

`--viewer [--port P] [--speed S]` runs the mission live in the mjorbit browser
viewer: ECI render frame, local scale 250, camera tracking off (the target
body origin is off its spin axis, and the tracker overwrote the user's camera
every frame).

**`Overlay`**, redrawn once per simulated second on the viewer's viser scene:

- target sphere (`R_t + SAFETY`, red) and chaser sphere (blue), wireframe;
- meet point (green), docking axis and the 1 m tube (green);
- the current IPOPT plan (yellow) and the FMT\* route (cyan, approach only);
- a sidebar: phase, Δv so far (vector and per-axis), separation, closing speed,
  attitude error, thrust, IPOPT solves, closest keep-out gap, meet-point hold
  load.

**Plans are drawn as inertial paths.** A plan is a list of F positions at
future times τ. Placing them all with the target's attitude *now* shows the
plan as seen from the turning target: a spiral, which the chaser never flies.
`Overlay._inertial()` places each point with the attitude predicted for its
own time, `CoM + R_at(τ)(r(τ) + c)`, the same prediction IPOPT used. That is
the path the chaser actually flies through space, so it lines up with the
bodies on screen (within 2 cm in a 6 °/s test). It is cached per plan, since
it only changes at a re-plan. Target-fixed items (spheres, tube, meet point)
use the current pose and turn with the target.

**`SpinDown`** (Endurance viewer only, after docking): a visual epilogue after
the film's docking scene, not part of the mission or its Δv.

- The latch is made rigid: each step, the chaser's pose and velocity are
  slaved to the target's.
- After a 10 s hold, the stack's spin ramps to zero over 120 s (cosine), and
  the viewer drops to 5× speed.
- The chaser docks on the spin axis, so a thruster through its CoM would have
  no lever arm. The plume is drawn as an RCS **couple**: two thrusters 1.5 m
  either side of the chaser axis firing opposite ways, a pure torque against
  the spin, strongest mid-ramp.
- The sidebar gives the real time: target angular momentum / (2 × 400 N ×
  1.5 m). At 3 °/s that is about 200 minutes, so the animation is heavily
  compressed.

### 8.8 Function map

| File | Function / class | What it does |
|---|---|---|
| `scene.py` | `Scene` | plain MuJoCo copy: body/joint indices, port and docking axis, keep-out spheres |
| | `Scene.ports` | world position, velocity, orientation, angular velocity of both ports |
| | `Scene.orbit_model` | mjorbit model, orbital motion on, perturbations off |
| `soyuz_scene.py`, `endurance_scene.py` | `XML`, `make()` | the two scenes |
| `target_frame.py` | `TargetFrame` | torque-free prediction of the target; `R_at`, `matrices` |
| | `discretize` | exact per-interval step (`scipy.linalg.expm`) |
| | `relative_state`, `target_com`, `skew` | state in F; small helpers |
| `fmt.py` | `FMT.steer`, `arc`, `costs`, `samples`, `plan` | two-impulse edges, inertial-rest samples, FMT\* tree |
| `solver.py` | `Solver(mass, u_max, mode)`, `Solver.solve` | the NLP of §8.5 |
| `dock.py` | `Mission.__init__` | setup and FMT\* |
| | `Mission.solvers`, `Mission.replan` | one solver per phase; the receding-horizon re-plan |
| | `Mission.__call__` | phase logic, translation and attitude control |
| | `dense`, `hermite`, `follow`, `interp` | tracking reference and tracking law |
| | `circular_orbit`, `att_error` | orbit initial state; attitude error vector |
| | `run`, `summary` | headless run and report |
| | `main(make_scene, meet, target, spindown)` | CLI, shared by `endurance_dock.py` |
| `dock_viewer.py` | `Overlay`, `SpinDown`, `view` | browser viewer |
| `endurance_dock.py` | | `main(endurance_scene.make, 30, "Endurance", spindown=True)` |

### 8.9 Differences from final_docking

| Step | final_docking (world frame) | rotating_dock (target frame) |
|---|---|---|
| Dynamics | `p'' = G(t) p + u/m` | `r'' = M_k (r + c) + W_k r' + u/m`, M/W from the predicted rotation (`target_frame.py`) |
| FMT\* | Φ from frozen CW, velocities sampled near 0 | Φ from the frozen rotating-frame model, in ρ = r + c; velocities sampled near inertial rest |
| IPOPT | one RK4 step per interval | exact step per interval (matrix exponential), passed as parameters |
| Meet point / tube / spheres | fixed in world axes (valid only for a roll about the axis) | fixed in F (valid for any rotation) |
| Chaser attitude | fixed on the approach, rolls with the target from the meet point | follows the target port throughout, so its sphere offset is constant in F |
| Tracking reference | parabola from each node | the plan stepped exactly every 0.5 s, interpolated by cubic Hermite |
| Re-plan | every 10 s, warm start = previous plan | same; previous plan shifted in time (F is target-fixed, so no rotation needed) |

---

## 9. Results side by side

> **Δv metric.** Since 2026-12-07 every script reports per-axis (L1) Δv in body
> axes, the quantity the planners minimise and the teammates' branches report.
> Method B's numbers below were already per-axis. The Method A, C and D numbers
> below were recorded earlier as the thrust magnitude (L2), which is up to √3×
> lower; re-measured per-axis: Method A 10.38 m/s (was 7.00), hybrid at 3 °/s
> 3.57 (was 2.67), MPPI alone at 3 °/s 5.61 (was 3.91), tumble (1, 0.5, 0.5)
> 1.78 (was 1.66), Endurance at 1 °/s 0.50 (was 0.48). Rerun the other rows
> before quoting them against L1 numbers.

### Method A on the tumbling ISS

| Version | Docked | Approach | Hold | Dock | Total Δv |
|---|---|---|---|---|---|
| σ = 100 N, no fuel term | 626 s | 14.66 | 0.51 | 0.84 | 16.07 m/s |
| **σ = 10 N, fuel term 1e6** | 650 s | 5.52 | 0.61 | 0.81 | **7.00 m/s** |

The Soyuz never entered the sphere. Its closest point was the hold point on
the sphere's surface.

### Method B on the ISS (10 m clearance, never violated)

| Target spin | Planned | Flown |
|---|---|---|
| none | 0.84 m/s | 0.90 m/s |
| 0.2 °/s about z | 0.41 m/s | 0.48 m/s |
| tumble (0.1, 0.1, 0.15) °/s | 0.81 m/s | 0.89 m/s |

### Two-Soyuz scene, roll about the docking axis (total Δv, m/s)

| Spin (°/s) | final_docking | rotating_dock | Method C (1 m handover) | Method C (15 m) | MPPI alone |
|---|---|---|---|---|---|
| 0 | 0.43 | **0.39** | 2.39 | 3.00 | 3.79 |
| 1 | 0.43 | **0.43** | 2.60 | 2.86 | 3.70 |
| 3 | 0.43 | **0.42** | 2.67 | 3.46 | 3.91 |
| 6 | 0.43 | 0.46 | 2.94 | 4.01 | 4.42 |
| 10 | 0.43 | 0.55 | 7.41 | 7.19 | 6.44 |

(rotating_dock before the cubic reference and the FMT\* sampling fix, §3:
1.12 m/s at 3 °/s and 1.43 at 10.)

Docking times:

- **final_docking:** always 1018 s, from its fixed 720 s + 300 s timeline.
- **MPPI alone:** 479–576 s.
- **Method C:** 750–941 s.
- **rotating_dock:** 1138–1258 s (FMT\* routes of 840–960 s, plus 300 s final).

### Two-Soyuz scene, off-axis tumble (the case final_docking was not built for)

| Tumble (°/s, body) | final_docking | rotating_dock |
|---|---|---|
| (1, 0.5, 0.5) | **not docked**: stuck 21 m out in the approach | **docked** 824 s, 1.66 m/s; meet-point hold needs 13% of authority |
| (0.5, 0.5, 1) | — | **docked** 826 s, 2.35 m/s; hold needs 28% |
| (0.5, 1, 1) | **not docked**: stuck 24 m out | **docked** 669 s, 3.02 m/s; hold needs 45% |

### Endurance target (`rotating_dock/endurance_dock.py` vs the `final_endurance` branch)

final_endurance's scene: the 500 t, 64 m Endurance ring (keep-out sphere
34.5 m), rolling about its docking axis; Soyuz chaser from (−40, −70, 5) m;
meet point 30 m out. `endurance_dock.py` is rotating_dock's mission on that
scene (`endurance_scene.py`).

| Target motion (°/s) | final_endurance | rotating_dock (Endurance) |
|---|---|---|
| roll 0 | 0.66 m/s, docked 1138 s | **0.55**, 1198 s |
| roll 1 | 0.66, 1138 s | **0.48**, 1498 s |
| roll 3 | 0.66, 1138 s | **0.56**, 1258 s |
| roll 6 | 0.66, 1138 s | **0.62**, 1198 s |
| roll 10 | 0.66, 1138 s | 0.85, 1258 s |
| tumble (1, 0.5, 0.5), body | (no `--tumble`; built for a roll) | **docked** 537 s, 4.87 m/s; hold needs 64% |
| tumble (0.5, 0.5, 1) | — | **docked** 537 s, 4.84 m/s; hold needs 55% |
| tumble (0.5, 1, 1) | — | **docked** 627 s, 6.08 m/s; hold needs 95% |

final_endurance's fuel does not depend on the roll rate: a roll about the
docking axis leaves the port and the sphere fixed in world, so its world-frame
plan is the same at every rate. The Endurance's off-axis tumbles cost far
more than the Soyuz's: the meet point is 30 + 12.7 m from its CoM, and
(0.5, 1, 1) °/s already needs 95% of the thrust just to hold there, the edge
of the feasibility limit above.

---

## 10. Assumptions

Everything in §9 holds under these assumptions. They are listed so the results
can be read correctly and so the next steps (§12) can relax them one at a
time.

**Dynamics**

- Circular reference orbit, and linearised (CW) relative gravity in the
  planner. Valid while the separation (≤ 100 m) is tiny next to the orbit
  radius (6778 km). The simulation itself uses mjorbit's orbit-following
  relative motion, so the CW error is felt as a model mismatch that re-planning
  absorbs.
- No differential drag, J2 or solar pressure (off in the two-Soyuz and
  Endurance scenes, as in final_docking; on in the ISS scenes).
- The target rotates torque-free: no gravity-gradient torque (about 1e-4 N·m
  on a Soyuz), no venting, no contact before latch.
- Rigid bodies: no flexible arrays, no fuel slosh, no moving parts.
- The target's inertia and the positions of its CoM and port on the body are
  known exactly.
- Constant chaser mass (fuel use is not subtracted). The chaser's CoM is at its
  port, so thrust causes no torque.

**Sensing**

- The controller reads the true relative position and velocity and the
  target's true attitude and angular velocity, with no noise and no delay.

**Actuation**

- Thrust is continuous, instantaneous and exact, up to ±400 N per body axis,
  with no minimum impulse, misalignment or plume impingement on the target.
- Reaction-wheel torques of ±150 N·m, with no momentum limit. (Matching a
  tumble needs large stored momentum; real systems would use RCS for that.)

**Planning**

- Thrust constant over each of the 40 intervals.
- Spin and gravity gradient held constant within an interval: exact for a pure
  roll, apart from the slowly turning gravity-gradient term.
- Every IPOPT solve finishes in time (0.07–0.09 s here).
- The arrival time at the meet point is fixed by the FMT\* route.

**Geometry and docking**

- Spheres bound each craft (CoACD hulls only in Method B).
- The chaser's attitude follows the target port, so its sphere is fixed in F.
- "Docked" is a threshold check (§8.1); there is no contact model, and
  thrusters hold the ports together afterwards.

---

## 11. Design choices and the literature

The approach builds on three papers:

- **Starek et al.**, "Fast, Safe, and Propellant-Efficient Spacecraft Planning
  under Clohessy-Wiltshire-Hill Dynamics" (arXiv 1601.00042; JGCD 2017).
  Sampling-based FMT\* over position *and* velocity samples, impulsive edges
  scored by Δv. Its main contribution is safety: the tree only grows through
  "actively safe" samples, with a one-burn escape manoeuvre under thruster
  failures; plume and approach-cone constraints; convex smoothing. The target
  does not rotate.
- **Albee et al.**, "A Robust Observation, Planning, and Control Pipeline for
  Autonomous Rendezvous with Tumbling Targets" (Frontiers in Robotics and AI,
  2021). A full observe–plan–control pipeline for a non-cooperative tumbling
  target, at Astrobee scale inside the ISS. A factor graph estimates the target
  motion and inertia ratios; the plan is a B-spline in the target body frame,
  rotated to inertial with the predicted tumble; energy cost, SLSQP, offline
  look-up-table warm start; tube MPC for robustness.
- **Virgili-Llop et al.**, "A convex-programming-based guidance algorithm to
  capture a tumbling object on orbit using a spacecraft equipped with a robotic
  manipulator" (IJRR 2018). Splits capture into a whole-system translation and
  an arm reconfiguration, each solved by sequential convex programming. The
  chaser is a sphere; the target keeps its true geometry through signed
  distances, with a convergence proof for the translation despite the
  non-convex keep-out. Inertial frame, fixed final time, quadratic cost,
  line-of-sight cone; air-bearing hardware-in-the-loop tests.

| Aspect | This work (Method D) | Starek | Albee | Virgili-Llop |
|---|---|---|---|---|
| Target | rolling or tumbling, known | static | tumbling, spin estimated | tumbling, 0–10 °/s |
| Relative dynamics | CW, written in the rotating target frame | CW | double integrator | double integrator, inertial |
| Tumble prediction | torque-free Euler, re-measured every 10 s | n/a | torque-free Euler, estimated inertia ratios | predicted from the initial state |
| Planning frame | target frame | LVLH | target frame, rotated to inertial | inertial |
| Warm start | FMT\* | (FMT\* itself, offline neighbour sets) | offline look-up table | none |
| Optimiser | IPOPT, multiple shooting, exact steps | convex smoothing | SLSQP on B-splines | sequential convex programming |
| Cost | L1 fuel | Δv | energy | quadratic |
| Target collision model | sphere | ellipsoid | max-radius ball | true geometry |
| Feedback | re-plan every 10 s + PD | n/a | tube MPC at 5 Hz | real-time guidance on hardware |
| Sensing | perfect | perfect | camera + IMU | real sensors |

**What this work takes from each.** FMT\* with velocity sampling and impulsive
edges from Starek (the inertial-rest sampling is its rotating-frame form);
target-frame planning with a torque-free tumble prediction from Albee;
optimisation-based capture of a fast tumbler with piecewise-constant thrust
and exact discrete dynamics, as in Virgili-Llop. **What is new here:** CW
gravity written exactly in a tumbling target frame, an L1-fuel FMT\* → IPOPT
pipeline in that frame with receding-horizon re-prediction, and orbital
(tens of metres, ~1000 s) scale.

**What they have that this does not.** Estimation and a robustness bound
(Albee), active safety (Starek), true target geometry with a convergence proof
(Virgili-Llop), field-of-view, line-of-sight and plume constraints (all
three), and hardware tests (Virgili-Llop).

### Why Albee uses a double integrator, not CW

CW adds the gravity gradient, about n² × distance of acceleration (n ≈ 1.1e-3
rad/s at 400 km). Albee's test runs inside the ISS over about 1.5 m and 3
minutes: everything there orbits together, so there is no relative orbital
motion, and even in free flight the term would move the chaser by millimetres.

| | Double integrator | CW |
|---|---|---|
| 1–2 m, minutes | exact enough | same answer |
| 20–100 m, 15–20 min (this work) | wrong by metres (a 100 m radial offset drifts ~2 m in 1000 s) | correct |
| Fuel optimality | misses free orbital drift a plan can use | uses it |
| Passive safety / abort analysis | not possible (a coast is a straight line) | possible (predicts where a dead chaser drifts) |
| Complexity | trivial | still linear, closed-form transition matrices |

### Why the others do not plan in the target frame

- **Starek:** the target does not rotate, so its frame is the orbital frame.
- **Virgili-Llop:** sequential convex programming needs simple linear
  dynamics. In the target frame the dynamics gain time-varying Coriolis and
  centrifugal terms, and their convergence proof is built for the inertial
  double integrator. Their manipulator dynamics are inertial too. The moving
  geometry becomes time-varying keep-out constraints, which SCP re-linearises
  at each node anyway.
- **Albee:** does both: the plan is built in the target body frame (the mating
  point is fixed there) and rotated to inertial for control.

The frame choice moves the complexity rather than removing it.

| | Target frame (this work) | Inertial frame (Starek, Virgili-Llop) |
|---|---|---|
| Goal, keep-out, tube, hulls | constant | moving |
| Dynamics | time-varying fictitious forces (still linear) | simple |
| Needs ω(t) prediction | in the dynamics | in the constraints |
| Suits | docking to a tumbling port; general NLP | convex methods with convergence proofs |

**Should the control loop be inertial?** No. Planning in F is what makes the
problem tractable. The tracking loop barely depends on the frame: the thrust
is the same physical force, position errors are the same up to a rotation, and
velocity errors differ by ω × (position error), under 1 mm/s at centimetre
errors. The one advantage of an inertial reference (it does not curve) is
already covered by the cubic interpolation.

### Spheres or hulls, and what the sensor allows

- **A sphere needs only the target's CoM and a radius, not its attitude.** It
  looks the same at every attitude, so attitude and spin errors, the hardest
  quantities to estimate on a tumbler, cannot break it. The CoM is not seen
  directly, but a filter finds it as the point the measured surface rotates
  about. (`rotating_dock`'s sphere is centred on the docking axis, not the
  CoM, so for off-axis tumbles it does depend on attitude; Method A's sphere
  about the ISS CoM does not.)
- **Range-only sensing** (a single-beam rangefinder) gives distance but no
  direction. Position is then only weakly observable over time through the
  orbital dynamics: enough for a reactive minimum-range rule, not for planning.
  **Scanning or flash 3D lidar**, which real rendezvous systems use, gives a
  point cloud, enough to estimate position, attitude and spin.
- **Hulls pay off on big or odd targets.** The Endurance sphere is 34.5 m and
  forces a 30 m meet point. The thrust to hold off-axis grows like ω⊥² d, so a
  closer meet point directly widens the dockable tumble range. On the ISS the
  port is deep in the structure, which no CoM sphere allows. In F the hulls are
  static, so the rotating frame makes them easy.
- **The catch:** hulls need the target's full attitude and spin across the
  horizon. An attitude error θ moves a point at distance L by θ L (1° at 30 m =
  0.5 m), and spin errors grow it over time, so hulls must be inflated by the
  current pose uncertainty.
- **Practice:** missions use a sphere far out and a corridor or cone close in
  (for example the ISS keep-out sphere plus an approach cone). The suggested
  layering here: sphere about the estimated CoM while the estimate is poor;
  CoACD hulls in F, inflated by the pose uncertainty, once it converges; a
  tube along the docking axis for the last metres.

---

## 12. Assessment and recommended next step

**What the numbers say.**

- **On fuel, optimisation wins by an order of magnitude.** On the same scene,
  IPOPT uses 0.43 m/s and the best MPPI variants use 2.4–3.8 m/s. Tuning
  helped MPPI a lot (16 → 7 m/s on the ISS), but three things are structural:
  - Sample noise leaks into the thrust.
  - A 90 s horizon cannot see a minute-long coast that pays off later.
  - The hold and PD final approach are fixed costs that the planner's direct
    tube approach avoids.

  Handing MPPI only the last metre still costs 2–2.6 m/s, mostly the hold and
  the final approach.
- **The rotating frame is what makes tumbling targets possible.** It matches
  final_docking where both work (0.430 vs 0.429 m/s at 1 °/s), and docks the
  off-axis tumbles where final_docking cannot. The model is about 160 lines
  (`target_frame.py`) plus small solver changes. Its four numerical requirements
  (§3) are now handled.
- **MPPI's robustness was never actually tested.** Every run here is
  deterministic: perfect state, perfect target knowledge, no thruster errors.
  MPPI never had to rescue anything. The receding-horizon IPOPT already has the
  main robustness mechanism, which is feedback: it re-measures the target and
  re-solves every 10 s, with a PD in between.

**Recommendation: go with the rotating-frame IPOPT approach (`rotating_dock`)
and make it robust deliberately. Keep MPPI only as an optional safety layer,
added if testing shows a need for it.** Concretely, in order:

1. **~~Fix the known inefficiency.~~ Done** (§3, points 3 and 4): fast rolls
   now cost 0.42–0.55 m/s against final_docking's 0.43 (were 1.1–1.4). What
   remains at 10 °/s (+0.1 m/s) is the chaser rolling with the target from the
   start; rolling only from the meet point, as final_docking does, would
   remove it for pure rolls.
2. **Bring in Method B's geometry.** Use the CoACD hulls and corridor planes
   instead of two spheres, with the ISS as the tumbling target. Combined with
   `rotating_dock`'s mission (meet point, tube, latch), this gives the full
   tumbling-ISS docking with a real hull clearance.
3. **Measure robustness with Monte Carlo runs** before adding machinery for it.
   - **Noise and errors to inject:** navigation noise on the relative state
     and the target's ω, inertia errors (the predicted tumble drifts),
     thruster misalignment and noise, and solver failures or timeouts.
   - **What to record:** success rate, Δv spread, minimum clearance.
4. **Add robustness only where the Monte Carlo runs show failures.** Options,
   cheapest first:
   - larger keep-out and tube margins scaled by the state uncertainty
   - shorter re-plan intervals near the target
   - **passively safe** plans: every coast arc must stay clear of the target
     even if the thrusters stop, a standard rendezvous requirement
   - an abort or safe-hold manoeuvre
   - and only then a sampling-based safety filter: a short-horizon MPPI or
     sampling checker that overrides the plan only when it predicts a
     violation.

   In that last role MPPI's strengths matter (reactive, non-convex, works on
   the real hulls), and its fuel cost does not, because it rarely acts.
5. **Respect the tumble limit.** Before attempting a target, compute
   `ω⊥² d` against the thrust authority. A target tumbling faster than about
   2.5–3 °/s across its docking axis cannot be docked at 20 m with this chaser.
   It needs a different approach (a closer meet point, a different port, or
   de-tumbling first).

So: do not pursue another method for the nominal trajectory. The
optimisation-based method is already better on every axis measured. The open
question is robustness, and that should be answered with testing first, then
with the targeted measures above.

---

## 13. Known limitations

- **No sensing or uncertainty.** All controllers read the true state, the true
  target rotation and the true inertia.
- **Latch by thrusters.** In Methods A and C the MuJoCo weld can't be switched
  on from Python, so a PD holds the ports together after latch (about
  0.06 m/s per 30 s).
- **Frozen-spin models.**
  - Method C's `PortMotion` freezes ω for each 10 s solve.
  - FMT\* freezes the whole model at t = 0 for the warm start. IPOPT then uses
    the time-varying model, so only the route choice (and T1) depends on it.
  - `rotating_dock` predicts ω torque-free over each solve horizon. That is
    exact here, because gravity-gradient torque is off in these scenes.
- **The meet point fixes the tumble limit.** Holding at the meet point needs
  ω⊥² d of acceleration: 95% of the authority for the Endurance at
  (0.5, 1, 1) °/s. Faster off-axis tumbles cannot be docked from there.
- **Fast pure rolls still cost about 0.1 m/s extra** at 10 °/s, because the
  chaser rolls with the target from the start instead of from the meet point.
- **No passive safety or abort.** A thruster failure mid-approach is not
  planned for.
- **Real-world gaps** (beyond the assumptions in §10), roughly in priority
  order: relative navigation and target-ω estimation (a filter on lidar or
  camera data); attitude by RCS rather than unlimited reaction wheels, with its
  fuel counted; discrete thrusters with a minimum impulse and no plume on the
  target; approach-corridor and keep-out rules with a defined escape burn;
  sensor field-of-view and lighting; Monte Carlo testing; a capture and contact
  model.
- **The Endurance spin-down is visual only.** It is compressed about 100×
  and the latch is made rigid by setting the chaser's pose.
- **Spheres are conservative.** The 24.2 m MPPI sphere on the two-Soyuz scene
  is 7.7 m bigger than the hulls need. That makes the MPPI comparison
  slightly unfavourable to MPPI on distance, but not on fuel.
- **Two-Soyuz scene perturbations are off,** as in final_docking. The ISS
  scenes have J2, drag, SRP and magnetic on.
- **Viewer camera tracking is off** in the two-Soyuz viewers. The target's body
  origin is 0.24 m off its roll axis, and tracking it overwrote the user's
  camera every frame.
- **Method C at 10 °/s** spends more than 2 m/s on the IPOPT transfer. This
  was not investigated; Method C is superseded by D.

---

## 14. How to run everything

From the repository root:

```bash
pixi run python examples/rendezvous_docking/mppi_iss_dock.py              # Method A, viewer (http://localhost:8080)
pixi run python examples/rendezvous_docking/mppi_iss_dock.py --headless   # Method A, delta-v log
pixi run python examples/rendezvous_docking/corridor_planner/run.py           # Method B, planner + viewer
pixi run python examples/rendezvous_docking/corridor_planner/run.py --no-viewer
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --spin 3     # Method C
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --compare    # C vs MPPI alone, 0-10 deg/s
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --viewer --spin 3 --port 8091
pixi run python examples/rendezvous_docking/mppi_soyuz_roll.py --spin 3         # MPPI alone on the two-Soyuz scene
pixi run python examples/rendezvous_docking/rotating_dock/dock.py --spin 1      # Method D
pixi run python examples/rendezvous_docking/rotating_dock/dock.py --tumble 1 0.5 0.5
pixi run python examples/rendezvous_docking/rotating_dock/dock.py --viewer --port 8091
pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --spin 3   # Endurance target
pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --spin 3 --viewer --port 8091   # + spin-down
```

Comparing against final_docking itself needs its files. Check the branch out
next to this one, then point the comparison at its docking folder:

```bash
git worktree add ../final_docking origin/final_docking
```

```bash
pixi run python examples/rendezvous_docking/mppi_soyuz_roll.py --compare ../final_docking/examples/docking
```

From WSL, open viewers with `explorer.exe http://localhost:8080`.

---

## 15. Glossary

| Term | Meaning |
|---|---|
| CW | Clohessy-Wiltshire: linearised relative motion about a circular reference orbit |
| F | target port frame: fixed to the target, turns with it |
| M, W | rotating-frame dynamics matrices: `r'' = M(r + c) + W r' + u/m` |
| ω⊥ | target spin component across the docking axis |
| FMT\* | Fast Marching Tree: sampling planner, here with two-impulse coast edges |
| IPOPT | interior-point NLP solver, used through CasADi `Opti` |
| Multiple shooting | states at every node are variables, linked by integrated dynamics constraints |
| L1 fuel | Σ\|uᵢ\| dt / m: the Δv of per-axis thrusters |
| SCP / corridor | successive convexification: re-linearise collision constraints around the last plan as separating planes |
| MPPI | Model Predictive Path Integral: sample control sequences, roll out, softmax-average by cost |
| Meet / hold point | point on the docking axis where the chaser stops before the final approach |
| Tube | final-approach constraint: within 1 m of the docking axis, in front of the port |
| Exact step / `discretize` | one interval of the linear rotating-frame model solved by a matrix exponential |
| Cubic Hermite | interpolation from end values and end slopes; used for the tracking reference |
| Inertial rest | in F, the velocity `−ω × ρ` of a point at rest in space; FMT\* samples around it |
| Inertial path | a plan drawn with the predicted attitude at each time: the path the chaser flies in space |
| Latch | docking condition: ports within 0.15 m, aligned, slow |
| CoACD | Collision-Aware Convex Decomposition: splits a mesh into convex pieces |
