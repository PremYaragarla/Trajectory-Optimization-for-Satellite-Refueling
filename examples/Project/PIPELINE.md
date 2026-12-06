# Soyuz rendezvous and docking with a rotating target

This document explains everything in `examples/Project/`. It covers the
problem, the two dynamics models, each method (what it does, the math, the
settings), how they compare, what is known to be weak, and where to go next.

> **One-line summary.** Two families of controllers were built and compared on
> the same scenes. *Sampling-based* MPPI is robust and simple, but it spends
> 5–17× the fuel of a planner. *Optimisation-based* FMT\* + IPOPT is near
> fuel-optimal. Planned in the target's rotating frame (`rotating_dock`), it
> also docks with tumbling targets that the original `final_docking` cannot.
> The recommendation (§10) is to build on the rotating-frame IPOPT approach and
> earn robustness with re-planning, margins and Monte Carlo testing, rather
> than with MPPI.

---

## Contents

1. [The problem](#1-the-problem)
2. [Where everything lives](#2-where-everything-lives)
3. [Frames, units and the two dynamics models](#3-frames-units-and-the-two-dynamics-models)
4. [Collision geometry (CoACD, keep-out spheres)](#4-collision-geometry-coacd-keep-out-spheres)
5. [Method A: MPPI + hold + dock (`collision_avoidance.py`)](#5-method-a-mppi--hold--dock-collision_avoidancepy)
6. [Method B: rendezvous planner (`rendezvous_planner/`)](#6-method-b-rendezvous-planner-rendezvous_planner)
7. [Method C: FMT\* + IPOPT + MPPI (`soyuz_roll_pipeline.py`)](#7-method-c-fmt--ipopt--mppi-soyuz_roll_pipelinepy)
8. [Method D: rotating-frame final_docking (`rotating_dock/`)](#8-method-d-rotating-frame-final_docking-rotating_dock)
9. [Results side by side](#9-results-side-by-side)
10. [Assessment and recommended next step](#10-assessment-and-recommended-next-step)
11. [Known limitations](#11-known-limitations)
12. [How to run everything](#12-how-to-run-everything)
13. [Glossary](#13-glossary)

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
| ISS (`collision_avoidance.xml`, `rendezvous_planner/scene.xml`) | ISS, 420 t, tumbling (default (0.1, 0.2, 0.3) °/s for MPPI, 0.2 °/s about z for the planner) | ~80 m away, beside the station | J2, drag, SRP, magnetic on | Methods A, B |
| Two Soyuz (`soyuz_roll_mppi.xml`, `rotating_dock/scene.py`), from the `final_docking` branch | Soyuz, 7 t, J = diag(1e4, 3e4, 3e4) kg·m², CoM on its docking axis; rolls (`--spin`) or tumbles (`--tumble`) | port at (−40, −70, 5) m, at rest | off (as in final_docking) | Methods C, D, and the final_docking comparison |

`final_docking` (branch `origin/final_docking`, John Nitsos) is the reference.
It runs FMT\* and then IPOPT, re-solved every 10 s in the world frame, to a meet
point 20 m out. There it matches the target's roll and flies a 1 m tube to the
port. It only handles a roll about the docking axis (§8).

---

## 2. Where everything lives

```
examples/Project/
├── collision_avoidance.py / .xml   Method A (also the shared MPPI controller)
├── soyuz_roll_pipeline.py          Method C
├── soyuz_roll_mppi.py / .xml       two-Soyuz scene for the MPPI controller (needed by C)
├── rendezvous_planner/             Method B
│   ├── run.py         pipeline: warm start → corridor SCP → fly → viewer
│   ├── config.py      every setting
│   ├── target.py      TargetMotion: predicted rotation, rotating-frame M, W
│   ├── fmt.py         FastTree (FMT*) in the target frame, cost-to-go, warm_start
│   ├── rrt.py         RRT-Connect, shortcut, time_parameterize (older warm start)
│   ├── solver.py      TrajectorySolver: CasADi/IPOPT multiple shooting
│   ├── corridor.py    separating-plane safe corridor
│   ├── collision.py   CollisionChecker on the CoACD hulls
│   ├── tracking.py    make_sim, PlanTracker, fly
│   ├── viz.py         browser layers
│   └── scene.xml      ISS (CoACD collision) + Soyuz
├── rotating_dock/                  Method D
│   ├── dock.py        mission (copy of final_docking's soyuz_roll_dock.py)
│   ├── frame.py       TargetFrame: predicted rotation, M, W; relative_state
│   ├── fmt.py         FMT* in the target frame (copy, modified)
│   ├── ipopt.py       IPOPT in the target frame (copy, modified)
│   └── scene.py       two-Soyuz scene (copy)
└── coacd/
    ├── make_coacd.py  offline CoACD decomposition of the ISS collision meshes
    └── iss_coacd/     97 convex pieces + ISS_coacd.xml
```

All scenes load the upstream meshes from `examples/docking/assets/`. Nothing
outside `examples/Project/` was changed, apart from the README, a comment in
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
  equations: torque-free in `rotating_dock/frame.py`, plus the
  gravity-gradient torque in `rendezvous_planner/target.py`. `ω` is re-measured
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

## 5. Method A: MPPI + hold + dock (`collision_avoidance.py`)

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

**Δv accounting.** `DeltaV` integrates `|F| dt / m` per mode (and the per-axis
sum `|Fx| + |Fy| + |Fz|`). It is shown in the viewer sidebar and the terminal,
and logged by `--headless`.

`make_controller(model, data, orbit, xml_path, keep_out, thrust_lim,
compile_fn)` takes any scene with the same body, site and sensor names. That
is how Methods C and the MPPI comparison reuse it.

---

## 6. Method B: rendezvous planner (`rendezvous_planner/`)

This flies the Soyuz to a hold point 30 m out on the ISS docking axis, with a
10 m hull clearance, as one fuel-optimal plan.

1. **Target motion** (`target.py`). `TargetMotion` predicts the ISS rotation:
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

## 7. Method C: FMT\* + IPOPT + MPPI (`soyuz_roll_pipeline.py`)

This runs on the two-Soyuz scene.

1. **FMT\*** (`rendezvous_planner/fmt.py`) plans once, in the target port
   frame, around the keep-out sphere to the 20 m hold point.
2. **Transfer.** IPOPT (`rendezvous_planner/solver.py` with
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

## 8. Method D: rotating-frame final_docking (`rotating_dock/`)

This is final_docking's mission with everything planned and tracked in F:

| Step | final_docking (world frame) | rotating_dock (target frame) |
|---|---|---|
| Dynamics | `p'' = G(t) p + u/m` | `r'' = M_k (r + c) + W_k r' + u/m`, M/W from the predicted rotation (`frame.py`) |
| FMT\* | Φ from frozen CW | Φ from the frozen rotating-frame model, in ρ = r + c |
| IPOPT | RK4, 1 step per interval | RK4 with sub-steps so that `|ω| h ≤ 0.2 rad` |
| Meet point / tube / spheres | fixed in world axes (valid only for a roll about the axis) | fixed in F (valid for any rotation) |
| Chaser attitude | fixed on the approach, rolls with the target from the meet point | follows the target port throughout, so its sphere offset is constant in F |
| Tracking reference | parabola from each node | the plan integrated every 0.5 s (`dense`) |
| Re-plan | every 10 s, warm start = previous plan | same; previous plan shifted in time (F is target-fixed, so no rotation needed) |

`--tumble WX WY WZ` sets any target angular velocity, in body axes, in °/s.
`--spin` sets a roll about the docking axis. Run `dock.py --help` for options.

---

## 9. Results side by side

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

## 10. Assessment and recommended next step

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
  (`frame.py`) plus small solver changes. Its two requirements (§3) are now
  handled.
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

## 11. Known limitations

- **No sensing or uncertainty.** All controllers read the true state, the true
  target rotation and the true inertia.
- **Latch by thrusters.** In Methods A and C the MuJoCo weld can't be switched
  on from Python, so a PD holds the ports together after latch (about
  0.06 m/s per 30 s).
- **Frozen-spin models.**
  - Method C's `PortMotion` freezes ω for each 10 s solve.
  - FMT\* freezes the whole model for the warm start. That is fine for a warm
    start, but its route choice may be poor (see the fast-roll result).
  - `rotating_dock` predicts ω torque-free over each solve horizon. That is
    exact here, because gravity-gradient torque is off in the two-Soyuz scene.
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

## 12. How to run everything

From the repository root:

```bash
pixi run python examples/Project/collision_avoidance.py              # Method A, viewer (http://localhost:8080)
pixi run python examples/Project/collision_avoidance.py --headless   # Method A, delta-v log
pixi run python examples/Project/rendezvous_planner/run.py           # Method B, planner + viewer
pixi run python examples/Project/rendezvous_planner/run.py --no-viewer
pixi run python examples/Project/soyuz_roll_pipeline.py --spin 3     # Method C
pixi run python examples/Project/soyuz_roll_pipeline.py --compare    # C vs MPPI alone, 0-10 deg/s
pixi run python examples/Project/soyuz_roll_pipeline.py --viewer --spin 3 --port 8091
pixi run python examples/Project/soyuz_roll_mppi.py --spin 3         # MPPI alone on the two-Soyuz scene
pixi run python examples/Project/rotating_dock/dock.py --spin 1      # Method D
pixi run python examples/Project/rotating_dock/dock.py --tumble 1 0.5 0.5
pixi run python examples/Project/rotating_dock/dock.py --viewer --port 8091
pixi run python examples/Project/rotating_dock/endurance_dock.py --spin 3   # Endurance target
```

Comparing against final_docking itself needs its files. Check the branch out
next to this one, then point the comparison at its docking folder:

```bash
git worktree add ../final_docking origin/final_docking
```

```bash
pixi run python examples/Project/soyuz_roll_mppi.py --compare ../final_docking/examples/docking
```

From WSL, open viewers with `explorer.exe http://localhost:8080`.

---

## 13. Glossary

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
| Latch | docking condition: ports within 0.15 m, aligned, slow |
| CoACD | Collision-Aware Convex Decomposition: splits a mesh into convex pieces |
