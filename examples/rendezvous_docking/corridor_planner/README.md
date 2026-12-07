# corridor_planner

Collision-free, minimum-fuel approach of a Soyuz to a hold point 30 m out on the
ISS docking axis. It plans the route, optimizes it, flies it in mjorbit, and
shows the result in the browser.

```bash
pixi run python examples/rendezvous_docking/corridor_planner/run.py              # then http://localhost:8080
pixi run python examples/rendezvous_docking/corridor_planner/run.py --compare    # + baseline, warm vs cold
pixi run python examples/rendezvous_docking/corridor_planner/run.py --no-viewer  # headless
```

| File | Contents |
|---|---|
| `run.py` | The pipeline: path → warm start → corridor rounds → flight → viewer |
| `config.py` | Every setting (scene names, limits, planner and solver parameters) |
| `collision.py` | Collision model; `CollisionChecker` (port geometry, docking attitude, `is_free`, `edge_free`) |
| `fmt.py` | `FastTree`: FMT* under the rotating-frame CW model (the warm start; `--planner fmt`, default) |
| `rrt.py` | `rrt_connect`, `shortcut`, `time_parameterize` (the older warm start; `--planner rrt`) |
| `target_frame.py` | `TargetMotion`: the target's predicted rotation and the target-frame dynamics |
| `solver.py` | `TrajectorySolver`: CW dynamics, RK4 multiple shooting, L1 fuel, CasADi/IPOPT, optional keep-out sphere or corridor planes |
| `corridor.py` | `Corridor`: separating-plane LPs, pruning, exact gap check |
| `tracking.py` | `make_sim` (mjorbit with J2/drag/SRP/magnetic), `PlanTracker` (feedforward + PD, attitude PD), `fly` |
| `viz.py` | `PlannerViz`: browser layers on top of the mjorbit viewer |
| `scene.xml` | ISS + Soyuz: bodies, ports, body-frame thrust/torque actuators |
| `../coacd/iss_coacd/` | 97 CoACD convex pieces for the ISS collision geometry, and their model XML |
| `../coacd/make_coacd.py` | Regenerates `iss_coacd/` (offline; needs `pip install coacd`) |

Dependencies: mjorbit (this repo), mujoco, numpy, scipy, casadi. The viewer
also needs viser through `src/viewer`. The scene reads the upstream meshes in
`../../docking/assets/` and the CoACD pieces in `../coacd/`.
