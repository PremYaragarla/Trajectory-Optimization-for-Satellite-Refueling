# Project: Soyuz rendezvous and docking with a rotating target

Everything here is this fork's own work; the rest of `examples/` is upstream
mjorbit. [PIPELINE.md](PIPELINE.md) explains all of it: the dynamics, each
method, the results and the recommended next step. The scenes use the upstream ISS and Soyuz meshes in
`../docking/assets/`. Run from the repository root.

```bash
pixi run python examples/rendezvous_docking/mppi_iss_dock.py              # viewer, http://localhost:8080
pixi run python examples/rendezvous_docking/mppi_iss_dock.py --headless   # delta-v log only
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --spin 3     # headless summary
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --viewer --spin 3 [--port 8091]
pixi run python examples/rendezvous_docking/hybrid_soyuz_roll.py --compare    # vs MPPI alone, 0-10 deg/s
pixi run python examples/rendezvous_docking/corridor_planner/run.py           # planner + viewer
pixi run python examples/rendezvous_docking/rotating_dock/dock.py --tumble 1 0.5 0.5 [--viewer --port 8091]
pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --spin 3   # same, Endurance target
```

| Path | Contents |
|---|---|
| `mppi_iss_dock.py`, `.xml` | Soyuz → tumbling ISS: MPPI translation (sigma 10 N, L1 fuel cost, keep-out sphere about the ISS CoM) to a hold point where the sphere meets the docking axis; station-keeping PD; final approach along the turning axis; latch. Attitude PD on the wheels matches the ISS port. Delta-v per mode in the sidebar and terminal. The controller takes a scene (`make_controller(..., xml_path, keep_out, thrust_lim, compile_fn)`). |
| `hybrid_soyuz_roll.py` | final_docking's scene with FMT* warm start → IPOPT re-solved every 10 s in the target port frame → MPPI within `MPPI_CLEARANCE` (1 m) of the keep-out sphere → hold → dock. |
| `mppi_soyuz_roll.py`, `.xml` | final_docking's two-Soyuz rolling-target scene, rebuilt with the body/sensor names `mppi_iss_dock` expects; MPPI alone on it, hull-gap measurement, and `--compare DIR` against final_docking's `soyuz_roll_dock.py`. Needed by the pipeline. |
| `corridor_planner/` | Collision-free minimum-fuel approach to the ISS hold point: FMT* (or RRT) warm start, CasADi/IPOPT with safe-corridor planes against the CoACD hulls (10 m clearance), planned in the tumbling target's frame (`target_frame.py`), flown in mjorbit and shown in the browser. See its README. |
| `rotating_dock/` | Copy of final_docking's FMT* + IPOPT mission (re-solve every 10 s, meet point, 1 m tube, latch) planned and tracked in the target port frame (`target_frame.py`: predicted torque-free rotation, CW gravity gradient + Coriolis/centrifugal/Euler terms; exact per-interval steps; dense cubic tracking reference), so the target may roll (`--spin`) or tumble about any axis (`--tumble WX WY WZ`). `scene.py` loads either scene XML (`soyuz_scene.py`, `endurance_scene.py`); `dock_viewer.py` is the browser viewer. `endurance_dock.py`: the same mission on final_endurance's Endurance target (meet point 30 m); its viewer de-spins the docked stack after the latch (visual epilogue, `dock_viewer.SpinDown`). |
| `assets/endurance/` | final_endurance's Endurance STL meshes. |
| `coacd/` | `make_coacd.py` (offline, `pip install coacd`) and its output `iss_coacd/`: the ISS collision meshes split into 97 convex pieces, used by `corridor_planner/scene.xml` and by `mppi_iss_dock`'s keep-out sizing. |