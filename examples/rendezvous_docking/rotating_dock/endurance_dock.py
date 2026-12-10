"""Soyuz docks with the rotating Endurance: rotating_dock's mission on final_endurance's scene.

Same pipeline as dock.py (FMT* warm start, IPOPT re-solved every 10 s in the
target port frame, meet point, 1 m tube, latch); only the target changes: the
500 t, 64 m Endurance ring from final_endurance (endurance_scene.py), with the
meet point 30 m out (its keep-out sphere, R = 34.5 m about the ring, plus the
Soyuz sphere and the margin reaches 25.3 m out from the port). --tumble is in
the Endurance body axes (spin/docking axis = body z).

In the viewer, once the ports latch, the docked stack is de-spun to rest (the
film's spin-down, for the visualization only; dock_viewer.SpinDown): the latch goes
rigid, the chaser's thruster plume fires against the spin and the spin ramps to
zero, compressed into 2 minutes, with the real duration for the Soyuz's
thrusters in the sidebar.

    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py  # 2 deg/s roll
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --spin 3
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --tumble 0.5 0.5 1
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --viewer --port 8091
"""

from __future__ import annotations

# --- demo branch: a faster, NOT physically accurate demo -----------------------------
# The mission's timing is fixed by FMT*'s hop durations and FINAL_TIME, not by thrust,
# so the timeline is compressed SPEEDUP x and the thrust raised THRUST_GAIN x so the
# compressed plan is feasible. The spin-down epilogue is also shortened. These patch
# module constants before the scene, mission and viewer are built.
import scene  # noqa: I001  (must be patched before endurance_scene builds its XML)

SPEEDUP = 5.0  # mission timeline compression
THRUST_GAIN = 10.0  # chaser thruster force multiplier
scene.THRUST_MAX *= THRUST_GAIN

import dock  # noqa: E402
import dock_viewer  # noqa: E402
import endurance_scene  # noqa: E402
import fmt  # noqa: E402
import numpy as np  # noqa: E402

dock.THRUST_MAX = scene.THRUST_MAX
dock.U_MAX = scene.THRUST_MAX / np.sqrt(3)
dock.FINAL_TIME /= SPEEDUP
dock.REPLAN /= SPEEDUP
dock.LAST_REPLAN /= SPEEDUP
fmt.DURATIONS = tuple(d / SPEEDUP for d in fmt.DURATIONS)
fmt.EDGE_DT /= SPEEDUP
n, j_max, v_max, seed = fmt.FMT.__init__.__defaults__
fmt.FMT.__init__.__defaults__ = (n, j_max * SPEEDUP, v_max * SPEEDUP, seed)  # dv ~ 1/T
dock_viewer.SpinDown.DELAY, dock_viewer.SpinDown.DURATION = 2.0, 20.0  # was 10 s, 120 s
dock.SPIN = 2.0  # deg/s default roll, was 1 (more dramatic); --spin still overrides

MEET = 30.0  # m, as final_endurance

if __name__ == "__main__":
    dock.main(endurance_scene.make, MEET, "Endurance", spindown=True)
