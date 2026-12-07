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

    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py  # 1 deg/s roll
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --spin 3
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --tumble 0.5 0.5 1
    pixi run python examples/rendezvous_docking/rotating_dock/endurance_dock.py --viewer --port 8091
"""

from __future__ import annotations

import endurance_scene
from dock import main

MEET = 30.0  # m, as final_endurance

if __name__ == "__main__":
    main(endurance_scene.make, MEET, "Endurance", spindown=True)
