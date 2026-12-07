"""Every setting of the rendezvous planner, in one place (SI units: m, s, kg, N)."""

from pathlib import Path

import numpy as np

# Scene
XML_PATH = Path(__file__).with_name("scene.xml")
OBSTACLE_BODY = "iss_main"  # top-level body treated as the obstacle (all its children too)
ROBOT_BODY = "soyuz"  # top-level body that moves (the chaser)
TARGET_SITE = "iss_dock_site"  # docking-port frames; docking axis = -x of the target site
ROBOT_SITE = "soyuz_dock_site"
ORBIT_ALT_KM, ORBIT_INC_DEG = 400.0, 51.6  # circular reference orbit the ISS sits on
# Target's initial angular velocity, in its body frame (deg/s). The docking axis
# is body -x through the CoM, so spin about x is the easy case (the chaser only
# rolls) and spin about y or z moves the port on a circle. Off a principal axis
# the target tumbles; the planner predicts that torque-free (target_frame.py).
TARGET_SPIN_DEG_S = (0.0, 0.0, 0.2)

# Chaser (as in scene.xml)
MASS = 7000.0  # kg
THRUST_MAX = 400.0  # N per body axis
TORQUE_MAX = 150.0  # N*m per body axis
INERTIA = np.diag([1.0e4, 3.0e4, 3.0e4])  # kg*m^2

# Path planning (RRT-Connect over the chaser port position, relative to the target port)
HOLD_DISTANCE = 30.0  # m, goal = this far out on the docking axis
BOUNDS = np.array([[-150.0, 150.0]] * 3)  # m, sampling box
STEP = 5.0  # m, max RRT extension
EDGE_RESOLUTION = 0.5  # m, collision-check spacing along edges
CLEARANCE = 10.0  # m, required chaser-ISS gap
MAX_ITERS = 5000
SEED = 0

# FMT* warm start (fmt.py, the default planner; --planner rrt for RRT-Connect)
FMT_SAMPLES = 400  # Halton samples over position and velocity
FMT_J_MAX = 0.3  # m/s, neighbour threshold (two-impulse delta-v); widened if stuck
FMT_V_MAX = 0.4  # m/s, sampled speed range per axis (0.2 doubles T; 1.0 costs fuel, clearance)
FMT_DURATIONS = (30.0, 60.0, 90.0, 120.0, 180.0, 240.0)  # s, coast durations tried
FMT_EDGE_DT = 1.0  # s between collision checks along a coast arc
FMT_PAD = 30.0  # m, sampling box margin around start, goal and the obstacle

# RRT warm start (trapezoidal speed profile along the path)
V_MAX = 0.5  # m/s
A_MAX = 0.5 * THRUST_MAX / MASS  # m/s^2, half the authority

# Trajectory optimisation
N_NODES = 40  # shooting intervals (at least)
MAX_NODE_DT = 24.0  # s, more intervals for long plans (edges are only checked as straight lines)
KEEP_OUT = 20.0  # m, keep-out sphere of the baseline solve (--compare)
SCP_ROUNDS = 4  # corridor rounds
CORRIDOR_BUFFER = 0.1  # m, extra clearance in the corridor planes
PRUNE_DIST = 25.0  # m, hulls farther than this get no plane
TRUST_RADIUS = 10.0  # m, max node move per round (makes pruning safe)
SLACK_WEIGHT = 1.0e3  # cost per metre of corridor violation
assert PRUNE_DIST - TRUST_RADIUS > CLEARANCE + CORRIDOR_BUFFER

# Flying the plan
SIM_TIMESTEP = 0.01  # s
FLY_HOLD = 60.0  # s, hold at the hold point after the plan ends
COLLISION_EVERY = 10  # steps between hull checks
WN, ZETA = 0.2, 1.0  # translation PD
ATT_WN = 0.1  # rad/s, attitude PD
