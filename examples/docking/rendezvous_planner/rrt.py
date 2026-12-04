"""Geometric path: RRT-Connect, random shortcutting, and timing into a warm start."""

import numpy as np
from config import A_MAX, BOUNDS, MASS, MAX_ITERS, STEP, V_MAX


def rrt_connect(start, goal, is_free, edge_free, rng):
    """Bidirectional RRT (Kuffner & LaValle 2000). Returns (path (K, 3), trees);
    trees = [(points, parents), ...] for the viewer. Raises if no path."""
    if not is_free(start) or not is_free(goal):
        raise ValueError("start or goal is within clearance of the obstacle")
    trees = [{"pts": [np.asarray(start, float)], "par": [-1]},
             {"pts": [np.asarray(goal, float)], "par": [-1]}]

    def extend(tree, q):
        P = np.asarray(tree["pts"])
        i = int(np.argmin(np.sum((P - q) ** 2, axis=1)))
        diff = q - P[i]
        dist = np.linalg.norm(diff)
        new = q if dist <= STEP else P[i] + diff * (STEP / dist)
        if not edge_free(P[i], new):
            return "trapped", None
        tree["pts"].append(new)
        tree["par"].append(i)
        return ("reached" if dist <= STEP else "advanced"), len(tree["pts"]) - 1

    def walk(tree, i):  # node i up to the root
        out = []
        while i != -1:
            out.append(tree["pts"][i])
            i = tree["par"][i]
        return out

    def export():
        return [(np.asarray(t["pts"]), np.asarray(t["par"])) for t in trees]

    a, b = trees
    for _ in range(MAX_ITERS):
        q = b["pts"][0] if rng.random() < 0.05 else rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
        status, ia = extend(a, q)
        if status != "trapped":
            status = "advanced"
            while status == "advanced":  # connect: step b toward a's new node
                status, ib = extend(b, a["pts"][ia])
            if status == "reached":
                path = np.array(walk(a, ia)[::-1] + walk(b, ib)[1:])
                if not np.allclose(path[0], start):  # trees were swapped
                    path = path[::-1]
                return path, export()
        a, b = b, a
    raise RuntimeError(f"RRT-Connect found no path in {MAX_ITERS} iterations")


def shortcut(path, edge_free, rng, iters=200):
    """Replace random stretches of the path with straight free edges."""
    path = np.asarray(path, float).copy()
    for _ in range(iters):
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path), size=2, replace=False))
        if j - i >= 2 and edge_free(path[i], path[j]):
            path = np.vstack([path[: i + 1], path[j:]])
    return path


def time_parameterize(path, N):
    """Trapezoidal speed profile (V_MAX, A_MAX, rest to rest) along the path.
    Returns (T, guess) with guess = dict(t (N+1,), x = [r, v] (N+1, 6), u (N, 3)),
    the layout TrajectorySolver.solve takes as a warm start."""
    path = np.asarray(path, float)
    s_nodes = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    L = s_nodes[-1]
    t_acc = V_MAX / A_MAX
    d_acc = 0.5 * A_MAX * t_acc**2
    if L >= 2 * d_acc:
        v_peak, T = V_MAX, 2 * t_acc + (L - 2 * d_acc) / V_MAX
    else:  # too short to reach V_MAX: triangle profile
        v_peak = np.sqrt(A_MAX * L)
        t_acc, d_acc = v_peak / A_MAX, 0.5 * L
        T = 2 * t_acc

    def s_of_t(t):
        if t < t_acc:
            return 0.5 * A_MAX * t**2
        if t > T - t_acc:
            return L - 0.5 * A_MAX * (T - t) ** 2
        return d_acc + v_peak * (t - t_acc)

    t = np.linspace(0.0, T, N + 1)
    s = np.array([s_of_t(tk) for tk in t])
    pos = np.stack([np.interp(s, s_nodes, path[:, i]) for i in range(3)], axis=1)
    vel = np.gradient(pos, t, axis=0)
    vel[0] = vel[-1] = 0.0
    u = MASS * np.diff(vel, axis=0) / (T / N)  # ignores the small orbital term
    return T, dict(t=t, x=np.hstack([pos, vel]), u=u)
