"""Report figure for run.py --plot: paths around the ISS, fuel per stage, thrust, clearance.

All positions are the chaser port relative to the target port, in the target frame F.
"""

import numpy as np
from config import CLEARANCE, MASS, SIM_TIMESTEP
from scipy.spatial import ConvexHull


def plot_run(path, out, exact, fuels, lg, plan):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    pts = np.vstack([out["path"], lg["r"]])
    i, j = np.argsort(np.ptp(pts, axis=0))[::-1][:2]  # the two axes the path spans most
    names = "xyz"

    a = ax[0, 0]
    for k, V in enumerate(exact.obstacles):  # ISS hull silhouettes
        P = V[:, [i, j]]
        P = P[ConvexHull(P).vertices]
        a.fill(P[:, 0], P[:, 1], color="0.75", ec="0.55", lw=0.4,
               label="ISS convex hulls" if k == 0 else None)
    a.plot(*out["path"][:, [i, j]].T, ":", color="tab:gray", lw=1.2, label="FMT* / RRT path")
    if "baseline" in out:
        a.plot(*out["baseline"][:, [i, j]].T, "--", color="tab:red", lw=1.2,
               label="keep-out-sphere baseline")
    a.plot(*out["plan"][:, [i, j]].T, "-", color="tab:blue", lw=2, label="corridor plan")
    a.plot(*lg["r"][:, [i, j]].T, "-", color="tab:orange", lw=1, label="flown (mjorbit)")
    a.plot(*out["path"][0, [i, j]], "o", color="k", label="start")
    a.plot(*out["plan"][-1, [i, j]], "*", color="gold", ms=14, mec="k", label="hold point")
    a.set_aspect("equal")
    a.set_xlabel(f"{names[i]}$_F$ (m)")
    a.set_ylabel(f"{names[j]}$_F$ (m)")
    a.set_title("Approach in the target frame")
    a.legend(fontsize=7, loc="best")

    a = ax[0, 1]
    labels = ["warm start\n(impulsive)"] + [f"SCP {k}" for k in range(1, len(fuels) - 1)] + \
        ["flown"]
    colors = ["tab:gray"] + ["tab:blue"] * (len(fuels) - 2) + ["tab:orange"]
    bars = a.bar(labels, fuels, color=colors)
    a.bar_label(bars, fmt="%.3f", fontsize=8)
    a.set_ylabel(r"$\Delta v$ (m/s)")
    a.set_title("Fuel per stage")

    a = ax[1, 0]
    t, F = lg["t"], lg["F"]
    for k, c in enumerate(("tab:red", "tab:green", "tab:blue")):
        a.plot(t, F[:, k], color=c, lw=0.8, label=f"$F_{names[k]}$ (body)")
    a.set_xlabel("t (s)")
    a.set_ylabel("thrust (N)")
    b = a.twinx()
    b.plot(t, np.cumsum(np.abs(F).sum(axis=1)) * SIM_TIMESTEP / MASS, "k-", lw=1.5,
           label=r"cumulative $\Delta v$")
    b.set_ylabel(r"cumulative $\Delta v$ (m/s)")
    a.axvline(plan["t"][-1], color="0.5", ls=":", lw=1)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    a.set_title("Tracking-controller thrust")

    a = ax[1, 1]
    k = slice(None, None, 50)
    gap = np.array([exact.gap(r) for r in lg["r"][k]])  # LP lower bound, docking attitude
    a.plot(t[k], gap, "-", color="tab:blue", lw=1.5, label="hull gap, flown path (LP bound)")
    if "baseline" in out:
        tb = np.linspace(0, plan["t"][-1], len(out["baseline"]))
        gb = np.array([exact.gap(r) for r in out["baseline"]])
        a.plot(tb, gb, "--", color="tab:red", lw=1.2, label="hull gap, keep-out baseline")
    g, tg = lg["gap"], lg["t_gap"]
    fin = np.isfinite(g)
    if fin.any():
        a.plot(tg[fin], g[fin], ".", color="tab:purple", ms=3, label="MuJoCo gap (actual attitude)")
    a.axhline(CLEARANCE, color="k", ls=":", lw=1, label=f"required clearance {CLEARANCE:.0f} m")
    a.axhline(0, color="k", lw=0.8)
    a.set_xlabel("t (s)")
    a.set_ylabel("gap (m)")
    a.set_ylim(bottom=min(-1.0, np.nanmin(gb) - 1 if "baseline" in out else -1.0))
    err = np.linalg.norm(lg["r"] - lg["r_ref"], axis=1)[lg["t"] <= plan["t"][-1]]
    a.set_title(f"Clearance to the ISS (max tracking error {err.max():.2f} m)")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"[plot] wrote {path}")
