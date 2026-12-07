"""Report figure for dock.py / endurance_dock.py --plot.

Positions are the chaser port relative to the target port in the target frame F
(target-fixed, turning with it), so a docking path ends at the origin.
"""

import numpy as np
from dock import REPLAN


def plot_mission(path, ms, lg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    names = "xyz"
    x, fx = lg["x"][:, :3], ms.fmt["x"][:, :3]
    i, j = np.argsort(np.ptp(np.vstack([x, fx]), axis=0))[::-1][:2]

    a = ax[0, 0]
    c = ms.c_t_F - ms.c_F  # keep-out sphere, as a constraint on the port position
    th = np.linspace(0, 2 * np.pi, 200)
    a.fill(c[i] + ms.R_keep * np.cos(th), c[j] + ms.R_keep * np.sin(th), color="0.85",
           ec="tab:red", ls="--", label=f"keep-out sphere ({ms.R_keep:.1f} m, projected)")
    a.plot(fx[:, i], fx[:, j], ":", color="tab:gray", lw=1.5, label="FMT* warm start")
    a.plot(x[:, i], x[:, j], "-", color="tab:blue", lw=1.5, label="flown (IPOPT MPC)")
    a.plot(x[0, i], x[0, j], "ko", label="start")
    a.plot(ms.meet_F[i], ms.meet_F[j], "s", color="tab:green", mec="k", label="meet point")
    a.plot(0, 0, "*", color="gold", ms=14, mec="k", label="target port")
    a.set_aspect("equal")
    a.set_xlabel(f"{names[i]}$_F$ (m)")
    a.set_ylabel(f"{names[j]}$_F$ (m)")
    a.set_title(f"{ms.target}, {ms.label}")
    a.legend(fontsize=7)

    def events(a):
        for tv, lab in ((ms.t_meet, "meet"), (ms.t_docked, "docked")):
            if tv is not None:
                a.axvline(tv, color="0.4", ls=":", lw=1)
                a.text(tv, a.get_ylim()[1], f" {lab}", va="top", fontsize=7)

    t = lg["t"]
    a = ax[0, 1]
    a.plot(t, lg["sep"], color="tab:blue", label="port separation")
    a.plot(t, lg["gap"], color="tab:red", label="keep-out sphere gap (approach)")
    a.axhline(0, color="k", lw=0.8)
    a.set_yscale("symlog", linthresh=1.0)
    a.set_ylim(bottom=0)
    a.set_xlabel("t (s)")
    a.set_ylabel("m")
    a.set_title("Separation and keep-out margin")
    a.legend(fontsize=7)
    events(a)

    a = ax[1, 0]
    for k, col in enumerate(("tab:red", "tab:green", "tab:blue")):
        a.plot(t, lg["F"][:, k], color=col, lw=0.7, label=f"$F_{names[k]}$ (body)")
    a.set_xlabel("t (s)")
    a.set_ylabel("thrust (N)")
    b = a.twinx()
    b.plot(t, lg["dv"], "k-", lw=1.5, label=r"cumulative $\Delta v$")
    b.set_ylabel(r"cumulative $\Delta v$ (m/s)")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")
    a.set_title("Thrust")
    events(a)

    a = ax[1, 1]
    for phase, col in (("approach", "tab:blue"), ("final", "tab:orange")):
        s = [v for v in ms.solves if v["phase"] == phase]
        if s:
            ok = np.array([v["success"] for v in s])
            ts = np.array([v["t"] for v in s])
            st = np.array([v["solve_time"] for v in s])
            a.plot(ts[ok], st[ok], "o", color=col, ms=4, label=f"{phase} (converged)")
            if (~ok).any():
                a.plot(ts[~ok], st[~ok], "x", color=col, ms=6, label=f"{phase} (not converged)")
    a.axhline(REPLAN, color="tab:red", ls="--", lw=1, label=f"replan period {REPLAN:g} s")
    a.set_yscale("log")
    a.set_xlabel("t (s)")
    a.set_ylabel("IPOPT solve time (s)")
    a.set_title("Replanning cost")
    a.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"[plot] wrote {path}")
