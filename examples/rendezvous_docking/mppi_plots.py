"""Report figures for the MPPI pipelines (mppi_iss_dock.py --headless --plot,
hybrid_soyuz_roll.py --plot).

Positions are the Soyuz port relative to the ISS port, in the ISS port frame
(sensor soyuz_port_rel), so the frame turns with the ISS and docking ends at 0.
"""

import numpy as np

COLORS = {"transfer": "tab:purple", "approach": "tab:blue", "hold": "tab:green",
          "dock": "tab:orange", "docked": "tab:gray"}


class FlightLog:
    """Call once per simulation step. Logs every `every` steps; gap_fn (qpos -> m)
    is evaluated every `gap_every` steps, NaN in between."""

    def __init__(self, model, every=10, gap_fn=None, gap_every=100):
        a = model.sensor("soyuz_port_rel")
        self.rel = slice(int(a.adr), int(a.adr) + 3)
        self.every, self.gap_fn, self.gap_every, self.n = every, gap_fn, gap_every, 0
        self.d = {k: [] for k in ("t", "r", "F", "dv", "mode", "gap")}

    def __call__(self, data, F, dv_total, mode):
        if self.n % self.every == 0:
            gap = np.nan
            if self.gap_fn is not None and self.n % self.gap_every == 0:
                gap = self.gap_fn(np.asarray(data.qpos))
            r = np.asarray(data.sensordata)[self.rel].copy()
            for k, v in zip(self.d, (data.time, r, np.array(F[:3]), dv_total, mode, gap)):
                self.d[k].append(v)
        self.n += 1

    def arrays(self):
        return {k: (v if k == "mode" else np.asarray(v)) for k, v in self.d.items()}


def plot_flight(path, log, title, gap_label="keep-out gap", clearance=None, parts=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lg = log.arrays()
    t, r, modes = lg["t"], lg["r"], np.array(lg["mode"])
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))

    a = ax[0, 0]
    i, j = np.argsort(np.ptp(r, axis=0))[::-1][:2]
    for m in dict.fromkeys(modes):
        k = modes == m
        a.plot(np.where(k, r[:, i], np.nan), np.where(k, r[:, j], np.nan), "-", lw=1.5,
               color=COLORS.get(m, "k"), label=m)
    a.plot(r[0, i], r[0, j], "ko", label="start")
    a.plot(0, 0, "*", color="gold", ms=14, mec="k", label="ISS port")
    a.set_aspect("equal")
    a.set_xlabel(f"{'xyz'[i]} (m, ISS port frame)")
    a.set_ylabel(f"{'xyz'[j]} (m, ISS port frame)")
    a.set_title(title)
    a.legend(fontsize=7)

    def shade(a):
        lo, start = 0, modes[0]
        for k in range(1, len(modes) + 1):
            if k == len(modes) or modes[k] != start:
                a.axvspan(t[lo], t[k - 1], color=COLORS.get(start, "k"), alpha=0.08, lw=0)
                if k < len(modes):
                    lo, start = k, modes[k]

    a = ax[0, 1]
    a.plot(t, np.linalg.norm(r, axis=1), color="tab:blue", label="port separation")
    g = np.isfinite(lg["gap"])
    if g.any():
        a.plot(t[g], lg["gap"][g], color="tab:red", label=gap_label)
    if clearance is not None:
        a.axhline(clearance, color="tab:red", ls=":", lw=1, label=f"clearance {clearance:g} m")
    a.set_yscale("symlog", linthresh=1.0)
    a.set_ylim(bottom=0)
    a.set_xlabel("t (s)")
    a.set_ylabel("m")
    a.set_title("Separation and clearance")
    a.legend(fontsize=7)
    shade(a)

    a = ax[1, 0]
    for k, col in enumerate(("tab:red", "tab:green", "tab:blue")):
        a.plot(t, lg["F"][:, k], color=col, lw=0.5, label=f"$F_{'xyz'[k]}$")
    a.set_xlabel("t (s)")
    a.set_ylabel("thrust (N)")
    a.set_title("Thrust command")
    a.legend(fontsize=7, loc="upper right")
    shade(a)

    a = ax[1, 1]
    a.plot(t, lg["dv"], "k-", lw=1.5)
    a.set_xlabel("t (s)")
    a.set_ylabel(r"cumulative $\Delta v$ (m/s)")
    title = r"$\Delta v$"
    if parts:
        title += ": " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()) + " m/s"
    a.set_title(title, fontsize=8)
    shade(a)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"[plot] wrote {path}")
