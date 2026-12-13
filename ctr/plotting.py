"""Figures for the closed-loop simulations (used by simulate.py and plot_results.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ORDER = ["mpc5", "mpc2", "jacobian", "dls"]
STYLE = {
    "mpc5": dict(color="#0b5cad", label="MPC, K = 5", zorder=5),
    "mpc2": dict(color="#2a9d3c", label="MPC, K = 2", zorder=4),
    "jacobian": dict(color="#d1342f", label="Jacobian-based", zorder=3),
    "dls": dict(color="#f08c00", label="Damped least-squares", zorder=3),
}
DESIRED = dict(color="black", ls="--", lw=2.6, label="Desired", zorder=6)
LW = 2.6
TITLES = {
    "line": "Linear trajectory",
    "circle": "Circular trajectory (20 s)",
    "circle3d": "3D circular trajectory (20 s)",
    "circle_fast": "Fast circular trajectory (6 s)",
    "extend": "Insertion trajectory (40 mm)",
}
TUBE_LS = ["-", "--", ":"]


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "axes.labelweight": "bold",
        "axes.linewidth": 1.4,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 12,
        "lines.linewidth": LW,
        "savefig.bbox": "tight",
    })
    return plt


def _style3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 1))
        axis.pane.set_edgecolor((0.8, 0.8, 0.8, 1))
        axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1)
    ax.set_xlabel("X [mm]", labelpad=8)
    ax.set_ylabel("Y [mm]", labelpad=8)
    ax.set_zlabel("Z [mm]", labelpad=8)
    ax.tick_params(labelsize=10)


def _error(log):
    return np.linalg.norm(log["x"] - log["xd"], axis=1)


def _snapped(log):
    return "snap" in str(log.get("status", ""))


def _ordered(logs):
    return {c: logs[c] for c in ORDER if c in logs}


def _zoom3d(ax, logs):
    """Keep the view on the desired path (controllers that snap can leave it)."""
    xd = next(iter(logs.values()))["xd"]
    lo, hi = xd.min(axis=0), xd.max(axis=0)
    span = max(np.max(hi - lo), 4.0)
    c = 0.5 * (lo + hi)
    for setlim, i in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
        setlim(c[i] - 0.65 * span, c[i] + 0.65 * span)


def plot_scenario(name, logs, model, outdir):
    """Detailed figure for one trajectory: tip path, error, tube translations/rotations, robot shape."""
    plt = _setup()
    logs = _ordered(logs)
    N = model.N
    fig = plt.figure(figsize=(19, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], wspace=0.28, hspace=0.32)

    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    xd = next(iter(logs.values()))["xd"]
    ax3.plot(xd[:, 0], xd[:, 1], xd[:, 2], **DESIRED)
    for c, lg in logs.items():
        ax3.plot(lg["x"][:, 0], lg["x"][:, 1], lg["x"][:, 2], lw=LW, **STYLE[c])
    _zoom3d(ax3, logs)
    _style3d(ax3)
    ax3.set_title("Tip trajectory")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=True, fontsize=12)

    ax = fig.add_subplot(gs[0, 1])
    for c, lg in logs.items():
        e = np.maximum(_error(lg)[1:], 1e-4)
        ax.semilogy(lg["t"][1:], e, lw=LW, **STYLE[c])
        if _snapped(lg):
            ax.plot(lg["t"][-1], e[-1], "X", ms=14, mec="black", mew=1.2, color=STYLE[c]["color"], zorder=10)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Tip error [mm]")
    ax.set_title("Tracking error")
    ax.grid(alpha=0.35, which="both")

    ax = fig.add_subplot(gs[0, 2])
    for c, lg in logs.items():
        for i in range(N):
            ax.plot(lg["t"], 1e3 * lg["q"][:, i], ls=TUBE_LS[i % 3], lw=LW, color=STYLE[c]["color"])
    ax.axhline(0, color="black", lw=1.5)
    ax.annotate("entry point", xy=(0.02, 0), xycoords=("axes fraction", "data"), xytext=(0, -4),
                textcoords="offset points", va="top", fontsize=11)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Base position [mm]")
    ax.set_title("Tube translations")
    ax.grid(alpha=0.35)

    ax = fig.add_subplot(gs[1, 1])
    for c, lg in logs.items():
        for i in range(N):
            ax.plot(lg["t"], lg["q"][:, N + i], ls=TUBE_LS[i % 3], lw=LW, color=STYLE[c]["color"])
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Base rotation [rad]")
    ax.set_title("Tube rotations")
    ax.grid(alpha=0.35)
    handles = [plt.Line2D([], [], color="gray", ls=TUBE_LS[i], lw=LW, label=f"Tube {i + 1}") for i in range(N)]
    ax.legend(handles=handles, loc="best", fontsize=11)

    ax = fig.add_subplot(gs[1, 2])
    ref = logs.get("mpc5", next(iter(logs.values())))
    for frac, alpha in ((0.0, 0.35), (0.5, 0.65), (1.0, 1.0)):
        q = ref["q"][int(frac * (len(ref["q"]) - 1))]
        _, psi, _ = model.forward(q)
        bb = 1e3 * model.backbone(q, psi)
        ax.plot(bb[:, 1], bb[:, 2], color=STYLE["mpc5"]["color"], alpha=alpha, lw=3.2,
                label=f"t = {frac * ref['t'][-1]:.1f} s")
    ax.plot(xd[:, 1], xd[:, 2], **{**DESIRED, "lw": 2.0, "label": None})
    ax.set_xlabel("Y [mm]")
    ax.set_ylabel("Z [mm]")
    ax.set_aspect("equal")
    ax.set_title("Robot shape (MPC, K = 5)")
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(alpha=0.35)

    fig.suptitle(TITLES.get(name, name), fontsize=19, fontweight="bold")
    path = Path(outdir) / f"{name}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_summary(runs, outdir, scenarios=("line", "circle", "circle3d", "circle_fast", "extend")):
    """One overview figure: tip paths (top) and tracking errors (bottom) for every trajectory."""
    plt = _setup()
    scenarios = [s for s in scenarios if s in runs]
    n = len(scenarios)
    fig = plt.figure(figsize=(5.4 * n, 10.5))
    gs = fig.add_gridspec(2, n, height_ratios=[1.15, 1], hspace=0.12, wspace=0.28)
    for i, s in enumerate(scenarios):
        logs = _ordered(runs[s])
        ax = fig.add_subplot(gs[0, i], projection="3d")
        xd = next(iter(logs.values()))["xd"]
        ax.plot(xd[:, 0], xd[:, 1], xd[:, 2], **DESIRED)
        for c in reversed(list(logs)):
            lg = logs[c]
            ax.plot(lg["x"][:, 0], lg["x"][:, 1], lg["x"][:, 2], lw=LW, **STYLE[c])
        _zoom3d(ax, logs)
        _style3d(ax)
        ax.set_title(TITLES.get(s, s), pad=0)

        ax2 = fig.add_subplot(gs[1, i])
        for c in reversed(list(logs)):
            lg = logs[c]
            e = np.maximum(_error(lg)[1:], 1e-4)
            ax2.semilogy(lg["t"][1:], e, lw=LW, **STYLE[c])
            if _snapped(lg):
                ax2.plot(lg["t"][-1], e[-1], "X", ms=15, mec="black", mew=1.2, color=STYLE[c]["color"], zorder=10)
        ax2.set_xlabel("Time [s]")
        if i == 0:
            ax2.set_ylabel("Tip error [mm]")
        ax2.grid(alpha=0.35, which="both")

    handles = [plt.Line2D([], [], **{k: v for k, v in DESIRED.items() if k != "zorder"})]
    handles += [plt.Line2D([], [], color=STYLE[c]["color"], lw=LW + 0.6, label=STYLE[c]["label"]) for c in ORDER]
    handles += [plt.Line2D([], [], ls="", marker="X", ms=14, mec="black", color="gray", label="Robot snapped")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=15,
               bbox_to_anchor=(0.5, 0.93))
    path = Path(outdir) / "tracking_summary.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def load_csv(path):
    """Read one run written by the C++ simulator."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    qcols = [n for n in data.dtype.names if n.startswith("q") and n[1:].isdigit()]
    return dict(
        t=data["t"],
        x=np.column_stack([data["x"], data["y"], data["z"]]),
        xd=np.column_stack([data["xd"], data["yd"], data["zd"]]),
        q=np.column_stack([data[c] for c in qcols]),
    )
