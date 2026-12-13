"""Closed-loop simulations of Sec. IV.

The plant is the CTR model of Table I with +-10 % error in the tubes' Young's and
shear moduli; the controllers use the nominal model. Each scenario is tracked by:
the MPC with K = 5, the MPC with K = 2, the Jacobian-based controller (19) and
the damped least-squares controller (Kp = 2 I, Lambda = 0.45), all sampled at
150 ms. Results (plots + metrics) are written to ./results.

    python simulate.py                 # all scenarios
    python simulate.py --only line     # one scenario
    python simulate.py --quick         # shorter trajectories
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ctr import CTRModel, JacobianController, MPCConfig, NMPC, paper_tubes, perturb_tubes
from ctr.plotting import plot_scenario, plot_summary

DT = 0.15
# Initial joints: base positions (m) close to those of Fig. 6, rotations (rad)
Q0 = np.array([-0.2858, -0.2025, -0.0945, 0.0, 0.0, 0.0])
# +-10 % model error on E and G (Sec. IV); fixed signs so runs are reproducible
DE = np.array([+0.10, -0.10, +0.10])
DG = np.array([-0.10, +0.10, -0.10])


# ----------------------------------------------------------------- trajectories (mm)
def line(x0, T, d=(-4.0, 10.0, 4.0)):
    # default: about the extent of the linear trajectory in Fig. 5(a)
    d = np.asarray(d, dtype=float)
    return lambda t: x0 + np.clip(np.asarray(t, dtype=float) / T, 0, 1)[..., None] * d, T


def circle(x0, T, r=12.0, tilt_deg=0.0):
    a = np.deg2rad(tilt_deg)
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, np.cos(a), np.sin(a)])
    c = x0 - r * e1  # start the circle at the current tip
    w = 2 * np.pi / T

    def f(t):
        t = np.asarray(t, dtype=float)[..., None]
        return c + r * (np.cos(w * t) * e1 + np.sin(w * t) * e2)

    return f, T


SCENARIOS = {
    "line": lambda x0, q: line(x0, 5.0 if q else 10.0),
    "circle": lambda x0, q: circle(x0, 6.0 if q else 20.0),
    "circle3d": lambda x0, q: circle(x0, 6.0 if q else 20.0, tilt_deg=45.0),
    # same circle in 6 s: the joint-rate limits become active and the horizon matters
    "circle_fast": lambda x0, q: circle(x0, 6.0),
    # 40 mm extension along z: requires coordinated insertion near snapping configurations
    "extend": lambda x0, q: line(x0, 6.0 if q else 10.0, d=(0.0, 0.0, 40.0)),
}
CONTROLLERS = {
    "line": ["mpc5", "mpc2", "jacobian", "dls"],
    "circle": ["mpc5", "mpc2", "jacobian", "dls"],
    "circle3d": ["mpc5", "dls"],
    "circle_fast": ["mpc5", "mpc2", "jacobian", "dls"],
    "extend": ["mpc5", "mpc2", "jacobian", "dls"],
}


# ----------------------------------------------------------------- helpers
def joint_violation(model, q, cfg):
    N = model.N
    phi = q[:N]
    v = []
    v.append(phi[N - 1] + cfg.base_gap)  # outer base must stay behind the entry
    v += [phi[i] - phi[i + 1] + cfg.base_gap for i in range(N - 1)]
    v.append(-phi[0] - cfg.phi_max)
    v += [(model.L[i + 1] + phi[i + 1]) - (model.L[i] + phi[i]) for i in range(N - 1)]
    return max(0.0, max(v))


def run(name, ctrl, model, plant, traj, T, cfg):
    n = int(round(T / DT))
    q = Q0.copy()
    x_plant, psi_plant, ok = plant.forward(q)
    x_nom, psi_nom, _ = model.forward(q)
    K = int(ctrl[3:]) if ctrl.startswith("mpc") else cfg.horizon
    if ctrl.startswith("mpc"):
        mpc = NMPC(model, MPCConfig(**{**cfg.__dict__, "horizon": K}))
    else:
        jc = JacobianController(model, kp=2.0, damping=0.45 if ctrl == "dls" else None, dt=DT)
    log = dict(t=[], x=[], xd=[], q=[], eu=[], viol=[], iters=[], solve_time=[])
    status = "completed"
    for k in range(n + 1):
        t = k * DT
        xm = 1e3 * x_plant
        log["t"].append(t)
        log["x"].append(xm)
        log["xd"].append(traj(t))
        log["q"].append(q.copy())
        log["viol"].append(joint_violation(model, q, cfg))
        if k == n:
            break
        t0 = time.perf_counter()
        if ctrl.startswith("mpc"):
            xd = traj(t + DT * np.arange(1, K + 1))
            q, _, info = mpc.solve(q, psi_nom, xm, 1e3 * x_nom, xd)
            log["eu"].append(info["eq_max"])
            log["iters"].append(info["iterations"])
        else:
            xd_dot = (traj(t + DT) - traj(t)) / DT
            q, psi_nom = jc.step(q, psi_nom, xm, traj(t), xd_dot)
        log["solve_time"].append(time.perf_counter() - t0)
        x_new, psi_plant, ok = plant.forward(q, psi_plant)
        jump = 1e3 * np.linalg.norm(x_new - x_plant)
        x_plant = x_new
        x_nom, psi_nom, _ = model.forward(q, psi_nom)
        if not ok or jump > 10.0:
            status = f"plant instability (snap) at t={t + DT:.2f}s, jump {jump:.1f} mm"
            log["t"].append(t + DT), log["x"].append(1e3 * x_plant), log["xd"].append(traj(t + DT))
            log["q"].append(q.copy()), log["viol"].append(joint_violation(model, q, cfg))
            break
    out = {k: np.array(v) for k, v in log.items()}
    out["status"] = status
    return out


def metrics(log):
    err = np.linalg.norm(log["x"] - log["xd"], axis=1)
    m = dict(
        status=log["status"],
        mean_error_mm=float(err.mean()),
        rmse_mm=float(np.sqrt((err**2).mean())),
        max_error_mm=float(err.max()),
        std_mm=float(err.std()),
        joint_limit_violations=int((log["viol"] > 1e-6).sum()),
        mean_solve_time_s=float(np.mean(log["solve_time"])) if len(log["solve_time"]) else 0.0,
    )
    if len(log["eu"]):
        m["eu_max_per_m"] = float(np.max(log["eu"]))
        m["rmse_u_per_m"] = float(np.sqrt(np.mean(np.square(log["eu"]))))
        m["mean_newton_iters"] = float(np.mean(log["iters"]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(SCENARIOS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    tubes = paper_tubes()
    model = CTRModel(tubes)
    plant = CTRModel(perturb_tubes(tubes, DE, DG))
    cfg = MPCConfig()
    x0, _, ok = plant.forward(Q0)
    assert ok, "initial configuration has no BVP solution"
    x0 = 1e3 * x0
    print(f"initial tip (plant) [mm]: {np.round(x0, 2)}")

    all_metrics, runs = {}, {}
    for name, make in SCENARIOS.items():
        if args.only and name != args.only:
            continue
        traj, T = make(x0, args.quick)
        logs = {}
        for c in CONTROLLERS[name]:
            t0 = time.perf_counter()
            logs[c] = run(name, c, model, plant, traj, T, cfg)
            m = metrics(logs[c])
            all_metrics.setdefault(name, {})[c] = m
            print(f"[{name:9s}] {c:9s} mean {m['mean_error_mm']:.3f} mm  RMSE {m['rmse_mm']:.3f} mm  "
                  f"max {m['max_error_mm']:.2f} mm  joint-limit violations {m['joint_limit_violations']:3d}  "
                  f"{m['status']}  ({time.perf_counter() - t0:.0f} s)", flush=True)
            np.savez(outdir / f"{name}_{c}.npz", **{k: v for k, v in logs[c].items() if k != "status"})
        plot_scenario(name, logs, model, outdir)
        runs[name] = logs

    if not args.only:
        plot_summary(runs, outdir)
    (outdir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    print(f"wrote {outdir}/metrics.json and plots")


if __name__ == "__main__":
    main()
