"""Nonlinear model predictive controller of Sec. III (Algorithms 1-3).

Decision variables, eq. (13), one block per prediction step k = 0..K-1:

    z = {q(t0), psi(0, t0), ..., q(t_{K-1}), psi(0, t_{K-1})}

Cost (Algorithm 2), with eq. (9) as stage cost:

    F(z) = sum_k (x_p(t_{k+1}) - x_d(t_{k+1}))^T W (x_p(t_{k+1}) - x_d(t_{k+1}))

where x_p is predicted by solving the CTR model (1) as an IVP from q and psi.

Equality constraints, eq. (14a):
    u3^i(l^i + phi^i, t_k) - U3^i = 0          for every tube i and step k
    x_p(t0) - x(t0) = 0                         (prediction starts at the measured tip)

Inequality constraints, eq. (14b), for every step k:
    -phi^N - eps >= 0                           (outer tube base stays behind the entry point)
    -phi^i + phi^{i+1} - eps >= 0               (tube bases do not collide)
    phi^1 + phi_max >= 0                        (innermost tube's maximum distance from s = 0)

The problem is solved with the primal-dual interior-point method of eqs.
(15)-(18) and Algorithm 3 (mu0 = 0.1, sigma1 = sigma2 = 0.1, Tol = 1e-7).

Implementation details:

* x_p(t0) = x(t0) is enforced as an output-offset correction: the measured tip
  minus the nominal model's tip at the currently applied joints is added to
  every prediction. This is what keeps the prediction anchored at the measured
  position when the model is wrong (e.g. the +-10 % moduli error of Sec. IV).
* The joints move at a bounded rate between samples (actuator limits). Without
  such a link between consecutive q(t_k) the K stages of the static
  (quasi-static) model are decoupled and the horizon would have no effect.
* Two extra ordering constraints keep tube 1 the longest-reaching tube, which
  the model assumes (r^i = r^1, end-effector = tip of tube 1).
* The Hessian of the Lagrangian is the Gauss-Newton approximation of the cost
  Hessian (finite-difference Jacobians of the IVP), damped by sigma1 as in (18).
* A backtracking step on a merit function safeguards the Newton iterations, and
  the number of Newton iterations per sample is capped for real-time use.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import CTRModel


def _max_step(v, dv, tau=0.995):
    """Fraction-to-boundary rule: largest step in (0, 1] keeping v + step * dv > 0."""
    neg = dv < 0
    if not neg.any():
        return 1.0
    return float(min(1.0, tau * np.min(-v[neg] / dv[neg])))


@dataclass
class MPCConfig:
    horizon: int = 5  # K (Sec. IV: 5)
    dt: float = 0.15  # sampling time [s] (Sec. IV, V: 150 ms)
    mu0: float = 0.1  # initial barrier/perturbation parameter
    sigma1: float = 0.1
    sigma2: float = 0.1
    tol: float = 1e-7  # termination tolerance on ||kappa||_inf (C in the paper)
    eps_mu: float = 0.2  # mu <- eps_mu * mu (Algorithm 3, step 10)
    max_newton: int = 25  # Newton iterations per sample (real-time cap)
    weight: np.ndarray = field(default_factory=lambda: np.eye(3))  # W, on tip error in mm
    base_gap: float = 5e-3  # eps in (14b): minimum base separation / distance to entry [m]
    tip_gap: float = 1e-3  # tube i+1 must end at least this far before tube i [m]
    phi_max: float = 0.40  # maximum distance of tube 1's base behind the entry [m]
    v_max: float = 10e-3  # translation speed limit [m/s]
    w_max: float = 1.0  # rotation speed limit [rad/s]


class NMPC:
    """Interior-point NMPC for an N-tube CTR."""

    def __init__(self, model: CTRModel, cfg: MPCConfig | None = None):
        self.model = model
        self.cfg = cfg or MPCConfig()
        N = model.N
        self.N = N
        self.nv = 3 * N  # per stage: phi (mm), theta (rad), psi (1/m)
        # scaled variables: translations in mm, rotations in rad, psi in 1/m
        self.scale = np.concatenate([np.full(N, 1e3), np.ones(N), np.ones(N)])
        self.fd_step = np.concatenate([np.full(N, 1e-4), np.full(N, 1e-6), np.full(N, 1e-5)])
        self.z = None  # warm start
        self.debug = False

    # ------------------------------------------------------------ helpers
    def _split(self, z):
        K, N = self.cfg.horizon, self.N
        Z = z.reshape(K, self.nv) / self.scale
        return Z[:, :2 * N], Z[:, 2 * N:]

    def _model_eval(self, z, offset, jac: bool):
        """Tips in mm (with offset) and distal torsion for every stage; optional Jacobians."""
        K, nv = self.cfg.horizon, self.nv
        Zs = z.reshape(K, nv)
        if jac:
            pert = np.vstack([np.zeros(nv), np.diag(self.fd_step)])  # (nv+1, nv)
            batch = (Zs[:, None, :] + pert[None]).reshape(K * (nv + 1), nv)
        else:
            batch = Zs
        B = batch / self.scale
        tip, u3e = self.model.integrate(B[:, :2 * self.N], B[:, 2 * self.N:])
        x = 1e3 * tip + offset
        if not jac:
            return x, u3e, None, None
        x = x.reshape(K, nv + 1, 3)
        u = u3e.reshape(K, nv + 1, self.N)
        Jx = np.transpose((x[:, 1:] - x[:, :1]) / self.fd_step[None, :, None], (0, 2, 1))
        Ju = np.transpose((u[:, 1:] - u[:, :1]) / self.fd_step[None, :, None], (0, 2, 1))
        return x[:, 0], u[:, 0], Jx, Ju

    def _inequalities(self, q_prev):
        """Linear inequality constraints I(z) = A z + b >= 0 (scaled variables)."""
        cfg, K, N, nv = self.cfg, self.cfg.horizon, self.N, self.nv
        L = self.model.L * 1e3
        gap, tgap, phimax = cfg.base_gap * 1e3, cfg.tip_gap * 1e3, cfg.phi_max * 1e3
        dmax = np.concatenate([np.full(N, cfg.v_max * 1e3 * cfg.dt), np.full(N, cfg.w_max * cfg.dt)])
        rows, rhs = [], []

        def row(k, coeffs, c):
            a = np.zeros(K * nv)
            for idx, v in coeffs:
                a[k * nv + idx] += v
            rows.append(a)
            rhs.append(c)

        qp = q_prev * self.scale[:2 * N]
        for k in range(K):
            row(k, [(N - 1, -1.0)], -gap)  # -phi^N - eps >= 0
            for i in range(N - 1):  # -phi^i + phi^{i+1} - eps >= 0
                row(k, [(i, -1.0), (i + 1, 1.0)], -gap)
            row(k, [(0, 1.0)], phimax)  # phi^1 + phi_max >= 0
            for i in range(N - 1):  # tube i reaches further than tube i+1
                row(k, [(i, 1.0), (i + 1, -1.0)], L[i] - L[i + 1] - tgap)
            for j in range(2 * N):  # |q_k - q_{k-1}| <= dmax
                if k == 0:
                    row(k, [(j, -1.0)], dmax[j] + qp[j])
                    row(k, [(j, 1.0)], dmax[j] - qp[j])
                else:
                    prev = (k - 1) * nv + j - k * nv  # index of q_{k-1, j} relative to stage k
                    row(k, [(j, -1.0), (prev, 1.0)], dmax[j])
                    row(k, [(j, 1.0), (prev, -1.0)], dmax[j])
        return np.array(rows), np.array(rhs)

    # ------------------------------------------------------------ solver
    def solve(self, q_prev, psi_prev, x_meas_mm, x_model_mm, x_des_mm):
        """One MPC step (Algorithm 2 solved with Algorithm 3).

        q_prev : currently applied joints (2N,) SI units.
        psi_prev : entry torsion of the nominal model at q_prev (N,).
        x_meas_mm : measured tip x(t0) [mm].
        x_model_mm : nominal-model tip at q_prev [mm].
        x_des_mm : (K, 3) desired tip at t1..tK [mm].

        Returns q to apply at the next sample, and a dict of diagnostics.
        """
        cfg, K, N, nv = self.cfg, self.cfg.horizon, self.N, self.nv
        W = cfg.weight
        offset = np.asarray(x_meas_mm) - np.asarray(x_model_mm)  # enforces x_p(t0) = x(t0)
        A, b = self._inequalities(np.asarray(q_prev, dtype=float))
        m, nz, ne = A.shape[0], K * nv, K * N

        stage0 = np.concatenate([q_prev, psi_prev]) * self.scale
        if self.z is None:
            z = np.tile(stage0, K)
        else:  # shift the previous solution by one step (warm start)
            Zp = self.z.reshape(K, nv)
            z = np.vstack([Zp[1:], Zp[-1:]]).ravel()

        def evaluate(z, mu, gam, lam1, lam2, jac=True):
            x, u3e, Jx, Ju = self._model_eval(z, offset, jac)
            e = x - x_des_mm
            F = float(np.einsum("ki,ij,kj->", e, W, e))
            E = u3e.ravel()  # U3 = 0
            I = A @ z + b
            out = dict(x=x, e=e, F=F, E=E, I=I)
            if jac:
                gF = np.zeros(nz)
                H = np.zeros((nz, nz))
                GE = np.zeros((ne, nz))
                for k in range(K):
                    sl = slice(k * nv, (k + 1) * nv)
                    gF[sl] = 2.0 * Jx[k].T @ W @ e[k]
                    H[sl, sl] = 2.0 * Jx[k].T @ W @ Jx[k]
                    GE[k * N:(k + 1) * N, sl] = Ju[k]
                out.update(gF=gF, H=H, GE=GE)
                out["kappa"] = kkt(out, mu, gam, lam1, lam2)
            return out

        def kkt(ev, mu, gam, lam1, lam2):  # eq. (17)
            k1 = ev["gF"] - ev["GE"].T @ lam1 - A.T @ lam2
            k2 = lam2 - mu / gam
            k3 = ev["E"]
            k4 = ev["I"] - gam
            return np.concatenate([k1, k2, k3, k4])

        def merit(ev, mu, gam, rho):
            return ev["F"] + rho * (np.abs(ev["E"]).sum() + np.abs(ev["I"] - gam).sum()) - mu * np.log(gam).sum()

        # Algorithm 3, steps 1-2
        mu = cfg.mu0
        ev = evaluate(z, mu, np.ones(m), np.zeros(ne), np.zeros(m))
        gam = np.maximum(ev["I"], 1e-2)
        lam2 = mu / gam
        lam1 = np.linalg.lstsq(ev["GE"].T, ev["gF"] - A.T @ lam2, rcond=None)[0]
        ev["kappa"] = kkt(ev, mu, gam, lam1, lam2)
        C = np.max(np.abs(ev["kappa"]))
        it = 0
        while True:
            while C > mu and it < cfg.max_newton:
                # Newton system, eq. (18)
                Sigma = lam2 / gam
                Mtx = np.zeros((nz + m + ne + m, nz + m + ne + m))
                i1, i2, i3 = nz, nz + m, nz + m + ne
                Mtx[:i1, :i1] = ev["H"] + cfg.sigma1 * np.eye(nz)
                Mtx[:i1, i2:i3] = ev["GE"].T
                Mtx[:i1, i3:] = A.T
                Mtx[i1:i2, i1:i2] = np.diag(Sigma)
                Mtx[i1:i2, i3:] = -np.eye(m)
                Mtx[i2:i3, :i1] = ev["GE"]
                Mtx[i2:i3, i2:i3] = -cfg.sigma2 * np.eye(ne)
                Mtx[i3:, :i1] = A
                Mtx[i3:, i1:i2] = -np.eye(m)
                # unknowns (dz, dgam, -dlam1, -dlam2) as in (18); the slack row is the
                # primal-dual (gamma-scaled) linearisation of k2: Sigma dgam + dlam2 = -k2
                sol = np.linalg.solve(Mtx, -ev["kappa"])
                dz, dgam = sol[:i1], sol[i1:i2]
                dlam1, dlam2 = -sol[i2:i3], -sol[i3:]
                # step 6: largest Theta in (0, 1] keeping the slacks strictly positive
                Theta = _max_step(gam, dgam)
                # dual step (paper: full step on lambda); kept positive for lam2 > 0
                Theta_d = _max_step(lam2, dlam2)
                # safeguard: backtrack on a merit function
                rho = 10.0 + np.max(np.abs(np.concatenate([lam1, lam2]))) if m else 10.0
                m0 = merit(ev, mu, gam, rho)
                for _ in range(6):
                    trial = evaluate(z + Theta * dz, mu, gam + Theta * dgam, lam1, lam2, jac=False)
                    if merit(trial, mu, gam + Theta * dgam, rho) <= m0:
                        break
                    Theta *= 0.5
                # step 7-8
                z = z + Theta * dz
                gam = gam + Theta * dgam
                lam1 = lam1 + Theta_d * dlam1
                lam2 = np.maximum(lam2 + Theta_d * dlam2, 1e-12)
                ev = evaluate(z, mu, gam, lam1, lam2)
                C = np.max(np.abs(ev["kappa"]))
                it += 1
                if self.debug:
                    kap = ev["kappa"]
                    print(f"it {it:2d} mu {mu:.1e} Theta {Theta:.2e} F {ev['F']:.4f} |E| {np.max(np.abs(ev['E'])):.1e} "
                          f"minI {ev['I'].min():.2e} C {C:.2e} k1 {np.abs(kap[:nz]).max():.1e} k2 {np.abs(kap[nz:nz+m]).max():.1e} "
                          f"k3 {np.abs(kap[nz+m:nz+m+ne]).max():.1e} k4 {np.abs(kap[nz+m+ne:]).max():.1e}")
            C0 = np.max(np.abs(kkt(ev, 0.0, gam, lam1, lam2)[np.r_[0:nz, nz + m:nz + m + ne + m]]))
            if C0 <= cfg.tol or it >= cfg.max_newton:
                break
            mu = cfg.eps_mu * mu  # step 10
            ev["kappa"] = kkt(ev, mu, gam, lam1, lam2)
            C = np.max(np.abs(ev["kappa"]))

        self.z = z
        q_seq, psi_seq = self._split(z)
        info = dict(
            iterations=it,
            kkt=float(C0),
            cost=ev["F"],
            eq_max=float(np.max(np.abs(ev["E"]))),
            ineq_min=float(np.min(ev["I"])),
            predicted=ev["x"],
            q_seq=q_seq,
        )
        return q_seq[0], psi_seq[0], info

    def reset(self):
        self.z = None
